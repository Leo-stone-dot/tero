//go:build arm64 || amd64

/*
 * Copyright 2026 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package codec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"runtime"
	"sync/atomic"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/jit/mem"
	"github.com/cloudwego/frugal/internal/jit/vm"
	"github.com/cloudwego/frugal/internal/opts"
	"github.com/cloudwego/gopkg/protocol/thrift"
)

var (
	EncMissCount uint64
	EncTypeCount uint64

	encCache = newEncProgCache()

	errNoMem      = errors.New("frugal: buffer is too small")
	errEncOver    = errors.New("frugal: encoder stack overflow")
	errDuplicated = errors.New("frugal: duplicated element within sets")
)

type encProg struct {
	entryPC     uintptr
	vt          reflect.Type
	isPtr       bool
	elemProg    *encProg
	directIface bool
	flatMeasure bool
	flatBase    int
	flatTerms   []flatSizeTerm
	maps        []*mapDesc
	defers      []reflect.Type
	deferProgs  []atomic.Pointer[encProg]
	strLit      [][]byte // keep pinned while entryPC is live
	opts        opts.Options
	encSizeHint atomic.Uint32
}

const maxAdaptiveEncHint = 1 << 20

func isDirectIface(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return true
	case reflect.Array:
		return t.Len() == 1 && isDirectIface(t.Elem())
	case reflect.Struct:
		return t.NumField() == 1 && isDirectIface(t.Field(0).Type)
	default:
		return false
	}
}

func resolveEncoder(key uintptr, vt reflect.Type, o opts.Options) (*encProg, error) {
	if p, ok := encCache.get(key); ok {
		return p, nil
	}
	if vt.Kind() == reflect.Pointer {
		ep, err := resolveEncoder(rtypeKey(vt.Elem()), vt.Elem(), o)
		if err != nil {
			return nil, err
		}
		return encCache.getOrCompute(key, func() (*encProg, error) {
			return &encProg{
				vt:          vt,
				isPtr:       true,
				elemProg:    ep,
				directIface: true,
				opts:        o,
			}, nil
		})
	}
	atomic.AddUint64(&EncMissCount, 1)
	p, err := encCache.getOrCompute(key, func() (*encProg, error) {
		ir, _, err := compileEncoderIR(vt, o)
		if err != nil {
			return nil, err
		}
		code, err := emitEncoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&EncTypeCount, 1)
		return &encProg{
			entryPC:     pc,
			vt:          vt,
			directIface: isDirectIface(vt),
			flatMeasure: ir.flatMeasure,
			flatBase:    ir.flatBase,
			flatTerms:   ir.flatTerms,
			maps:        ir.maps,
			defers:      ir.defers,
			deferProgs:  make([]atomic.Pointer[encProg], len(ir.defers)),
			strLit:      ir.strLit,
			opts:        o,
		}, nil
	})
	return p, err
}

// PretouchEncoder compiles vt ahead of time and returns deferred child types.
func PretouchEncoder(vt reflect.Type, o opts.Options) (map[reflect.Type]struct{}, error) {
	key := rtypeKey(vt)
	if _, ok := encCache.get(key); ok {
		return nil, nil
	}
	var defers map[reflect.Type]struct{}
	_, err := encCache.getOrCompute(key, func() (*encProg, error) {
		ir, d, err := compileEncoderIR(vt, o)
		if err != nil {
			return nil, err
		}
		defers = d
		code, err := emitEncoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&EncTypeCount, 1)
		return &encProg{
			entryPC:     pc,
			vt:          vt,
			directIface: isDirectIface(vt),
			flatMeasure: ir.flatMeasure,
			flatBase:    ir.flatBase,
			flatTerms:   ir.flatTerms,
			maps:        ir.maps,
			defers:      ir.defers,
			deferProgs:  make([]atomic.Pointer[encProg], len(ir.defers)),
			strLit:      ir.strLit,
			opts:        o,
		}, nil
	})
	return defers, err
}

// jitPtr converts a valid Go heap/slice pointer returned as a uintptr from
// the Leaf-Frame JIT register context back into unsafe.Pointer without
// tripping -d=checkptr=2 provenance tracking across the asm boundary.
//
//go:nocheckptr
//go:noinline
func jitPtr(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

// EncodedSize measures the Thrift Binary encoded size of val.
func EncodedSize(val interface{}) int {
	typKey, data := efaceParts(val)
	if typKey != 0 {
		if prog, ok := encCache.getFast(typKey); ok {
			if prog.isPtr {
				if data == nil {
					return 0
				}
				prog = prog.elemProg
			} else if prog.directIface {
				goto slow
			}
			if prog.flatMeasure {
				sz := prog.flatBase
				terms := prog.flatTerms
				switch len(terms) {
				case 0:
				case 1:
					sz += int(*(*int64)(unsafe.Add(data, terms[0].lenOff))) * terms[0].mult
				case 2:
					sz += int(*(*int64)(unsafe.Add(data, terms[0].lenOff))) * terms[0].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[1].lenOff))) * terms[1].mult
				case 3:
					sz += int(*(*int64)(unsafe.Add(data, terms[0].lenOff))) * terms[0].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[1].lenOff))) * terms[1].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[2].lenOff))) * terms[2].mult
				case 4:
					sz += int(*(*int64)(unsafe.Add(data, terms[0].lenOff))) * terms[0].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[1].lenOff))) * terms[1].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[2].lenOff))) * terms[2].mult
					sz += int(*(*int64)(unsafe.Add(data, terms[3].lenOff))) * terms[3].mult
				default:
					for _, t := range terms {
						sz += int(*(*int64)(unsafe.Add(data, t.lenOff))) * t.mult
					}
				}
				runtime.KeepAlive(val)
				return sz
			}
		}
	}
slow:
	n, err := EncodeObject(nil, nil, val)
	if err != nil {
		panic(fmt.Errorf("frugal: cannot measure encoded size: %w", err))
	}
	return n
}

// EncodeObject encodes val into buf (or measures size when buf == nil).
func EncodeObject(buf []byte, w thrift.NocopyWriter, val interface{}) (int, error) {
	typKey, data := efaceParts(val)
	if typKey == 0 {
		return 0, errors.New("frugal: cannot encode nil interface")
	}
	prog, ok := encCache.getFast(typKey)
	if !ok {
		if prog, ok = encCache.get(typKey); !ok {
			var err error
			prog, err = resolveEncoder(typKey, reflect.TypeOf(val), opts.GetDefaultOptions())
			if err != nil {
				return -1, err
			}
		}
	}

	var wp uintptr
	if prog.isPtr {
		if data == nil {
			// Nil top-level pointer encodes 0 bytes (matches legacy Frugal JIT compilePtr).
			return 0, nil
		}
		wp = uintptr(data)
		prog = prog.elemProg
	} else if prog.directIface {
		// Rare value-boxed direct-interface type (e.g. top-level map or 1-ptr-field struct).
		// Keep slot heap-allocated so stack growth during VM-Exits never invalidates wp.
		slot := new(unsafe.Pointer)
		*slot = data
		wp = uintptr(unsafe.Pointer(slot))
		defer runtime.KeepAlive(slot)
	} else {
		wp = uintptr(data)
	}

	n, err := runEncode(prog, buf, w, wp)
	runtime.KeepAlive(val)
	runtime.KeepAlive(buf)
	return n, err
}

func roundEncHint(n int) uint32 {
	if n <= 0 {
		return 64
	}
	pad := n >> 3 // +12.5% predictive headroom for variable-size nested containers
	if pad < 32 {
		pad = 32
	} else if pad > 4096 {
		pad = 4096
	}
	h := (n + pad + 63) &^ 63
	if h > maxAdaptiveEncHint {
		h = maxAdaptiveEncHint
	}
	return uint32(h)
}

func growSlice(dst []byte, need int) []byte {
	base := len(dst)
	newCap := base + need
	if base > 0 {
		if double := cap(dst) * 2; double > newCap {
			newCap = double
		}
	}
	next := make([]byte, base, newCap)
	if base > 0 {
		copy(next, dst)
	}
	return next
}

// AppendObject appends the Thrift Binary Protocol serialization of val to dst
// and returns the extended slice, preserving dst[:len(dst)].
func AppendObject(dst []byte, val interface{}) ([]byte, error) {
	typKey, data := efaceParts(val)
	if typKey == 0 {
		return dst, errors.New("frugal: cannot encode nil interface")
	}
	prog, ok := encCache.getFast(typKey)
	if !ok {
		if prog, ok = encCache.get(typKey); !ok {
			var err error
			prog, err = resolveEncoder(typKey, reflect.TypeOf(val), opts.GetDefaultOptions())
			if err != nil {
				return dst, err
			}
		}
	}

	var wp uintptr
	var dataPtr unsafe.Pointer
	var directSlot *unsafe.Pointer
	if prog.isPtr {
		if data == nil {
			// Nil top-level pointer encodes 0 bytes (matches EncodeObject).
			return dst, nil
		}
		dataPtr = data
		wp = uintptr(data)
		prog = prog.elemProg
	} else if prog.directIface {
		directSlot = new(unsafe.Pointer)
		*directSlot = data
		dataPtr = unsafe.Pointer(directSlot)
		wp = uintptr(dataPtr)
	} else {
		dataPtr = data
		wp = uintptr(data)
	}

	base := len(dst)
	avail := cap(dst) - base
	hint := int(prog.encSizeHint.Load())
	if avail == 0 || (base > 0 && hint > 0 && avail < hint) {
		need := hint
		if need == 0 {
			if prog.flatMeasure {
				sz := prog.flatBase
				for _, t := range prog.flatTerms {
					sz += int(*(*int64)(unsafe.Add(dataPtr, t.lenOff))) * t.mult
				}
				need = sz
				if sz > 0 && sz <= maxAdaptiveEncHint {
					h := roundEncHint(sz)
					prog.encSizeHint.Store(h)
					hint = int(h)
				}
			} else {
				need = 256
			}
		}
		if need <= 0 {
			need = 64
		}
		if base == 0 {
			dst = make([]byte, 0, need)
		} else {
			dst = growSlice(dst, need)
		}
	}

	out := dst[base:cap(dst)]
	n, err := runEncode(prog, out, nil, wp)
	if err == nil {
		if n <= maxAdaptiveEncHint && (n > hint || (hint > 0 && n < hint>>1)) {
			prog.encSizeHint.Store(roundEncHint(n))
		}
		runtime.KeepAlive(val)
		runtime.KeepAlive(directSlot)
		return dst[:base+n], nil
	}

	if errors.Is(err, errNoMem) {
		exact, merr := runEncode(prog, nil, nil, wp)
		if merr != nil {
			runtime.KeepAlive(val)
			runtime.KeepAlive(directSlot)
			return dst[:base], merr
		}
		if exact <= maxAdaptiveEncHint && (exact > hint || (hint > 0 && exact < hint>>1)) {
			prog.encSizeHint.Store(roundEncHint(exact))
		}
		if base == 0 {
			dst = make([]byte, 0, exact)
		} else {
			next := make([]byte, base, base+exact)
			copy(next, dst)
			dst = next
		}
		n, err = runEncode(prog, dst[base:base+exact], nil, wp)
		runtime.KeepAlive(val)
		runtime.KeepAlive(directSlot)
		if err != nil {
			return dst[:base], err
		}
		return dst[:base+n], nil
	}

	runtime.KeepAlive(val)
	runtime.KeepAlive(directSlot)
	return dst[:base], err
}

func runEncode(prog *encProg, buf []byte, w thrift.NocopyWriter, wp uintptr) (int, error) {
	var ctx vm.EncodeCtx
	if len(buf) > 0 {
		ctx.BufPtr = uintptr(unsafe.Pointer(unsafe.SliceData(buf)))
		ctx.BufLen = int64(len(buf))
	} else if buf != nil {
		// Non-nil empty slice: still enter encode mode so ErrNoMem is returned if needed.
		ctx.BufPtr = uintptr(unsafe.Pointer(&zeroByte))
		ctx.BufLen = 0
	}
	ctx.WP = wp
	// StackPtr == 0 tells JIT to derive InlineStack directly from CTX (stack-move safe!).
	ctx.StackCap = vm.EncInlineStackCap
	ctx.LoopBudget = vm.DefaultLoopBudget
	if w != nil {
		ctx.HasNoCopy = 1
	}

	var dynStack []vm.EncFrame
	pc := prog.entryPC

	for {
		exit := vm.Enter(pc, unsafe.Pointer(&ctx))
		switch exit {
		case vm.ExitDone:
			return int(ctx.Pos), nil
		case vm.ExitError:
			switch ctx.ErrCode {
			case vm.ErrNoMem:
				return int(ctx.Pos), errNoMem
			case vm.ErrStackOverflow:
				return int(ctx.Pos), errEncOver
			case vm.ErrDuplicatedSet:
				return int(ctx.Pos), errDuplicated
			default:
				return int(ctx.Pos), fmt.Errorf("frugal: encoder error %d", ctx.ErrCode)
			}
		case vm.ExitYield:
			ctx.LoopBudget = vm.DefaultLoopBudget
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitGrowStack:
			newCap := int(ctx.StackCap) * 2
			if newCap > defs.StackSize {
				if int(ctx.StackCap) >= defs.StackSize {
					return int(ctx.Pos), errEncOver
				}
				newCap = defs.StackSize
			}
			ns := make([]vm.EncFrame, newCap)
			if dynStack == nil {
				copy(ns, ctx.InlineStack[:ctx.ST])
			} else {
				copy(ns, dynStack[:ctx.ST])
			}
			dynStack = ns
			ctx.StackPtr = uintptr(unsafe.Pointer(&dynStack[0]))
			ctx.StackCap = int64(len(dynStack))
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitCheckUnique:
			if checkUnique(ctx.Arg0, ctx.Arg2, ctx.Arg1) {
				return int(ctx.Pos), errDuplicated
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitWriteNoCopy:
			n := int(ctx.Arg1)
			src := unsafe.Slice((*byte)(jitPtr(ctx.Arg2)), n)
			if err := w.WriteDirect(src, int(ctx.BufLen)-int(ctx.Pos)-n); err != nil {
				return int(ctx.Pos), err
			}
			ctx.Pos += int64(n)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitMeasureMap:
			md := prog.maps[ctx.Arg0]
			if swissMapFastReady && md.fast == mapFastStrStr {
				ctx.Pos += int64(swissMeasureStrStr(*(*unsafe.Pointer)(jitPtr(ctx.WP))))
				pc = prog.entryPC + uintptr(ctx.ResumeOff)
				continue
			}
			sz, err := measureMap(md, jitPtr(ctx.WP))
			if err != nil {
				return int(ctx.Pos), err
			}
			ctx.Pos += int64(sz)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitEncodeMap:
			md := prog.maps[ctx.Arg0]
			if swissMapFastReady && md.fast == mapFastStrStr {
				dst := buf[ctx.Pos:]
				if len(dst) < 6 {
					return int(ctx.Pos), errNoMem
				}
				dst[0] = byte(md.kTag)
				dst[1] = byte(md.vTag)
				written, err := swissEncodeStrStr(dst, *(*unsafe.Pointer)(jitPtr(ctx.WP)))
				if err != nil {
					return int(ctx.Pos), err
				}
				ctx.Pos += int64(written)
				pc = prog.entryPC + uintptr(ctx.ResumeOff)
				continue
			}
			written, err := encodeMap(md, buf[ctx.Pos:], w, jitPtr(ctx.WP))
			if err != nil {
				return int(ctx.Pos), err
			}
			ctx.Pos += int64(written)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		case vm.ExitEncodeDefer:
			idx := ctx.Arg0
			child := prog.deferProgs[idx].Load()
			if child == nil {
				dt := prog.defers[idx]
				var err error
				child, err = resolveEncoder(rtypeKey(dt), dt, prog.opts)
				if err != nil {
					return int(ctx.Pos), err
				}
				prog.deferProgs[idx].Store(child)
			}
			var subBuf []byte
			if ctx.BufPtr != 0 {
				subBuf = buf[ctx.Pos:]
			}
			n, err := runEncode(child, subBuf, w, ctx.WP)
			if err != nil {
				return int(ctx.Pos), err
			}
			ctx.Pos += int64(n)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)
		default:
			panic(fmt.Sprintf("frugal: unknown encoder VM exit %d", exit))
		}
	}
}

var zeroByte byte

// --- SwissMap-Native Map Measure & Encode (zero go:linkname) ---

func measureMap(md *mapDesc, mapPtr unsafe.Pointer) (int, error) {
	return measureMapRaw(md, *(*unsafe.Pointer)(mapPtr))
}

func measureFlat(prog *encProg, p unsafe.Pointer) int {
	sz := prog.flatBase
	terms := prog.flatTerms
	for _, t := range terms {
		sz += int(*(*int64)(unsafe.Add(p, t.lenOff))) * t.mult
	}
	return sz
}

func measureMapRaw(md *mapDesc, rawMap unsafe.Pointer) (int, error) {
	if swissMapFastReady {
		if md.fast == mapFastStrStr {
			return swissMeasureStrStr(rawMap), nil
		}
		if sz, ok, err := swissMeasureMapRaw(md, rawMap); ok {
			return sz, err
		}
	}
	mapPtr := unsafe.Pointer(&rawMap)
	// Fast monomorphic paths (zero reflection, native SwissMap).
	switch md.fast {
	case mapFastStrStr:
		m := *(*map[string]string)(mapPtr)
		sz := 6
		for k, v := range m {
			sz += 4 + len(k) + 4 + len(v)
		}
		return sz, nil
	case mapFastStrI64:
		m := *(*map[string]int64)(mapPtr)
		vSize := 8
		if md.vIsEnum {
			vSize = 4
		}
		sz := 6 + len(m)*vSize
		for k := range m {
			sz += 4 + len(k)
		}
		return sz, nil
	case mapFastStrI32:
		m := *(*map[string]int32)(mapPtr)
		sz := 6 + len(m)*4
		for k := range m {
			sz += 4 + len(k)
		}
		return sz, nil
	case mapFastStrBool:
		m := *(*map[string]bool)(mapPtr)
		sz := 6 + len(m)
		for k := range m {
			sz += 4 + len(k)
		}
		return sz, nil
	case mapFastStrF64:
		m := *(*map[string]float64)(mapPtr)
		sz := 6 + len(m)*8
		for k := range m {
			sz += 4 + len(k)
		}
		return sz, nil
	case mapFastStrBin:
		m := *(*map[string][]byte)(mapPtr)
		sz := 6
		for k, v := range m {
			sz += 4 + len(k) + 4 + len(v)
		}
		return sz, nil
	case mapFastI64Str:
		m := *(*map[int64]string)(mapPtr)
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + len(m)*kSize
		for _, v := range m {
			sz += 4 + len(v)
		}
		return sz, nil
	case mapFastI64I64:
		m := *(*map[int64]int64)(mapPtr)
		pairSize := 16
		if md.kIsEnum {
			pairSize -= 4
		}
		if md.vIsEnum {
			pairSize -= 4
		}
		return 6 + len(m)*pairSize, nil
	case mapFastI64I32:
		m := *(*map[int64]int32)(mapPtr)
		pairSize := 12
		if md.kIsEnum {
			pairSize = 8
		}
		return 6 + len(m)*pairSize, nil
	case mapFastI64I16:
		m := *(*map[int64]int16)(mapPtr)
		pairSize := 10
		if md.kIsEnum {
			pairSize = 6
		}
		return 6 + len(m)*pairSize, nil
	case mapFastI32Str:
		m := *(*map[int32]string)(mapPtr)
		sz := 6 + len(m)*4
		for _, v := range m {
			sz += 4 + len(v)
		}
		return sz, nil
	case mapFastI32I32:
		m := *(*map[int32]int32)(mapPtr)
		return 6 + len(m)*8, nil
	case mapFastI32I64:
		m := *(*map[int32]int64)(mapPtr)
		pairSize := 12
		if md.vIsEnum {
			pairSize = 8
		}
		return 6 + len(m)*pairSize, nil
	case mapFastI16Str:
		m := *(*map[int16]string)(mapPtr)
		sz := 6 + len(m)*2
		for _, v := range m {
			sz += 4 + len(v)
		}
		return sz, nil
	case mapFastI8Str:
		m := *(*map[int8]string)(mapPtr)
		sz := 6 + len(m)
		for _, v := range m {
			sz += 4 + len(v)
		}
		return sz, nil
	case mapFastStrListStr:
		m := *(*map[string][]string)(mapPtr)
		sz := 6 + len(m)*9
		for k, v := range m {
			sz += len(k)
			for _, s := range v {
				sz += 4 + len(s)
			}
		}
		return sz, nil
	case mapFastI64ListStr:
		m := *(*map[int64][]string)(mapPtr)
		sz := 6 + len(m)*13
		for _, v := range m {
			for _, s := range v {
				sz += 4 + len(s)
			}
		}
		return sz, nil
	case mapFastI32ListStr:
		m := *(*map[int32][]string)(mapPtr)
		sz := 6 + len(m)*9
		for _, v := range m {
			for _, s := range v {
				sz += 4 + len(s)
			}
		}
		return sz, nil
	case mapFastStrListI64:
		m := *(*map[string][]int64)(mapPtr)
		elemSz := 8
		if md.vElemIsEnum {
			elemSz = 4
		}
		sz := 6 + len(m)*9
		for k, v := range m {
			sz += len(k) + len(v)*elemSz
		}
		return sz, nil
	case mapFastStrListI32:
		m := *(*map[string][]int32)(mapPtr)
		sz := 6 + len(m)*9
		for k, v := range m {
			sz += len(k) + len(v)*4
		}
		return sz, nil
	case mapFastStrListF64:
		m := *(*map[string][]float64)(mapPtr)
		sz := 6 + len(m)*9
		for k, v := range m {
			sz += len(k) + len(v)*8
		}
		return sz, nil
	case mapFastStrListBool:
		m := *(*map[string][]bool)(mapPtr)
		sz := 6 + len(m)*9
		for k, v := range m {
			sz += len(k) + len(v)
		}
		return sz, nil
	case mapFastI64ListI64:
		m := *(*map[int64][]int64)(mapPtr)
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		elemSz := 8
		if md.vElemIsEnum {
			elemSz = 4
		}
		sz := 6 + len(m)*(kSz+5)
		for _, v := range m {
			sz += len(v) * elemSz
		}
		return sz, nil
	case mapFastI64ListI32:
		m := *(*map[int64][]int32)(mapPtr)
		sz := 6 + len(m)*13
		for _, v := range m {
			sz += len(v) * 4
		}
		return sz, nil
	case mapFastI64ListF64:
		m := *(*map[int64][]float64)(mapPtr)
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		sz := 6 + len(m)*(kSz+5)
		for _, v := range m {
			sz += len(v) * 8
		}
		return sz, nil
	case mapFastI64ListBool:
		m := *(*map[int64][]bool)(mapPtr)
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		sz := 6 + len(m)*(kSz+5)
		for _, v := range m {
			sz += len(v)
		}
		return sz, nil
	case mapFastI64Bool:
		m := *(*map[int64]bool)(mapPtr)
		pairSz := 9
		if md.kIsEnum {
			pairSz = 5
		}
		return 6 + len(m)*pairSz, nil
	case mapFastI64F64:
		m := *(*map[int64]float64)(mapPtr)
		pairSz := 16
		if md.kIsEnum {
			pairSz = 12
		}
		return 6 + len(m)*pairSz, nil
	case mapFastI32Bool:
		m := *(*map[int32]bool)(mapPtr)
		return 6 + len(m)*5, nil
	case mapFastI32F64:
		m := *(*map[int32]float64)(mapPtr)
		return 6 + len(m)*12, nil
	case mapFastI64Bin:
		m := *(*map[int64][]byte)(mapPtr)
		sz := 6 + len(m)*12
		for _, v := range m {
			sz += len(v)
		}
		return sz, nil
	case mapFastI32Bin:
		m := *(*map[int32][]byte)(mapPtr)
		sz := 6 + len(m)*8
		for _, v := range m {
			sz += len(v)
		}
		return sz, nil
	case mapFastI64Ptr:
		m := *(*map[int64]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + len(m)*kSize
		if md.v.T == defs.T_map {
			for _, v := range m {
				n, err := measureMapRaw(md.vMapDesc, v)
				if err != nil {
					return sz, err
				}
				sz += n
			}
			return sz, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if vProg.flatMeasure {
			for _, v := range m {
				if v == nil {
					sz++
					continue
				}
				sz += measureFlat(vProg, v)
			}
			return sz, nil
		}
		for _, v := range m {
			if v == nil {
				sz++
				continue
			}
			n, err := runEncode(vProg, nil, nil, uintptr(v))
			if err != nil {
				return sz, err
			}
			sz += n
		}
		return sz, nil
	case mapFastI32Ptr:
		m := *(*map[int32]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		sz := 6 + len(m)*4
		if md.v.T == defs.T_map {
			for _, v := range m {
				n, err := measureMapRaw(md.vMapDesc, v)
				if err != nil {
					return sz, err
				}
				sz += n
			}
			return sz, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if vProg.flatMeasure {
			for _, v := range m {
				if v == nil {
					sz++
					continue
				}
				sz += measureFlat(vProg, v)
			}
			return sz, nil
		}
		for _, v := range m {
			if v == nil {
				sz++
				continue
			}
			n, err := runEncode(vProg, nil, nil, uintptr(v))
			if err != nil {
				return sz, err
			}
			sz += n
		}
		return sz, nil
	case mapFastStrPtr:
		m := *(*map[string]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		sz := 6
		if md.v.T == defs.T_map {
			for k, v := range m {
				n, err := measureMapRaw(md.vMapDesc, v)
				if err != nil {
					return sz, err
				}
				sz += 4 + len(k) + n
			}
			return sz, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if vProg.flatMeasure {
			for k, v := range m {
				sz += 4 + len(k)
				if v == nil {
					sz++
					continue
				}
				sz += measureFlat(vProg, v)
			}
			return sz, nil
		}
		for k, v := range m {
			sz += 4 + len(k)
			if v == nil {
				sz++
				continue
			}
			n, err := runEncode(vProg, nil, nil, uintptr(v))
			if err != nil {
				return sz, err
			}
			sz += n
		}
		return sz, nil
	case mapFastI64ListPtr:
		m := *(*map[int64][]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + len(m)*(kSize+5)
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if vProg.flatMeasure {
			for _, list := range m {
				for _, ep := range list {
					if ep == nil {
						sz++
						continue
					}
					sz += measureFlat(vProg, ep)
				}
			}
			return sz, nil
		}
		for _, list := range m {
			for _, ep := range list {
				if ep == nil {
					sz++
					continue
				}
				n, err := runEncode(vProg, nil, nil, uintptr(ep))
				if err != nil {
					return sz, err
				}
				sz += n
			}
		}
		return sz, nil
	case mapFastStrListPtr:
		m := *(*map[string][]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		sz := 6
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if vProg.flatMeasure {
			for k, list := range m {
				sz += 4 + len(k) + 5
				for _, ep := range list {
					if ep == nil {
						sz++
						continue
					}
					sz += measureFlat(vProg, ep)
				}
			}
			return sz, nil
		}
		for k, list := range m {
			sz += 4 + len(k) + 5
			for _, ep := range list {
				if ep == nil {
					sz++
					continue
				}
				n, err := runEncode(vProg, nil, nil, uintptr(ep))
				if err != nil {
					return sz, err
				}
				sz += n
			}
		}
		return sz, nil
	case mapFastPtrPtr:
		m := *(*map[unsafe.Pointer]unsafe.Pointer)(mapPtr)
		if len(m) == 0 {
			return 6, nil
		}
		sz := 6
		kProg, err := md.resolveEncProg(true)
		if err != nil {
			return sz, err
		}
		if md.v.T == defs.T_map {
			for k, v := range m {
				if k == nil {
					sz++
				} else {
					kn, err := runEncode(kProg, nil, nil, uintptr(k))
					if err != nil {
						return sz, err
					}
					sz += kn
				}
				vn, err := measureMapRaw(md.vMapDesc, v)
				if err != nil {
					return sz, err
				}
				sz += vn
			}
			return sz, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, err
		}
		if kProg.flatMeasure && vProg.flatMeasure {
			for k, v := range m {
				if k == nil {
					sz++
				} else {
					sz += measureFlat(kProg, k)
				}
				if v == nil {
					sz++
				} else {
					sz += measureFlat(vProg, v)
				}
			}
			return sz, nil
		}
		for k, v := range m {
			if k == nil {
				sz++
			} else {
				kn, err := runEncode(kProg, nil, nil, uintptr(k))
				if err != nil {
					return sz, err
				}
				sz += kn
			}
			if v == nil {
				sz++
			} else {
				vn, err := runEncode(vProg, nil, nil, uintptr(v))
				if err != nil {
					return sz, err
				}
				sz += vn
			}
		}
		return sz, nil
	}

	// General SwissMap-safe path via standard reflect.MapIter (zero reflect.NewAt / ptrTo, zero defer).
	if rawMap == nil {
		return 6, nil
	}
	sc := md.getScratch()
	*(*unsafe.Pointer)(sc.mp) = rawMap
	cnt := sc.mv.Len()
	if cnt == 0 {
		md.putScratch(sc)
		return 6, nil
	}
	if md.kFixed > 0 && md.vFixed > 0 {
		md.putScratch(sc)
		return 6 + cnt*(md.kFixed+md.vFixed), nil
	}
	sz := 6
	if md.kFixed > 0 {
		sz += cnt * md.kFixed
	}
	if md.vFixed > 0 {
		sz += cnt * md.vFixed
	}

	var kProg, vProg *encProg
	var err error
	if md.kFixed == 0 && (md.k.T == defs.T_struct || (md.k.T == defs.T_pointer && md.k.V.T == defs.T_struct)) {
		if kProg, err = md.resolveEncProg(true); err != nil {
			md.putScratch(sc)
			return sz, err
		}
	}
	if md.vFixed == 0 && (md.v.T == defs.T_struct || (md.v.T == defs.T_pointer && md.v.V.T == defs.T_struct)) {
		if vProg, err = md.resolveEncProg(false); err != nil {
			md.putScratch(sc)
			return sz, err
		}
	}

	sc.iter.Reset(sc.mv)
	for sc.iter.Next() {
		if md.kFixed == 0 {
			sc.kv.SetIterKey(&sc.iter)
			n, err := measureElem(md.k, md.kMapDesc, kProg, sc.kp, md.opts)
			if err != nil {
				md.putScratch(sc)
				return sz, err
			}
			sz += n
		}
		if md.vFixed == 0 {
			sc.vv.SetIterValue(&sc.iter)
			n, err := measureElem(md.v, md.vMapDesc, vProg, sc.vp, md.opts)
			if err != nil {
				md.putScratch(sc)
				return sz, err
			}
			sz += n
		}
	}
	md.putScratch(sc)
	return sz, nil
}

func (md *mapDesc) resolveEncProg(isKey bool) (*encProg, error) {
	var slot *atomic.Pointer[encProg]
	var t *defs.Type
	if isKey {
		slot = &md.kEncProg
		t = md.k
	} else {
		slot = &md.vEncProg
		t = md.v
	}
	if p := slot.Load(); p != nil {
		return p, nil
	}
	st := t.S
	if t.T == defs.T_pointer {
		st = t.V.S
	} else if (t.T == defs.T_list || t.T == defs.T_set) && t.V != nil && t.V.T == defs.T_pointer && t.V.V != nil && t.V.V.T == defs.T_struct {
		st = t.V.V.S
	}
	p, err := resolveEncoder(rtypeKey(st), st, md.opts)
	if err != nil {
		return nil, err
	}
	slot.Store(p)
	return p, nil
}

func measureElem(t *defs.Type, subMap *mapDesc, cached *encProg, p unsafe.Pointer, o opts.Options) (int, error) {
	if sz := fixedWireSize[t.Tag()]; sz > 0 {
		return sz, nil
	}
	switch t.T {
	case defs.T_string:
		return 4 + len(*(*string)(p)), nil
	case defs.T_binary:
		return 4 + len(*(*[]byte)(p)), nil
	case defs.T_pointer:
		ptr := *(*unsafe.Pointer)(p)
		if ptr == nil {
			return 1, nil // tSTOP for nil struct pointer inside map
		}
		prog := cached
		if prog == nil {
			var err error
			prog, err = resolveEncoder(rtypeKey(t.V.S), t.V.S, o)
			if err != nil {
				return 0, err
			}
		}
		return runEncode(prog, nil, nil, uintptr(ptr))
	case defs.T_map:
		if subMap == nil {
			subMap = newMapDesc(t, o)
		}
		return measureMap(subMap, p)
	case defs.T_list, defs.T_set:
		type sliceHdr struct {
			data unsafe.Pointer
			len  int
			cap  int
		}
		sh := (*sliceHdr)(p)
		if sh.len == 0 {
			return 5, nil
		}
		if elemSz := fixedWireSize[t.V.Tag()]; elemSz > 0 {
			return 5 + sh.len*elemSz, nil
		}
		sz := 5
		stride := t.V.S.Size()
		for i := 0; i < sh.len; i++ {
			ep := unsafe.Add(sh.data, uintptr(i)*stride)
			n, err := measureElem(t.V, nil, nil, ep, o)
			if err != nil {
				return sz, err
			}
			sz += n
		}
		return sz, nil
	default:
		prog := cached
		if prog == nil {
			var err error
			prog, err = resolveEncoder(rtypeKey(t.S), t.S, o)
			if err != nil {
				return 0, err
			}
		}
		return runEncode(prog, nil, nil, uintptr(p))
	}
}

func encodeStrSlice(buf []byte, s []string, isSet bool) (int, error) {
	if len(buf) < 5 {
		return 0, errNoMem
	}
	if isSet && len(s) > 1 && checkUnique(uniqueKindString, uintptr(unsafe.Pointer(unsafe.SliceData(s))), int64(len(s))) {
		return 0, errDuplicated
	}
	buf[0] = byte(defs.T_string)
	binary.BigEndian.PutUint32(buf[1:], uint32(len(s)))
	pos := 5
	for _, e := range s {
		if pos+4+len(e) > len(buf) {
			return pos, errNoMem
		}
		binary.BigEndian.PutUint32(buf[pos:], uint32(len(e)))
		pos += 4
		pos += copy(buf[pos:], e)
	}
	return pos, nil
}

func encodeEnumSlice(buf []byte, s []int64, isSet bool) (int, error) {
	if isSet && len(s) > 1 && checkUnique(int64(defs.T_enum), uintptr(unsafe.Pointer(unsafe.SliceData(s))), int64(len(s))) {
		return 0, errDuplicated
	}
	need := 5 + len(s)*4
	if need > len(buf) {
		return 0, errNoMem
	}
	buf[0] = byte(defs.T_i32)
	binary.BigEndian.PutUint32(buf[1:], uint32(len(s)))
	pos := 5
	for _, x := range s {
		binary.BigEndian.PutUint32(buf[pos:], uint32(int32(x)))
		pos += 4
	}
	return pos, nil
}

func encodeI64Slice(buf []byte, s []int64, isSet bool) (int, error) {
	if len(buf) < 5 {
		return 0, errNoMem
	}
	if isSet && len(s) > 1 && checkUnique(uniqueKindI64, uintptr(unsafe.Pointer(unsafe.SliceData(s))), int64(len(s))) {
		return 0, errDuplicated
	}
	need := 5 + len(s)*8
	if len(buf) < need {
		return 0, errNoMem
	}
	buf[0] = byte(defs.T_i64)
	binary.BigEndian.PutUint32(buf[1:], uint32(len(s)))
	pos := 5
	for _, e := range s {
		binary.BigEndian.PutUint64(buf[pos:], uint64(e))
		pos += 8
	}
	return pos, nil
}

func encodeI32Slice(buf []byte, s []int32, isSet bool) (int, error) {
	if len(buf) < 5 {
		return 0, errNoMem
	}
	if isSet && len(s) > 1 && checkUnique(uniqueKindI32, uintptr(unsafe.Pointer(unsafe.SliceData(s))), int64(len(s))) {
		return 0, errDuplicated
	}
	need := 5 + len(s)*4
	if len(buf) < need {
		return 0, errNoMem
	}
	buf[0] = byte(defs.T_i32)
	binary.BigEndian.PutUint32(buf[1:], uint32(len(s)))
	pos := 5
	for _, e := range s {
		binary.BigEndian.PutUint32(buf[pos:], uint32(e))
		pos += 4
	}
	return pos, nil
}

func encodeMap(md *mapDesc, buf []byte, w thrift.NocopyWriter, mapPtr unsafe.Pointer) (int, error) {
	return encodeMapRaw(md, buf, w, *(*unsafe.Pointer)(mapPtr))
}

func encodeMapRaw(md *mapDesc, buf []byte, w thrift.NocopyWriter, rawMap unsafe.Pointer) (int, error) {
	if len(buf) < 6 {
		return 0, errNoMem
	}
	buf[0] = byte(md.kTag)
	buf[1] = byte(md.vTag)

	if swissMapFastReady {
		if md.fast == mapFastStrStr {
			return swissEncodeStrStr(buf, rawMap)
		}
		if n, ok, err := swissEncodeMapRaw(md, buf, w, rawMap); ok {
			return n, err
		}
	}

	mapPtr := unsafe.Pointer(&rawMap)

	switch md.fast {
	case mapFastStrStr:
		m := *(*map[string]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			need := 4 + len(k) + 4 + len(v)
			if pos+need > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastStrI64:
		m := *(*map[string]int64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.vIsEnum {
			for k, v := range m {
				if pos+4+len(k)+4 > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				binary.BigEndian.PutUint32(buf[pos:], uint32(v))
				pos += 4
			}
		} else {
			for k, v := range m {
				if pos+4+len(k)+8 > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				binary.BigEndian.PutUint64(buf[pos:], uint64(v))
				pos += 8
			}
		}
		return pos, nil
	case mapFastStrI32:
		m := *(*map[string]int32)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+4 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			binary.BigEndian.PutUint32(buf[pos:], uint32(v))
			pos += 4
		}
		return pos, nil
	case mapFastStrBool:
		m := *(*map[string]bool)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+1 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			if v {
				buf[pos] = 1
			} else {
				buf[pos] = 0
			}
			pos++
		}
		return pos, nil
	case mapFastStrF64:
		m := *(*map[string]float64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+8 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			binary.BigEndian.PutUint64(buf[pos:], math.Float64bits(v))
			pos += 8
		}
		return pos, nil
	case mapFastStrBin:
		m := *(*map[string][]byte)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastI64Str:
		m := *(*map[int64]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.kIsEnum {
			for k, v := range m {
				if pos+4+4+len(v) > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				pos += 4
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
				pos += 4
				pos += copy(buf[pos:], v)
			}
		} else {
			for k, v := range m {
				if pos+8+4+len(v) > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				pos += 8
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
				pos += 4
				pos += copy(buf[pos:], v)
			}
		}
		return pos, nil
	case mapFastI64I64:
		m := *(*map[int64]int64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		switch {
		case !md.kIsEnum && !md.vIsEnum:
			if pos+len(m)*16 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				binary.BigEndian.PutUint64(buf[pos+8:], uint64(v))
				pos += 16
			}
		case md.kIsEnum && md.vIsEnum:
			if pos+len(m)*8 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint32(buf[pos+4:], uint32(v))
				pos += 8
			}
		case md.kIsEnum:
			if pos+len(m)*12 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint64(buf[pos+4:], uint64(v))
				pos += 12
			}
		default:
			if pos+len(m)*12 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				binary.BigEndian.PutUint32(buf[pos+8:], uint32(v))
				pos += 12
			}
		}
		return pos, nil
	case mapFastI64I32:
		m := *(*map[int64]int32)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.kIsEnum {
			if pos+len(m)*8 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint32(buf[pos+4:], uint32(v))
				pos += 8
			}
		} else {
			if pos+len(m)*12 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				binary.BigEndian.PutUint32(buf[pos+8:], uint32(v))
				pos += 12
			}
		}
		return pos, nil
	case mapFastI64I16:
		m := *(*map[int64]int16)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.kIsEnum {
			if pos+len(m)*6 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint16(buf[pos+4:], uint16(v))
				pos += 6
			}
		} else {
			if pos+len(m)*10 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				binary.BigEndian.PutUint16(buf[pos+8:], uint16(v))
				pos += 10
			}
		}
		return pos, nil
	case mapFastI32Str:
		m := *(*map[int32]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			pos += 4
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastI32I32:
		m := *(*map[int32]int32)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if pos+len(m)*8 > len(buf) {
			return pos, errNoMem
		}
		for k, v := range m {
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			binary.BigEndian.PutUint32(buf[pos+4:], uint32(v))
			pos += 8
		}
		return pos, nil
	case mapFastI32I64:
		m := *(*map[int32]int64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.vIsEnum {
			if pos+len(m)*8 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint32(buf[pos+4:], uint32(v))
				pos += 8
			}
		} else {
			if pos+len(m)*12 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				binary.BigEndian.PutUint64(buf[pos+4:], uint64(v))
				pos += 12
			}
		}
		return pos, nil
	case mapFastI16Str:
		m := *(*map[int16]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+2+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint16(buf[pos:], uint16(k))
			pos += 2
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastI8Str:
		m := *(*map[int8]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+1+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			buf[pos] = byte(k)
			pos++
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastStrListStr:
		m := *(*map[string][]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			n, err := encodeStrSlice(buf[pos:], v, md.vIsSet)
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI64ListStr:
		m := *(*map[int64][]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+8 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			pos += 8
			n, err := encodeStrSlice(buf[pos:], v, md.vIsSet)
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI32ListStr:
		m := *(*map[int32][]string)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			pos += 4
			n, err := encodeStrSlice(buf[pos:], v, md.vIsSet)
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastStrListI64:
		m := *(*map[string][]int64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			var n int
			var err error
			if md.vElemIsEnum {
				n, err = encodeEnumSlice(buf[pos:], v, md.vIsSet)
			} else {
				n, err = encodeI64Slice(buf[pos:], v, md.vIsSet)
			}
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastStrListI32:
		m := *(*map[string][]int32)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			n, err := encodeI32Slice(buf[pos:], v, md.vIsSet)
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastStrListF64:
		m := *(*map[string][]float64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+5+len(v)*8 > len(buf) {
				return pos, errNoMem
			}
			if md.vIsSet && len(v) > 1 && checkUnique(int64(defs.T_double), uintptr(unsafe.Pointer(unsafe.SliceData(v))), int64(len(v))) {
				return pos, errDuplicated
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			buf[pos] = byte(defs.T_double)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(v)))
			pos += 5
			for _, x := range v {
				binary.BigEndian.PutUint64(buf[pos:], math.Float64bits(x))
				pos += 8
			}
		}
		return pos, nil
	case mapFastStrListBool:
		m := *(*map[string][]bool)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+len(k)+5+len(v) > len(buf) {
				return pos, errNoMem
			}
			if md.vIsSet && len(v) > 1 && checkUnique(int64(defs.T_bool), uintptr(unsafe.Pointer(unsafe.SliceData(v))), int64(len(v))) {
				return pos, errDuplicated
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			buf[pos] = byte(defs.T_bool)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(v)))
			pos += 5
			for _, x := range v {
				if x {
					buf[pos] = 1
				} else {
					buf[pos] = 0
				}
				pos++
			}
		}
		return pos, nil
	case mapFastI64ListI64:
		m := *(*map[int64][]int64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if md.kIsEnum {
				if pos+4 > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
				pos += 4
			} else {
				if pos+8 > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				pos += 8
			}
			var n int
			var err error
			if md.vElemIsEnum {
				n, err = encodeEnumSlice(buf[pos:], v, md.vIsSet)
			} else {
				n, err = encodeI64Slice(buf[pos:], v, md.vIsSet)
			}
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI64ListI32:
		m := *(*map[int64][]int32)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+8 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			pos += 8
			n, err := encodeI32Slice(buf[pos:], v, md.vIsSet)
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI64ListF64:
		m := *(*map[int64][]float64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		for k, v := range m {
			if pos+kSz+5+len(v)*8 > len(buf) {
				return pos, errNoMem
			}
			if md.vIsSet && len(v) > 1 && checkUnique(int64(defs.T_double), uintptr(unsafe.Pointer(unsafe.SliceData(v))), int64(len(v))) {
				return pos, errDuplicated
			}
			if md.kIsEnum {
				binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
				pos += 4
			} else {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				pos += 8
			}
			buf[pos] = byte(defs.T_double)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(v)))
			pos += 5
			for _, x := range v {
				binary.BigEndian.PutUint64(buf[pos:], math.Float64bits(x))
				pos += 8
			}
		}
		return pos, nil
	case mapFastI64ListBool:
		m := *(*map[int64][]bool)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		for k, v := range m {
			if pos+kSz+5+len(v) > len(buf) {
				return pos, errNoMem
			}
			if md.vIsSet && len(v) > 1 && checkUnique(int64(defs.T_bool), uintptr(unsafe.Pointer(unsafe.SliceData(v))), int64(len(v))) {
				return pos, errDuplicated
			}
			if md.kIsEnum {
				binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
				pos += 4
			} else {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				pos += 8
			}
			buf[pos] = byte(defs.T_bool)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(v)))
			pos += 5
			for _, x := range v {
				if x {
					buf[pos] = 1
				} else {
					buf[pos] = 0
				}
				pos++
			}
		}
		return pos, nil
	case mapFastI64Bool:
		m := *(*map[int64]bool)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.kIsEnum {
			if pos+len(m)*5 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
				if v {
					buf[pos+4] = 1
				} else {
					buf[pos+4] = 0
				}
				pos += 5
			}
			return pos, nil
		}
		if pos+len(m)*9 > len(buf) {
			return pos, errNoMem
		}
		for k, v := range m {
			binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			if v {
				buf[pos+8] = 1
			} else {
				buf[pos+8] = 0
			}
			pos += 9
		}
		return pos, nil
	case mapFastI64F64:
		m := *(*map[int64]float64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if md.kIsEnum {
			if pos+len(m)*12 > len(buf) {
				return pos, errNoMem
			}
			for k, v := range m {
				binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
				binary.BigEndian.PutUint64(buf[pos+4:], math.Float64bits(v))
				pos += 12
			}
			return pos, nil
		}
		if pos+len(m)*16 > len(buf) {
			return pos, errNoMem
		}
		for k, v := range m {
			binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			binary.BigEndian.PutUint64(buf[pos+8:], math.Float64bits(v))
			pos += 16
		}
		return pos, nil
	case mapFastI32Bool:
		m := *(*map[int32]bool)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if pos+len(m)*5 > len(buf) {
			return pos, errNoMem
		}
		for k, v := range m {
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			if v {
				buf[pos+4] = 1
			} else {
				buf[pos+4] = 0
			}
			pos += 5
		}
		return pos, nil
	case mapFastI32F64:
		m := *(*map[int32]float64)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		if pos+len(m)*12 > len(buf) {
			return pos, errNoMem
		}
		for k, v := range m {
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			binary.BigEndian.PutUint64(buf[pos+4:], math.Float64bits(v))
			pos += 12
		}
		return pos, nil
	case mapFastI64Bin:
		m := *(*map[int64][]byte)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+8+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			pos += 8
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastI32Bin:
		m := *(*map[int32][]byte)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		pos := 6
		for k, v := range m {
			if pos+4+4+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			pos += 4
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
		return pos, nil
	case mapFastI64Ptr:
		m := *(*map[int64]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		if md.v.T == defs.T_map {
			for k, v := range m {
				if pos+kSize > len(buf) {
					return pos, errNoMem
				}
				if md.kIsEnum {
					binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				} else {
					binary.BigEndian.PutUint64(buf[pos:], uint64(k))
				}
				pos += kSize
				n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, v)
				if err != nil {
					return pos + n, err
				}
				pos += n
			}
			return pos, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, v := range m {
			if pos+kSize > len(buf) {
				return pos, errNoMem
			}
			if md.kIsEnum {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			} else {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			}
			pos += kSize
			if v == nil {
				if pos >= len(buf) {
					return pos, errNoMem
				}
				buf[pos] = 0
				pos++
				continue
			}
			n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI32Ptr:
		m := *(*map[int32]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		if md.v.T == defs.T_map {
			for k, v := range m {
				if pos+4 > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
				pos += 4
				n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, v)
				if err != nil {
					return pos + n, err
				}
				pos += n
			}
			return pos, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, v := range m {
			if pos+4 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			pos += 4
			if v == nil {
				if pos >= len(buf) {
					return pos, errNoMem
				}
				buf[pos] = 0
				pos++
				continue
			}
			n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastStrPtr:
		m := *(*map[string]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		if md.v.T == defs.T_map {
			for k, v := range m {
				if pos+4+len(k) > len(buf) {
					return pos, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, v)
				if err != nil {
					return pos + n, err
				}
				pos += n
			}
			return pos, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, v := range m {
			if pos+4+len(k) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			if v == nil {
				if pos >= len(buf) {
					return pos, errNoMem
				}
				buf[pos] = 0
				pos++
				continue
			}
			n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
			if err != nil {
				return pos + n, err
			}
			pos += n
		}
		return pos, nil
	case mapFastI64ListPtr:
		m := *(*map[int64][]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, list := range m {
			if pos+kSize+5 > len(buf) {
				return pos, errNoMem
			}
			if md.kIsEnum {
				binary.BigEndian.PutUint32(buf[pos:], uint32(k))
			} else {
				binary.BigEndian.PutUint64(buf[pos:], uint64(k))
			}
			pos += kSize
			buf[pos] = byte(defs.T_struct)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(list)))
			pos += 5
			for _, ep := range list {
				if ep == nil {
					if pos >= len(buf) {
						return pos, errNoMem
					}
					buf[pos] = 0
					pos++
					continue
				}
				n, err := runEncode(vProg, buf[pos:], w, uintptr(ep))
				if err != nil {
					return pos + n, err
				}
				pos += n
			}
		}
		return pos, nil
	case mapFastStrListPtr:
		m := *(*map[string][]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, list := range m {
			if pos+4+len(k)+5 > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			buf[pos] = byte(defs.T_struct)
			binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(list)))
			pos += 5
			for _, ep := range list {
				if ep == nil {
					if pos >= len(buf) {
						return pos, errNoMem
					}
					buf[pos] = 0
					pos++
					continue
				}
				n, err := runEncode(vProg, buf[pos:], w, uintptr(ep))
				if err != nil {
					return pos + n, err
				}
				pos += n
			}
		}
		return pos, nil
	case mapFastPtrPtr:
		m := *(*map[unsafe.Pointer]unsafe.Pointer)(mapPtr)
		binary.BigEndian.PutUint32(buf[2:], uint32(len(m)))
		if len(m) == 0 {
			return 6, nil
		}
		pos := 6
		kProg, err := md.resolveEncProg(true)
		if err != nil {
			return pos, err
		}
		if md.v.T == defs.T_map {
			for k, v := range m {
				if k == nil {
					if pos >= len(buf) {
						return pos, errNoMem
					}
					buf[pos] = 0
					pos++
				} else {
					kn, err := runEncode(kProg, buf[pos:], w, uintptr(k))
					if err != nil {
						return pos + kn, err
					}
					pos += kn
				}
				vn, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, v)
				if err != nil {
					return pos + vn, err
				}
				pos += vn
			}
			return pos, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, err
		}
		for k, v := range m {
			if k == nil {
				if pos >= len(buf) {
					return pos, errNoMem
				}
				buf[pos] = 0
				pos++
			} else {
				kn, err := runEncode(kProg, buf[pos:], w, uintptr(k))
				if err != nil {
					return pos + kn, err
				}
				pos += kn
			}
			if v == nil {
				if pos >= len(buf) {
					return pos, errNoMem
				}
				buf[pos] = 0
				pos++
			} else {
				vn, err := runEncode(vProg, buf[pos:], w, uintptr(v))
				if err != nil {
					return pos + vn, err
				}
				pos += vn
			}
		}
		return pos, nil
	}

	// General SwissMap-safe path (zero reflect.NewAt / ptrTo, zero defer).
	if rawMap == nil {
		binary.BigEndian.PutUint32(buf[2:], 0)
		return 6, nil
	}
	sc := md.getScratch()
	*(*unsafe.Pointer)(sc.mp) = rawMap
	cnt := sc.mv.Len()
	if cnt == 0 {
		md.putScratch(sc)
		binary.BigEndian.PutUint32(buf[2:], 0)
		return 6, nil
	}
	binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
	pos := 6

	var kProg, vProg *encProg
	var err error
	if md.k.T == defs.T_struct || (md.k.T == defs.T_pointer && md.k.V.T == defs.T_struct) {
		if kProg, err = md.resolveEncProg(true); err != nil {
			md.putScratch(sc)
			return pos, err
		}
	}
	if md.v.T == defs.T_struct || (md.v.T == defs.T_pointer && md.v.V.T == defs.T_struct) {
		if vProg, err = md.resolveEncProg(false); err != nil {
			md.putScratch(sc)
			return pos, err
		}
	}

	sc.iter.Reset(sc.mv)
	for sc.iter.Next() {
		sc.kv.SetIterKey(&sc.iter)
		n, err := encodeElem(md.k, md.kMapDesc, kProg, buf[pos:], w, sc.kp, md.opts)
		if err != nil {
			md.putScratch(sc)
			return pos, err
		}
		pos += n

		sc.vv.SetIterValue(&sc.iter)
		n, err = encodeElem(md.v, md.vMapDesc, vProg, buf[pos:], w, sc.vp, md.opts)
		if err != nil {
			md.putScratch(sc)
			return pos, err
		}
		pos += n
	}
	md.putScratch(sc)
	return pos, nil
}

func encodeElem(t *defs.Type, subMap *mapDesc, cached *encProg, buf []byte, w thrift.NocopyWriter, p unsafe.Pointer, o opts.Options) (int, error) {
	switch t.T {
	case defs.T_bool, defs.T_i8:
		if len(buf) < 1 {
			return 0, errNoMem
		}
		buf[0] = *(*byte)(p)
		return 1, nil
	case defs.T_i16:
		if len(buf) < 2 {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint16(buf, *(*uint16)(p))
		return 2, nil
	case defs.T_i32:
		if len(buf) < 4 {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint32(buf, *(*uint32)(p))
		return 4, nil
	case defs.T_enum:
		if len(buf) < 4 {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint32(buf, uint32(*(*int64)(p)))
		return 4, nil
	case defs.T_i64, defs.T_double:
		if len(buf) < 8 {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint64(buf, *(*uint64)(p))
		return 8, nil
	case defs.T_string:
		s := *(*string)(p)
		if len(buf) < 4+len(s) {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint32(buf, uint32(len(s)))
		copy(buf[4:], s)
		return 4 + len(s), nil
	case defs.T_binary:
		b := *(*[]byte)(p)
		if len(buf) < 4+len(b) {
			return 0, errNoMem
		}
		binary.BigEndian.PutUint32(buf, uint32(len(b)))
		copy(buf[4:], b)
		return 4 + len(b), nil
	case defs.T_pointer:
		ptr := *(*unsafe.Pointer)(p)
		if ptr == nil {
			if len(buf) < 1 {
				return 0, errNoMem
			}
			buf[0] = 0
			return 1, nil
		}
		prog := cached
		if prog == nil {
			var err error
			prog, err = resolveEncoder(rtypeKey(t.V.S), t.V.S, o)
			if err != nil {
				return 0, err
			}
		}
		return runEncode(prog, buf, w, uintptr(ptr))
	case defs.T_map:
		if subMap == nil {
			subMap = newMapDesc(t, o)
		}
		return encodeMap(subMap, buf, w, p)
	case defs.T_list, defs.T_set:
		if len(buf) < 5 {
			return 0, errNoMem
		}
		type sliceHdr struct {
			data unsafe.Pointer
			len  int
			cap  int
		}
		sh := (*sliceHdr)(p)
		buf[0] = byte(t.V.Tag())
		binary.BigEndian.PutUint32(buf[1:], uint32(sh.len))
		if sh.len == 0 {
			return 5, nil
		}
		if t.T == defs.T_set {
			if uk := uniqueKindFor(t.V); uk >= 0 && checkUnique(uk, uintptr(sh.data), int64(sh.len)) {
				return 5, errDuplicated
			}
		}
		pos := 5
		stride := t.V.S.Size()
		for i := 0; i < sh.len; i++ {
			ep := unsafe.Add(sh.data, uintptr(i)*stride)
			n, err := encodeElem(t.V, nil, nil, buf[pos:], w, ep, o)
			if err != nil {
				return pos, err
			}
			pos += n
		}
		return pos, nil
	default:
		prog := cached
		if prog == nil {
			var err error
			prog, err = resolveEncoder(rtypeKey(t.S), t.S, o)
			if err != nil {
				return 0, err
			}
		}
		return runEncode(prog, buf, w, uintptr(p))
	}
}
