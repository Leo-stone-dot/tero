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
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/jit/mem"
	"github.com/cloudwego/frugal/internal/jit/vm"
	"github.com/cloudwego/frugal/internal/opts"
)

var (
	DecMissCount uint64
	DecTypeCount uint64

	decCache = newDecProgCache()

	zeroBytes     = make([]byte, 0)
	zeroSliceBase = unsafe.Pointer(unsafe.SliceData(zeroBytes))
	emptyStrSlice = make([]string, 0)
	emptyI64Slice = make([]int64, 0)
	emptyI32Slice = make([]int32, 0)
)

type sliceHeader struct {
	data unsafe.Pointer
	len  int
	cap  int
}

// DecodeError reports an invalid destination value passed to DecodeObject.
type DecodeError struct {
	vt reflect.Type
}

func (e DecodeError) Error() string {
	if e.vt == nil {
		return "frugal: unmarshal to nil interface"
	}
	if e.vt.Kind() == reflect.Pointer {
		return "frugal: unmarshal to nil " + e.vt.String()
	}
	return "frugal: unmarshal to non-pointer " + e.vt.String()
}

type decProg struct {
	entryPC    uintptr
	vt         reflect.Type // element type T (caller passes *T)
	arenaType  reflect.Type // optional reflect.StructOf arena batching >=2 *SubStruct deref allocations
	maps       []*mapDesc
	defers     []reflect.Type
	derefTypes []derefDesc
	slices     []sliceAllocDesc
	initFns    []defs.DefaultInitializer
	reqs       []reqDesc
	topInit    defs.DefaultInitializer
	opts       opts.Options
	slabHint   atomic.Uint32
}

// buildDerefArena synthesizes a single GC-exact Go struct type via reflect.StructOf
// for compatible pointer-to-struct slots. An interior pointer keeps the
// entire arena alive, so bound the allocation by the smallest selected slot.
func buildDerefArena(derefs []derefDesc) reflect.Type {
	const (
		maxSlotSize        = 2048
		maxArenaSizeFactor = 4
	)
	var idxs []int
	var total uintptr
	smallest := uintptr(maxSlotSize)
	for i := range derefs {
		dd := &derefs[i]
		if dd.kind != derefGeneric || dd.rt.Kind() != reflect.Struct {
			continue
		}
		sz := dd.rt.Size()
		if sz == 0 || sz > maxSlotSize {
			continue
		}
		nextSmallest := smallest
		if sz < nextSmallest {
			nextSmallest = sz
		}
		if total+sz > maxArenaSizeFactor*nextSmallest {
			continue
		}
		idxs = append(idxs, i)
		total += sz
		smallest = nextSmallest
	}
	if len(idxs) < 2 {
		return nil
	}
	fields := make([]reflect.StructField, len(idxs))
	for k, idx := range idxs {
		fields[k] = reflect.StructField{
			Name: fmt.Sprintf("F%d", k),
			Type: derefs[idx].rt,
		}
	}
	at := reflect.StructOf(fields)
	if at.Size() > maxArenaSizeFactor*smallest {
		return nil
	}
	for k, idx := range idxs {
		derefs[idx].inArena = true
		derefs[idx].arenaSlot = uint8(k)
		derefs[idx].arenaOff = at.Field(k).Offset
	}
	return at
}

type ifaceHeader struct {
	tab  uintptr
	data unsafe.Pointer
}

func callInitDefault(tmpl defs.DefaultInitializer, dst unsafe.Pointer) {
	fn := tmpl
	(*ifaceHeader)(unsafe.Pointer(&fn)).data = dst
	fn.InitDefault()
}

func resolveDecoder(elemKey uintptr, elemType reflect.Type, o opts.Options) (*decProg, error) {
	if p, ok := decCache.get(elemKey); ok {
		return p, nil
	}
	atomic.AddUint64(&DecMissCount, 1)
	p, err := decCache.getOrCompute(elemKey, func() (*decProg, error) {
		ir, _, err := compileDecoderIR(elemType, o)
		if err != nil {
			return nil, err
		}
		code, err := emitDecoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&DecTypeCount, 1)
		arenaType := buildDerefArena(ir.derefTypes)
		return &decProg{
			entryPC:    pc,
			vt:         elemType,
			arenaType:  arenaType,
			maps:       ir.maps,
			defers:     ir.defers,
			derefTypes: ir.derefTypes,
			slices:     ir.slices,
			initFns:    ir.initFns,
			reqs:       ir.reqs,
			topInit:    ir.topInit,
			opts:       o,
		}, nil
	})
	return p, err
}

// PretouchDecoder compiles elemType ahead of time and returns deferred child types.
func PretouchDecoder(elemType reflect.Type, o opts.Options) (map[reflect.Type]struct{}, error) {
	key := rtypeKey(elemType)
	if _, ok := decCache.get(key); ok {
		return nil, nil
	}
	var defers map[reflect.Type]struct{}
	_, err := decCache.getOrCompute(key, func() (*decProg, error) {
		ir, d, err := compileDecoderIR(elemType, o)
		if err != nil {
			return nil, err
		}
		defers = d
		code, err := emitDecoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&DecTypeCount, 1)
		arenaType := buildDerefArena(ir.derefTypes)
		return &decProg{
			entryPC:    pc,
			vt:         elemType,
			arenaType:  arenaType,
			maps:       ir.maps,
			defers:     ir.defers,
			derefTypes: ir.derefTypes,
			slices:     ir.slices,
			initFns:    ir.initFns,
			reqs:       ir.reqs,
			topInit:    ir.topInit,
			opts:       o,
		}, nil
	})
	return defers, err
}

// --- Noscan Bump-Allocator Slab (100% standard Go, zero linkname) ---

const (
	defaultSlabSize   = 4096
	maxAdaptiveSlab   = 24576 // 24KB (Go small-object size class, avoids 32KB large-object cliff)
	defaultStrSlabLen = 64
	inlineObjsCap     = 16
	maxPooledObjsCap  = 256
	maxCachedCtxDepth = 4
)

type noscanSlab struct {
	buf    []byte
	pos    int
	strBuf []string
	strPos int
}

func (s *noscanSlab) allocStrSlot() unsafe.Pointer {
	if s.strPos >= len(s.strBuf) {
		s.strBuf = make([]string, defaultStrSlabLen)
		s.strPos = 0
	}
	p := unsafe.Pointer(&s.strBuf[s.strPos])
	s.strPos++
	return p
}

type decCtxBuf struct {
	ctx        vm.DecodeCtx
	inlineObjs [inlineObjsCap]unsafe.Pointer
	objs       []unsafe.Pointer
	next       *decCtxBuf
}

func (b *decCtxBuf) getChild(depth int) *decCtxBuf {
	if depth < maxCachedCtxDepth {
		if b.next == nil {
			b.next = &decCtxBuf{}
		}
		return b.next
	}
	return &decCtxBuf{}
}

func (b *decCtxBuf) releaseObjs(objs []unsafe.Pointer) {
	for i := range objs {
		objs[i] = nil
	}
	if cap(objs) > inlineObjsCap {
		if b.objs == nil {
			for i := range b.inlineObjs {
				b.inlineObjs[i] = nil
			}
		}
		if cap(objs) <= maxPooledObjsCap {
			b.objs = objs[:0]
		} else {
			b.objs = nil
		}
	}
}

var (
	slabPool = sync.Pool{
		New: func() interface{} {
			return &noscanSlab{buf: make([]byte, defaultSlabSize)}
		},
	}
	decCtxPool = sync.Pool{
		New: func() interface{} {
			return &decCtxBuf{}
		},
	}
	decCtxRing   [32]atomic.Pointer[decCtxBuf]
	decCtxCursor atomic.Uint64
)

func getDecCtx() (*decCtxBuf, uint64) {
	slot := decCtxCursor.Load() & 31
	if c := decCtxRing[slot].Swap(nil); c != nil {
		return c, slot
	}
	slot = decCtxCursor.Add(1) & 31
	if c := decCtxRing[slot].Swap(nil); c != nil {
		return c, slot
	}
	return decCtxPool.Get().(*decCtxBuf), slot
}

func putDecCtx(c *decCtxBuf, slot uint64) {
	if decCtxRing[slot].CompareAndSwap(nil, c) {
		return
	}
	decCtxPool.Put(c)
}

func (s *noscanSlab) ensure(need, align int) {
	s.ensureWithHint(need, align, defaultSlabSize)
}

func (s *noscanSlab) ensureWithHint(need, align, hint int) {
	if align < 1 {
		align = 1
	}
	aligned := (s.pos + align - 1) &^ (align - 1)
	if aligned+need <= len(s.buf) {
		s.pos = aligned
		return
	}
	sz := hint
	if sz < defaultSlabSize {
		sz = defaultSlabSize
	}
	if need > sz {
		sz = need
	}
	s.buf = make([]byte, sz)
	s.pos = 0
}

func (s *noscanSlab) allocString(src []byte) string {
	n := len(src)
	if n == 0 {
		return ""
	}
	if n > defaultSlabSize/2 {
		return string(src)
	}
	s.ensure(n, 1)
	dst := s.buf[s.pos : s.pos+n]
	copy(dst, src)
	s.pos += n
	return unsafe.String(unsafe.SliceData(dst), n)
}

func (s *noscanSlab) allocBytes(src []byte) []byte {
	n := len(src)
	if n == 0 {
		return zeroBytes
	}
	if n > defaultSlabSize/2 {
		cp := make([]byte, n)
		copy(cp, src)
		return cp
	}
	s.ensure(n, 1)
	dst := s.buf[s.pos : s.pos+n : s.pos+n]
	copy(dst, src)
	s.pos += n
	return dst
}

func (s *noscanSlab) allocI64Slice(n int) []int64 {
	if n == 0 {
		return emptyI64Slice
	}
	need := n * 8
	if need > defaultSlabSize/2 {
		return make([]int64, n)
	}
	s.ensure(need, 8)
	ptr := (*int64)(unsafe.Pointer(&s.buf[s.pos]))
	s.pos += need
	return unsafe.Slice(ptr, n)
}

func (s *noscanSlab) allocI32Slice(n int) []int32 {
	if n == 0 {
		return emptyI32Slice
	}
	need := n * 4
	if need > defaultSlabSize/2 {
		return make([]int32, n)
	}
	s.ensure(need, 4)
	ptr := (*int32)(unsafe.Pointer(&s.buf[s.pos]))
	s.pos += need
	return unsafe.Slice(ptr, n)
}

// Cache ptrTypeKey -> *decProg so DecodeObject skips reflect.TypeOf(val).Elem() on hot path!
var ptrDecCache = newDecProgCache()

// DecodeObject deserializes buf into val (must be a non-nil pointer).
func DecodeObject(buf []byte, val interface{}) (int, error) {
	ptrKey, data := efaceParts(val)
	if ptrKey == 0 {
		return 0, DecodeError{nil}
	}
	prog, ok := ptrDecCache.getFast(ptrKey)
	if !ok {
		prog, ok = ptrDecCache.get(ptrKey)
	}
	if !ok {
		vt := reflect.TypeOf(val)
		if vt.Kind() != reflect.Pointer {
			return 0, DecodeError{vt}
		}
		if data == nil {
			return 0, DecodeError{vt}
		}
		var err error
		elem := vt.Elem()
		prog, err = resolveDecoder(rtypeKey(elem), elem, opts.GetDefaultOptions())
		if err != nil {
			return 0, err
		}
		prog, _ = ptrDecCache.getOrCompute(ptrKey, func() (*decProg, error) { return prog, nil })
	} else if data == nil {
		return 0, DecodeError{reflect.PointerTo(prog.vt)}
	}

	slab := slabPool.Get().(*noscanSlab)
	ctxBuf, ctxSlot := getDecCtx()
	n, err := runDecode(prog, buf, data, slab, ctxBuf, 0)
	putDecCtx(ctxBuf, ctxSlot)
	slabPool.Put(slab)
	runtime.KeepAlive(val)
	runtime.KeepAlive(buf)
	return n, err
}

// commitPtrWrites applies all queued integer PtrWrites using standard Go pointer
// assignments so the Go compiler emits exact GC write barriers for every Go version.
func commitPtrWrites(ctx *vm.DecodeCtx, objs []unsafe.Pointer, slabBase, bufBase unsafe.Pointer) {
	n := int(ctx.WriteLen)
	if n == 0 {
		return
	}
	writes := ctx.InlineWrites[:n]
	for i := range writes {
		w := writes[i]
		dst := (*unsafe.Pointer)(unsafe.Add(objs[w.ObjIdx], uintptr(w.FieldOff)))
		switch w.SrcFlag {
		case vm.SrcSlab:
			*dst = unsafe.Add(slabBase, uintptr(w.SrcOff))
		case vm.SrcBuf:
			*dst = unsafe.Add(bufBase, uintptr(w.SrcOff))
		case vm.SrcNil:
			*dst = nil
		case vm.SrcZeroSlice:
			*dst = zeroSliceBase
		}
	}
	ctx.WriteLen = 0
}

type multiReqState struct {
	descIdx int
	seen    map[uint16]bool
}

func runDecode(prog *decProg, buf []byte, root unsafe.Pointer, slab *noscanSlab, cur *decCtxBuf, depth int) (int, error) {
	if prog.topInit != nil {
		callInitDefault(prog.topInit, root)
	}
	ctx := &cur.ctx
	var bufBase unsafe.Pointer
	if len(buf) > 0 {
		bufBase = unsafe.Pointer(unsafe.SliceData(buf))
		ctx.BufPtr = uintptr(bufBase)
		ctx.BufLen = int64(len(buf))
	} else {
		ctx.BufPtr = 0
		ctx.BufLen = 0
	}

	var objs []unsafe.Pointer
	if cur.objs != nil {
		objs = append(cur.objs[:0], root)
	} else {
		cur.inlineObjs[0] = root
		objs = cur.inlineObjs[:1]
	}

	slabBase := unsafe.Pointer(unsafe.SliceData(slab.buf))
	ctx.IC = 0
	ctx.WP = uintptr(root)
	ctx.ObjIdx = 0
	ctx.ObjOff = 0
	ctx.ST = 0
	ctx.ResumeOff = 0
	ctx.SlabPtr = uintptr(slabBase)
	ctx.SlabPos = int64(slab.pos)
	ctx.SlabCap = int64(len(slab.buf))
	ctx.WritePtr = 0
	ctx.WriteLen = 0
	// StackPtr == 0 tells JIT to derive InlineStack & InlineWrites directly from CTX (stack-move safe!).
	ctx.WriteCap = vm.InlineWriteCap
	ctx.Tag = 0
	ctx.Arg0 = 0
	ctx.Arg1 = 0
	ctx.Arg2 = 0
	ctx.ErrCode = 0
	ctx.StackPtr = 0
	ctx.StackCap = vm.DecInlineStackCap
	ctx.LoopBudget = vm.DefaultLoopBudget

	var dynStack []vm.DecFrame
	var reqStack []multiReqState
	var arenaBase unsafe.Pointer
	var arenaUsed uint64

	getStackSlice := func() []vm.DecFrame {
		if dynStack != nil {
			return dynStack
		}
		return ctx.InlineStack[:]
	}

	pc := prog.entryPC
	for {
		exit := vm.Enter(pc, unsafe.Pointer(ctx))
		// Invariant I5: ALWAYS commit pending PtrWrites against the current slabBase first!
		commitPtrWrites(ctx, objs, slabBase, bufBase)
		slab.pos = int(ctx.SlabPos)

		switch exit {
		case vm.ExitDone:
			ic := int(ctx.IC)
			cur.releaseObjs(objs)
			return ic, nil

		case vm.ExitError:
			ic := int(ctx.IC)
			err := decodeErrFromCtx(prog, ctx)
			cur.releaseObjs(objs)
			return ic, err

		case vm.ExitYield:
			ctx.LoopBudget = vm.DefaultLoopBudget
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitGrowStack:
			newCap := int(ctx.StackCap) * 2
			if newCap > defs.StackSize {
				if int(ctx.StackCap) >= defs.StackSize {
					ic := int(ctx.IC)
					cur.releaseObjs(objs)
					return ic, fmt.Errorf("frugal: decoder stack overflow")
				}
				newCap = defs.StackSize
			}
			ns := make([]vm.DecFrame, newCap)
			copy(ns, getStackSlice()[:ctx.ST])
			dynStack = ns
			ctx.StackPtr = uintptr(unsafe.Pointer(&dynStack[0]))
			ctx.StackCap = int64(len(dynStack))
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitFlushSlab:
			need := int(ctx.Arg0)
			align := int(ctx.Arg1)
			if need > 0 {
				hint := defaultSlabSize
				if depth == 0 {
					hint = int(prog.slabHint.Load())
					next := len(slab.buf) * 2
					if need > next {
						next = (need + defaultSlabSize - 1) &^ (defaultSlabSize - 1)
					}
					if next > maxAdaptiveSlab {
						next = maxAdaptiveSlab
					}
					if next > hint {
						hint = next
						prog.slabHint.Store(uint32(hint))
					}
					if hint < defaultSlabSize {
						hint = defaultSlabSize
					}
				}
				slab.ensureWithHint(need, align, hint)
				slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
				ctx.SlabPtr = uintptr(slabBase)
				ctx.SlabPos = int64(slab.pos)
				ctx.SlabCap = int64(len(slab.buf))
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDerefAlloc:
			dd := &prog.derefTypes[ctx.Arg0]
			dst := (*unsafe.Pointer)(unsafe.Add(objs[ctx.ObjIdx], uintptr(ctx.ObjOff)))
			p := *dst
			if p == nil {
				switch dd.kind {
				case derefString:
					p = slab.allocStrSlot()
				case derefBinary:
					p = unsafe.Pointer(new([]byte))
				default:
					if dd.inArena {
						bit := uint64(1) << dd.arenaSlot
						if arenaUsed&bit == 0 {
							if arenaBase == nil {
								arenaBase = reflect.New(prog.arenaType).UnsafePointer()
							}
							arenaUsed |= bit
							p = unsafe.Add(arenaBase, dd.arenaOff)
						} else {
							p = reflect.New(dd.rt).UnsafePointer()
						}
					} else {
						p = reflect.New(dd.rt).UnsafePointer()
					}
				}
				*dst = p // Go compiler emits exact GC write barrier!
			}
			idx := uint32(len(objs))
			objs = append(objs, p)
			ctx.WP = uintptr(p)
			ctx.ObjIdx = idx
			ctx.ObjOff = 0
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitAllocSlice:
			sd := &prog.slices[ctx.Arg0]
			cnt := int(ctx.Arg1)
			rem := len(buf) - int(ctx.IC)
			if cnt < 0 || cnt > rem {
				ic := int(ctx.IC)
				cur.releaseObjs(objs)
				return ic, fmt.Errorf("frugal: declared list size %d exceeds remaining buffer %d", cnt, rem)
			}
			dst := unsafe.Add(objs[ctx.ObjIdx], uintptr(ctx.ObjOff))
			stk := getStackSlice()
			top := &stk[ctx.ST-1]
			if cnt == 0 {
				// Non-nil empty slice with zero heap allocations.
				sh := (*sliceHeader)(dst)
				sh.data = zeroSliceBase
				sh.len = 0
				sh.cap = 0
				top.Counter = 0
			} else {
				var elemBase unsafe.Pointer
				switch sd.kind {
				case sliceAllocString:
					s := make([]string, cnt)
					elemBase = unsafe.Pointer(unsafe.SliceData(s))
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = cnt
				case sliceAllocBinary:
					s := make([][]byte, cnt)
					elemBase = unsafe.Pointer(unsafe.SliceData(s))
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = cnt
				case sliceAllocPtrStruct:
					// Batch-allocate ONE contiguous backing array (1..8 via cached ArrayOf, >8 via MakeSlice)
					// plus native []unsafe.Pointer (GC-identical to []*SubStruct: 0 garbage SliceHeader).
					backingPtr := sd.backing.alloc(cnt)
					ptrs := make([]unsafe.Pointer, cnt)
					for i := 0; i < cnt; i++ {
						ptrs[i] = unsafe.Add(backingPtr, uintptr(i)*sd.elemSize)
					}
					sh := (*sliceHeader)(dst)
					sh.data = unsafe.Pointer(unsafe.SliceData(ptrs))
					sh.len = cnt
					sh.cap = cnt
					elemBase = backingPtr
				default:
					elemBase = sd.backing.alloc(cnt)
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = cnt
				}
				idx := uint32(len(objs))
				objs = append(objs, elemBase)
				ctx.WP = uintptr(elemBase)
				ctx.ObjIdx = idx
				ctx.ObjOff = 0
				top.Counter = uint64(cnt)
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDecodeMap:
			md := prog.maps[ctx.Arg0]
			dst := unsafe.Add(objs[ctx.ObjIdx], uintptr(ctx.ObjOff))
			raw, newIC, err := decodeMap(md, buf, int(ctx.IC), slab, cur, depth)
			if err != nil {
				cur.releaseObjs(objs)
				return newIC, err
			}
			*(*unsafe.Pointer)(dst) = raw
			ctx.IC = int64(newIC)
			// Sync slab in case decodeMap advanced/refilled it.
			slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
			ctx.SlabPtr = uintptr(slabBase)
			ctx.SlabPos = int64(slab.pos)
			ctx.SlabCap = int64(len(slab.buf))
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDecodeDefer:
			dt := prog.defers[ctx.Arg0]
			child, err := resolveDecoder(rtypeKey(dt), dt, prog.opts)
			if err != nil {
				ic := int(ctx.IC)
				cur.releaseObjs(objs)
				return ic, err
			}
			dst := unsafe.Add(objs[ctx.ObjIdx], uintptr(ctx.ObjOff))
			consumed, err := runDecode(child, buf[ctx.IC:], dst, slab, cur.getChild(depth), depth+1)
			if err != nil {
				ic := int(ctx.IC)
				cur.releaseObjs(objs)
				return ic + consumed, err
			}
			ctx.IC += int64(consumed)
			slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
			ctx.SlabPtr = uintptr(slabBase)
			ctx.SlabPos = int64(slab.pos)
			ctx.SlabCap = int64(len(slab.buf))
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitSkipField:
			newIC, err := skipValue(buf, int(ctx.IC), defs.Tag(ctx.Tag))
			if err != nil {
				cur.releaseObjs(objs)
				return newIC, err
			}
			ctx.IC = int64(newIC)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitSkipStruct:
			newIC, err := skipValue(buf, int(ctx.IC), defs.T_struct)
			if err != nil {
				cur.releaseObjs(objs)
				return newIC, err
			}
			ctx.IC = int64(newIC)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitInitDefault:
			dst := unsafe.Add(objs[ctx.ObjIdx], uintptr(ctx.ObjOff))
			callInitDefault(prog.initFns[ctx.Arg0], dst)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitReqBitmapInit:
			reqStack = append(reqStack, multiReqState{
				descIdx: int(ctx.Arg0),
				seen:    make(map[uint16]bool),
			})
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitReqBitmapMark:
			reqStack[len(reqStack)-1].seen[uint16(ctx.Arg0)] = true
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitReqBitmapChk:
			top := reqStack[len(reqStack)-1]
			reqStack = reqStack[:len(reqStack)-1]
			rd := &prog.reqs[top.descIdx]
			for _, id := range rd.reqIDs {
				if !top.seen[id] {
					ic := int(ctx.IC)
					cur.releaseObjs(objs)
					return ic, fmt.Errorf("frugal: missing required field %d for type %s", id, rd.structType)
				}
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		default:
			panic(fmt.Sprintf("frugal: unknown decoder VM exit %d", exit))
		}
	}
}

func decodeErrFromCtx(prog *decProg, ctx *vm.DecodeCtx) error {
	switch ctx.ErrCode {
	case vm.ErrEOF:
		return fmt.Errorf("frugal: unexpected EOF at offset %d", ctx.IC)
	case vm.ErrTypeMismatch:
		return fmt.Errorf("frugal: type mismatch, %d expected, got %d", defs.Tag(ctx.Arg0), ctx.Arg1)
	case vm.ErrOversizedAlloc:
		return fmt.Errorf("frugal: invalid or oversized length at offset %d", ctx.IC)
	case vm.ErrMissingRequired:
		rd := &prog.reqs[ctx.Arg0]
		remMask := uint64(ctx.Arg1)
		bit := bits.TrailingZeros64(remMask)
		fid := uint16(0)
		if bit < len(rd.reqIDs) {
			fid = rd.reqIDs[bit]
		}
		return fmt.Errorf("frugal: missing required field %d for type %s", fid, rd.structType)
	default:
		return fmt.Errorf("frugal: decoder error %d at offset %d", ctx.ErrCode, ctx.IC)
	}
}

// --- SwissMap-Native Map Decoding (zero go:linkname) ---

func readStr(buf []byte, pos int, slab *noscanSlab) (string, int, error) {
	if pos+4 > len(buf) {
		return "", pos, fmt.Errorf("frugal: unexpected EOF reading string length")
	}
	ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
	pos += 4
	if ln < 0 || pos+ln > len(buf) {
		return "", pos, fmt.Errorf("frugal: invalid string length %d", ln)
	}
	return slab.allocString(buf[pos : pos+ln]), pos + ln, nil
}

func readBin(buf []byte, pos int, slab *noscanSlab) ([]byte, int, error) {
	if pos+4 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF reading binary length")
	}
	ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
	pos += 4
	if ln < 0 || pos+ln > len(buf) {
		return nil, pos, fmt.Errorf("frugal: invalid binary length %d", ln)
	}
	return slab.allocBytes(buf[pos : pos+ln]), pos + ln, nil
}

func readStrSlice(buf []byte, pos int, slab *noscanSlab) ([]string, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding string list header")
	}
	et := defs.Tag(buf[pos])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative list length %d", cnt)
	}
	if et != defs.T_string {
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = skipValue(buf, pos, et)
			if err != nil {
				return nil, pos, err
			}
		}
		return nil, pos, nil
	}
	if cnt == 0 {
		return emptyStrSlice, pos, nil
	}
	if cnt > (len(buf)-pos)/4 {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := make([]string, cnt)
	for i := 0; i < cnt; i++ {
		str, p2, err := readStr(buf, pos, slab)
		if err != nil {
			return nil, p2, err
		}
		s[i] = str
		pos = p2
	}
	return s, pos, nil
}

func readI64Slice(buf []byte, pos int, slab *noscanSlab) ([]int64, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding i64 list header")
	}
	et := defs.Tag(buf[pos])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative list length %d", cnt)
	}
	if et != defs.T_i64 {
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = skipValue(buf, pos, et)
			if err != nil {
				return nil, pos, err
			}
		}
		return nil, pos, nil
	}
	if cnt == 0 {
		return emptyI64Slice, pos, nil
	}
	if cnt > (len(buf)-pos)/8 {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := slab.allocI64Slice(cnt)
	for i := 0; i < cnt; i++ {
		s[i] = int64(binary.BigEndian.Uint64(buf[pos:]))
		pos += 8
	}
	return s, pos, nil
}

func readI32Slice(buf []byte, pos int, slab *noscanSlab) ([]int32, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding i32 list header")
	}
	et := defs.Tag(buf[pos])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative list length %d", cnt)
	}
	if et != defs.T_i32 {
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = skipValue(buf, pos, et)
			if err != nil {
				return nil, pos, err
			}
		}
		return nil, pos, nil
	}
	if cnt == 0 {
		return emptyI32Slice, pos, nil
	}
	if cnt > (len(buf)-pos)/4 {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := slab.allocI32Slice(cnt)
	for i := 0; i < cnt; i++ {
		s[i] = int32(binary.BigEndian.Uint32(buf[pos:]))
		pos += 4
	}
	return s, pos, nil
}

func (md *mapDesc) resolveDecProg(isKey bool) (*decProg, error) {
	var slot *atomic.Pointer[decProg]
	var t *defs.Type
	if isKey {
		slot = &md.kDecProg
		t = md.k
	} else {
		slot = &md.vDecProg
		t = md.v
	}
	if p := slot.Load(); p != nil {
		return p, nil
	}
	st := t.S
	if t.T == defs.T_pointer {
		st = t.V.S
	}
	p, err := resolveDecoder(rtypeKey(st), st, md.opts)
	if err != nil {
		return nil, err
	}
	slot.Store(p)
	return p, nil
}

func decodeMap(md *mapDesc, buf []byte, pos int, slab *noscanSlab, cur *decCtxBuf, depth int) (unsafe.Pointer, int, error) {
	if pos+6 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF reading map header")
	}
	kt := defs.Tag(buf[pos])
	vt := defs.Tag(buf[pos+1])
	if kt != md.kTag {
		return nil, pos, fmt.Errorf("frugal: map key type mismatch, expected %d got %d", md.kTag, kt)
	}
	if vt != md.vTag {
		return nil, pos, fmt.Errorf("frugal: map value type mismatch, expected %d got %d", md.vTag, vt)
	}
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+2:])))
	pos += 6
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative map length %d", cnt)
	}
	minPair := 2
	if md.kFixed > 0 && md.vFixed > 0 {
		minPair = md.kFixed + md.vFixed
	}
	if cnt > (len(buf)-pos)/minPair {
		return nil, pos, fmt.Errorf("frugal: declared map size %d exceeds remaining buffer %d", cnt, len(buf)-pos)
	}

	// Fast monomorphic SwissMap-native paths!
	switch md.fast {
	case mapFastStrStr:
		m := make(map[string]string, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readStr(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrI64:
		m := make(map[string]int64, cnt)
		if md.vIsEnum {
			for i := 0; i < cnt; i++ {
				k, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return nil, p2, err
				}
				if p2+4 > len(buf) {
					return nil, p2, fmt.Errorf("frugal: unexpected EOF in map<string:enum>")
				}
				m[k] = int64(int32(binary.BigEndian.Uint32(buf[p2:])))
				pos = p2 + 4
			}
		} else {
			for i := 0; i < cnt; i++ {
				k, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return nil, p2, err
				}
				if p2+8 > len(buf) {
					return nil, p2, fmt.Errorf("frugal: unexpected EOF in map<string:i64>")
				}
				m[k] = int64(binary.BigEndian.Uint64(buf[p2:]))
				pos = p2 + 8
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrI32:
		m := make(map[string]int32, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			if p2+4 > len(buf) {
				return nil, p2, fmt.Errorf("frugal: unexpected EOF in map<string:i32>")
			}
			m[k] = int32(binary.BigEndian.Uint32(buf[p2:]))
			pos = p2 + 4
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrBool:
		m := make(map[string]bool, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			if p2+1 > len(buf) {
				return nil, p2, fmt.Errorf("frugal: unexpected EOF in map<string:bool>")
			}
			m[k] = buf[p2] != 0
			pos = p2 + 1
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrF64:
		m := make(map[string]float64, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			if p2+8 > len(buf) {
				return nil, p2, fmt.Errorf("frugal: unexpected EOF in map<string:double>")
			}
			m[k] = math.Float64frombits(binary.BigEndian.Uint64(buf[p2:]))
			pos = p2 + 8
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrBin:
		m := make(map[string][]byte, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readBin(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Str:
		m := make(map[int64]string, cnt)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<enum:string>")
				}
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v, p2, err := readStr(buf, pos+4, slab)
				if err != nil {
					return nil, p2, err
				}
				m[k] = v
				pos = p2
			}
		} else {
			for i := 0; i < cnt; i++ {
				if pos+8 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:string>")
				}
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				v, p2, err := readStr(buf, pos+8, slab)
				if err != nil {
					return nil, p2, err
				}
				m[k] = v
				pos = p2
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64I64:
		m := make(map[int64]int64, cnt)
		switch {
		case !md.kIsEnum && !md.vIsEnum:
			for i := 0; i < cnt; i++ {
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				v := int64(binary.BigEndian.Uint64(buf[pos+8:]))
				m[k] = v
				pos += 16
			}
		case md.kIsEnum && md.vIsEnum:
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v := int64(int32(binary.BigEndian.Uint32(buf[pos+4:])))
				m[k] = v
				pos += 8
			}
		case md.kIsEnum:
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v := int64(binary.BigEndian.Uint64(buf[pos+4:]))
				m[k] = v
				pos += 12
			}
		default:
			for i := 0; i < cnt; i++ {
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				v := int64(int32(binary.BigEndian.Uint32(buf[pos+8:])))
				m[k] = v
				pos += 12
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64I32:
		m := make(map[int64]int32, cnt)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v := int32(binary.BigEndian.Uint32(buf[pos+4:]))
				m[k] = v
				pos += 8
			}
		} else {
			for i := 0; i < cnt; i++ {
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				v := int32(binary.BigEndian.Uint32(buf[pos+8:]))
				m[k] = v
				pos += 12
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64I16:
		m := make(map[int64]int16, cnt)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v := int16(binary.BigEndian.Uint16(buf[pos+4:]))
				m[k] = v
				pos += 6
			}
		} else {
			for i := 0; i < cnt; i++ {
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				v := int16(binary.BigEndian.Uint16(buf[pos+8:]))
				m[k] = v
				pos += 10
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Str:
		m := make(map[int32]string, cnt)
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:string>")
			}
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v, p2, err := readStr(buf, pos+4, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32I32:
		m := make(map[int32]int32, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v := int32(binary.BigEndian.Uint32(buf[pos+4:]))
			m[k] = v
			pos += 8
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32I64:
		m := make(map[int32]int64, cnt)
		if md.vIsEnum {
			for i := 0; i < cnt; i++ {
				k := int32(binary.BigEndian.Uint32(buf[pos:]))
				v := int64(int32(binary.BigEndian.Uint32(buf[pos+4:])))
				m[k] = v
				pos += 8
			}
		} else {
			for i := 0; i < cnt; i++ {
				k := int32(binary.BigEndian.Uint32(buf[pos:]))
				v := int64(binary.BigEndian.Uint64(buf[pos+4:]))
				m[k] = v
				pos += 12
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI16Str:
		m := make(map[int16]string, cnt)
		for i := 0; i < cnt; i++ {
			if pos+2 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i16:string>")
			}
			k := int16(binary.BigEndian.Uint16(buf[pos:]))
			v, p2, err := readStr(buf, pos+2, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI8Str:
		m := make(map[int8]string, cnt)
		for i := 0; i < cnt; i++ {
			if pos+1 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i8:string>")
			}
			k := int8(buf[pos])
			v, p2, err := readStr(buf, pos+1, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListStr:
		m := make(map[string][]string, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readStrSlice(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListStr:
		m := make(map[int64][]string, cnt)
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<string>>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readStrSlice(buf, pos+8, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32ListStr:
		m := make(map[int32][]string, cnt)
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:list<string>>")
			}
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v, p2, err := readStrSlice(buf, pos+4, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListI64:
		m := make(map[string][]int64, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readI64Slice(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListI32:
		m := make(map[string][]int32, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readI32Slice(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListI64:
		m := make(map[int64][]int64, cnt)
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<i64>>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readI64Slice(buf, pos+8, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListI32:
		m := make(map[int64][]int32, cnt)
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<i32>>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readI32Slice(buf, pos+8, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Bool:
		m := make(map[int64]bool, cnt)
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			m[k] = buf[pos+8] != 0
			pos += 9
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64F64:
		m := make(map[int64]float64, cnt)
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+8:]))
			m[k] = v
			pos += 16
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Bool:
		m := make(map[int32]bool, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			m[k] = buf[pos+4] != 0
			pos += 5
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32F64:
		m := make(map[int32]float64, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+4:]))
			m[k] = v
			pos += 12
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Bin:
		m := make(map[int64][]byte, cnt)
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:binary>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readBin(buf, pos+8, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Bin:
		m := make(map[int32][]byte, cnt)
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:binary>")
			}
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v, p2, err := readBin(buf, pos+4, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Ptr:
		m := make(map[int64]unsafe.Pointer, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		if md.vBacking != nil {
			vProg, err := md.resolveDecProg(false)
			if err != nil {
				return nil, pos, err
			}
			vBase := md.vBacking.alloc(cnt)
			vStride := md.v.V.S.Size()
			for i := 0; i < cnt; i++ {
				if pos+kSize > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:*struct>")
				}
				var k int64
				if md.kIsEnum {
					k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				} else {
					k = int64(binary.BigEndian.Uint64(buf[pos:]))
				}
				pos += kSize
				ep := unsafe.Add(vBase, uintptr(i)*vStride)
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
				if err != nil {
					return nil, pos + consumed, err
				}
				pos += consumed
				m[k] = ep
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.v.T == defs.T_map {
			for i := 0; i < cnt; i++ {
				if pos+kSize > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:map>")
				}
				var k int64
				if md.kIsEnum {
					k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				} else {
					k = int64(binary.BigEndian.Uint64(buf[pos:]))
				}
				pos += kSize
				var subMapPtr unsafe.Pointer
				var err error
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth)
				if err != nil {
					return nil, pos, err
				}
				m[k] = subMapPtr
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		for i := 0; i < cnt; i++ {
			if pos+kSize > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:ptr>")
			}
			var k int64
			if md.kIsEnum {
				k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			} else {
				k = int64(binary.BigEndian.Uint64(buf[pos:]))
			}
			pos += kSize
			var vp unsafe.Pointer
			var err error
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Ptr:
		m := make(map[int32]unsafe.Pointer, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.vBacking != nil {
			vProg, err := md.resolveDecProg(false)
			if err != nil {
				return nil, pos, err
			}
			vBase := md.vBacking.alloc(cnt)
			vStride := md.v.V.S.Size()
			for i := 0; i < cnt; i++ {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:*struct>")
				}
				k := int32(binary.BigEndian.Uint32(buf[pos:]))
				pos += 4
				ep := unsafe.Add(vBase, uintptr(i)*vStride)
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
				if err != nil {
					return nil, pos + consumed, err
				}
				pos += consumed
				m[k] = ep
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.v.T == defs.T_map {
			for i := 0; i < cnt; i++ {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:map>")
				}
				k := int32(binary.BigEndian.Uint32(buf[pos:]))
				pos += 4
				var subMapPtr unsafe.Pointer
				var err error
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth)
				if err != nil {
					return nil, pos, err
				}
				m[k] = subMapPtr
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:ptr>")
			}
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			pos += 4
			var vp unsafe.Pointer
			var err error
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrPtr:
		m := make(map[string]unsafe.Pointer, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.vBacking != nil {
			vProg, err := md.resolveDecProg(false)
			if err != nil {
				return nil, pos, err
			}
			vBase := md.vBacking.alloc(cnt)
			vStride := md.v.V.S.Size()
			for i := 0; i < cnt; i++ {
				k, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return nil, p2, err
				}
				pos = p2
				ep := unsafe.Add(vBase, uintptr(i)*vStride)
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
				if err != nil {
					return nil, pos + consumed, err
				}
				pos += consumed
				m[k] = ep
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.v.T == defs.T_map {
			for i := 0; i < cnt; i++ {
				k, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return nil, p2, err
				}
				pos = p2
				var subMapPtr unsafe.Pointer
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth)
				if err != nil {
					return nil, pos, err
				}
				m[k] = subMapPtr
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			pos = p2
			var vp unsafe.Pointer
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	}

	// General SwissMap-safe path using reflect.MakeMapWithSize + batch backing slices for pointer structs!
	mv := reflect.MakeMapWithSize(md.rt, cnt)
	raw := mv.UnsafePointer()
	if cnt == 0 {
		return raw, pos, nil
	}

	var kBase, vBase unsafe.Pointer
	var kStride, vStride uintptr
	var kProg, vProg *decProg
	var err error
	kIsPtrStruct := md.kBacking != nil
	vIsPtrStruct := md.vBacking != nil
	if kIsPtrStruct {
		if kProg, err = md.resolveDecProg(true); err != nil {
			return nil, pos, err
		}
		kBase = md.kBacking.alloc(cnt)
		kStride = md.k.V.S.Size()
	} else if md.k.T == defs.T_struct {
		if kProg, err = md.resolveDecProg(true); err != nil {
			return nil, pos, err
		}
	}
	if vIsPtrStruct {
		if vProg, err = md.resolveDecProg(false); err != nil {
			return nil, pos, err
		}
		vBase = md.vBacking.alloc(cnt)
		vStride = md.v.V.S.Size()
	} else if md.v.T == defs.T_struct {
		if vProg, err = md.resolveDecProg(false); err != nil {
			return nil, pos, err
		}
	}

	sc := md.getScratch()

	for i := 0; i < cnt; i++ {
		if kIsPtrStruct {
			ep := unsafe.Add(kBase, uintptr(i)*kStride)
			consumed, err := runDecode(kProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
			if err != nil {
				md.putDecScratch(sc)
				return nil, pos + consumed, err
			}
			pos += consumed
			*(*unsafe.Pointer)(sc.kp) = ep
		} else {
			if !md.k.IsSimpleType() {
				sc.kv.SetZero()
			}
			pos, err = decodeElem(md.k, md.kMapDesc, kProg, buf, pos, sc.kp, slab, md.opts, cur, depth)
			if err != nil {
				md.putDecScratch(sc)
				return nil, pos, err
			}
		}

		if vIsPtrStruct {
			ep := unsafe.Add(vBase, uintptr(i)*vStride)
			consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
			if err != nil {
				md.putDecScratch(sc)
				return nil, pos + consumed, err
			}
			pos += consumed
			*(*unsafe.Pointer)(sc.vp) = ep
		} else {
			// Reset non-scalar value slot before decoding to avoid stale fields/slices.
			if !md.v.IsSimpleType() {
				sc.vv.SetZero()
			}
			pos, err = decodeElem(md.v, md.vMapDesc, vProg, buf, pos, sc.vp, slab, md.opts, cur, depth)
			if err != nil {
				md.putDecScratch(sc)
				return nil, pos, err
			}
		}
		mv.SetMapIndex(sc.kv, sc.vv)
	}
	md.putDecScratch(sc)
	return raw, pos, nil
}

func decodePtrElem(t *defs.Type, buf []byte, pos int, slab *noscanSlab, o opts.Options, cur *decCtxBuf, depth int) (unsafe.Pointer, int, error) {
	var ptr unsafe.Pointer
	if t.V.T == defs.T_string && t.V.S.Kind() == reflect.String {
		ptr = unsafe.Pointer(new(string))
	} else if t.V.T == defs.T_binary && t.V.S.Kind() == reflect.Slice && t.V.S.Elem().Kind() == reflect.Uint8 {
		ptr = unsafe.Pointer(new([]byte))
	} else {
		ptr = reflect.New(t.V.S).UnsafePointer()
	}
	newPos, err := decodeElem(t.V, nil, nil, buf, pos, ptr, slab, o, cur, depth)
	return ptr, newPos, err
}

func decodeElem(t *defs.Type, subMap *mapDesc, cached *decProg, buf []byte, pos int, dst unsafe.Pointer, slab *noscanSlab, o opts.Options, cur *decCtxBuf, depth int) (int, error) {
	switch t.T {
	case defs.T_bool, defs.T_i8:
		if pos+1 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding byte")
		}
		*(*byte)(dst) = buf[pos]
		return pos + 1, nil
	case defs.T_i16:
		if pos+2 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding i16")
		}
		*(*uint16)(dst) = binary.BigEndian.Uint16(buf[pos:])
		return pos + 2, nil
	case defs.T_i32:
		if pos+4 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding i32")
		}
		*(*uint32)(dst) = binary.BigEndian.Uint32(buf[pos:])
		return pos + 4, nil
	case defs.T_enum:
		if pos+4 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding enum")
		}
		*(*int64)(dst) = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
		return pos + 4, nil
	case defs.T_i64, defs.T_double:
		if pos+8 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding i64/double")
		}
		*(*uint64)(dst) = binary.BigEndian.Uint64(buf[pos:])
		return pos + 8, nil
	case defs.T_string:
		s, p2, err := readStr(buf, pos, slab)
		if err != nil {
			return p2, err
		}
		*(*string)(dst) = s
		return p2, nil
	case defs.T_binary:
		b, p2, err := readBin(buf, pos, slab)
		if err != nil {
			return p2, err
		}
		*(*[]byte)(dst) = b
		return p2, nil
	case defs.T_map:
		if subMap == nil {
			subMap = newMapDesc(t, o)
		}
		raw, newPos, err := decodeMap(subMap, buf, pos, slab, cur, depth)
		if err != nil {
			return newPos, err
		}
		*(*unsafe.Pointer)(dst) = raw
		return newPos, nil
	case defs.T_list, defs.T_set:
		if pos+5 > len(buf) {
			return pos, fmt.Errorf("frugal: unexpected EOF decoding list/set header")
		}
		et := defs.Tag(buf[pos])
		cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
		pos += 5
		if cnt < 0 {
			return pos, fmt.Errorf("frugal: negative list/set length %d", cnt)
		}
		if et != t.V.Tag() {
			for i := 0; i < cnt; i++ {
				var err error
				pos, err = skipValue(buf, pos, et)
				if err != nil {
					return pos, err
				}
			}
			return pos, nil
		}
		if cnt == 0 {
			sh := (*sliceHeader)(dst)
			sh.data = zeroSliceBase
			sh.len = 0
			sh.cap = 0
			return pos, nil
		}
		minWire := fixedWireSize[et]
		if minWire <= 0 {
			minWire = 1
		}
		if cnt > (len(buf)-pos)/minWire {
			return pos, fmt.Errorf("frugal: list/set length %d exceeds remaining wire bytes", cnt)
		}
		switch {
		case t.V.T == defs.T_string && t.V.S.Kind() == reflect.String:
			s := make([]string, cnt)
			for i := 0; i < cnt; i++ {
				str, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return p2, err
				}
				s[i] = str
				pos = p2
			}
			sh := (*sliceHeader)(dst)
			sh.data = unsafe.Pointer(unsafe.SliceData(s))
			sh.len = cnt
			sh.cap = cnt
			return pos, nil
		case t.V.T == defs.T_binary && t.V.S.Kind() == reflect.Slice && t.V.S.Elem().Kind() == reflect.Uint8:
			s := make([][]byte, cnt)
			for i := 0; i < cnt; i++ {
				b, p2, err := readBin(buf, pos, slab)
				if err != nil {
					return p2, err
				}
				s[i] = b
				pos = p2
			}
			sh := (*sliceHeader)(dst)
			sh.data = unsafe.Pointer(unsafe.SliceData(s))
			sh.len = cnt
			sh.cap = cnt
			return pos, nil
		case t.V.T == defs.T_i64 && t.V.S.Kind() == reflect.Int64:
			s := slab.allocI64Slice(cnt)
			for i := 0; i < cnt; i++ {
				s[i] = int64(binary.BigEndian.Uint64(buf[pos:]))
				pos += 8
			}
			sh := (*sliceHeader)(dst)
			sh.data = unsafe.Pointer(unsafe.SliceData(s))
			sh.len = cnt
			sh.cap = cnt
			return pos, nil
		case t.V.T == defs.T_i32 && t.V.S.Kind() == reflect.Int32:
			s := slab.allocI32Slice(cnt)
			for i := 0; i < cnt; i++ {
				s[i] = int32(binary.BigEndian.Uint32(buf[pos:]))
				pos += 4
			}
			sh := (*sliceHeader)(dst)
			sh.data = unsafe.Pointer(unsafe.SliceData(s))
			sh.len = cnt
			sh.cap = cnt
			return pos, nil
		case t.V.T == defs.T_pointer && t.V.V.T == defs.T_struct:
			prog, err := resolveDecoder(rtypeKey(t.V.V.S), t.V.V.S, o)
			if err != nil {
				return pos, err
			}
			var bBase unsafe.Pointer
			if cnt == 1 {
				bBase = reflect.New(t.V.V.S).UnsafePointer()
			} else {
				bBase = reflect.MakeSlice(reflect.SliceOf(t.V.V.S), cnt, cnt).UnsafePointer()
			}
			bStride := t.V.V.S.Size()
			ptrs := make([]unsafe.Pointer, cnt)
			for i := 0; i < cnt; i++ {
				ep := unsafe.Add(bBase, uintptr(i)*bStride)
				ptrs[i] = ep
				consumed, err := runDecode(prog, buf[pos:], ep, slab, cur.getChild(depth), depth+1)
				if err != nil {
					return pos + consumed, err
				}
				pos += consumed
			}
			sh := (*sliceHeader)(dst)
			sh.data = unsafe.Pointer(unsafe.SliceData(ptrs))
			sh.len = cnt
			sh.cap = cnt
			return pos, nil
		}
		sl := reflect.MakeSlice(t.S, cnt, cnt)
		base := sl.UnsafePointer()
		sh := (*sliceHeader)(dst)
		sh.data = base
		sh.len = cnt
		sh.cap = cnt
		stride := t.V.S.Size()
		var elemProg *decProg
		if t.V.T == defs.T_struct {
			var err error
			if elemProg, err = resolveDecoder(rtypeKey(t.V.S), t.V.S, o); err != nil {
				return pos, err
			}
		}
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = decodeElem(t.V, nil, elemProg, buf, pos, unsafe.Add(base, uintptr(i)*stride), slab, o, cur, depth)
			if err != nil {
				return pos, err
			}
		}
		return pos, nil
	case defs.T_pointer:
		ptr, newPos, err := decodePtrElem(t, buf, pos, slab, o, cur, depth)
		*(*unsafe.Pointer)(dst) = ptr
		return newPos, err
	default:
		prog := cached
		if prog == nil {
			var err error
			prog, err = resolveDecoder(rtypeKey(t.S), t.S, o)
			if err != nil {
				return pos, err
			}
		}
		consumed, err := runDecode(prog, buf[pos:], dst, slab, cur.getChild(depth), depth+1)
		return pos + consumed, err
	}
}
