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
	"math"
	"reflect"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/opts"
)

// --- Shared Metadata Descriptors (owned by compiled programs on Go heap) ---

type mapFastKind uint8

const (
	mapFastNone mapFastKind = iota
	mapFastStrStr
	mapFastStrI64
	mapFastStrI32
	mapFastStrBool
	mapFastStrF64
	mapFastStrBin
	mapFastI64Str
	mapFastI64I64
	mapFastI64I32
	mapFastI32Str
	mapFastI32I32
	mapFastI32I64
	mapFastI16Str
	mapFastI8Str
	mapFastStrListStr
	mapFastI64ListStr
	mapFastI32ListStr
	mapFastStrListI64
	mapFastStrListI32
	mapFastStrListF64
	mapFastStrListBool
	mapFastI64ListI64
	mapFastI64ListI32
	mapFastI64ListF64
	mapFastI64ListBool
	mapFastI64Bool
	mapFastI64F64
	mapFastI32Bool
	mapFastI32F64
	mapFastI64Bin
	mapFastI32Bin
	mapFastI64I16
	mapFastI64Ptr
	mapFastI32Ptr
	mapFastStrPtr
	mapFastI64ListPtr
	mapFastStrListPtr
	mapFastPtrPtr
)

type mapScratch struct {
	iter reflect.MapIter
	mv   reflect.Value
	kv   reflect.Value
	vv   reflect.Value
	mp   unsafe.Pointer
	kp   unsafe.Pointer
	vp   unsafe.Pointer
}

type smallArrCache struct {
	elem     reflect.Type
	slice    reflect.Type
	arr      [9]atomic.Pointer[reflect.Type]
	elemProg atomic.Pointer[decProg]
}

func (c *smallArrCache) alloc(n int) unsafe.Pointer {
	if n == 1 {
		return reflect.New(c.elem).UnsafePointer()
	}
	if n <= 8 {
		p := c.arr[n].Load()
		if p == nil {
			at := reflect.ArrayOf(n, c.elem)
			c.arr[n].Store(&at)
			p = &at
		}
		return reflect.New(*p).UnsafePointer()
	}
	return reflect.MakeSlice(c.slice, n, n).UnsafePointer()
}

type mapDesc struct {
	kTag        defs.Tag
	vTag        defs.Tag
	fast        mapFastKind
	kIsEnum     bool
	vIsEnum     bool
	vElemIsEnum bool
	vIsSet      bool
	swissOK     bool
	kFixed      int // wire bytes if fixed, else 0
	vFixed      int // wire bytes if fixed, else 0
	rt          reflect.Type
	rtKey       uintptr
	kStructKey   uintptr
	vStructKey   uintptr
	vListElemKey uintptr
	k            *defs.Type
	v           *defs.Type
	kBacking    *smallArrCache
	vBacking    *smallArrCache
	kMapDesc    *mapDesc
	vMapDesc    *mapDesc
	kDecProg    atomic.Pointer[decProg]
	vDecProg    atomic.Pointer[decProg]
	kEncProg    atomic.Pointer[encProg]
	vEncProg    atomic.Pointer[encProg]
	opts        opts.Options
	scratchPool sync.Pool
}

func (md *mapDesc) getScratch() *mapScratch {
	if s := md.scratchPool.Get(); s != nil {
		return s.(*mapScratch)
	}
	mv := reflect.New(md.rt).Elem()
	kv := reflect.New(md.k.S).Elem()
	vv := reflect.New(md.v.S).Elem()
	return &mapScratch{
		mv: mv,
		kv: kv,
		vv: vv,
		mp: unsafe.Pointer(mv.UnsafeAddr()),
		kp: unsafe.Pointer(kv.UnsafeAddr()),
		vp: unsafe.Pointer(vv.UnsafeAddr()),
	}
}

func (md *mapDesc) putScratch(s *mapScratch) {
	// Clear references before pooling so GC doesn't retain user objects or maps.
	s.iter.Reset(reflect.Value{})
	*(*unsafe.Pointer)(s.mp) = nil
	if !md.k.IsSimpleType() {
		s.kv.SetZero()
	}
	if !md.v.IsSimpleType() {
		s.vv.SetZero()
	}
	md.scratchPool.Put(s)
}

func (md *mapDesc) putDecScratch(s *mapScratch) {
	// Decode never uses s.iter; skip s.iter.Reset(reflect.Value{}) overhead.
	*(*unsafe.Pointer)(s.mp) = nil
	if !md.k.IsSimpleType() {
		s.kv.SetZero()
	}
	if !md.v.IsSimpleType() {
		s.vv.SetZero()
	}
	md.scratchPool.Put(s)
}

func cloneDefsType(t *defs.Type) *defs.Type {
	if t == nil {
		return nil
	}
	c := &defs.Type{T: t.T, S: t.S}
	if t.K != nil {
		c.K = cloneDefsType(t.K)
	}
	if t.V != nil {
		c.V = cloneDefsType(t.V)
	}
	return c
}

func defsTypeEqual(a, b *defs.Type) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil || a.T != b.T || a.S != b.S {
		return false
	}
	return defsTypeEqual(a.K, b.K) && defsTypeEqual(a.V, b.V)
}

func newMapDesc(vt *defs.Type, o opts.Options) *mapDesc {
	md := &mapDesc{
		rt:     vt.S,
		rtKey:  rtypeKey(vt.S),
		k:      cloneDefsType(vt.K),
		v:      cloneDefsType(vt.V),
		kTag:   vt.K.Tag(),
		vTag:   vt.V.Tag(),
		kFixed: fixedWireSize[vt.K.Tag()],
		vFixed: fixedWireSize[vt.V.Tag()],
		vIsSet: vt.V.T == defs.T_set,
		opts:   o,
	}
	// Enable monomorphic Go-compiler-generated SwissMap fast paths for exact built-ins,
	// named Thrift enums (underlying int64), and pointer/map values (1-word GC-scanned pointer).
	if vt.S.PkgPath() == "" {
		k, v := vt.K, vt.V
		kNamed := k.S.PkgPath() != ""
		vNamed := v.S.PkgPath() != ""
		kIsEnum := k.T == defs.T_enum && k.S.Kind() == reflect.Int64
		vIsEnum := v.T == defs.T_enum && v.S.Kind() == reflect.Int64
		md.kIsEnum = kIsEnum
		md.vIsEnum = vIsEnum

		kIsStr := k.T == defs.T_string && !kNamed && k.S.Kind() == reflect.String
		kIsI64Pure := k.T == defs.T_i64 && !kNamed && k.S.Kind() == reflect.Int64
		kIsI64 := kIsI64Pure || kIsEnum
		kIsI32 := k.T == defs.T_i32 && !kNamed && k.S.Kind() == reflect.Int32

		vIsStr := v.T == defs.T_string && !vNamed && v.S.Kind() == reflect.String
		vIsI64Pure := v.T == defs.T_i64 && !vNamed && v.S.Kind() == reflect.Int64
		vIsI64 := vIsI64Pure || vIsEnum
		vIsI32 := v.T == defs.T_i32 && !vNamed && v.S.Kind() == reflect.Int32
		vIsI16 := v.T == defs.T_i16 && !vNamed && v.S.Kind() == reflect.Int16
		vIsSeq := !vNamed && (v.T == defs.T_list || v.T == defs.T_set)
		vElemUnnamed := vIsSeq && v.V != nil && v.V.S.PkgPath() == ""
		vElemIsEnum := vIsSeq && v.V != nil && v.V.T == defs.T_enum && v.V.S.Kind() == reflect.Int64
		md.vElemIsEnum = vElemIsEnum
		vIsBin := !vNamed && v.T == defs.T_binary && v.S.Elem().PkgPath() == ""
		vIsPtrOrMap := (v.T == defs.T_pointer || v.T == defs.T_map) &&
			(v.S.Kind() == reflect.Pointer || v.S.Kind() == reflect.Map) &&
			v.S.Size() == 8
		vIsListPtrStruct := vIsSeq && v.V != nil &&
			v.V.T == defs.T_pointer && v.V.V != nil && v.V.V.T == defs.T_struct &&
			v.S.Kind() == reflect.Slice && v.S.Elem().Kind() == reflect.Pointer
		kIsPtr := k.T == defs.T_pointer && k.S.Kind() == reflect.Pointer && k.S.Size() == 8

		switch {
		case kIsStr && vIsStr:
			md.fast = mapFastStrStr
		case kIsStr && vIsI64:
			md.fast = mapFastStrI64
		case kIsStr && vIsI32:
			md.fast = mapFastStrI32
		case kIsStr && !vNamed && v.T == defs.T_bool:
			md.fast = mapFastStrBool
		case kIsStr && !vNamed && v.T == defs.T_double:
			md.fast = mapFastStrF64
		case kIsStr && vIsBin:
			md.fast = mapFastStrBin
		case kIsStr && vElemUnnamed && v.V.T == defs.T_string:
			md.fast = mapFastStrListStr
		case kIsStr && ((vElemUnnamed && v.V.T == defs.T_i64 && v.V.S.Kind() == reflect.Int64) || vElemIsEnum):
			md.fast = mapFastStrListI64
		case kIsStr && vElemUnnamed && v.V.T == defs.T_i32 && v.V.S.Kind() == reflect.Int32:
			md.fast = mapFastStrListI32
		case kIsStr && vElemUnnamed && v.V.T == defs.T_double && v.V.S.Kind() == reflect.Float64:
			md.fast = mapFastStrListF64
		case kIsStr && vElemUnnamed && v.V.T == defs.T_bool && v.V.S.Kind() == reflect.Bool:
			md.fast = mapFastStrListBool
		case kIsStr && vIsListPtrStruct:
			md.fast = mapFastStrListPtr
		case kIsStr && vIsPtrOrMap:
			md.fast = mapFastStrPtr
		case kIsI64 && vIsStr:
			md.fast = mapFastI64Str
		case kIsI64 && vIsI64:
			md.fast = mapFastI64I64
		case kIsI64 && vIsI32:
			md.fast = mapFastI64I32
		case kIsI64 && vIsI16:
			md.fast = mapFastI64I16
		case kIsI64 && vIsListPtrStruct:
			md.fast = mapFastI64ListPtr
		case kIsI64 && vIsPtrOrMap:
			md.fast = mapFastI64Ptr
		case kIsI64 && !vNamed && v.T == defs.T_bool:
			md.fast = mapFastI64Bool
		case kIsI64 && !vNamed && v.T == defs.T_double:
			md.fast = mapFastI64F64
		case kIsI64Pure && vIsBin:
			md.fast = mapFastI64Bin
		case kIsI64Pure && vElemUnnamed && v.V.T == defs.T_string:
			md.fast = mapFastI64ListStr
		case kIsI64 && ((vElemUnnamed && v.V.T == defs.T_i64 && v.V.S.Kind() == reflect.Int64) || vElemIsEnum):
			md.fast = mapFastI64ListI64
		case kIsI64Pure && vElemUnnamed && v.V.T == defs.T_i32 && v.V.S.Kind() == reflect.Int32:
			md.fast = mapFastI64ListI32
		case kIsI64 && vElemUnnamed && v.V.T == defs.T_double && v.V.S.Kind() == reflect.Float64:
			md.fast = mapFastI64ListF64
		case kIsI64 && vElemUnnamed && v.V.T == defs.T_bool && v.V.S.Kind() == reflect.Bool:
			md.fast = mapFastI64ListBool
		case kIsI32 && vIsStr:
			md.fast = mapFastI32Str
		case kIsI32 && vIsI32:
			md.fast = mapFastI32I32
		case kIsI32 && vIsI64:
			md.fast = mapFastI32I64
		case kIsI32 && vIsPtrOrMap:
			md.fast = mapFastI32Ptr
		case kIsI32 && !vNamed && v.T == defs.T_bool:
			md.fast = mapFastI32Bool
		case kIsI32 && !vNamed && v.T == defs.T_double:
			md.fast = mapFastI32F64
		case kIsI32 && vIsBin:
			md.fast = mapFastI32Bin
		case kIsI32 && vElemUnnamed && v.V.T == defs.T_string:
			md.fast = mapFastI32ListStr
		case !kNamed && k.T == defs.T_i16 && vIsStr:
			md.fast = mapFastI16Str
		case !kNamed && k.T == defs.T_i8 && vIsStr:
			md.fast = mapFastI8Str
		case kIsPtr && vIsPtrOrMap:
			md.fast = mapFastPtrPtr
		}
	}
	if md.k.T == defs.T_map {
		md.kMapDesc = newMapDesc(md.k, o)
	} else if md.k.T == defs.T_pointer && md.k.V.T == defs.T_struct {
		md.kBacking = &smallArrCache{elem: md.k.V.S, slice: reflect.SliceOf(md.k.V.S)}
		md.kStructKey = rtypeKey(md.k.V.S)
	}
	if md.v.T == defs.T_map {
		md.vMapDesc = newMapDesc(md.v, o)
	} else if md.v.T == defs.T_pointer && md.v.V.T == defs.T_struct {
		md.vBacking = &smallArrCache{elem: md.v.V.S, slice: reflect.SliceOf(md.v.V.S)}
		md.vStructKey = rtypeKey(md.v.V.S)
	} else if (md.v.T == defs.T_list || md.v.T == defs.T_set) && md.v.V != nil && md.v.V.T == defs.T_pointer && md.v.V.V != nil && md.v.V.V.T == defs.T_struct {
		md.vBacking = &smallArrCache{elem: md.v.V.V.S, slice: reflect.SliceOf(md.v.V.V.S)}
		md.vStructKey = rtypeKey(md.v.V.V.S)
		md.vListElemKey = rtypeKey(md.v.V.S)
	}
	md.swissOK = swissVerifyMapDesc(md.rt, md.fast)
	return md
}

type sliceAllocKind uint8

const (
	sliceAllocGeneric sliceAllocKind = iota
	sliceAllocString
	sliceAllocBinary
	sliceAllocPtrStruct
)

type sliceAllocDesc struct {
	backing        *smallArrCache
	elemSize       uintptr
	elemKey        uintptr
	backingElemKey uintptr
	kind           sliceAllocKind
}

func (sd *sliceAllocDesc) resolveElemProg(o opts.Options) (*decProg, error) {
	if p := sd.backing.elemProg.Load(); p != nil {
		return p, nil
	}
	p, err := resolveDecoder(sd.backingElemKey, sd.backing.elem, o)
	if err != nil {
		return nil, err
	}
	sd.backing.elemProg.Store(p)
	return p, nil
}

type derefKind uint8

const (
	derefGeneric derefKind = iota
	derefString
	derefBinary
)

type derefDesc struct {
	rt        reflect.Type
	rtKey     uintptr
	kind      derefKind
	arenaOff  uintptr
	arenaSlot uint8
	inArena   bool
}

const (
	maxInlineIRLen       = 200 // keeps compiled ARM64/AMD64 functions comfortably within a single 16KB page
	maxInlineChildFields = 12  // avoid combinatorial code bloat from inlining giant structs
)

func canInlineStruct(o opts.Options, sp int, curIRLen int, st reflect.Type) bool {
	if sp == 0 {
		return true
	}
	if !o.CanInline(sp, curIRLen*20) {
		return false
	}
	if o.MaxInlineILSize != 0 && curIRLen >= maxInlineIRLen {
		return false
	}
	if fvs, err := defs.ResolveFields(st); err == nil && len(fvs) > maxInlineChildFields {
		return false
	}
	return true
}

type initDefaultInfo struct {
	tmpl      defs.DefaultInitializer
	err       error
	probeOnce sync.Once
	nonZero   bool
}

func (info *initDefaultInfo) isNonZero(st reflect.Type) bool {
	info.probeOnce.Do(func() {
		v := reflect.New(st)
		if def, ok := v.Interface().(defs.DefaultInitializer); ok {
			def.InitDefault()
			info.nonZero = !v.Elem().IsZero()
		}
	})
	return info.nonZero
}

var initDefaultCache sync.Map // reflect.Type -> *initDefaultInfo

func probeInitDefault(st reflect.Type) (*initDefaultInfo, error) {
	if v, ok := initDefaultCache.Load(st); ok {
		info := v.(*initDefaultInfo)
		return info, info.err
	}
	info := &initDefaultInfo{}
	ifn, err := defs.GetDefaultInitializer(st)
	if err != nil {
		info.err = err
		initDefaultCache.Store(st, info)
		return info, err
	}
	if ifn != nil {
		if def, ok := reflect.Zero(reflect.PointerTo(st)).Interface().(defs.DefaultInitializer); ok {
			info.tmpl = def
		}
	}
	actual, _ := initDefaultCache.LoadOrStore(st, info)
	res := actual.(*initDefaultInfo)
	return res, res.err
}

type reqDesc struct {
	structType reflect.Type
	reqIDs     []uint16
}

// --- Encoder IR ---

type encOp uint8

const (
	eNop encOp = iota
	eIfHasBuf
	eGoto
	eHalt
	eSizeCheck
	eSizeConst
	eSizeDyn        // Pos += (*int64)(WP + 8) * Iv
	eWriteByte      // write 1 byte Iv
	eWriteHdr       // write 3 bytes: Tag(Uv), ID(Iv) big-endian
	eWriteZero32    // write 4 zero bytes (nil map/list length = 0)
	eWriteScalar        // write Iv (1,2,4,8) bytes from *WP big-endian
	eWriteEnum          // write 4 low bytes of *int64(WP) big-endian
	eWriteFieldScalarAt // fused 3B header (Uv=tag|(id<<8)) + BE scalar from WP+Iv (Aux=1,2,4,8 or 5=enum)
	eWriteStr           // write 4B len + bytes for string/binary at WP (handles NocopyWriter)
	eWritePrimSlice // write 5B header + primitive slice (Uv=tag, Iv=elemSize: 1,2,4,8; Flag=isEnum, Flag2=uniqueKind+1)
	eSeek           // WP += Iv
	ePush           // push WP onto EncFrame stack
	ePop            // pop WP from EncFrame stack
	eDeref          // WP = *(*uintptr)(WP)
	eIfNil          // if *(*uintptr)(WP) == 0 -> goto To
	eIfEqImm        // if load(WP, Uv bytes) == Iv -> goto To
	eIfEqStr        // if string/bytes at WP == Str -> goto To
	eListIfEmpty    // if (*int64)(WP+8) == 0 -> goto To
	eListBegin      // push frame with WP=*WP, Ln=(*int64)(WP+8); WP = *(*uintptr)(WP)
	eListNext       // top.Ln--; if top.Ln > 0 { WP += Iv; goto To }
	eMeasureMap     // VM-Exit ExitMeasureMap(descIdx=Iv)
	eEncodeMap      // VM-Exit ExitEncodeMap(descIdx=Iv)
	eEncodeDefer    // VM-Exit ExitEncodeDefer(descIdx=Iv)
	eCheckUnique    // VM-Exit ExitCheckUnique(kind=Iv) on slice at WP
)

type encInstr struct {
	op    encOp
	uv    int32  // small aux (size, tag, flags)
	aux   int32  // secondary aux (unique kind, etc.)
	iv    int64  // immediate / offset / descIdx
	to    int    // branch target PC
	str   string // default string literal for eIfEqStr
}

func (i encInstr) isBranch() bool {
	switch i.op {
	case eIfHasBuf, eGoto, eIfNil, eIfEqImm, eIfEqStr, eListIfEmpty, eListNext:
		return true
	}
	return false
}

type flatSizeTerm struct {
	lenOff uintptr
	mult   int
}

type encIR struct {
	ins         []encInstr
	maps        []*mapDesc
	defers      []reflect.Type
	strLit      [][]byte // pinned byte slices for eIfEqStr
	flatMeasure bool
	flatBase    int
	flatTerms   []flatSizeTerm
}

func (ir *encIR) emit(in encInstr) int {
	pc := len(ir.ins)
	ir.ins = append(ir.ins, in)
	return pc
}

func (ir *encIR) pin(pc int) {
	ir.ins[pc].to = len(ir.ins)
}

func (ir *encIR) addMap(vt *defs.Type, o opts.Options) int64 {
	for i, existing := range ir.maps {
		if existing.rt == vt.S && defsTypeEqual(existing.k, vt.K) && defsTypeEqual(existing.v, vt.V) {
			return int64(i)
		}
	}
	idx := len(ir.maps)
	ir.maps = append(ir.maps, newMapDesc(vt, o))
	return int64(idx)
}

func (ir *encIR) addDefer(t reflect.Type) int64 {
	idx := len(ir.defers)
	ir.defers = append(ir.defers, t)
	return int64(idx)
}

func compileEncoderIR(vt reflect.Type, o opts.Options) (*encIR, map[reflect.Type]struct{}, error) {
	vtp, err := defs.ParseType(vt, "")
	if err != nil {
		return nil, nil, err
	}
	defer vtp.Free()

	c := &encCompiler{
		o:  o,
		ir: &encIR{ins: make([]encInstr, 0, 64)},
	}
	c.active = c.activeBuf[:0]
	if err := c.build(vtp); err != nil {
		return nil, nil, err
	}
	optimizeEncIR(c.ir)
	analyzeFlatMeasure(c.ir)
	return c.ir, c.defers, nil
}

type encCompiler struct {
	o         opts.Options
	activeBuf [8]reflect.Type
	active    []reflect.Type
	defers    map[reflect.Type]struct{}
	ir        *encIR
}

func (c *encCompiler) isActive(t reflect.Type) bool {
	for _, a := range c.active {
		if a == t {
			return true
		}
	}
	return false
}

func (c *encCompiler) addDefer(t reflect.Type) {
	if c.defers == nil {
		c.defers = make(map[reflect.Type]struct{}, 4)
	}
	c.defers[t] = struct{}{}
}

func (c *encCompiler) build(vtp *defs.Type) (err error) {
	defer func() {
		if r := recover(); r != nil {
			if e, ok := r.(error); ok {
				err = e
			} else {
				panic(r)
			}
		}
	}()

	// Dispatch: if BufPtr != 0 -> encode, else measure.
	jmpEnc := c.ir.emit(encInstr{op: eIfHasBuf})
	c.measure(0, vtp, len(c.ir.ins))
	jmpEnd := c.ir.emit(encInstr{op: eGoto})
	c.ir.pin(jmpEnc)
	c.active = c.active[:0]
	c.encode(0, vtp, len(c.ir.ins))
	c.ir.pin(jmpEnd)
	c.ir.emit(encInstr{op: eHalt})
	return nil
}

func (c *encCompiler) measure(sp int, vt *defs.Type, startpc int) {
	if vt.T == defs.T_struct {
		if c.isActive(vt.S) || !canInlineStruct(c.o, sp, len(c.ir.ins)-startpc, vt.S) {
			c.addDefer(vt.S)
			c.ir.emit(encInstr{op: eEncodeDefer, iv: c.ir.addDefer(vt.S)})
			return
		}
		c.active = append(c.active, vt.S)
		c.measureStruct(sp, vt, startpc)
		c.active = c.active[:len(c.active)-1]
		return
	}
	switch vt.T {
	case defs.T_bool, defs.T_i8:
		c.ir.emit(encInstr{op: eSizeConst, iv: 1})
	case defs.T_i16:
		c.ir.emit(encInstr{op: eSizeConst, iv: 2})
	case defs.T_i32, defs.T_enum:
		c.ir.emit(encInstr{op: eSizeConst, iv: 4})
	case defs.T_i64, defs.T_double:
		c.ir.emit(encInstr{op: eSizeConst, iv: 8})
	case defs.T_string, defs.T_binary:
		c.ir.emit(encInstr{op: eSizeConst, iv: 4})
		c.ir.emit(encInstr{op: eSizeDyn, iv: 1})
	case defs.T_map:
		c.ir.emit(encInstr{op: eMeasureMap, iv: c.ir.addMap(vt, c.o)})
	case defs.T_list, defs.T_set:
		c.measureSeq(sp, vt, startpc)
	case defs.T_pointer:
		j := c.ir.emit(encInstr{op: eIfNil})
		c.ir.emit(encInstr{op: ePush})
		c.ir.emit(encInstr{op: eDeref})
		c.measure(sp, vt.V, startpc)
		c.ir.emit(encInstr{op: ePop})
		c.ir.pin(j)
	default:
		panic("measure: unreachable type " + vt.String())
	}
}

func (c *encCompiler) measureSeq(sp int, vt *defs.Type, startpc int) {
	et := vt.V
	c.ir.emit(encInstr{op: eSizeConst, iv: 5})
	jNil := c.ir.emit(encInstr{op: eIfNil})
	if nb := defs.GetSize(et.S); nb > 0 {
		c.ir.emit(encInstr{op: eSizeDyn, iv: int64(nb)})
		c.ir.pin(jNil)
		return
	}
	jEmpty := c.ir.emit(encInstr{op: eListIfEmpty})
	c.ir.emit(encInstr{op: eListBegin})
	loop := len(c.ir.ins)
	c.measureItem(sp, et, startpc)
	c.ir.emit(encInstr{op: eListNext, iv: int64(et.S.Size()), to: loop})
	c.ir.emit(encInstr{op: ePop})
	c.ir.pin(jNil)
	c.ir.pin(jEmpty)
}

func (c *encCompiler) measureItem(sp int, vt *defs.Type, startpc int) {
	if vt.T != defs.T_pointer {
		c.measure(sp, vt, startpc)
		return
	}
	jNil := c.ir.emit(encInstr{op: eIfNil})
	c.ir.emit(encInstr{op: ePush})
	c.ir.emit(encInstr{op: eDeref})
	c.measure(sp, vt.V, startpc)
	c.ir.emit(encInstr{op: ePop})
	jEnd := c.ir.emit(encInstr{op: eGoto})
	c.ir.pin(jNil)
	c.ir.emit(encInstr{op: eSizeConst, iv: 1})
	c.ir.pin(jEnd)
}

func fixedFieldWireSize(fv defs.Field) int64 {
	switch fv.Type.T {
	case defs.T_bool, defs.T_i8, defs.T_i16, defs.T_i32, defs.T_i64, defs.T_double, defs.T_enum:
		if fv.Default.IsValid() && fv.Spec == defs.Optional {
			return 0
		}
		return 3 + int64(fixedWireSize[fv.Type.Tag()])
	case defs.T_struct:
		if nb := defs.GetSize(fv.Type.S); nb > 0 {
			return 3 + int64(nb)
		}
	}
	return 0
}

func (c *encCompiler) measureStruct(sp int, vt *defs.Type, startpc int) {
	if nb := defs.GetSize(vt.S); nb > 0 {
		c.ir.emit(encInstr{op: eSizeConst, iv: int64(nb)})
		return
	}
	fvs, err := defs.ResolveFields(vt.S)
	if err != nil {
		panic(err)
	}
	constSz := int64(1) // tSTOP
	for _, fv := range fvs {
		if sz := fixedFieldWireSize(fv); sz > 0 {
			constSz += sz
		}
	}
	c.ir.emit(encInstr{op: eSizeConst, iv: constSz})
	curOff := int64(0)
	for _, fv := range fvs {
		if fixedFieldWireSize(fv) > 0 {
			continue
		}
		if delta := int64(fv.F) - curOff; delta != 0 {
			c.ir.emit(encInstr{op: eSeek, iv: delta})
			curOff = int64(fv.F)
		}
		c.measureField(sp+1, fv, startpc)
	}
	if curOff != 0 {
		c.ir.emit(encInstr{op: eSeek, iv: -curOff})
	}
}

func (c *encCompiler) measureField(sp int, fv defs.Field, startpc int) {
	switch fv.Type.T {
	case defs.T_bool, defs.T_i8, defs.T_double, defs.T_i16, defs.T_i32, defs.T_i64, defs.T_string, defs.T_enum:
		if fv.Default.IsValid() && fv.Spec == defs.Optional {
			j := c.emitIfDefault(fv)
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
			c.ir.pin(j)
		} else {
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
		}
	case defs.T_binary:
		if fv.Spec == defs.Optional {
			jNil := c.ir.emit(encInstr{op: eIfNil})
			var jDef int
			if fv.Default.IsValid() {
				jDef = c.emitIfDefault(fv)
			}
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
			if fv.Default.IsValid() {
				c.ir.pin(jDef)
			}
			c.ir.pin(jNil)
		} else {
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
		}
	case defs.T_struct:
		c.ir.emit(encInstr{op: eSizeConst, iv: 3})
		c.measure(sp, fv.Type, startpc)
	case defs.T_map, defs.T_set, defs.T_list:
		if fv.Spec == defs.Optional {
			j := c.ir.emit(encInstr{op: eIfNil})
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
			c.ir.pin(j)
		} else {
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.measure(sp, fv.Type, startpc)
		}
	case defs.T_pointer:
		if fv.Spec == defs.Optional {
			j := c.ir.emit(encInstr{op: eIfNil})
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.ir.emit(encInstr{op: ePush})
			c.ir.emit(encInstr{op: eDeref})
			c.measure(sp, fv.Type.V, startpc)
			c.ir.emit(encInstr{op: ePop})
			c.ir.pin(j)
		} else {
			// Required/default *Struct: if nil, encodes field header (3) + tSTOP (1).
			jNil := c.ir.emit(encInstr{op: eIfNil})
			c.ir.emit(encInstr{op: eSizeConst, iv: 3})
			c.ir.emit(encInstr{op: ePush})
			c.ir.emit(encInstr{op: eDeref})
			c.measure(sp, fv.Type.V, startpc)
			c.ir.emit(encInstr{op: ePop})
			jEnd := c.ir.emit(encInstr{op: eGoto})
			c.ir.pin(jNil)
			c.ir.emit(encInstr{op: eSizeConst, iv: 4})
			c.ir.pin(jEnd)
		}
	}
}

func (c *encCompiler) encode(sp int, vt *defs.Type, startpc int) {
	if vt.T == defs.T_struct {
		if c.isActive(vt.S) || !canInlineStruct(c.o, sp, len(c.ir.ins)-startpc, vt.S) {
			c.addDefer(vt.S)
			c.ir.emit(encInstr{op: eEncodeDefer, iv: c.ir.addDefer(vt.S)})
			return
		}
		c.active = append(c.active, vt.S)
		c.encodeStruct(sp, vt, startpc)
		c.active = c.active[:len(c.active)-1]
		return
	}
	switch vt.T {
	case defs.T_bool, defs.T_i8:
		c.ir.emit(encInstr{op: eSizeCheck, iv: 1})
		c.ir.emit(encInstr{op: eWriteScalar, iv: 1})
	case defs.T_i16:
		c.ir.emit(encInstr{op: eSizeCheck, iv: 2})
		c.ir.emit(encInstr{op: eWriteScalar, iv: 2})
	case defs.T_i32:
		c.ir.emit(encInstr{op: eSizeCheck, iv: 4})
		c.ir.emit(encInstr{op: eWriteScalar, iv: 4})
	case defs.T_enum:
		c.ir.emit(encInstr{op: eSizeCheck, iv: 4})
		c.ir.emit(encInstr{op: eWriteEnum})
	case defs.T_i64, defs.T_double:
		c.ir.emit(encInstr{op: eSizeCheck, iv: 8})
		c.ir.emit(encInstr{op: eWriteScalar, iv: 8})
	case defs.T_string, defs.T_binary:
		c.ir.emit(encInstr{op: eWriteStr})
	case defs.T_map:
		c.ir.emit(encInstr{op: eEncodeMap, iv: c.ir.addMap(vt, c.o)})
	case defs.T_list:
		c.encodeSeq(sp, vt, startpc, false)
	case defs.T_set:
		c.encodeSeq(sp, vt, startpc, true)
	case defs.T_pointer:
		j := c.ir.emit(encInstr{op: eIfNil})
		c.ir.emit(encInstr{op: ePush})
		c.ir.emit(encInstr{op: eDeref})
		c.encode(sp, vt.V, startpc)
		c.ir.emit(encInstr{op: ePop})
		c.ir.pin(j)
	default:
		panic("encode: unreachable type " + vt.String())
	}
}

func uniqueKindFor(et *defs.Type) int64 {
	switch et.T {
	case defs.T_bool:
		return uniqueKindBool
	case defs.T_i8:
		return uniqueKindI8
	case defs.T_i16:
		return uniqueKindI16
	case defs.T_i32:
		return uniqueKindI32
	case defs.T_i64, defs.T_double, defs.T_enum:
		return uniqueKindI64
	case defs.T_string:
		return uniqueKindString
	case defs.T_binary:
		return uniqueKindBinary
	default:
		return -1
	}
}

func (c *encCompiler) encodeSeq(sp int, vt *defs.Type, startpc int, isSet bool) {
	et := vt.V

	// Fast path: primitive slices (bool/i8/i16/i32/i64/double/enum) directly in JIT!
	var elemSize int64
	isEnum := int32(0)
	switch et.T {
	case defs.T_bool, defs.T_i8:
		elemSize = 1
	case defs.T_i16:
		elemSize = 2
	case defs.T_i32:
		elemSize = 4
	case defs.T_i64, defs.T_double:
		elemSize = 8
	case defs.T_enum:
		elemSize = 4 // wire size 4, go size 8
		isEnum = 1
	}

	if elemSize > 0 {
		if isSet {
			if uk := uniqueKindFor(et); uk >= 0 {
				jNilU := c.ir.emit(encInstr{op: eIfNil})
				c.ir.emit(encInstr{op: eCheckUnique, iv: uk})
				c.ir.pin(jNilU)
			}
		}
		c.ir.emit(encInstr{
			op:  eWritePrimSlice,
			uv:  int32(et.Tag()),
			aux: isEnum,
			iv:  elemSize,
		})
		return
	}

	// Complex element slice (string, binary, *Struct, Struct, list, map).
	c.ir.emit(encInstr{op: eSizeCheck, iv: 5})
	c.ir.emit(encInstr{op: eWriteByte, iv: int64(et.Tag())})
	jNil := c.ir.emit(encInstr{op: eIfNil})
	if isSet {
		if uk := uniqueKindFor(et); uk >= 0 {
			c.ir.emit(encInstr{op: eCheckUnique, iv: uk})
		}
	}
	// Write 4B BE slice length (from WP+8).
	c.ir.emit(encInstr{op: eSeek, iv: 8})
	c.ir.emit(encInstr{op: eWriteEnum}) // low 4 bytes of int64 len, big-endian
	c.ir.emit(encInstr{op: eSeek, iv: -8})

	jEmpty := c.ir.emit(encInstr{op: eListIfEmpty})
	c.ir.emit(encInstr{op: eListBegin})
	loop := len(c.ir.ins)
	c.encodeItem(sp, et, startpc)
	c.ir.emit(encInstr{op: eListNext, iv: int64(et.S.Size()), to: loop})
	c.ir.emit(encInstr{op: ePop})
	jDone := c.ir.emit(encInstr{op: eGoto})
	c.ir.pin(jNil)
	c.ir.emit(encInstr{op: eWriteZero32})
	c.ir.pin(jEmpty)
	c.ir.pin(jDone)
}

func (c *encCompiler) encodeItem(sp int, vt *defs.Type, startpc int) {
	if vt.T != defs.T_pointer {
		c.encode(sp, vt, startpc)
		return
	}
	jNil := c.ir.emit(encInstr{op: eIfNil})
	c.ir.emit(encInstr{op: ePush})
	c.ir.emit(encInstr{op: eDeref})
	c.encode(sp, vt.V, startpc)
	c.ir.emit(encInstr{op: ePop})
	jEnd := c.ir.emit(encInstr{op: eGoto})
	c.ir.pin(jNil)
	c.ir.emit(encInstr{op: eSizeCheck, iv: 1})
	c.ir.emit(encInstr{op: eWriteByte, iv: 0})
	c.ir.pin(jEnd)
}

func encDirectScalarInfo(fv defs.Field) (wireSize int32, isEnum int32, ok bool) {
	if fv.Default.IsValid() && fv.Spec == defs.Optional {
		return 0, 0, false
	}
	switch fv.Type.T {
	case defs.T_bool, defs.T_i8:
		return 1, 0, true
	case defs.T_i16:
		return 2, 0, true
	case defs.T_i32:
		return 4, 0, true
	case defs.T_i64, defs.T_double:
		return 8, 0, true
	case defs.T_enum:
		return 4, 1, true
	}
	return 0, 0, false
}

func (c *encCompiler) encodeStruct(sp int, vt *defs.Type, startpc int) {
	fvs, err := defs.ResolveFields(vt.S)
	if err != nil {
		panic(err)
	}
	curOff := int64(0)
	for i := 0; i < len(fvs); {
		// Fuse runs of unconditional fixed-size scalar fields with a single eSizeCheck
		// and direct-offset eWriteFieldScalarAt (zero eSeek, fused header+value write).
		runEnd := i
		totalBytes := int64(0)
		for runEnd < len(fvs) {
			ws, _, ok := encDirectScalarInfo(fvs[runEnd])
			if !ok {
				break
			}
			totalBytes += 3 + int64(ws)
			runEnd++
		}
		if runEnd > i {
			c.ir.emit(encInstr{op: eSizeCheck, iv: totalBytes})
			for k := i; k < runEnd; k++ {
				fv := fvs[k]
				ws, isEnum, _ := encDirectScalarInfo(fv)
				aux := ws
				if isEnum == 1 {
					aux = 5
				}
				c.ir.emit(encInstr{
					op:  eWriteFieldScalarAt,
					uv:  int32(uint32(fv.Type.Tag()) | (uint32(fv.ID) << 8)),
					aux: aux,
					iv:  int64(fv.F) - curOff,
				})
			}
			i = runEnd
			continue
		}
		fv := fvs[i]
		if delta := int64(fv.F) - curOff; delta != 0 {
			c.ir.emit(encInstr{op: eSeek, iv: delta})
			curOff = int64(fv.F)
		}
		c.encodeField(sp+1, fv, startpc)
		i++
	}
	if curOff != 0 {
		c.ir.emit(encInstr{op: eSeek, iv: -curOff})
	}
	c.ir.emit(encInstr{op: eSizeCheck, iv: 1})
	c.ir.emit(encInstr{op: eWriteByte, iv: 0})
}

func (c *encCompiler) emitIfDefault(fv defs.Field) int {
	switch fv.Type.T {
	case defs.T_bool:
		v := int64(0)
		if fv.Default.Bool() {
			v = 1
		}
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 1, iv: v})
	case defs.T_i8:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 1, iv: fv.Default.Int() & 0xff})
	case defs.T_i16:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 2, iv: fv.Default.Int() & 0xffff})
	case defs.T_i32:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 4, iv: fv.Default.Int() & 0xffffffff})
	case defs.T_enum:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 8, iv: fv.Default.Int()})
	case defs.T_i64:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 8, iv: fv.Default.Int()})
	case defs.T_double:
		return c.ir.emit(encInstr{op: eIfEqImm, uv: 8, iv: int64(math.Float64bits(fv.Default.Float()))})
	case defs.T_string:
		return c.ir.emit(encInstr{op: eIfEqStr, str: fv.Default.String()})
	case defs.T_binary:
		return c.ir.emit(encInstr{op: eIfEqStr, str: string(fv.Default.Bytes())})
	default:
		panic("emitIfDefault: unsupported type")
	}
}

func (c *encCompiler) encodeField(sp int, fv defs.Field, startpc int) {
	emitHdr := func(extraCheck int64) {
		c.ir.emit(encInstr{op: eSizeCheck, iv: 3 + extraCheck})
		c.ir.emit(encInstr{op: eWriteHdr, uv: int32(fv.Type.Tag()), iv: int64(fv.ID)})
	}
	switch fv.Type.T {
	case defs.T_bool, defs.T_i8, defs.T_double, defs.T_i16, defs.T_i32, defs.T_i64, defs.T_string, defs.T_enum:
		if fv.Default.IsValid() && fv.Spec == defs.Optional {
			j := c.emitIfDefault(fv)
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
			c.ir.pin(j)
		} else {
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
		}
	case defs.T_binary:
		if fv.Spec == defs.Optional {
			jNil := c.ir.emit(encInstr{op: eIfNil})
			var jDef int
			if fv.Default.IsValid() {
				jDef = c.emitIfDefault(fv)
			}
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
			if fv.Default.IsValid() {
				c.ir.pin(jDef)
			}
			c.ir.pin(jNil)
		} else {
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
		}
	case defs.T_struct:
		emitHdr(0)
		c.encode(sp, fv.Type, startpc)
	case defs.T_map, defs.T_set, defs.T_list:
		if fv.Spec == defs.Optional {
			j := c.ir.emit(encInstr{op: eIfNil})
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
			c.ir.pin(j)
		} else {
			emitHdr(0)
			c.encode(sp, fv.Type, startpc)
		}
	case defs.T_pointer:
		if fv.Spec == defs.Optional {
			j := c.ir.emit(encInstr{op: eIfNil})
			emitHdr(0)
			c.ir.emit(encInstr{op: ePush})
			c.ir.emit(encInstr{op: eDeref})
			c.encode(sp, fv.Type.V, startpc)
			c.ir.emit(encInstr{op: ePop})
			c.ir.pin(j)
		} else {
			jNil := c.ir.emit(encInstr{op: eIfNil})
			emitHdr(0)
			c.ir.emit(encInstr{op: ePush})
			c.ir.emit(encInstr{op: eDeref})
			c.encode(sp, fv.Type.V, startpc)
			c.ir.emit(encInstr{op: ePop})
			jEnd := c.ir.emit(encInstr{op: eGoto})
			c.ir.pin(jNil)
			emitHdr(1)
			c.ir.emit(encInstr{op: eWriteByte, iv: 0})
			c.ir.pin(jEnd)
		}
	}
}

// optimizeEncIR fuses consecutive seeks and size checks within basic blocks.
func optimizeEncIR(ir *encIR) {
	n := len(ir.ins)
	targets := make([]bool, n+1)
	for _, in := range ir.ins {
		if in.isBranch() && in.to >= 0 && in.to <= n {
			targets[in.to] = true
		}
	}
	// Fuse consecutive eSeek and eSizeConst inside basic blocks (turning absorbed ops into eNop).
	for i := 0; i < n; i++ {
		switch ir.ins[i].op {
		case eSeek:
			total := ir.ins[i].iv
			j := i + 1
			for j < n && !targets[j] && (ir.ins[j].op == eSeek || ir.ins[j].op == eNop) {
				if ir.ins[j].op == eSeek {
					total += ir.ins[j].iv
					ir.ins[j].op = eNop
				}
				j++
			}
			if total == 0 {
				ir.ins[i].op = eNop
			} else {
				ir.ins[i].iv = total
			}
		case eSizeConst:
			total := ir.ins[i].iv
			j := i + 1
			for j < n && !targets[j] && (ir.ins[j].op == eSizeConst || ir.ins[j].op == eNop) {
				if ir.ins[j].op == eSizeConst {
					total += ir.ins[j].iv
					ir.ins[j].op = eNop
				}
				j++
			}
			ir.ins[i].iv = total
		}
	}
	// Hoist and coalesce eSizeCheck across consecutive fixed-byte writes within basic blocks.
	for i := 0; i < n; i++ {
		if ir.ins[i].op != eSizeCheck {
			continue
		}
		need := ir.ins[i].iv
		written := int64(0)
		j := i + 1
		for j < n && !targets[j] {
			switch ir.ins[j].op {
			case eNop, eSeek:
			case eWriteByte:
				written++
			case eWriteHdr:
				written += 3
			case eWriteZero32, eWriteEnum:
				written += 4
			case eWriteScalar:
				written += ir.ins[j].iv
			case eWriteFieldScalarAt:
				ws := int64(ir.ins[j].aux)
				if ws == 5 {
					ws = 4
				}
				written += 3 + ws
			case eSizeCheck:
				req := written + ir.ins[j].iv
				if req > math.MaxInt32 {
					goto doneBlock
				}
				if req > need {
					need = req
				}
				ir.ins[j].op = eNop
			default:
				goto doneBlock
			}
			j++
		}
	doneBlock:
		ir.ins[i].iv = need
		i = j - 1
	}
}

// analyzeFlatMeasure detects pure-linear measure regions (zero branches, stack ops, maps, or defers)
// so EncodedSize can compute the exact Thrift wire size directly in Go without vm.Enter.
func analyzeFlatMeasure(ir *encIR) {
	if len(ir.ins) < 3 || ir.ins[0].op != eIfHasBuf {
		return
	}
	encStart := ir.ins[0].to
	if encStart < 2 || encStart > len(ir.ins) {
		return
	}
	endGoto := ir.ins[encStart-1]
	if endGoto.op != eGoto || endGoto.to < 0 || endGoto.to >= len(ir.ins) || ir.ins[endGoto.to].op != eHalt {
		return
	}
	var off, base int64
	var terms []flatSizeTerm
	for _, in := range ir.ins[1 : encStart-1] {
		switch in.op {
		case eNop:
		case eSizeConst:
			base += in.iv
		case eSeek:
			off += in.iv
		case eSizeDyn:
			if off < 0 {
				return
			}
			terms = append(terms, flatSizeTerm{
				lenOff: uintptr(off + 8),
				mult:   int(in.iv),
			})
		default:
			return
		}
	}
	ir.flatMeasure = true
	ir.flatBase = int(base)
	ir.flatTerms = terms
}

// --- Decoder IR ---

type decOp uint8

const (
	dNop decOp = iota
	dGoto
	dHalt
	dScalar         // read Iv (1,2,4,8) bytes BE -> store at WP
	dEnum           // read 4B BE, sign-extend to int64 -> store at WP
	dScalarAt       // read Uv (1,2,4,8) bytes BE (Aux=isEnum) -> store at WP+Iv (no dSeek)
	dScalarPtr      // inline noscan slab alloc + read scalar/enum (Iv=wireSize, Aux=isEnum) + PtrWrite
	dStr            // read 4B len + copy into noscan slab + PtrWrite (Aux: 0=str, 1=bin, 2=str_nocopy, 3=bin_nocopy)
	dStrPtr         // inline noscan slab + StrSlab *string alloc + PtrWrite (zero VM-Exit)
	dPrimList       // read 5B header (Uv=wireTag) + slab alloc + native decode loop (Iv=wireElemSize, Aux=isEnum) + PtrWrite
	dSeek           // WP += Iv; ObjOff += Iv
	dPush           // push (WP, ObjIdx, ObjOff, Counter=0) onto DecFrame stack
	dPop            // pop (WP, ObjIdx, ObjOff) from DecFrame stack
	dDerefAlloc     // VM-Exit ExitDerefAlloc(descIdx=Iv)
	dAllocSlice     // check 5B header (Uv=wireTag), VM-Exit ExitAllocSlice(descIdx=Iv)
	dListIfZero     // if top.Counter == 0 -> goto To
	dListNext       // top.Counter--; if top.Counter > 0 { WP += Iv; ObjOff += Iv; goto To }
	dStructReadHdr  // read 1B tag into TAG; if 0 -> goto To; else read 2B BE fieldID into scratch
	dBatchCheck     // speculative bounds check: if IC+Iv > BLEN -> goto To
	dExpectHdr      // speculative 3B header check (Uv=tag, Iv=fieldID); on mismatch or <3B avail -> goto To
	dExpectScalarAt // batch-checked 3B header (Uv=tag|(id<<8)) + decode scalar (Aux=1,2,4,8 or 5=enum) to WP+Iv; mismatch -> goto To
	dExpectStop     // speculative 1B tSTOP (0x00) check; on non-zero -> goto To; on EOF -> lEOF
	dDenseSwitch    // compact jump table: base=Uv, targets=Sw (entry -1 => fallthrough to skip)
	dSparseSwitch   // binary search: Sw[:len/2]=sorted IDs, Sw[len/2:]=targets
	dCheckTag       // if TAG != Uv -> goto To
	dSkipField      // VM-Exit ExitSkipField
	dSkipStruct     // VM-Exit ExitSkipStruct
	dInitDefault    // VM-Exit ExitInitDefault(descIdx=Iv)
	dReqInlineInit  // top.Counter = uint64(Iv)
	dReqInlineMark  // top.Counter &= ^(1 << Iv)
	dReqInlineCheck // if top.Counter != 0 -> ExitError(ErrMissingRequired, descIdx=Uv, remBits=top.Counter)
	dReqWideInit    // ctx.ReqBits[Uv] = uint64(Iv)
	dReqWideMark    // ctx.ReqBits[Uv] &= ^(1 << Iv)
	dReqWideCheck   // if any ctx.ReqBits[0..Aux-1] != 0 -> ExitError(ErrMissingRequired, descIdx=Uv)
	dReqMultiInit   // VM-Exit ExitReqBitmapInit(descIdx=Iv)
	dReqMultiMark   // VM-Exit ExitReqBitmapMark(fieldID=Iv)
	dReqMultiCheck  // VM-Exit ExitReqBitmapChk(descIdx=Iv)
	dDecodeMap      // VM-Exit ExitDecodeMap(descIdx=Iv)
	dDecodeDefer    // VM-Exit ExitDecodeDefer(descIdx=Iv)
)

type decInstr struct {
	op  decOp
	uv  int32 // tag, base field ID, or descIdx
	aux int32 // sub-mode
	iv  int64 // immediate / size / offset / mask / descIdx
	to  int   // branch target PC
	sw  []int // switch table (dense targets, or sparse IDs + targets)
}

func (i decInstr) isBranch() bool {
	switch i.op {
	case dGoto, dListIfZero, dListNext, dStructReadHdr, dBatchCheck, dExpectHdr, dExpectScalarAt, dExpectStop, dDenseSwitch, dSparseSwitch, dCheckTag:
		return true
	}
	return false
}

type decIR struct {
	ins        []decInstr
	maps       []*mapDesc
	defers     []reflect.Type
	derefTypes []derefDesc // elem type T + fast kind for *T
	slices     []sliceAllocDesc
	initFns    []defs.DefaultInitializer // cached itab templates for structs with non-zero InitDefault()
	reqs       []reqDesc
	topInit    defs.DefaultInitializer // cached itab template for top-level InitDefault()
}

func (ir *decIR) emit(in decInstr) int {
	pc := len(ir.ins)
	ir.ins = append(ir.ins, in)
	return pc
}

func (ir *decIR) pin(pc int) {
	ir.ins[pc].to = len(ir.ins)
}

func (ir *decIR) addMap(vt *defs.Type, o opts.Options) int64 {
	for i, existing := range ir.maps {
		if existing.rt == vt.S && defsTypeEqual(existing.k, vt.K) && defsTypeEqual(existing.v, vt.V) {
			return int64(i)
		}
	}
	idx := len(ir.maps)
	ir.maps = append(ir.maps, newMapDesc(vt, o))
	return int64(idx)
}

func compileDecoderIR(vt reflect.Type, o opts.Options) (*decIR, map[reflect.Type]struct{}, error) {
	return compileDecoderIRWithPGO(vt, o, nil)
}

func compileDecoderIRWithPGO(vt reflect.Type, o opts.Options, hotOrder []uint16) (*decIR, map[reflect.Type]struct{}, error) {
	vtp, err := defs.ParseType(vt, "")
	if err != nil {
		return nil, nil, err
	}
	defer vtp.Free()

	c := &decCompiler{
		o:        o,
		ir:       &decIR{ins: make([]decInstr, 0, 64)},
		hotOrder: hotOrder,
	}
	c.active = c.activeBuf[:0]
	if err := c.build(vtp); err != nil {
		return nil, nil, err
	}
	optimizeDecIR(c.ir)
	return c.ir, c.defers, nil
}

type decCompiler struct {
	o         opts.Options
	activeBuf [8]reflect.Type
	active    []reflect.Type
	defers    map[reflect.Type]struct{}
	ir        *decIR
	hotOrder  []uint16
}

func (c *decCompiler) isActive(t reflect.Type) bool {
	for _, a := range c.active {
		if a == t {
			return true
		}
	}
	return false
}

func (c *decCompiler) addDefer(t reflect.Type) {
	if c.defers == nil {
		c.defers = make(map[reflect.Type]struct{}, 4)
	}
	c.defers[t] = struct{}{}
}

func (c *decCompiler) build(vtp *defs.Type) (err error) {
	defer func() {
		if r := recover(); r != nil {
			if e, ok := r.(error); ok {
				err = e
			} else {
				panic(r)
			}
		}
	}()
	c.compileOne(0, vtp, 0)
	c.ir.emit(decInstr{op: dHalt})
	return nil
}

func (c *decCompiler) compileOne(sp int, vt *defs.Type, fopts defs.Options) {
	if vt.T == defs.T_pointer {
		c.compilePtr(sp, vt, fopts)
		return
	}
	if vt.T == defs.T_struct {
		if c.isActive(vt.S) || !canInlineStruct(c.o, sp, len(c.ir.ins), vt.S) {
			c.addDefer(vt.S)
			idx := int64(len(c.ir.defers))
			c.ir.defers = append(c.ir.defers, vt.S)
			c.ir.emit(decInstr{op: dDecodeDefer, iv: idx})
			return
		}
		c.active = append(c.active, vt.S)
		c.compileStruct(sp, vt)
		c.active = c.active[:len(c.active)-1]
		return
	}
	switch vt.T {
	case defs.T_bool, defs.T_i8:
		c.ir.emit(decInstr{op: dScalar, iv: 1})
	case defs.T_i16:
		c.ir.emit(decInstr{op: dScalar, iv: 2})
	case defs.T_i32:
		c.ir.emit(decInstr{op: dScalar, iv: 4})
	case defs.T_i64, defs.T_double:
		c.ir.emit(decInstr{op: dScalar, iv: 8})
	case defs.T_enum:
		c.ir.emit(decInstr{op: dEnum})
	case defs.T_string:
		mode := int32(0)
		if fopts&defs.NoCopy != 0 {
			mode = 2
		}
		c.ir.emit(decInstr{op: dStr, aux: mode})
	case defs.T_binary:
		mode := int32(1)
		if fopts&defs.NoCopy != 0 {
			mode = 3
		}
		c.ir.emit(decInstr{op: dStr, aux: mode})
	case defs.T_map:
		c.ir.emit(decInstr{op: dDecodeMap, iv: c.ir.addMap(vt, c.o)})
	case defs.T_list, defs.T_set:
		c.compileList(sp, vt)
	default:
		panic("decode: unreachable type " + vt.String())
	}
}

func (c *decCompiler) compilePtr(sp int, vt *defs.Type, fopts defs.Options) {
	ev := vt.V
	// Fast path: optional scalar/enum pointers allocate inline from noscan slab (zero VM-Exit)!
	switch ev.T {
	case defs.T_bool, defs.T_i8:
		c.ir.emit(decInstr{op: dScalarPtr, iv: 1, aux: 0})
		return
	case defs.T_i16:
		c.ir.emit(decInstr{op: dScalarPtr, iv: 2, aux: 0})
		return
	case defs.T_i32:
		c.ir.emit(decInstr{op: dScalarPtr, iv: 4, aux: 0})
		return
	case defs.T_i64, defs.T_double:
		c.ir.emit(decInstr{op: dScalarPtr, iv: 8, aux: 0})
		return
	case defs.T_enum:
		c.ir.emit(decInstr{op: dScalarPtr, iv: 4, aux: 1})
		return
	case defs.T_string:
		if ev.S.Kind() == reflect.String && fopts&defs.NoCopy == 0 {
			c.ir.emit(decInstr{op: dStrPtr})
			return
		}
	}

	// Pointer to struct, string, binary, slice, map: allocate/reuse via VM-Exit.
	c.ir.emit(decInstr{op: dPush})
	idx := int64(len(c.ir.derefTypes))
	dd := derefDesc{rt: ev.S, rtKey: rtypeKey(ev.S), kind: derefGeneric}
	if ev.T == defs.T_string && ev.S.Kind() == reflect.String {
		dd.kind = derefString
	} else if ev.T == defs.T_binary && ev.S.Kind() == reflect.Slice && ev.S.Elem().Kind() == reflect.Uint8 {
		dd.kind = derefBinary
	}
	c.ir.derefTypes = append(c.ir.derefTypes, dd)
	c.ir.emit(decInstr{op: dDerefAlloc, iv: idx})
	c.compileOne(sp, ev, fopts)
	c.ir.emit(decInstr{op: dPop})
}

func (c *decCompiler) compileList(sp int, vt *defs.Type) {
	et := vt.V
	// Fast path: primitive slices allocate inline from noscan slab and decode in tight native loop!
	switch et.T {
	case defs.T_bool, defs.T_i8:
		c.ir.emit(decInstr{op: dPrimList, uv: int32(et.Tag()), iv: 1, aux: 0})
		return
	case defs.T_i16:
		c.ir.emit(decInstr{op: dPrimList, uv: int32(et.Tag()), iv: 2, aux: 0})
		return
	case defs.T_i32:
		c.ir.emit(decInstr{op: dPrimList, uv: int32(et.Tag()), iv: 4, aux: 0})
		return
	case defs.T_i64, defs.T_double:
		c.ir.emit(decInstr{op: dPrimList, uv: int32(et.Tag()), iv: 8, aux: 0})
		return
	case defs.T_enum:
		c.ir.emit(decInstr{op: dPrimList, uv: int32(et.Tag()), iv: 4, aux: 1})
		return
	}

	// Complex element slice: 1 VM-Exit allocates slice (and contiguous backing []Struct for []*Struct).
	desc := sliceAllocDesc{
		elemSize: et.S.Size(),
		elemKey:  rtypeKey(et.S),
		kind:     sliceAllocGeneric,
	}
	loopElem := et
	if et.T == defs.T_string && et.S.Kind() == reflect.String {
		desc.kind = sliceAllocString
	} else if et.T == defs.T_binary && et.S.Kind() == reflect.Slice && et.S.Elem().Kind() == reflect.Uint8 {
		desc.kind = sliceAllocBinary
	} else if et.T == defs.T_pointer && et.V.T == defs.T_struct {
		desc.kind = sliceAllocPtrStruct
		desc.backing = &smallArrCache{elem: et.V.S, slice: reflect.SliceOf(et.V.S)}
		desc.backingElemKey = rtypeKey(et.V.S)
		desc.elemSize = et.V.S.Size()
		loopElem = et.V // JIT decodes directly into contiguous backing []Struct without per-elem DerefAlloc!
	} else {
		desc.backing = &smallArrCache{elem: et.S, slice: vt.S}
	}

	idx := int64(len(c.ir.slices))
	c.ir.slices = append(c.ir.slices, desc)

	c.ir.emit(decInstr{op: dPush})
	aux := int32(0)
	if desc.kind == sliceAllocString {
		aux = 1
	}
	c.ir.emit(decInstr{op: dAllocSlice, uv: int32(et.Tag()), iv: idx, aux: aux})
	jZero := c.ir.emit(decInstr{op: dListIfZero})
	loop := len(c.ir.ins)
	c.compileOne(sp, loopElem, 0)
	c.ir.emit(decInstr{op: dListNext, iv: int64(desc.elemSize), to: loop})
	c.ir.pin(jZero)
	c.ir.emit(decInstr{op: dPop})
}

func (c *decCompiler) compileStruct(sp int, vt *defs.Type) {
	fvs, err := defs.ResolveFields(vt.S)
	if err != nil {
		panic(err)
	}
	if len(fvs) == 0 {
		c.ir.emit(decInstr{op: dSkipStruct})
		return
	}

	// Cache DefaultInitializer probe & itab template once per struct type (zero redundant reflection during Pretouch).
	info, err := probeInitDefault(vt.S)
	if err != nil {
		panic(err)
	}
	if info.tmpl != nil {
		if sp == 0 {
			// Run top-level InitDefault() directly in Go before vm.Enter (saves a VM-Exit!).
			c.ir.topInit = info.tmpl
		} else if info.isNonZero(vt.S) {
			// Freshly allocated nested structs are already zeroed; only call InitDefault if it sets non-zero values!
			idx := int64(len(c.ir.initFns))
			c.ir.initFns = append(c.ir.initFns, info.tmpl)
			c.ir.emit(decInstr{op: dInitDefault, iv: idx})
		}
	}

	var maxID int
	var reqIDs []uint16
	for _, fv := range fvs {
		if int(fv.ID) > maxID {
			maxID = int(fv.ID)
		}
		if fv.Spec == defs.Required {
			reqIDs = append(reqIDs, fv.ID)
		}
	}
	sort.Slice(reqIDs, func(i, j int) bool { return reqIDs[i] < reqIDs[j] })

	c.ir.emit(decInstr{op: dPush})

	// Dense single-word inline required bitmap (<=64 required fields) or
	// top-level multi-word inline required bitmap (65..256 required fields, zero VM-Exits!).
	inlineReq := len(reqIDs) > 0 && len(reqIDs) <= 64
	wideReq := sp == 0 && len(reqIDs) > 64 && len(reqIDs) <= 256
	wideWords := int32((len(reqIDs) + 63) / 64)
	var reqBitIdx map[uint16]int
	reqDescIdx := -1
	if len(reqIDs) > 0 {
		reqDescIdx = len(c.ir.reqs)
		c.ir.reqs = append(c.ir.reqs, reqDesc{
			structType: vt.S,
			reqIDs:     reqIDs,
		})
		if inlineReq {
			reqBitIdx = make(map[uint16]int, len(reqIDs))
			var mask uint64
			for k, id := range reqIDs {
				reqBitIdx[id] = k
				mask |= uint64(1) << k
			}
			c.ir.emit(decInstr{op: dReqInlineInit, iv: int64(mask)})
		} else if wideReq {
			reqBitIdx = make(map[uint16]int, len(reqIDs))
			var masks [4]uint64
			for k, id := range reqIDs {
				reqBitIdx[id] = k
				masks[k/64] |= uint64(1) << (k % 64)
			}
			for w := int32(0); w < wideWords; w++ {
				c.ir.emit(decInstr{op: dReqWideInit, uv: w, iv: int64(masks[w])})
			}
		} else {
			c.ir.emit(decInstr{op: dReqMultiInit, iv: int64(reqDescIdx)})
		}
	}

	emitReqMark := func(id uint16) {
		if inlineReq {
			c.ir.emit(decInstr{op: dReqInlineMark, iv: int64(reqBitIdx[id])})
		} else if wideReq {
			bit := reqBitIdx[id]
			c.ir.emit(decInstr{op: dReqWideMark, uv: int32(bit / 64), iv: int64(bit % 64)})
		} else {
			c.ir.emit(decInstr{op: dReqMultiMark, iv: int64(id)})
		}
	}
	emitReqCheck := func() {
		if len(reqIDs) == 0 {
			return
		}
		if inlineReq {
			c.ir.emit(decInstr{op: dReqInlineCheck, uv: int32(reqDescIdx)})
		} else if wideReq {
			c.ir.emit(decInstr{op: dReqWideCheck, uv: int32(reqDescIdx), aux: wideWords})
		} else {
			c.ir.emit(decInstr{op: dReqMultiCheck, iv: int64(reqDescIdx)})
		}
	}

	scalarInfo := func(t defs.Tag) (wireSize int32, isEnum int32, ok bool) {
		switch t {
		case defs.T_bool, defs.T_i8:
			return 1, 0, true
		case defs.T_i16:
			return 2, 0, true
		case defs.T_i32:
			return 4, 0, true
		case defs.T_i64, defs.T_double:
			return 8, 0, true
		case defs.T_enum:
			return 4, 1, true
		}
		return 0, 0, false
	}

	// Preserve density-aware field dispatch optimization (commit e9ed3d9).
	base := int(fvs[0].ID)
	if base <= 64 {
		base = 0
	}
	span := maxID - base + 1
	useSparse := span > 64 && span > 4*len(fvs)
	var cases []int
	if useSparse {
		cases = make([]int, 2*len(fvs))
	} else {
		cases = make([]int, span)
		for i := range cases {
			cases[i] = -1
		}
	}

	// Speculative zero-code-duplication in-order fallthrough:
	// - Tier-0: structs with <= 128 fields speculate ascending static ID order.
	// - Tier-1 (PGO): top-level structs with observed hotOrder speculate ONLY hot fields in wire order!
	var specIdxs []int
	if sp == 0 && len(c.hotOrder) > 0 {
		idToIdx := make(map[uint16]int, len(fvs))
		for i, fv := range fvs {
			idToIdx[fv.ID] = i
		}
		seen := make(map[uint16]bool, len(c.hotOrder))
		for _, id := range c.hotOrder {
			if seen[id] {
				continue
			}
			if idx, ok := idToIdx[id]; ok {
				seen[id] = true
				specIdxs = append(specIdxs, idx)
			}
		}
	} else if len(fvs) <= 128 {
		specIdxs = make([]int, len(fvs))
		for i := range fvs {
			specIdxs[i] = i
		}
	}

	if len(specIdxs) > 0 {
		var slowBranches []int
		bodyPCs := make([]int, len(fvs))
		for i := range bodyPCs {
			bodyPCs[i] = -1
		}
		inBatch := make([]bool, len(fvs))
		canBatchReq := inlineReq || wideReq || len(reqIDs) == 0

		for pos := 0; pos < len(specIdxs); {
			// Check for a consecutive run of >= 2 direct scalar/enum fields.
			if canBatchReq {
				runEnd := pos
				totalBytes := int64(0)
				for runEnd < len(specIdxs) {
					ws, _, ok := scalarInfo(fvs[specIdxs[runEnd]].Type.T)
					if !ok {
						break
					}
					totalBytes += 3 + int64(ws)
					runEnd++
				}
				if runEnd-pos >= 2 {
					slowBranches = append(slowBranches, c.ir.emit(decInstr{op: dBatchCheck, iv: totalBytes}))
					for k := pos; k < runEnd; k++ {
						fvIdx := specIdxs[k]
						fv := fvs[fvIdx]
						ws, isEnum, _ := scalarInfo(fv.Type.T)
						aux := ws
						if isEnum == 1 {
							aux = 5
						}
						slowBranches = append(slowBranches, c.ir.emit(decInstr{
							op:  dExpectScalarAt,
							uv:  int32(fv.Type.Tag()) | (int32(fv.ID) << 8),
							aux: aux,
							iv:  int64(fv.F),
						}))
						if fv.Spec == defs.Required {
							emitReqMark(fv.ID)
						}
						inBatch[fvIdx] = true
					}
					pos = runEnd
					continue
				}
			}

			fvIdx := specIdxs[pos]
			fv := fvs[fvIdx]
			slowBranches = append(slowBranches, c.ir.emit(decInstr{op: dExpectHdr, uv: int32(fv.Type.Tag()), iv: int64(fv.ID)}))
			bodyPCs[fvIdx] = len(c.ir.ins)
			if fv.Spec == defs.Required {
				emitReqMark(fv.ID)
			}
			if ws, isEnum, ok := scalarInfo(fv.Type.T); ok {
				c.ir.emit(decInstr{op: dScalarAt, uv: ws, aux: isEnum, iv: int64(fv.F)})
			} else {
				off := int64(fv.F)
				if off != 0 {
					c.ir.emit(decInstr{op: dSeek, iv: off})
				}
				c.compileOne(sp+1, fv.Type, fv.Opts)
				if off != 0 {
					c.ir.emit(decInstr{op: dSeek, iv: -off})
				}
			}
			pos++
		}
		slowBranches = append(slowBranches, c.ir.emit(decInstr{op: dExpectStop}))

		stopPC := len(c.ir.ins)
		emitReqCheck()
		c.ir.emit(decInstr{op: dPop})
		jEnd := c.ir.emit(decInstr{op: dGoto})

		// Out-of-line slow dispatch switch.
		slowPC := len(c.ir.ins)
		for _, epc := range slowBranches {
			c.ir.ins[epc].to = slowPC
		}
		c.ir.emit(decInstr{op: dStructReadHdr, to: stopPC})
		swOp := dDenseSwitch
		if useSparse {
			swOp = dSparseSwitch
		}
		c.ir.emit(decInstr{op: swOp, uv: int32(base), sw: cases})
		skipPC := c.ir.emit(decInstr{op: dSkipField})
		c.ir.emit(decInstr{op: dGoto, to: slowPC})

		// Tiny tag-check stubs jumping into shared field bodies (or inline decode for batched/cold fields).
		for idx, fv := range fvs {
			stubPC := len(c.ir.ins)
			if useSparse {
				cases[idx] = int(fv.ID)
				cases[len(fvs)+idx] = stubPC
			} else {
				cases[int(fv.ID)-base] = stubPC
			}
			c.ir.emit(decInstr{op: dCheckTag, uv: int32(fv.Type.Tag()), to: skipPC})
			if inBatch[idx] {
				if fv.Spec == defs.Required {
					emitReqMark(fv.ID)
				}
				ws, isEnum, _ := scalarInfo(fv.Type.T)
				c.ir.emit(decInstr{op: dScalarAt, uv: ws, aux: isEnum, iv: int64(fv.F)})
				c.ir.emit(decInstr{op: dGoto, to: slowPC})
			} else if bodyPCs[idx] >= 0 {
				c.ir.emit(decInstr{op: dGoto, to: bodyPCs[idx]})
			} else {
				// Cold field excluded from PGO hot chain: decode out-of-line and return to slowPC.
				if fv.Spec == defs.Required {
					emitReqMark(fv.ID)
				}
				if ws, isEnum, ok := scalarInfo(fv.Type.T); ok {
					c.ir.emit(decInstr{op: dScalarAt, uv: ws, aux: isEnum, iv: int64(fv.F)})
				} else {
					off := int64(fv.F)
					if off != 0 {
						c.ir.emit(decInstr{op: dSeek, iv: off})
					}
					c.compileOne(sp+1, fv.Type, fv.Opts)
					if off != 0 {
						c.ir.emit(decInstr{op: dSeek, iv: -off})
					}
				}
				c.ir.emit(decInstr{op: dGoto, to: slowPC})
			}
		}
		c.ir.pin(jEnd)
		return
	}

	loopPC := len(c.ir.ins)
	jStop := c.ir.emit(decInstr{op: dStructReadHdr})
	swOp := dDenseSwitch
	if useSparse {
		swOp = dSparseSwitch
	}
	swPC := c.ir.emit(decInstr{op: swOp, uv: int32(base), sw: cases})
	skipPC := c.ir.emit(decInstr{op: dSkipField})
	c.ir.emit(decInstr{op: dGoto, to: loopPC})

	for idx, fv := range fvs {
		casePC := len(c.ir.ins)
		if useSparse {
			cases[idx] = int(fv.ID)
			cases[len(fvs)+idx] = casePC
		} else {
			cases[int(fv.ID)-base] = casePC
		}
		c.ir.emit(decInstr{op: dCheckTag, uv: int32(fv.Type.Tag()), to: skipPC})
		if fv.Spec == defs.Required {
			emitReqMark(fv.ID)
		}
		if ws, isEnum, ok := scalarInfo(fv.Type.T); ok {
			c.ir.emit(decInstr{op: dScalarAt, uv: ws, aux: isEnum, iv: int64(fv.F)})
		} else {
			off := int64(fv.F)
			if off != 0 {
				c.ir.emit(decInstr{op: dSeek, iv: off})
			}
			c.compileOne(sp+1, fv.Type, fv.Opts)
			if off != 0 {
				c.ir.emit(decInstr{op: dSeek, iv: -off})
			}
		}
		c.ir.emit(decInstr{op: dGoto, to: loopPC})
	}
	_ = swPC

	c.ir.pin(jStop)
	emitReqCheck()
	c.ir.emit(decInstr{op: dPop})
}

func optimizeDecIR(ir *decIR) {
	// Eliminate zero seeks.
	for i := range ir.ins {
		if ir.ins[i].op == dSeek && ir.ins[i].iv == 0 {
			ir.ins[i].op = dNop
		}
	}
}
