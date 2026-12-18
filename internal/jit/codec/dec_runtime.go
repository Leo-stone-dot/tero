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
	emptyStrSlice  = make([]string, 0)
	emptyI64Slice  = make([]int64, 0)
	emptyI32Slice  = make([]int32, 0)
	emptyF64Slice  = make([]float64, 0)
	emptyBoolSlice = make([]bool, 0)
	emptyPtrSlice  = make([]unsafe.Pointer, 0)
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
	entryPC     uintptr
	vt          reflect.Type // element type T (caller passes *T)
	arenaType   reflect.Type // optional reflect.StructOf arena batching >=2 *SubStruct deref allocations
	maps        []*mapDesc
	defers      []reflect.Type
	deferProgs  []atomic.Pointer[decProg]
	derefTypes  []derefDesc
	slices      []sliceAllocDesc
	initFns     []defs.DefaultInitializer
	reqs        []reqDesc
	topInit     defs.DefaultInitializer
	opts        opts.Options
	reusePlan   atomic.Pointer[reusePlan]
	decSlabHint atomic.Uint32 // adaptive per-struct noscanSlab size hint
	pgoCalls         atomic.Uint32 // Tier-0 sample counter (0 = Tier-1 done or ineligible)
	pgoEligible      bool          // true for structs with >= 8 fields
	hasFastStrStrMap bool          // true if prog has any JIT-inlineable map[string]string
	usesStrSlab      bool          // true if JIT or deref/slice descriptors touch slab.strBuf
}

const (
	swissStrStrBundleSize = 312
	swissStrStrSlotsOff   = 56 // 48 (swissMapHdr) + 8 (ctrls)
	swissStrStrSlotStride = 32
	pendingSwissStrStrCap = 64
	pendingSwissStrStrSz  = 16
)

// pendingSwissStrStr records a JIT-decoded small map[string]string bundle
// awaiting Go-side hashing, deduplication, and write-barrier pointer store.
// Pure integers (zero Go pointers) so JIT can write directly without GC barriers.
type pendingSwissStrStr struct {
	objIdx    uint32 // 0
	fieldOff  uint32 // 4
	bundlePos uint32 // 8: byte offset into slab.swiss.ssBundles
	_         uint32 // 12
}

func hasFastStrStrMap(maps []*mapDesc) bool {
	if !swissMapDecFastReady {
		return false
	}
	for _, md := range maps {
		if md.fast == mapFastStrStr && md.swissOK {
			return true
		}
	}
	return false
}

func computeUsesStrSlab(ir *decIR) bool {
	for _, in := range ir.ins {
		if in.op == dStrPtr || (in.op == dAllocSlice && in.aux == 1) {
			return true
		}
	}
	for i := range ir.derefTypes {
		if ir.derefTypes[i].kind == derefString {
			return true
		}
	}
	for i := range ir.slices {
		if ir.slices[i].kind == sliceAllocString {
			return true
		}
	}
	return false
}

// buildDerefArena synthesizes a single GC-exact Go struct type via reflect.StructOf
// for compatible pointer-to-struct slots. An interior pointer keeps the
// entire arena alive, so bound the allocation by the smallest selected slot.
func buildDerefArena(derefs []derefDesc) reflect.Type {
	const (
		maxSlotSize        = 2048
		maxArenaTotal      = 4096
		maxArenaSlots      = 64
		maxArenaSizeFactor = 64
	)
	var totalStructBytes uintptr
	for i := range derefs {
		dd := &derefs[i]
		if dd.kind == derefGeneric && dd.rt.Kind() == reflect.Struct {
			totalStructBytes += dd.rt.Size()
			if totalStructBytes > maxArenaTotal {
				return nil
			}
		}
	}
	var idxs []int
	var total uintptr
	smallest := uintptr(maxSlotSize)
	for i := range derefs {
		if len(idxs) >= maxArenaSlots {
			break
		}
		dd := &derefs[i]
		if dd.kind != derefGeneric || dd.rt.Kind() != reflect.Struct {
			continue
		}
		sz := dd.rt.Size()
		if sz == 0 || sz > maxSlotSize || total+sz > maxArenaTotal {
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
	if at.Size() > maxArenaTotal || at.Size() > maxArenaSizeFactor*smallest {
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
		arenaType := buildDerefArena(ir.derefTypes)
		code, err := emitDecoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&DecTypeCount, 1)
		pgoElig := elemType.Kind() == reflect.Struct && elemType.NumField() >= 8
		return &decProg{
			entryPC:     pc,
			vt:          elemType,
			arenaType:   arenaType,
			maps:        ir.maps,
			defers:      ir.defers,
			deferProgs:  make([]atomic.Pointer[decProg], len(ir.defers)),
			derefTypes:  ir.derefTypes,
			slices:      ir.slices,
			initFns:     ir.initFns,
			reqs:        ir.reqs,
			topInit:     ir.topInit,
			opts:             o,
			pgoEligible:      pgoElig,
			hasFastStrStrMap: hasFastStrStrMap(ir.maps),
			usesStrSlab:      computeUsesStrSlab(ir),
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
		arenaType := buildDerefArena(ir.derefTypes)
		code, err := emitDecoderNative(ir)
		if err != nil {
			return nil, err
		}
		pc, err := mem.Load(code)
		if err != nil {
			return nil, err
		}
		atomic.AddUint64(&DecTypeCount, 1)
		pgoElig := elemType.Kind() == reflect.Struct && elemType.NumField() >= 8
		return &decProg{
			entryPC:     pc,
			vt:          elemType,
			arenaType:   arenaType,
			maps:        ir.maps,
			defers:      ir.defers,
			deferProgs:  make([]atomic.Pointer[decProg], len(ir.defers)),
			derefTypes:  ir.derefTypes,
			slices:      ir.slices,
			initFns:     ir.initFns,
			reqs:        ir.reqs,
			topInit:     ir.topInit,
			opts:             o,
			pgoEligible:      pgoElig,
			hasFastStrStrMap: hasFastStrStrMap(ir.maps),
			usesStrSlab:      computeUsesStrSlab(ir),
		}, nil
	})
	return defers, err
}

// --- Noscan Bump-Allocator Slab (100% standard Go, zero linkname) ---

const (
	defaultSlabSize   = 4096
	defaultStrSlabLen = 128
	defaultPtrSlabLen = 128
	inlineObjsCap     = 16
	maxPooledObjsCap  = 256
	maxCachedCtxDepth = 4
)

type noscanSlab struct {
	buf      []byte
	pos      int
	strBuf   []string
	strPos   int
	ptrBuf   []unsafe.Pointer
	ptrPos   int
	reusable bool
	mapSeed  uint64
	swiss    swissBundleSlab
}

func (s *noscanSlab) allocStrSlice(n int) []string {
	if n == 0 {
		return emptyStrSlice
	}
	if n <= defaultStrSlabLen/2 && s.strPos+n <= len(s.strBuf) {
		res := s.strBuf[s.strPos : s.strPos+n : s.strPos+n]
		s.strPos += n
		return res
	}
	return s.allocStrSliceSlow(n)
}

func (s *noscanSlab) allocStrSliceSlow(n int) []string {
	if n > defaultStrSlabLen/2 {
		return make([]string, n)
	}
	sz := defaultStrSlabLen
	if s.reusable && len(s.strBuf) > 0 {
		sz = len(s.strBuf) * 2
		if sz < n {
			sz = n
		}
		if sz > 1<<20 {
			sz = 1 << 20
		}
	}
	s.strBuf = make([]string, sz)
	s.strPos = n
	return s.strBuf[0:n:n]
}

func (s *noscanSlab) allocPtrSlice(n int) []unsafe.Pointer {
	if n == 0 {
		return emptyPtrSlice
	}
	if s.reusable || n > defaultPtrSlabLen/2 {
		return make([]unsafe.Pointer, n)
	}
	if s.ptrPos+n > len(s.ptrBuf) {
		s.ptrBuf = make([]unsafe.Pointer, defaultPtrSlabLen)
		s.ptrPos = 0
	}
	res := s.ptrBuf[s.ptrPos : s.ptrPos+n : s.ptrPos+n]
	s.ptrPos += n
	return res
}

func (s *noscanSlab) allocStrSlot() unsafe.Pointer {
	if s.strPos >= len(s.strBuf) {
		sz := defaultStrSlabLen
		if s.reusable && len(s.strBuf) > 0 {
			sz = len(s.strBuf) * 2
		}
		s.strBuf = make([]string, sz)
		s.strPos = 0
	}
	p := unsafe.Pointer(&s.strBuf[s.strPos])
	s.strPos++
	return p
}

type decCtxBuf struct {
	next       *decCtxBuf
	objs       []unsafe.Pointer
	inlineObjs [inlineObjsCap]unsafe.Pointer
	ctx        vm.DecodeCtx
	pendMaps   [pendingSwissStrStrCap]pendingSwissStrStr
}

func (b *decCtxBuf) init() {
	b.ctx.WritePtr = 0
	b.ctx.WriteCap = vm.InlineWriteCap
	b.ctx.StackPtr = 0
	b.ctx.StackCap = vm.DecInlineStackCap
}

func (b *decCtxBuf) getChild(depth int) *decCtxBuf {
	if depth < maxCachedCtxDepth {
		if b.next == nil {
			c := &decCtxBuf{}
			c.init()
			b.next = c
		}
		return b.next
	}
	c := &decCtxBuf{}
	c.init()
	return c
}

func (b *decCtxBuf) releaseObjs(objs []unsafe.Pointer) {
	clearSlice(objs)
	if cap(objs) <= maxPooledObjsCap {
		b.objs = objs[:0]
	} else {
		b.objs = nil
	}
}

//go:noinline
func (b *decCtxBuf) growObjs(objs []unsafe.Pointer, p unsafe.Pointer) []unsafe.Pointer {
	n := len(objs)
	if cap(objs) == inlineObjsCap {
		var dst []unsafe.Pointer
		if cap(b.objs) >= inlineObjsCap*2 {
			dst = b.objs[:n+1]
		} else {
			dst = make([]unsafe.Pointer, n+1, inlineObjsCap*2)
		}
		copy(dst, objs)
		dst[n] = p
		clearSlice(b.inlineObjs[:])
		return dst
	}
	newCap := cap(objs) * 2
	if newCap < inlineObjsCap*2 {
		newCap = inlineObjsCap * 2
	}
	dst := make([]unsafe.Pointer, n+1, newCap)
	copy(dst, objs)
	dst[n] = p
	clearSlice(objs)
	return dst
}

func (b *decCtxBuf) cleanup(objs []unsafe.Pointer, dynStack []vm.DecFrame) {
	b.inlineObjs[0] = nil
	if len(objs) == 2 && dynStack == nil {
		b.inlineObjs[1] = nil
		return
	}
	if len(objs) > 1 || dynStack != nil {
		b.cleanupSlow(objs, dynStack)
	}
}

//go:noinline
func (b *decCtxBuf) cleanupSlow(objs []unsafe.Pointer, dynStack []vm.DecFrame) {
	if cap(objs) > inlineObjsCap {
		b.releaseObjs(objs)
	} else if len(objs) > 1 {
		clearSlice(objs[1:])
	}
	if dynStack != nil {
		b.ctx.StackPtr = 0
		b.ctx.StackCap = vm.DecInlineStackCap
	}
}

func decStackSlice(ctx *vm.DecodeCtx, dynStack []vm.DecFrame) []vm.DecFrame {
	if dynStack != nil {
		return dynStack
	}
	return ctx.InlineStack[:]
}

type decState struct {
	slab   noscanSlab
	ctxBuf decCtxBuf
}

var decStatePool = sync.Pool{
	New: func() interface{} {
		s := &decState{
			slab: noscanSlab{buf: make([]byte, defaultSlabSize)},
		}
		s.ctxBuf.init()
		return s
	},
}

func (s *noscanSlab) ensure(need, align int) {
	if align < 1 {
		align = 1
	}
	aligned := (s.pos + align - 1) &^ (align - 1)
	if aligned+need <= len(s.buf) {
		s.pos = aligned
		return
	}
	sz := defaultSlabSize
	if s.reusable && len(s.buf) > 0 {
		sz = len(s.buf) * 2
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
	pos := s.pos
	if pos+n <= len(s.buf) {
		copy(s.buf[pos:pos+n], src)
		s.pos = pos + n
		return unsafe.String(&s.buf[pos], n)
	}
	return s.allocStringSlow(src)
}

func (s *noscanSlab) allocStringSlow(src []byte) string {
	n := len(src)
	if !s.reusable && n > defaultSlabSize/2 {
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
	pos := s.pos
	if pos+n <= len(s.buf) {
		dst := s.buf[pos : pos+n : pos+n]
		copy(dst, src)
		s.pos = pos + n
		return dst
	}
	return s.allocBytesSlow(src)
}

func (s *noscanSlab) allocBytesSlow(src []byte) []byte {
	n := len(src)
	if !s.reusable && n > defaultSlabSize/2 {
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

func (s *noscanSlab) allocF64Slice(n int) []float64 {
	if n == 0 {
		return emptyF64Slice
	}
	need := n * 8
	if !s.reusable && need > defaultSlabSize/2 {
		return make([]float64, n)
	}
	s.ensure(need, 8)
	ptr := (*float64)(unsafe.Pointer(&s.buf[s.pos]))
	s.pos += need
	return unsafe.Slice(ptr, n)
}

func (s *noscanSlab) allocBoolSlice(n int) []bool {
	if n == 0 {
		return emptyBoolSlice
	}
	if !s.reusable && n > defaultSlabSize/2 {
		return make([]bool, n)
	}
	s.ensure(n, 1)
	ptr := (*bool)(unsafe.Pointer(&s.buf[s.pos]))
	s.pos += n
	return unsafe.Slice(ptr, n)
}

func (s *noscanSlab) allocI64Slice(n int) []int64 {
	if n == 0 {
		return emptyI64Slice
	}
	need := n * 8
	if !s.reusable && need > defaultSlabSize/2 {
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
	if !s.reusable && need > defaultSlabSize/2 {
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

	st := decStatePool.Get().(*decState)
	n, err := runDecode(prog, buf, data, &st.slab, &st.ctxBuf, 0, nil)
	if err == nil && prog.pgoEligible && prog.pgoCalls.Load() < 64 {
		if c := prog.pgoCalls.Add(1); c == 64 {
			sample := append([]byte(nil), buf[:n]...)
			go maybePromoteDecoderPGO(prog, ptrKey, sample)
		}
	}
	decStatePool.Put(st)
	runtime.KeepAlive(val)
	runtime.KeepAlive(buf)
	return n, err
}

func sampleTopFieldOrder(buf []byte) []uint16 {
	var order []uint16
	pos := 0
	n := len(buf)
	for pos < n {
		ft := defs.Tag(buf[pos])
		pos++
		if ft == 0 {
			return order
		}
		if pos+2 > n {
			return nil
		}
		fid := binary.BigEndian.Uint16(buf[pos:])
		pos += 2
		order = append(order, fid)
		next, err := skipValue(buf, pos, ft)
		if err != nil {
			return nil
		}
		pos = next
	}
	return nil
}

func maybePromoteDecoderPGO(oldProg *decProg, ptrKey uintptr, frame []byte) {
	hotOrder := sampleTopFieldOrder(frame)
	if len(hotOrder) == 0 {
		return
	}
	fvs, err := defs.ResolveFields(oldProg.vt)
	if err != nil || len(fvs) == 0 {
		return
	}
	// Only recompile if observed wire order differs from static ID order or struct is sparse/wide (>128 fields).
	needsRecompile := len(fvs) > 128 || len(hotOrder) < len(fvs)
	if !needsRecompile && len(hotOrder) == len(fvs) {
		for i, id := range hotOrder {
			if fvs[i].ID != id {
				needsRecompile = true
				break
			}
		}
	}
	if !needsRecompile {
		return
	}
	ir, _, err := compileDecoderIRWithPGO(oldProg.vt, oldProg.opts, hotOrder)
	if err != nil {
		return
	}
	arenaType := buildDerefArena(ir.derefTypes)
	code, err := emitDecoderNative(ir)
	if err != nil {
		return
	}
	pc, err := mem.Load(code)
	if err != nil {
		return
	}
	tier1 := &decProg{
		entryPC:     pc,
		vt:          oldProg.vt,
		arenaType:   arenaType,
		maps:        ir.maps,
		defers:      ir.defers,
		deferProgs:  make([]atomic.Pointer[decProg], len(ir.defers)),
		derefTypes:  ir.derefTypes,
		slices:      ir.slices,
		initFns:     ir.initFns,
		reqs:        ir.reqs,
		topInit:     ir.topInit,
		opts:             oldProg.opts,
		pgoEligible:      false,
		hasFastStrStrMap: hasFastStrStrMap(ir.maps),
		usesStrSlab:      computeUsesStrSlab(ir),
	}
	tier1.decSlabHint.Store(oldProg.decSlabHint.Load())
	if rp := oldProg.reusePlan.Load(); rp != nil {
		tier1.reusePlan.Store(rp)
	}
	decCache.replace(rtypeKey(oldProg.vt), tier1)
	ptrDecCache.replace(ptrKey, tier1)
}

func resolveObjBase(objs []unsafe.Pointer, slab *noscanSlab, arenaBase unsafe.Pointer, idx uint32) unsafe.Pointer {
	switch idx {
	case vm.ObjStrSlab:
		return unsafe.Pointer(unsafe.SliceData(slab.strBuf))
	case vm.ObjArena:
		return arenaBase
	default:
		return objs[idx&^vm.ObjFreshBit]
	}
}

// commitPtrWrites applies all queued integer PtrWrites using standard Go pointer
// assignments so the Go compiler emits exact GC write barriers for every Go version.
func commitPtrWrites(ctx *vm.DecodeCtx, objs []unsafe.Pointer, slab *noscanSlab, slabBase, bufBase, arenaBase unsafe.Pointer) {
	n := int(ctx.WriteLen)
	if n == 0 {
		return
	}
	writes := ctx.InlineWrites[:n]
	var strBufBase unsafe.Pointer
	if len(slab.strBuf) > 0 {
		strBufBase = unsafe.Pointer(unsafe.SliceData(slab.strBuf))
	}
	for i := range writes {
		w := writes[i]
		var base unsafe.Pointer
		switch w.ObjIdx {
		case vm.ObjStrSlab:
			base = strBufBase
		case vm.ObjArena:
			base = arenaBase
		default:
			base = objs[w.ObjIdx&^vm.ObjFreshBit]
		}
		dst := (*unsafe.Pointer)(unsafe.Add(base, uintptr(w.FieldOff)))
		switch w.SrcFlag & 0xff {
		case vm.SrcSlab:
			*dst = unsafe.Add(slabBase, uintptr(w.SrcOff))
		case vm.SrcBuf:
			*dst = unsafe.Add(bufBase, uintptr(w.SrcOff))
		case vm.SrcNil:
			if *dst != nil {
				*dst = nil
			}
		case vm.SrcZeroSlice:
			*dst = zeroSliceBase
		case vm.SrcStrSlot:
			slot := &slab.strBuf[w.SrcFlag>>8]
			*(*unsafe.Pointer)(unsafe.Pointer(slot)) = unsafe.Add(slabBase, uintptr(w.SrcOff))
			*dst = unsafe.Pointer(slot)
		case vm.SrcStrSlotEmpty:
			slot := &slab.strBuf[w.SrcFlag>>8]
			*(*unsafe.Pointer)(unsafe.Pointer(slot)) = nil
			*dst = unsafe.Pointer(slot)
		case vm.SrcStrSlice:
			*dst = unsafe.Add(strBufBase, uintptr(w.SrcOff))
		case vm.SrcArena:
			*dst = unsafe.Add(arenaBase, uintptr(w.SrcOff))
		}
	}
	ctx.WriteLen = 0
}

func syncStrSlabCtx(ctx *vm.DecodeCtx, slab *noscanSlab) {
	if len(slab.strBuf) > 0 {
		ctx.StrSlabPtr = uintptr(unsafe.Pointer(unsafe.SliceData(slab.strBuf)))
		ctx.StrSlabPos = int64(slab.strPos) * 16
		ctx.StrSlabCap = int64(len(slab.strBuf)) * 16
	} else {
		ctx.StrSlabPtr = 0
		ctx.StrSlabPos = 0
		ctx.StrSlabCap = 0
	}
}

type multiReqState struct {
	descIdx int
	seen    map[uint16]bool
}

func runDecode(prog *decProg, buf []byte, root unsafe.Pointer, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (int, error) {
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

	cur.inlineObjs[0] = root
	objs := cur.inlineObjs[:1]

	slabBase := unsafe.Pointer(unsafe.SliceData(slab.buf))
	ctx.IC = 0
	ctx.WP = uintptr(root)
	ctx.ObjIdx = 0
	ctx.ObjOff = 0
	ctx.ST = 0
	ctx.SlabPtr = uintptr(slabBase)
	ctx.SlabPos = int64(slab.pos)
	ctx.SlabCap = int64(len(slab.buf))
	ctx.WriteLen = 0
	ctx.LoopBudget = vm.DefaultLoopBudget
	ctx.ArenaPtr = 0
	ctx.ArenaUsed = 0
	if prog.usesStrSlab {
		syncStrSlabCtx(ctx, slab)
	}
	if prog.hasFastStrStrMap {
		if stash == nil {
			syncMapSlabCtx(ctx, slab)
			ctx.PendMapPtr = uintptr(unsafe.Pointer(&cur.pendMaps[0]))
			ctx.PendMapPos = 0
			ctx.PendMapEnd = pendingSwissStrStrCap * pendingSwissStrStrSz
		} else {
			ctx.MapSlabPtr = 0
			ctx.MapSlabPos = 0
			ctx.MapSlabEnd = 0
			ctx.PendMapPtr = 0
			ctx.PendMapPos = 0
			ctx.PendMapEnd = 0
		}
	}

	var dynStack []vm.DecFrame
	var reqStack []multiReqState
	var arenaBase unsafe.Pointer

	pc := prog.entryPC
	for {
		exit := vm.Enter(pc, unsafe.Pointer(ctx))
		// Keep all direct-store target bases rooted on runDecode's stack across vm.Enter
		// so Go's hybrid write barrier is satisfied when JIT writes directly to nil slots.
		runtime.KeepAlive(buf)
		runtime.KeepAlive(slab)
		runtime.KeepAlive(arenaBase)
		runtime.KeepAlive(root)
		// Invariant I5: ALWAYS commit pending PtrWrites against the current slabBase/strBuf first!
		if ctx.WriteLen != 0 {
			commitPtrWrites(ctx, objs, slab, slabBase, bufBase, arenaBase)
		}
		slab.pos = int(ctx.SlabPos)
		if prog.usesStrSlab {
			slab.strPos = int(ctx.StrSlabPos >> 4)
		}
		if prog.hasFastStrStrMap && stash == nil {
			syncMapSlabPosFromCtx(ctx, slab)
			if ctx.PendMapPos != 0 {
				if exit != vm.ExitError {
					finalizePendingSwissStrStr(cur.pendMaps[:ctx.PendMapPos>>4], objs, slab, arenaBase)
				}
				ctx.PendMapPos = 0
			}
		}

		switch exit {
		case vm.ExitDone:
			ic := int(ctx.IC)
			cur.inlineObjs[0] = nil
			if len(objs) == 2 && dynStack == nil {
				cur.inlineObjs[1] = nil
			} else if len(objs) > 1 || dynStack != nil {
				cur.cleanupSlow(objs, dynStack)
			}
			return ic, nil

		case vm.ExitError:
			ic := int(ctx.IC)
			err := decodeErrFromCtx(prog, ctx)
			cur.cleanup(objs, dynStack)
			return ic, err

		case vm.ExitYield:
			ctx.LoopBudget = vm.DefaultLoopBudget
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitGrowStack:
			newCap := int(ctx.StackCap) * 2
			if newCap > defs.StackSize {
				if int(ctx.StackCap) >= defs.StackSize {
					ic := int(ctx.IC)
					cur.cleanup(objs, dynStack)
					return ic, fmt.Errorf("frugal: decoder stack overflow")
				}
				newCap = defs.StackSize
			}
			ns := make([]vm.DecFrame, newCap)
			copy(ns, decStackSlice(ctx, dynStack)[:ctx.ST])
			dynStack = ns
			ctx.StackPtr = uintptr(unsafe.Pointer(&dynStack[0]))
			ctx.StackCap = int64(len(dynStack))
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitFlushSlab:
			need := int(ctx.Arg0)
			align := int(ctx.Arg1)
			if need > 0 {
				slab.ensure(need, align)
				slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
				ctx.SlabPtr = uintptr(slabBase)
				ctx.SlabPos = int64(slab.pos)
				ctx.SlabCap = int64(len(slab.buf))
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitFlushStrSlab:
			sz := defaultStrSlabLen
			if slab.reusable && len(slab.strBuf) > 0 {
				sz = len(slab.strBuf) * 2
				if sz > 1<<20 {
					sz = 1 << 20
				}
			}
			slab.strBuf = make([]string, sz)
			slab.strPos = 0
			syncStrSlabCtx(ctx, slab)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitAllocLargeStr:
			n := int(ctx.Arg0)
			kind := ctx.Arg1 // 0=string, 1=[]byte, 2=*string
			src := buf[ctx.IC+4 : ctx.IC+4+int64(n)]
			dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff))
			if slab.reusable {
				slab.ensure(n, 1)
				slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
				p := unsafe.Add(slabBase, uintptr(slab.pos))
				copy(slab.buf[slab.pos:slab.pos+n], src)
				slab.pos += n
				ctx.SlabPtr = uintptr(slabBase)
				ctx.SlabPos = int64(slab.pos)
				ctx.SlabCap = int64(len(slab.buf))
				switch kind {
				case 0:
					*(*string)(dst) = unsafe.String((*byte)(p), n)
				case 1:
					*(*[]byte)(dst) = unsafe.Slice((*byte)(p), n)
				case 2:
					slot := (*string)(slab.allocStrSlot())
					*slot = unsafe.String((*byte)(p), n)
					*(*unsafe.Pointer)(dst) = unsafe.Pointer(slot)
					syncStrSlabCtx(ctx, slab)
				}
			} else {
				cp := make([]byte, n)
				copy(cp, src)
				switch kind {
				case 0:
					*(*string)(dst) = unsafe.String(unsafe.SliceData(cp), n)
				case 1:
					*(*[]byte)(dst) = cp
				case 2:
					slot := (*string)(slab.allocStrSlot())
					*slot = unsafe.String(unsafe.SliceData(cp), n)
					*(*unsafe.Pointer)(dst) = unsafe.Pointer(slot)
					syncStrSlabCtx(ctx, slab)
				}
			}
			ctx.IC += 4 + int64(n)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDerefAlloc:
			dd := &prog.derefTypes[ctx.Arg0]
			dst := (*unsafe.Pointer)(unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff)))
			p := *dst
			wasNil := p == nil
			fromArena := false
			if wasNil {
				switch dd.kind {
				case derefString:
					p = slab.allocStrSlot()
					syncStrSlabCtx(ctx, slab)
				case derefBinary:
					p = unsafe.Pointer(new([]byte))
				default:
					if stash != nil {
						p = stash.popStruct(dd.rtKey)
					}
					if p == nil {
						if dd.inArena {
							bit := uint64(1) << dd.arenaSlot
							if ctx.ArenaUsed&bit == 0 {
								if arenaBase == nil {
									arenaBase = reflect.New(prog.arenaType).UnsafePointer()
									ctx.ArenaPtr = uintptr(arenaBase)
								}
								ctx.ArenaUsed |= bit
								p = unsafe.Add(arenaBase, dd.arenaOff)
								fromArena = true
							} else {
								p = reflect.New(dd.rt).UnsafePointer()
							}
						} else {
							p = reflect.New(dd.rt).UnsafePointer()
						}
					}
				}
				*dst = p // Go compiler emits exact GC write barrier!
			}
			if fromArena {
				ctx.WP = uintptr(p)
				ctx.ObjIdx = vm.ObjArena
				ctx.ObjOff = uint32(dd.arenaOff)
			} else {
				idx := uint32(len(objs))
				if int(idx) < cap(objs) {
					objs = objs[:idx+1]
					objs[idx] = p
				} else {
					objs = cur.growObjs(objs, p)
				}
				ctx.WP = uintptr(p)
				if wasNil {
					idx |= vm.ObjFreshBit
				}
				ctx.ObjIdx = idx
				ctx.ObjOff = 0
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitAllocSlice:
			sd := &prog.slices[ctx.Arg0]
			cnt := int(ctx.Arg1)
			rem := len(buf) - int(ctx.IC)
			if cnt < 0 || cnt > rem {
				ic := int(ctx.IC)
				cur.cleanup(objs, dynStack)
				return ic, fmt.Errorf("frugal: declared list size %d exceeds remaining buffer %d", cnt, rem)
			}
			dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff))
			stk := decStackSlice(ctx, dynStack)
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
				decodedInGo := false
				fresh := false
				switch sd.kind {
				case sliceAllocString:
					var capN int
					if stash != nil {
						elemBase, capN = stash.popSlice(stringElemKey, cnt)
					}
					if elemBase == nil {
						fresh = true
						s := slab.allocStrSlice(cnt)
						elemBase = unsafe.Pointer(unsafe.SliceData(s))
						capN = cap(s)
						if cnt <= defaultStrSlabLen/2 {
							syncStrSlabCtx(ctx, slab)
						}
					}
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = capN
				case sliceAllocBinary:
					var capN int
					if stash != nil {
						elemBase, capN = stash.popSlice(bytesElemKey, cnt)
					}
					if elemBase == nil {
						fresh = true
						s := make([][]byte, cnt)
						elemBase = unsafe.Pointer(unsafe.SliceData(s))
						capN = cnt
					}
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = capN
				case sliceAllocPtrStruct:
					var reusedBacking unsafe.Pointer
					var reusedCap int
					if stash != nil {
						reusedBacking, reusedCap = stash.popBacking(sd.backingElemKey, cnt)
					}
					if reusedBacking == nil && stash != nil && stash.hasStruct(sd.backingElemKey) {
						elemProg, err := sd.resolveElemProg(prog.opts)
						if err != nil {
							ic := int(ctx.IC)
							cur.cleanup(objs, dynStack)
							return ic, err
						}
						ptrsData, ptrsCap := stash.popSlice(sd.elemKey, cnt)
						if ptrsData == nil {
							ptrs := make([]unsafe.Pointer, cnt)
							ptrsData = unsafe.Pointer(unsafe.SliceData(ptrs))
							ptrsCap = cnt
						}
						ptrsSlice := unsafe.Slice((*unsafe.Pointer)(ptrsData), cnt)
						var remBase unsafe.Pointer
						var remIdx int
						childCtx := cur.getChild(depth)
						for i := 0; i < cnt; i++ {
							ep := stash.popStruct(sd.backingElemKey)
							if ep == nil {
								if remBase == nil {
									remBase = sd.backing.alloc(cnt - i)
									remIdx = 0
								}
								ep = unsafe.Add(remBase, uintptr(remIdx)*sd.elemSize)
								remIdx++
							}
							consumed, err := runDecode(elemProg, buf[ctx.IC:], ep, slab, childCtx, depth+1, stash)
							if err != nil {
								ic := int(ctx.IC)
								cur.cleanup(objs, dynStack)
								return ic + consumed, err
							}
							ctx.IC += int64(consumed)
							ptrsSlice[i] = ep
						}
						sh := (*sliceHeader)(dst)
						sh.data = ptrsData
						sh.len = cnt
						sh.cap = ptrsCap
						slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
						ctx.SlabPtr = uintptr(slabBase)
						ctx.SlabPos = int64(slab.pos)
						ctx.SlabCap = int64(len(slab.buf))
						if prog.usesStrSlab {
							syncStrSlabCtx(ctx, slab)
						}
						top.Counter = 0
						decodedInGo = true
					} else {
						// Batch-allocate ONE contiguous backing array (or reuse contiguous stashed backing!)
						// plus native []unsafe.Pointer (GC-identical to []*SubStruct: 0 garbage SliceHeader).
						backingPtr := reusedBacking
						backingCap := reusedCap
						if backingPtr == nil {
							backingPtr = sd.backing.alloc(cnt)
							backingCap = cnt
						}
						if stash != nil && backingCap >= 2 {
							stash.recordActiveBacking(uintptr(backingPtr), backingCap)
						}
						var ptrsData unsafe.Pointer
						var ptrsCap int
						if stash != nil {
							ptrsData, ptrsCap = stash.popSlice(sd.elemKey, cnt)
						}
						if ptrsData == nil {
							ptrs := slab.allocPtrSlice(cnt)
							ptrsData = unsafe.Pointer(unsafe.SliceData(ptrs))
							ptrsCap = cap(ptrs)
						}
						ptrsSlice := unsafe.Slice((*unsafe.Pointer)(ptrsData), cnt)
						for i := 0; i < cnt; i++ {
							ptrsSlice[i] = unsafe.Add(backingPtr, uintptr(i)*sd.elemSize)
						}
						sh := (*sliceHeader)(dst)
						sh.data = ptrsData
						sh.len = cnt
						sh.cap = ptrsCap
						elemBase = backingPtr
						fresh = true
					}
				default:
					var capN int
					if stash != nil {
						elemBase, capN = stash.popSlice(sd.elemKey, cnt)
					}
					if elemBase == nil {
						fresh = true
						elemBase = sd.backing.alloc(cnt)
						capN = cnt
					}
					sh := (*sliceHeader)(dst)
					sh.data = elemBase
					sh.len = cnt
					sh.cap = capN
				}
				if !decodedInGo {
					idx := uint32(len(objs))
					if int(idx) < cap(objs) {
						objs = objs[:idx+1]
						objs[idx] = elemBase
					} else {
						objs = cur.growObjs(objs, elemBase)
					}
					ctx.WP = uintptr(elemBase)
					if fresh {
						idx |= vm.ObjFreshBit
					}
					ctx.ObjIdx = idx
					ctx.ObjOff = 0
					top.Counter = uint64(cnt)
				}
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDecodeMap:
			md := prog.maps[ctx.Arg0]
			dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff))
			raw, newIC, err := decodeMap(md, buf, int(ctx.IC), slab, cur, depth, stash)
			if err != nil {
				cur.cleanup(objs, dynStack)
				return newIC, err
			}
			*(*unsafe.Pointer)(dst) = raw
			ctx.IC = int64(newIC)
			// Sync slab in case decodeMap advanced/refilled it.
			if newBase := unsafe.Pointer(unsafe.SliceData(slab.buf)); newBase != slabBase {
				slabBase = newBase
				ctx.SlabPtr = uintptr(slabBase)
				ctx.SlabCap = int64(len(slab.buf))
			}
			ctx.SlabPos = int64(slab.pos)
			if prog.usesStrSlab && len(slab.strBuf) > 0 && (uintptr(unsafe.Pointer(unsafe.SliceData(slab.strBuf))) != ctx.StrSlabPtr || int64(slab.strPos)*16 != ctx.StrSlabPos) {
				syncStrSlabCtx(ctx, slab)
			}
			if prog.hasFastStrStrMap && stash == nil {
				syncMapSlabCtx(ctx, slab)
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitDecodeDefer:
			idx := ctx.Arg0
			child := prog.deferProgs[idx].Load()
			if child == nil {
				dt := prog.defers[idx]
				var err error
				child, err = resolveDecoder(rtypeKey(dt), dt, prog.opts)
				if err != nil {
					ic := int(ctx.IC)
					cur.cleanup(objs, dynStack)
					return ic, err
				}
				prog.deferProgs[idx].Store(child)
			}
			dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff))
			consumed, err := runDecode(child, buf[ctx.IC:], dst, slab, cur.getChild(depth), depth+1, stash)
			if err != nil {
				ic := int(ctx.IC)
				cur.cleanup(objs, dynStack)
				return ic + consumed, err
			}
			ctx.IC += int64(consumed)
			slabBase = unsafe.Pointer(unsafe.SliceData(slab.buf))
			ctx.SlabPtr = uintptr(slabBase)
			ctx.SlabPos = int64(slab.pos)
			ctx.SlabCap = int64(len(slab.buf))
			if prog.usesStrSlab {
				syncStrSlabCtx(ctx, slab)
			}
			if prog.hasFastStrStrMap && stash == nil {
				syncMapSlabCtx(ctx, slab)
			}
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitSkipField:
			newIC, err := skipValue(buf, int(ctx.IC), defs.Tag(ctx.Tag))
			if err != nil {
				cur.cleanup(objs, dynStack)
				return newIC, err
			}
			ctx.IC = int64(newIC)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitSkipStruct:
			newIC, err := skipValue(buf, int(ctx.IC), defs.T_struct)
			if err != nil {
				cur.cleanup(objs, dynStack)
				return newIC, err
			}
			ctx.IC = int64(newIC)
			pc = prog.entryPC + uintptr(ctx.ResumeOff)

		case vm.ExitInitDefault:
			dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, ctx.ObjIdx), uintptr(ctx.ObjOff))
			callInitDefault(prog.initFns[ctx.Arg0], dst)
			if ctx.ObjIdx != vm.ObjArena && ctx.ObjIdx != vm.ObjStrSlab {
				ctx.ObjIdx &^= vm.ObjFreshBit
			}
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
					cur.cleanup(objs, dynStack)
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
		bit := int(ctx.Arg2)*64 + bits.TrailingZeros64(remMask)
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

func reuseOrMakeMap[K comparable, V any](stash *reuseStash, rtKey uintptr, cnt int) map[K]V {
	if stash != nil {
		if raw := stash.popMap(rtKey); raw != nil {
			return *(*map[K]V)(unsafe.Pointer(&raw))
		}
	}
	return make(map[K]V, cnt)
}

func readStrSlice(buf []byte, pos int, slab *noscanSlab, stash *reuseStash) ([]string, int, error) {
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
	var s []string
	if stash != nil {
		if data, c := stash.popSlice(stringElemKey, cnt); data != nil {
			s = unsafe.Slice((*string)(data), c)[:cnt]
		}
	}
	if s == nil {
		s = slab.allocStrSlice(cnt)
	}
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

func readEnumSlice(buf []byte, pos int, slab *noscanSlab) ([]int64, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding enum list header")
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
		return emptyI64Slice, pos, nil
	}
	if cnt > (len(buf)-pos)/4 {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := slab.allocI64Slice(cnt)
	for i := 0; i < cnt; i++ {
		s[i] = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
	}
	return s, pos, nil
}

func readF64Slice(buf []byte, pos int, slab *noscanSlab) ([]float64, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding double list header")
	}
	et := defs.Tag(buf[pos])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative list length %d", cnt)
	}
	if et != defs.T_double {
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
		return emptyF64Slice, pos, nil
	}
	if cnt > (len(buf)-pos)/8 {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := slab.allocF64Slice(cnt)
	for i := 0; i < cnt; i++ {
		s[i] = math.Float64frombits(binary.BigEndian.Uint64(buf[pos:]))
		pos += 8
	}
	return s, pos, nil
}

func readBoolSlice(buf []byte, pos int, slab *noscanSlab) ([]bool, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding bool list header")
	}
	et := defs.Tag(buf[pos])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 {
		return nil, pos, fmt.Errorf("frugal: negative list length %d", cnt)
	}
	if et != defs.T_bool {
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
		return emptyBoolSlice, pos, nil
	}
	if cnt > len(buf)-pos {
		return nil, pos, fmt.Errorf("frugal: list length %d exceeds remaining wire bytes", cnt)
	}
	s := slab.allocBoolSlice(cnt)
	for i := 0; i < cnt; i++ {
		s[i] = buf[pos] != 0
		pos++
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

func readPtrStructSlice(md *mapDesc, vProg *decProg, buf []byte, pos int, slab *noscanSlab, child *decCtxBuf, depth int, stash *reuseStash) ([]unsafe.Pointer, int, error) {
	if pos+5 > len(buf) {
		return nil, pos, fmt.Errorf("frugal: unexpected EOF decoding struct list header")
	}
	et := defs.Tag(buf[pos])
	if et != defs.T_struct {
		return nil, pos, fmt.Errorf("frugal: type mismatch, %d expected, got %d", defs.T_struct, et)
	}
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
	pos += 5
	if cnt < 0 || cnt > len(buf)-pos {
		return nil, pos, fmt.Errorf("frugal: declared list size %d exceeds remaining buffer %d", cnt, len(buf)-pos)
	}
	if cnt == 0 {
		return emptyPtrSlice, pos, nil
	}
	var ptrs []unsafe.Pointer
	if stash != nil {
		if data, capN := stash.popSlice(md.vListElemKey, cnt); data != nil {
			ptrs = unsafe.Slice((*unsafe.Pointer)(data), capN)[:cnt]
		}
	}
	if ptrs == nil {
		ptrs = slab.allocPtrSlice(cnt)
	}
	var base unsafe.Pointer
	var idx int
	stride := md.v.V.V.S.Size()
	for i := 0; i < cnt; i++ {
		var ep unsafe.Pointer
		if stash != nil {
			ep = stash.popStruct(md.vStructKey)
		}
		if ep == nil {
			if base == nil {
				base = md.vBacking.alloc(cnt - i)
				idx = 0
			}
			ep = unsafe.Add(base, uintptr(idx)*stride)
			idx++
		}
		consumed, err := runDecode(vProg, buf[pos:], ep, slab, child, depth+1, stash)
		if err != nil {
			return nil, pos + consumed, err
		}
		pos += consumed
		ptrs[i] = ep
	}
	return ptrs, pos, nil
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
	} else if (t.T == defs.T_list || t.T == defs.T_set) && t.V != nil && t.V.T == defs.T_pointer && t.V.V != nil && t.V.V.T == defs.T_struct {
		st = t.V.V.S
	}
	p, err := resolveDecoder(rtypeKey(st), st, md.opts)
	if err != nil {
		return nil, err
	}
	slot.Store(p)
	return p, nil
}

func decodeMap(md *mapDesc, buf []byte, pos int, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, error) {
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
	if md.fast == mapFastStrStr {
		if cnt > (len(buf)-pos)>>3 {
			return nil, pos, fmt.Errorf("frugal: declared map size %d exceeds remaining buffer %d", cnt, len(buf)-pos)
		}
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrStrSmall(buf, pos, cnt, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, string](stash, md.rtKey, cnt)
		if cnt > 0 {
			bufLen := len(buf)
			slabBuf := slab.buf
			slabPos := slab.pos
			slabCap := len(slabBuf)
			for i := 0; i < cnt; i++ {
				if pos+4 > bufLen {
					slab.pos = slabPos
					return nil, pos, fmt.Errorf("frugal: unexpected EOF reading string length")
				}
				klen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if klen < 0 || pos+klen > bufLen {
					slab.pos = slabPos
					return nil, pos, fmt.Errorf("frugal: invalid string length %d", klen)
				}
				var k string
				if klen > 0 {
					if slabPos+klen <= slabCap {
						copy(slabBuf[slabPos:slabPos+klen], buf[pos:pos+klen])
						k = unsafe.String(&slabBuf[slabPos], klen)
						slabPos += klen
					} else {
						slab.pos = slabPos
						k = slab.allocStringSlow(buf[pos : pos+klen])
						slabBuf = slab.buf
						slabPos = slab.pos
						slabCap = len(slabBuf)
					}
					pos += klen
				}
				if pos+4 > bufLen {
					slab.pos = slabPos
					return nil, pos, fmt.Errorf("frugal: unexpected EOF reading string length")
				}
				vlen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if vlen < 0 || pos+vlen > bufLen {
					slab.pos = slabPos
					return nil, pos, fmt.Errorf("frugal: invalid string length %d", vlen)
				}
				var v string
				if vlen > 0 {
					if slabPos+vlen <= slabCap {
						copy(slabBuf[slabPos:slabPos+vlen], buf[pos:pos+vlen])
						v = unsafe.String(&slabBuf[slabPos], vlen)
						slabPos += vlen
					} else {
						slab.pos = slabPos
						v = slab.allocStringSlow(buf[pos : pos+vlen])
						slabBuf = slab.buf
						slabPos = slab.pos
						slabCap = len(slabBuf)
					}
					pos += vlen
				}
				m[k] = v
			}
			slab.pos = slabPos
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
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
	case mapFastStrI64:
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrI64Small(buf, pos, cnt, md.vIsEnum, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, int64](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrI32Small(buf, pos, cnt, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, int32](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[string, bool](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrF64Small(buf, pos, cnt, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, float64](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[string, []byte](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeI64StrSmall(buf, pos, cnt, md.kIsEnum, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[int64, string](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok := swissDecodeI64I64Small(buf, pos, cnt, md.kIsEnum, md.vIsEnum, slab, stash, md.rtKey); ok {
				return raw, p2, nil
			}
		}
		m := reuseOrMakeMap[int64, int64](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok := swissDecodeI64I32Small(buf, pos, cnt, md.kIsEnum, slab, stash, md.rtKey); ok {
				return raw, p2, nil
			}
		}
		m := reuseOrMakeMap[int64, int32](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[int64, int16](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[int32, string](stash, md.rtKey, cnt)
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
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok := swissDecodeI32I32Small(buf, pos, cnt, slab, stash, md.rtKey); ok {
				return raw, p2, nil
			}
		}
		m := reuseOrMakeMap[int32, int32](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v := int32(binary.BigEndian.Uint32(buf[pos+4:]))
			m[k] = v
			pos += 8
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32I64:
		m := reuseOrMakeMap[int32, int64](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[int16, string](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[int8, string](stash, md.rtKey, cnt)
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
		if md.swissOK && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrListStrSmall(buf, pos, cnt, slab, stash, md.rtKey); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, []string](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readStrSlice(buf, p2, slab, stash)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListStr:
		m := reuseOrMakeMap[int64, []string](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<string>>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readStrSlice(buf, pos+8, slab, stash)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32ListStr:
		m := reuseOrMakeMap[int32, []string](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:list<string>>")
			}
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v, p2, err := readStrSlice(buf, pos+4, slab, stash)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListI64:
		m := reuseOrMakeMap[string, []int64](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			var v []int64
			var p3 int
			if md.vElemIsEnum {
				v, p3, err = readEnumSlice(buf, p2, slab)
			} else {
				v, p3, err = readI64Slice(buf, p2, slab)
			}
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListI32:
		m := reuseOrMakeMap[string, []int32](stash, md.rtKey, cnt)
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
	case mapFastStrListF64:
		m := reuseOrMakeMap[string, []float64](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readF64Slice(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListBool:
		m := reuseOrMakeMap[string, []bool](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			v, p3, err := readBoolSlice(buf, p2, slab)
			if err != nil {
				return nil, p3, err
			}
			m[k] = v
			pos = p3
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListI64:
		m := reuseOrMakeMap[int64, []int64](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			var k int64
			if md.kIsEnum {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<enum:list<i64>>")
				}
				k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
			} else {
				if pos+8 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<i64>>")
				}
				k = int64(binary.BigEndian.Uint64(buf[pos:]))
				pos += 8
			}
			var v []int64
			var p2 int
			var err error
			if md.vElemIsEnum {
				v, p2, err = readEnumSlice(buf, pos, slab)
			} else {
				v, p2, err = readI64Slice(buf, pos, slab)
			}
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListI32:
		m := reuseOrMakeMap[int64, []int32](stash, md.rtKey, cnt)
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
	case mapFastI64ListF64:
		m := reuseOrMakeMap[int64, []float64](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			var k int64
			if md.kIsEnum {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<enum:list<double>>")
				}
				k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
			} else {
				if pos+8 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<double>>")
				}
				k = int64(binary.BigEndian.Uint64(buf[pos:]))
				pos += 8
			}
			v, p2, err := readF64Slice(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListBool:
		m := reuseOrMakeMap[int64, []bool](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			var k int64
			if md.kIsEnum {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<enum:list<bool>>")
				}
				k = int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
			} else {
				if pos+8 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<bool>>")
				}
				k = int64(binary.BigEndian.Uint64(buf[pos:]))
				pos += 8
			}
			v, p2, err := readBoolSlice(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			m[k] = v
			pos = p2
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Bool:
		m := reuseOrMakeMap[int64, bool](stash, md.rtKey, cnt)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				m[k] = buf[pos+4] != 0
				pos += 5
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			m[k] = buf[pos+8] != 0
			pos += 9
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64F64:
		if swissMapDecFastReady && cnt > 0 && cnt <= 8 {
			if raw, p2, ok := swissDecodeI64F64Small(buf, pos, cnt, md.kIsEnum, slab, stash, md.rtKey); ok {
				return raw, p2, nil
			}
		}
		m := reuseOrMakeMap[int64, float64](stash, md.rtKey, cnt)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+4:]))
				m[k] = v
				pos += 12
			}
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+8:]))
			m[k] = v
			pos += 16
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Bool:
		m := reuseOrMakeMap[int32, bool](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			m[k] = buf[pos+4] != 0
			pos += 5
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32F64:
		m := reuseOrMakeMap[int32, float64](stash, md.rtKey, cnt)
		for i := 0; i < cnt; i++ {
			k := int32(binary.BigEndian.Uint32(buf[pos:]))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+4:]))
			m[k] = v
			pos += 12
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64Bin:
		m := reuseOrMakeMap[int64, []byte](stash, md.rtKey, cnt)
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
		m := reuseOrMakeMap[int32, []byte](stash, md.rtKey, cnt)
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
		if md.swissOK && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeI64PtrSmall(md, buf, pos, cnt, slab, cur, depth, stash); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[int64, unsafe.Pointer](stash, md.rtKey, cnt)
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
			var vBase unsafe.Pointer
			var vIdx int
			vStride := md.v.V.S.Size()
			child := cur.getChild(depth)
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
				var ep unsafe.Pointer
				if stash != nil {
					ep = stash.popStruct(md.vStructKey)
				}
				if ep == nil {
					if vBase == nil {
						vBase = md.vBacking.alloc(cnt - i)
						vIdx = 0
					}
					ep = unsafe.Add(vBase, uintptr(vIdx)*vStride)
					vIdx++
				}
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, child, depth+1, stash)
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
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth, stash)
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
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth, stash)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI32Ptr:
		m := reuseOrMakeMap[int32, unsafe.Pointer](stash, md.rtKey, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.vBacking != nil {
			vProg, err := md.resolveDecProg(false)
			if err != nil {
				return nil, pos, err
			}
			var vBase unsafe.Pointer
			var vIdx int
			vStride := md.v.V.S.Size()
			for i := 0; i < cnt; i++ {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i32:*struct>")
				}
				k := int32(binary.BigEndian.Uint32(buf[pos:]))
				pos += 4
				var ep unsafe.Pointer
				if stash != nil {
					ep = stash.popStruct(md.vStructKey)
				}
				if ep == nil {
					if vBase == nil {
						vBase = md.vBacking.alloc(cnt - i)
						vIdx = 0
					}
					ep = unsafe.Add(vBase, uintptr(vIdx)*vStride)
					vIdx++
				}
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1, stash)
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
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth, stash)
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
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth, stash)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrPtr:
		if md.swissOK && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrPtrSmall(md, buf, pos, cnt, slab, cur, depth, stash); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, unsafe.Pointer](stash, md.rtKey, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		if md.vBacking != nil {
			vProg, err := md.resolveDecProg(false)
			if err != nil {
				return nil, pos, err
			}
			var vBase unsafe.Pointer
			var vIdx int
			vStride := md.v.V.S.Size()
			child := cur.getChild(depth)
			for i := 0; i < cnt; i++ {
				k, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return nil, p2, err
				}
				pos = p2
				var ep unsafe.Pointer
				if stash != nil {
					ep = stash.popStruct(md.vStructKey)
				}
				if ep == nil {
					if vBase == nil {
						vBase = md.vBacking.alloc(cnt - i)
						vIdx = 0
					}
					ep = unsafe.Add(vBase, uintptr(vIdx)*vStride)
					vIdx++
				}
				consumed, err := runDecode(vProg, buf[pos:], ep, slab, child, depth+1, stash)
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
				subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth, stash)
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
			vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth, stash)
			if err != nil {
				return nil, pos, err
			}
			m[k] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastI64ListPtr:
		if md.swissOK && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeI64ListPtrSmall(md, buf, pos, cnt, slab, cur, depth, stash); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[int64, []unsafe.Pointer](stash, md.rtKey, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		vProg, err := md.resolveDecProg(false)
		if err != nil {
			return nil, pos, err
		}
		child := cur.getChild(depth)
		if md.kIsEnum {
			for i := 0; i < cnt; i++ {
				if pos+4 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<enum:list<*struct>>")
				}
				k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				var list []unsafe.Pointer
				list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
				if err != nil {
					return nil, pos, err
				}
				m[k] = list
			}
		} else {
			for i := 0; i < cnt; i++ {
				if pos+8 > len(buf) {
					return nil, pos, fmt.Errorf("frugal: unexpected EOF in map<i64:list<*struct>>")
				}
				k := int64(binary.BigEndian.Uint64(buf[pos:]))
				pos += 8
				var list []unsafe.Pointer
				list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
				if err != nil {
					return nil, pos, err
				}
				m[k] = list
			}
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastStrListPtr:
		if md.swissOK && cnt > 0 && cnt <= 8 {
			if raw, p2, ok, err := swissDecodeStrListPtrSmall(md, buf, pos, cnt, slab, cur, depth, stash); ok || err != nil {
				return raw, p2, err
			}
		}
		m := reuseOrMakeMap[string, []unsafe.Pointer](stash, md.rtKey, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		vProg, err := md.resolveDecProg(false)
		if err != nil {
			return nil, pos, err
		}
		child := cur.getChild(depth)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				return nil, p2, err
			}
			pos = p2
			var list []unsafe.Pointer
			list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
			if err != nil {
				return nil, pos, err
			}
			m[k] = list
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	case mapFastPtrPtr:
		m := reuseOrMakeMap[unsafe.Pointer, unsafe.Pointer](stash, md.rtKey, cnt)
		if cnt == 0 {
			return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
		}
		var kProg, vProg *decProg
		var err error
		var kBase, vBase unsafe.Pointer
		var kIdx, vIdx int
		var kStride, vStride uintptr
		if md.kBacking != nil {
			if kProg, err = md.resolveDecProg(true); err != nil {
				return nil, pos, err
			}
			kStride = md.k.V.S.Size()
		}
		if md.vBacking != nil {
			if vProg, err = md.resolveDecProg(false); err != nil {
				return nil, pos, err
			}
			vStride = md.v.V.S.Size()
		}
		child := cur.getChild(depth)
		for i := 0; i < cnt; i++ {
			var kp unsafe.Pointer
			if md.kBacking != nil {
				if stash != nil {
					kp = stash.popStruct(md.kStructKey)
				}
				if kp == nil {
					if kBase == nil {
						kBase = md.kBacking.alloc(cnt - i)
						kIdx = 0
					}
					kp = unsafe.Add(kBase, uintptr(kIdx)*kStride)
					kIdx++
				}
				consumed, err := runDecode(kProg, buf[pos:], kp, slab, child, depth+1, stash)
				if err != nil {
					return nil, pos + consumed, err
				}
				pos += consumed
			} else {
				kp, pos, err = decodePtrElem(md.k, buf, pos, slab, md.opts, cur, depth, stash)
				if err != nil {
					return nil, pos, err
				}
			}

			var vp unsafe.Pointer
			if md.vBacking != nil {
				if stash != nil {
					vp = stash.popStruct(md.vStructKey)
				}
				if vp == nil {
					if vBase == nil {
						vBase = md.vBacking.alloc(cnt - i)
						vIdx = 0
					}
					vp = unsafe.Add(vBase, uintptr(vIdx)*vStride)
					vIdx++
				}
				consumed, err := runDecode(vProg, buf[pos:], vp, slab, child, depth+1, stash)
				if err != nil {
					return nil, pos + consumed, err
				}
				pos += consumed
			} else if md.v.T == defs.T_map {
				vp, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth, stash)
				if err != nil {
					return nil, pos, err
				}
			} else {
				vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth, stash)
				if err != nil {
					return nil, pos, err
				}
			}
			m[kp] = vp
		}
		return *(*unsafe.Pointer)(unsafe.Pointer(&m)), pos, nil
	}

	// General SwissMap-safe path using reflect.MakeMapWithSize + batch backing slices for pointer structs!
	var raw unsafe.Pointer
	if stash != nil {
		raw = stash.popMap(md.rtKey)
	}
	if cnt == 0 {
		if raw == nil {
			raw = reflect.MakeMapWithSize(md.rt, 0).UnsafePointer()
		}
		return raw, pos, nil
	}

	var kBase, vBase unsafe.Pointer
	var kIdx, vIdx int
	var kStride, vStride uintptr
	var kProg, vProg *decProg
	var err error
	kIsPtrStruct := md.kBacking != nil
	vIsPtrStruct := md.v.T == defs.T_pointer && md.vBacking != nil
	if kIsPtrStruct {
		if kProg, err = md.resolveDecProg(true); err != nil {
			return nil, pos, err
		}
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
		vStride = md.v.V.S.Size()
	} else if md.v.T == defs.T_struct {
		if vProg, err = md.resolveDecProg(false); err != nil {
			return nil, pos, err
		}
	}

	sc := md.getScratch()
	var mv reflect.Value
	if raw != nil {
		*(*unsafe.Pointer)(sc.mp) = raw
		mv = sc.mv
	} else {
		mv = reflect.MakeMapWithSize(md.rt, cnt)
		raw = mv.UnsafePointer()
	}

	for i := 0; i < cnt; i++ {
		if kIsPtrStruct {
			var ep unsafe.Pointer
			if stash != nil {
				ep = stash.popStruct(md.kStructKey)
			}
			if ep == nil {
				if kBase == nil {
					kBase = md.kBacking.alloc(cnt - i)
					kIdx = 0
				}
				ep = unsafe.Add(kBase, uintptr(kIdx)*kStride)
				kIdx++
			}
			consumed, err := runDecode(kProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1, stash)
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
			pos, err = decodeElem(md.k, md.kMapDesc, kProg, buf, pos, sc.kp, slab, md.opts, cur, depth, stash)
			if err != nil {
				md.putDecScratch(sc)
				return nil, pos, err
			}
		}

		if vIsPtrStruct {
			var ep unsafe.Pointer
			if stash != nil {
				ep = stash.popStruct(md.vStructKey)
			}
			if ep == nil {
				if vBase == nil {
					vBase = md.vBacking.alloc(cnt - i)
					vIdx = 0
				}
				ep = unsafe.Add(vBase, uintptr(vIdx)*vStride)
				vIdx++
			}
			consumed, err := runDecode(vProg, buf[pos:], ep, slab, cur.getChild(depth), depth+1, stash)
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
			pos, err = decodeElem(md.v, md.vMapDesc, vProg, buf, pos, sc.vp, slab, md.opts, cur, depth, stash)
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

func decodePtrElem(t *defs.Type, buf []byte, pos int, slab *noscanSlab, o opts.Options, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, error) {
	var ptr unsafe.Pointer
	if t.V.T == defs.T_string && t.V.S.Kind() == reflect.String {
		ptr = unsafe.Pointer(new(string))
	} else if t.V.T == defs.T_binary && t.V.S.Kind() == reflect.Slice && t.V.S.Elem().Kind() == reflect.Uint8 {
		ptr = unsafe.Pointer(new([]byte))
	} else {
		if stash != nil && t.V.T == defs.T_struct {
			ptr = stash.popStruct(rtypeKey(t.V.S))
		}
		if ptr == nil {
			ptr = reflect.New(t.V.S).UnsafePointer()
		}
	}
	newPos, err := decodeElem(t.V, nil, nil, buf, pos, ptr, slab, o, cur, depth, stash)
	return ptr, newPos, err
}

func decodeElem(t *defs.Type, subMap *mapDesc, cached *decProg, buf []byte, pos int, dst unsafe.Pointer, slab *noscanSlab, o opts.Options, cur *decCtxBuf, depth int, stash *reuseStash) (int, error) {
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
		raw, newPos, err := decodeMap(subMap, buf, pos, slab, cur, depth, stash)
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
			var data unsafe.Pointer
			var capN int
			if stash != nil {
				data, capN = stash.popSlice(stringElemKey, cnt)
			}
			var s []string
			if data != nil {
				s = unsafe.Slice((*string)(data), capN)[:cnt]
			} else {
				s = slab.allocStrSlice(cnt)
				data = unsafe.Pointer(unsafe.SliceData(s))
				capN = cap(s)
			}
			for i := 0; i < cnt; i++ {
				str, p2, err := readStr(buf, pos, slab)
				if err != nil {
					return p2, err
				}
				s[i] = str
				pos = p2
			}
			sh := (*sliceHeader)(dst)
			sh.data = data
			sh.len = cnt
			sh.cap = capN
			return pos, nil
		case t.V.T == defs.T_binary && t.V.S.Kind() == reflect.Slice && t.V.S.Elem().Kind() == reflect.Uint8:
			var data unsafe.Pointer
			var capN int
			if stash != nil {
				data, capN = stash.popSlice(bytesElemKey, cnt)
			}
			var s [][]byte
			if data != nil {
				s = unsafe.Slice((*[]byte)(data), capN)[:cnt]
			} else {
				s = make([][]byte, cnt)
				data = unsafe.Pointer(unsafe.SliceData(s))
				capN = cnt
			}
			for i := 0; i < cnt; i++ {
				b, p2, err := readBin(buf, pos, slab)
				if err != nil {
					return p2, err
				}
				s[i] = b
				pos = p2
			}
			sh := (*sliceHeader)(dst)
			sh.data = data
			sh.len = cnt
			sh.cap = capN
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
			subKey := rtypeKey(t.V.V.S)
			prog, err := resolveDecoder(subKey, t.V.V.S, o)
			if err != nil {
				return pos, err
			}
			var ptrsData unsafe.Pointer
			var ptrsCap int
			if stash != nil {
				ptrsData, ptrsCap = stash.popSlice(rtypeKey(t.V.S), cnt)
			}
			if ptrsData == nil {
				ptrs := slab.allocPtrSlice(cnt)
				ptrsData = unsafe.Pointer(unsafe.SliceData(ptrs))
				ptrsCap = cap(ptrs)
			}
			ptrsSlice := unsafe.Slice((*unsafe.Pointer)(ptrsData), cnt)
			var bBase unsafe.Pointer
			var bIdx int
			bStride := t.V.V.S.Size()
			for i := 0; i < cnt; i++ {
				var ep unsafe.Pointer
				if stash != nil {
					ep = stash.popStruct(subKey)
				}
				if ep == nil {
					if bBase == nil {
						rem := cnt - i
						if rem == 1 {
							bBase = reflect.New(t.V.V.S).UnsafePointer()
						} else {
							bBase = reflect.MakeSlice(reflect.SliceOf(t.V.V.S), rem, rem).UnsafePointer()
						}
						bIdx = 0
					}
					ep = unsafe.Add(bBase, uintptr(bIdx)*bStride)
					bIdx++
				}
				ptrsSlice[i] = ep
				consumed, err := runDecode(prog, buf[pos:], ep, slab, cur.getChild(depth), depth+1, stash)
				if err != nil {
					return pos + consumed, err
				}
				pos += consumed
			}
			sh := (*sliceHeader)(dst)
			sh.data = ptrsData
			sh.len = cnt
			sh.cap = ptrsCap
			return pos, nil
		}
		var base unsafe.Pointer
		var capN int
		if stash != nil {
			base, capN = stash.popSlice(rtypeKey(t.V.S), cnt)
		}
		if base == nil {
			sl := reflect.MakeSlice(t.S, cnt, cnt)
			base = sl.UnsafePointer()
			capN = cnt
		}
		sh := (*sliceHeader)(dst)
		sh.data = base
		sh.len = cnt
		sh.cap = capN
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
			pos, err = decodeElem(t.V, nil, elemProg, buf, pos, unsafe.Add(base, uintptr(i)*stride), slab, o, cur, depth, stash)
			if err != nil {
				return pos, err
			}
		}
		return pos, nil
	case defs.T_pointer:
		ptr, newPos, err := decodePtrElem(t, buf, pos, slab, o, cur, depth, stash)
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
		consumed, err := runDecode(prog, buf[pos:], dst, slab, cur.getChild(depth), depth+1, stash)
		return pos + consumed, err
	}
}
