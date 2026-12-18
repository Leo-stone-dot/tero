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
	"reflect"
	"runtime"
	"sync"
	"unsafe"

	"github.com/cloudwego/frugal/internal/opts"
)

const (
	maxStashMaps    = 256
	maxStashSlices  = 256
	maxStashStructs = 512
	maxHarvestDepth = 16
	seenTableSize   = 1024 // power of 2
	maxStashBuckets = 16
)

var (
	stringElemKey = rtypeKey(reflect.TypeOf(""))
	bytesElemKey  = rtypeKey(reflect.TypeOf(([]byte)(nil)))
)

type mapBucket struct {
	rt   uintptr
	raws []unsafe.Pointer
}

type sliceItem struct {
	data unsafe.Pointer
	end  uintptr
	cap  int
}

type sliceBucket struct {
	elemRT uintptr
	items  []sliceItem
}

type structBucket struct {
	rt   uintptr
	ptrs []unsafe.Pointer
}

type seenEntry struct {
	ptr uintptr
	gen uint32
}

type knownBacking struct {
	base uintptr
	cap  int
}

type reuseStash struct {
	maps          []mapBucket
	slices        []sliceBucket
	backings      []sliceBucket
	structs       []structBucket
	prevBackings  []knownBacking
	curBackings   []knownBacking
	totalMaps     int
	totalSlices   int
	totalBackings int
	totalStructs  int
	sliceBloom    uint64
	strBufStart   uintptr
	strBufEnd     uintptr
	gen           uint32
	mapIterBusy  bool
	tmpPtr       unsafe.Pointer
	mapIter      reflect.MapIter
	seen         [seenTableSize]seenEntry
}

func (s *reuseStash) nextGen() {
	s.gen++
	if s.gen == 0 {
		clearSlice(s.seen[:])
		s.gen = 1
	}
	s.prevBackings, s.curBackings = s.curBackings, s.prevBackings[:0]
}

func (s *reuseStash) knownBackingCap(addr uintptr) int {
	for i := range s.prevBackings {
		if s.prevBackings[i].base == addr {
			return s.prevBackings[i].cap
		}
	}
	return 0
}

func (s *reuseStash) recordActiveBacking(base uintptr, c int) {
	if len(s.curBackings) < maxStashSlices && c >= 2 {
		s.curBackings = append(s.curBackings, knownBacking{base: base, cap: c})
	}
}

func (s *reuseStash) markSeen(p unsafe.Pointer) bool {
	u := uintptr(p)
	h := (u >> 4) ^ (u >> 13)
	g := s.gen
	for probe := uintptr(0); probe < 8; probe++ {
		idx := (h + probe) & (seenTableSize - 1)
		e := &s.seen[idx]
		if e.gen != g {
			e.ptr = u
			e.gen = g
			return true
		}
		if e.ptr == u {
			return false
		}
	}
	return false
}

func (s *reuseStash) pushMap(rt uintptr, raw unsafe.Pointer) {
	if s.totalMaps >= maxStashMaps || raw == nil {
		return
	}
	for i := range s.maps {
		if s.maps[i].rt == rt {
			s.maps[i].raws = append(s.maps[i].raws, raw)
			s.totalMaps++
			return
		}
	}
	if len(s.maps) >= maxStashBuckets {
		return
	}
	s.maps = append(s.maps, mapBucket{rt: rt, raws: []unsafe.Pointer{raw}})
	s.totalMaps++
}

func (s *reuseStash) popMap(rt uintptr) unsafe.Pointer {
	if s.totalMaps == 0 {
		return nil
	}
	for i := range s.maps {
		if s.maps[i].rt == rt {
			raws := s.maps[i].raws
			n := len(raws)
			if n == 0 {
				return nil
			}
			raw := raws[n-1]
			raws[n-1] = nil
			s.maps[i].raws = raws[:n-1]
			s.totalMaps--
			return raw
		}
	}
	return nil
}

func sliceByteEnd(data unsafe.Pointer, c int, elemSize uintptr) (uintptr, bool) {
	if data == nil || c <= 0 || elemSize == 0 {
		return 0, false
	}
	start := uintptr(data)
	span := uintptr(c) * elemSize
	if span/elemSize != uintptr(c) || start+span < start {
		return 0, false
	}
	return start + span, true
}

func pageBloomMask(start, end uintptr) uint64 {
	p0 := start >> 12
	p1 := (end - 1) >> 12
	if p1-p0 >= 63 {
		return ^uint64(0)
	}
	var mask uint64
	for p := p0; p <= p1; p++ {
		mask |= 1 << (p & 63)
	}
	return mask
}

func (s *reuseStash) overlapsSlice(data unsafe.Pointer, c int, elemSize uintptr) bool {
	if s.totalSlices == 0 && s.totalBackings == 0 {
		return false
	}
	end, ok := sliceByteEnd(data, c, elemSize)
	if !ok {
		return true
	}
	start := uintptr(data)
	if s.sliceBloom&pageBloomMask(start, end) == 0 {
		return false
	}
	for i := range s.slices {
		items := s.slices[i].items
		for j := range items {
			it := items[j]
			if uintptr(it.data) < end && start < it.end {
				return true
			}
		}
	}
	for i := range s.backings {
		items := s.backings[i].items
		for j := range items {
			it := items[j]
			if uintptr(it.data) < end && start < it.end {
				return true
			}
		}
	}
	return false
}

func (s *reuseStash) pushSlice(elemRT uintptr, data unsafe.Pointer, c int, elemSize uintptr) {
	if s.totalSlices >= maxStashSlices || c <= 0 || data == nil {
		return
	}
	end, ok := sliceByteEnd(data, c, elemSize)
	if !ok {
		return
	}
	s.sliceBloom |= pageBloomMask(uintptr(data), end)
	for i := range s.slices {
		if s.slices[i].elemRT == elemRT {
			s.slices[i].items = append(s.slices[i].items, sliceItem{data: data, end: end, cap: c})
			s.totalSlices++
			return
		}
	}
	if len(s.slices) >= maxStashBuckets {
		return
	}
	s.slices = append(s.slices, sliceBucket{elemRT: elemRT, items: []sliceItem{{data: data, end: end, cap: c}}})
	s.totalSlices++
}

func (s *reuseStash) pushBacking(elemRT uintptr, data unsafe.Pointer, c int, elemSize uintptr) {
	if s.totalBackings >= maxStashSlices || c <= 0 || data == nil {
		return
	}
	end, ok := sliceByteEnd(data, c, elemSize)
	if !ok {
		return
	}
	s.sliceBloom |= pageBloomMask(uintptr(data), end)
	for i := range s.backings {
		if s.backings[i].elemRT == elemRT {
			s.backings[i].items = append(s.backings[i].items, sliceItem{data: data, end: end, cap: c})
			s.totalBackings++
			return
		}
	}
	if len(s.backings) >= maxStashBuckets {
		return
	}
	s.backings = append(s.backings, sliceBucket{elemRT: elemRT, items: []sliceItem{{data: data, end: end, cap: c}}})
	s.totalBackings++
}

func (s *reuseStash) popBacking(elemRT uintptr, minCap int) (unsafe.Pointer, int) {
	if s.totalBackings == 0 {
		return nil, 0
	}
	for i := range s.backings {
		if s.backings[i].elemRT == elemRT {
			items := s.backings[i].items
			for j := len(items) - 1; j >= 0; j-- {
				if items[j].cap >= minCap {
					it := items[j]
					last := len(items) - 1
					items[j] = items[last]
					items[last] = sliceItem{}
					s.backings[i].items = items[:last]
					s.totalBackings--
					return it.data, it.cap
				}
			}
			return nil, 0
		}
	}
	return nil, 0
}

func (s *reuseStash) popSlice(elemRT uintptr, minCap int) (unsafe.Pointer, int) {
	if s.totalSlices == 0 {
		return nil, 0
	}
	for i := range s.slices {
		if s.slices[i].elemRT == elemRT {
			items := s.slices[i].items
			for j := len(items) - 1; j >= 0; j-- {
				if items[j].cap >= minCap {
					it := items[j]
					last := len(items) - 1
					items[j] = items[last]
					items[last] = sliceItem{}
					s.slices[i].items = items[:last]
					s.totalSlices--
					return it.data, it.cap
				}
			}
			return nil, 0
		}
	}
	return nil, 0
}

func (s *reuseStash) pushStruct(rt uintptr, ptr unsafe.Pointer) {
	if s.totalStructs >= maxStashStructs || ptr == nil {
		return
	}
	for i := range s.structs {
		if s.structs[i].rt == rt {
			s.structs[i].ptrs = append(s.structs[i].ptrs, ptr)
			s.totalStructs++
			return
		}
	}
	if len(s.structs) >= maxStashBuckets {
		return
	}
	s.structs = append(s.structs, structBucket{rt: rt, ptrs: []unsafe.Pointer{ptr}})
	s.totalStructs++
}

func (s *reuseStash) popStruct(rt uintptr) unsafe.Pointer {
	if s.totalStructs == 0 {
		return nil
	}
	for i := range s.structs {
		if s.structs[i].rt == rt {
			ptrs := s.structs[i].ptrs
			n := len(ptrs)
			if n == 0 {
				return nil
			}
			p := ptrs[n-1]
			ptrs[n-1] = nil
			s.structs[i].ptrs = ptrs[:n-1]
			s.totalStructs--
			return p
		}
	}
	return nil
}

func (s *reuseStash) hasStruct(rt uintptr) bool {
	if s.totalStructs == 0 {
		return false
	}
	for i := range s.structs {
		if s.structs[i].rt == rt {
			return len(s.structs[i].ptrs) > 0
		}
	}
	return false
}

func (s *reuseStash) wipe() {
	if s.totalMaps > 0 {
		for i := range s.maps {
			raws := s.maps[i].raws
			if len(raws) > 0 {
				clearSlice(raws)
				s.maps[i].raws = raws[:0]
			}
		}
		s.totalMaps = 0
	}
	if s.totalSlices > 0 {
		for i := range s.slices {
			items := s.slices[i].items
			if len(items) > 0 {
				clearSlice(items)
				s.slices[i].items = items[:0]
			}
		}
		s.totalSlices = 0
	}
	if s.totalBackings > 0 {
		for i := range s.backings {
			items := s.backings[i].items
			if len(items) > 0 {
				clearSlice(items)
				s.backings[i].items = items[:0]
			}
		}
		s.totalBackings = 0
	}
	s.sliceBloom = 0
	if s.totalStructs > 0 {
		for i := range s.structs {
			ptrs := s.structs[i].ptrs
			if len(ptrs) > 0 {
				clearSlice(ptrs)
				s.structs[i].ptrs = ptrs[:0]
			}
		}
		s.totalStructs = 0
	}
	s.tmpPtr = nil
	s.mapIter.Reset(reflect.Value{})
}

func (s *reuseStash) reset() {
	s.wipe()
	s.maps = nil
	s.slices = nil
	s.backings = nil
	s.structs = nil
	s.prevBackings = nil
	s.curBackings = nil
}

// --- Lazy Reuse Plan Compilation ---

type reuseFieldKind uint8

const (
	reuseFieldMap reuseFieldKind = iota
	reuseFieldSlice
	reuseFieldPtrStruct
	reuseFieldInlineStruct
)

type reuseMapKind uint8

const (
	reuseMapGeneric reuseMapKind = iota
	reuseMapStrStr
	reuseMapStrI64
	reuseMapStrI32
	reuseMapStrBool
	reuseMapStrF64
	reuseMapStrBin
	reuseMapI64Str
	reuseMapI64I64
	reuseMapI64I32
	reuseMapI64I16
	reuseMapI64Bool
	reuseMapI64F64
	reuseMapI64Bin
	reuseMapI32Str
	reuseMapI32I32
	reuseMapI32I64
	reuseMapI32Bool
	reuseMapI32F64
	reuseMapI32Bin
	reuseMapI16Str
	reuseMapI8Str
	reuseMapStrListStr
	reuseMapI64ListStr
	reuseMapI32ListStr
	reuseMapStrListI64
	reuseMapStrListI32
	reuseMapStrListF64
	reuseMapStrListBool
	reuseMapI64ListI64
	reuseMapI64ListI32
	reuseMapI64ListF64
	reuseMapI64ListBool
	reuseMapI64Ptr
	reuseMapI32Ptr
	reuseMapStrPtr
	reuseMapI64ListPtr
	reuseMapStrListPtr
)

type reuseSliceKind uint8

const (
	reuseSliceGeneric reuseSliceKind = iota
	reuseSliceNoscan
	reuseSliceString
	reuseSliceBinary
	reuseSlicePtrStruct
	reuseSliceStruct
	reuseSliceMap
)

type reuseMapInfo struct {
	rt           reflect.Type
	rtKey        uintptr
	kind         reuseMapKind
	vListElemKey uintptr
	kPtrPlan     *reusePlan
	vPtrPlan     *reusePlan
	vListPtrPlan *reusePlan
	vMapInfo     *reuseMapInfo
}

type reuseField struct {
	offset    uintptr
	kind      reuseFieldKind
	ft        reflect.Type
	elemKey   uintptr
	elemSize  uintptr
	sliceKind reuseSliceKind
	mapInfo   *reuseMapInfo
	subPlan   *reusePlan
}

type zeroSpan struct {
	off  uintptr
	size uintptr
}

type reusePlan struct {
	vt            reflect.Type
	rtKey         uintptr
	size          uintptr
	hasContainers bool
	isNoscan      bool
	hasOpaquePtr  bool
	ptrOffs       []uintptr
	zeroSpans     []zeroSpan
	fields        []reuseField
}

func collectPtrOffsets(t reflect.Type, base uintptr, out *[]uintptr) bool {
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return true
	case reflect.Pointer, reflect.Map, reflect.UnsafePointer, reflect.String, reflect.Slice:
		*out = append(*out, base)
		return true
	case reflect.Array:
		if isNoscanType(t.Elem()) {
			return true
		}
		es := t.Elem().Size()
		for i := 0; i < t.Len(); i++ {
			if !collectPtrOffsets(t.Elem(), base+uintptr(i)*es, out) {
				return false
			}
		}
		return true
	case reflect.Struct:
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			if !collectPtrOffsets(f.Type, base+f.Offset, out) {
				return false
			}
		}
		return true
	default:
		// interface, chan, func: fall back to reflect SetZero
		return false
	}
}

func buildZeroPlan(plan *reusePlan) {
	if plan.isNoscan || plan.size == 0 {
		return
	}
	var ptrs []uintptr
	if !collectPtrOffsets(plan.vt, 0, &ptrs) {
		plan.hasOpaquePtr = true
		return
	}
	plan.ptrOffs = ptrs
	const ptrSize = unsafe.Sizeof(unsafe.Pointer(nil))
	var cur uintptr
	for _, p := range ptrs {
		if p > cur {
			plan.zeroSpans = append(plan.zeroSpans, zeroSpan{off: cur, size: p - cur})
		}
		cur = p + ptrSize
	}
	if cur < plan.size {
		plan.zeroSpans = append(plan.zeroSpans, zeroSpan{off: cur, size: plan.size - cur})
	}
}

var (
	reusePlanMu  sync.Mutex
	reusePlanMap = make(map[reflect.Type]*reusePlan)
)

func getReusePlan(prog *decProg) *reusePlan {
	if p := prog.reusePlan.Load(); p != nil {
		return p
	}
	reusePlanMu.Lock()
	plan := buildReusePlanLocked(prog.vt)
	reusePlanMu.Unlock()
	prog.reusePlan.Store(plan)
	return plan
}

func isNoscanType(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return true
	case reflect.Array:
		return isNoscanType(t.Elem())
	case reflect.Struct:
		for i := 0; i < t.NumField(); i++ {
			if !isNoscanType(t.Field(i).Type) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func isUnnamedPrimSliceElem(elem reflect.Type) bool {
	if elem.PkgPath() != "" {
		return false
	}
	switch elem.Kind() {
	case reflect.Uint8, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64, reflect.Float64, reflect.Bool:
		return true
	default:
		return false
	}
}

func buildReuseMapInfoLocked(ft reflect.Type) *reuseMapInfo {
	mi := &reuseMapInfo{
		rt:    ft,
		rtKey: rtypeKey(ft),
		kind:  classifyReuseMap(ft),
	}
	k := ft.Key()
	v := ft.Elem()
	if k.Kind() == reflect.Pointer && k.Elem().Kind() == reflect.Struct {
		mi.kPtrPlan = buildReusePlanLocked(k.Elem())
	}
	if v.Kind() == reflect.Pointer && v.Elem().Kind() == reflect.Struct {
		mi.vPtrPlan = buildReusePlanLocked(v.Elem())
	} else if v.Kind() == reflect.Slice && v.Elem().Kind() == reflect.Pointer && v.Elem().Elem().Kind() == reflect.Struct {
		mi.vListPtrPlan = buildReusePlanLocked(v.Elem().Elem())
		mi.vListElemKey = rtypeKey(v.Elem())
	} else if v.Kind() == reflect.Map {
		mi.vMapInfo = buildReuseMapInfoLocked(v)
	}
	return mi
}

func classifyReuseMap(ft reflect.Type) reuseMapKind {
	if ft.PkgPath() != "" {
		return reuseMapGeneric
	}
	k, v := ft.Key(), ft.Elem()
	kNamed := k.PkgPath() != ""
	vNamed := v.PkgPath() != ""
	kIsStr := !kNamed && k.Kind() == reflect.String
	kIsI64Pure := !kNamed && k.Kind() == reflect.Int64
	kIsI64 := k.Kind() == reflect.Int64 && k.Size() == 8 // includes named Thrift enums
	kIsI32 := !kNamed && k.Kind() == reflect.Int32

	vIsStr := !vNamed && v.Kind() == reflect.String
	vIsI64 := v.Kind() == reflect.Int64 && v.Size() == 8
	vIsI32 := !vNamed && v.Kind() == reflect.Int32
	vIsI16 := !vNamed && v.Kind() == reflect.Int16
	vIsBin := !vNamed && v.Kind() == reflect.Slice && v.Elem().Kind() == reflect.Uint8 && v.Elem().PkgPath() == ""
	vIsSlice := !vNamed && v.Kind() == reflect.Slice && v.Elem().PkgPath() == ""
	vIsListPtrStruct := !vNamed && v.Kind() == reflect.Slice && v.Elem().Kind() == reflect.Pointer && v.Elem().Elem().Kind() == reflect.Struct
	vIsPtrOrMap := (v.Kind() == reflect.Pointer || v.Kind() == reflect.Map) && v.Size() == 8

	switch {
	case kIsStr && vIsStr:
		return reuseMapStrStr
	case kIsStr && vIsI64:
		return reuseMapStrI64
	case kIsStr && vIsI32:
		return reuseMapStrI32
	case kIsStr && !vNamed && v.Kind() == reflect.Bool:
		return reuseMapStrBool
	case kIsStr && !vNamed && v.Kind() == reflect.Float64:
		return reuseMapStrF64
	case kIsStr && vIsBin:
		return reuseMapStrBin
	case kIsStr && vIsSlice && v.Elem().Kind() == reflect.String:
		return reuseMapStrListStr
	case kIsStr && vIsSlice && v.Elem().Kind() == reflect.Int64:
		return reuseMapStrListI64
	case kIsStr && vIsSlice && v.Elem().Kind() == reflect.Int32:
		return reuseMapStrListI32
	case kIsStr && vIsSlice && v.Elem().Kind() == reflect.Float64:
		return reuseMapStrListF64
	case kIsStr && vIsSlice && v.Elem().Kind() == reflect.Bool:
		return reuseMapStrListBool
	case kIsStr && !vNamed && v.Kind() == reflect.Slice && v.Elem().Kind() == reflect.Int64 && v.Elem().Size() == 8:
		return reuseMapStrListI64
	case kIsStr && vIsListPtrStruct:
		return reuseMapStrListPtr
	case kIsStr && vIsPtrOrMap:
		return reuseMapStrPtr
	case kIsI64 && vIsStr:
		return reuseMapI64Str
	case kIsI64 && vIsI64:
		return reuseMapI64I64
	case kIsI64 && vIsI32:
		return reuseMapI64I32
	case kIsI64 && vIsI16:
		return reuseMapI64I16
	case kIsI64 && vIsListPtrStruct:
		return reuseMapI64ListPtr
	case kIsI64 && vIsPtrOrMap:
		return reuseMapI64Ptr
	case kIsI64 && !vNamed && v.Kind() == reflect.Bool:
		return reuseMapI64Bool
	case kIsI64 && !vNamed && v.Kind() == reflect.Float64:
		return reuseMapI64F64
	case kIsI64Pure && vIsBin:
		return reuseMapI64Bin
	case kIsI64Pure && vIsSlice && v.Elem().Kind() == reflect.String:
		return reuseMapI64ListStr
	case kIsI64 && !vNamed && v.Kind() == reflect.Slice && v.Elem().Kind() == reflect.Int64 && v.Elem().Size() == 8:
		return reuseMapI64ListI64
	case kIsI64Pure && vIsSlice && v.Elem().Kind() == reflect.Int32:
		return reuseMapI64ListI32
	case kIsI64 && vIsSlice && v.Elem().Kind() == reflect.Float64:
		return reuseMapI64ListF64
	case kIsI64 && vIsSlice && v.Elem().Kind() == reflect.Bool:
		return reuseMapI64ListBool
	case kIsI32 && vIsStr:
		return reuseMapI32Str
	case kIsI32 && vIsI32:
		return reuseMapI32I32
	case kIsI32 && vIsI64:
		return reuseMapI32I64
	case kIsI32 && vIsPtrOrMap:
		return reuseMapI32Ptr
	case kIsI32 && !vNamed && v.Kind() == reflect.Bool:
		return reuseMapI32Bool
	case kIsI32 && !vNamed && v.Kind() == reflect.Float64:
		return reuseMapI32F64
	case kIsI32 && vIsBin:
		return reuseMapI32Bin
	case kIsI32 && vIsSlice && v.Elem().Kind() == reflect.String:
		return reuseMapI32ListStr
	case !kNamed && k.Kind() == reflect.Int16 && vIsStr:
		return reuseMapI16Str
	case !kNamed && k.Kind() == reflect.Int8 && vIsStr:
		return reuseMapI8Str
	default:
		return reuseMapGeneric
	}
}

func buildReusePlanLocked(vt reflect.Type) *reusePlan {
	if p, ok := reusePlanMap[vt]; ok {
		return p
	}
	plan := &reusePlan{
		vt:       vt,
		rtKey:    rtypeKey(vt),
		size:     vt.Size(),
		isNoscan: isNoscanType(vt),
	}
	buildZeroPlan(plan)
	// Register before recursing to handle cyclic/self-referential structs safely.
	reusePlanMap[vt] = plan

	if vt.Kind() != reflect.Struct {
		return plan
	}

	n := vt.NumField()
	for i := 0; i < n; i++ {
		f := vt.Field(i)
		if f.PkgPath != "" {
			continue // skip unexported fields
		}
		ft := f.Type
		switch ft.Kind() {
		case reflect.Map:
			mi := buildReuseMapInfoLocked(ft)
			plan.fields = append(plan.fields, reuseField{
				offset:  f.Offset,
				kind:    reuseFieldMap,
				ft:      ft,
				mapInfo: mi,
			})
		case reflect.Slice:
			elem := ft.Elem()
			if isUnnamedPrimSliceElem(elem) {
				continue // bump-allocated from noscanSlab; not popped from stash
			}
			rf := reuseField{
				offset:   f.Offset,
				kind:     reuseFieldSlice,
				ft:       ft,
				elemKey:  rtypeKey(elem),
				elemSize: elem.Size(),
			}
			switch {
			case elem.Kind() == reflect.String && elem.PkgPath() == "":
				rf.sliceKind = reuseSliceString
			case elem.Kind() == reflect.Slice && elem.Elem().Kind() == reflect.Uint8 && elem.PkgPath() == "" && elem.Elem().PkgPath() == "":
				rf.sliceKind = reuseSliceBinary
			case elem.Kind() == reflect.Pointer && elem.Elem().Kind() == reflect.Struct:
				rf.sliceKind = reuseSlicePtrStruct
				rf.subPlan = buildReusePlanLocked(elem.Elem())
			case elem.Kind() == reflect.Struct:
				rf.sliceKind = reuseSliceStruct
				rf.subPlan = buildReusePlanLocked(elem)
			case elem.Kind() == reflect.Map:
				rf.sliceKind = reuseSliceMap
				rf.mapInfo = buildReuseMapInfoLocked(elem)
			case isNoscanType(elem):
				rf.sliceKind = reuseSliceNoscan
			default:
				rf.sliceKind = reuseSliceGeneric
			}
			plan.fields = append(plan.fields, rf)
		case reflect.Pointer:
			if ft.Elem().Kind() == reflect.Struct {
				sub := buildReusePlanLocked(ft.Elem())
				plan.fields = append(plan.fields, reuseField{
					offset:  f.Offset,
					kind:    reuseFieldPtrStruct,
					ft:      ft.Elem(),
					subPlan: sub,
				})
			}
		case reflect.Struct:
			sub := buildReusePlanLocked(ft)
			if sub.hasContainers || len(sub.fields) > 0 {
				plan.fields = append(plan.fields, reuseField{
					offset:  f.Offset,
					kind:    reuseFieldInlineStruct,
					ft:      ft,
					subPlan: sub,
				})
			}
		}
	}
	plan.hasContainers = len(plan.fields) > 0
	return plan
}

// --- Phase 1: Harvest & Zero ---

func clearAndPushStrSlice(v []string, stash *reuseStash) {
	if stash.totalSlices >= maxStashSlices {
		return
	}
	c := cap(v)
	if c <= 0 {
		return
	}
	data := unsafe.Pointer(unsafe.SliceData(v))
	if data == nil {
		return
	}
	if u := uintptr(data); u >= stash.strBufStart && u < stash.strBufEnd {
		return
	}
	if !stash.markSeen(data) || stash.overlapsSlice(data, c, unsafe.Sizeof("")) {
		return
	}
	clearSlice(v)
	stash.pushSlice(stringElemKey, data, c, unsafe.Sizeof(""))
}

//go:noinline
func clearSimpleMap(kind reuseMapKind, raw unsafe.Pointer) {
	switch kind {
	case reuseMapStrStr:
		clearMap(*(*map[string]string)(unsafe.Pointer(&raw)))
	case reuseMapStrI64:
		clearMap(*(*map[string]int64)(unsafe.Pointer(&raw)))
	case reuseMapStrI32:
		clearMap(*(*map[string]int32)(unsafe.Pointer(&raw)))
	case reuseMapStrBool:
		clearMap(*(*map[string]bool)(unsafe.Pointer(&raw)))
	case reuseMapStrF64:
		clearMap(*(*map[string]float64)(unsafe.Pointer(&raw)))
	case reuseMapStrBin:
		clearMap(*(*map[string][]byte)(unsafe.Pointer(&raw)))
	case reuseMapI64Str:
		clearMap(*(*map[int64]string)(unsafe.Pointer(&raw)))
	case reuseMapI64I64:
		clearMap(*(*map[int64]int64)(unsafe.Pointer(&raw)))
	case reuseMapI64I32:
		clearMap(*(*map[int64]int32)(unsafe.Pointer(&raw)))
	case reuseMapI64I16:
		clearMap(*(*map[int64]int16)(unsafe.Pointer(&raw)))
	case reuseMapI64Bool:
		clearMap(*(*map[int64]bool)(unsafe.Pointer(&raw)))
	case reuseMapI64F64:
		clearMap(*(*map[int64]float64)(unsafe.Pointer(&raw)))
	case reuseMapI64Bin:
		clearMap(*(*map[int64][]byte)(unsafe.Pointer(&raw)))
	case reuseMapI32Str:
		clearMap(*(*map[int32]string)(unsafe.Pointer(&raw)))
	case reuseMapI32I32:
		clearMap(*(*map[int32]int32)(unsafe.Pointer(&raw)))
	case reuseMapI32I64:
		clearMap(*(*map[int32]int64)(unsafe.Pointer(&raw)))
	case reuseMapI32Bool:
		clearMap(*(*map[int32]bool)(unsafe.Pointer(&raw)))
	case reuseMapI32F64:
		clearMap(*(*map[int32]float64)(unsafe.Pointer(&raw)))
	case reuseMapI32Bin:
		clearMap(*(*map[int32][]byte)(unsafe.Pointer(&raw)))
	case reuseMapI16Str:
		clearMap(*(*map[int16]string)(unsafe.Pointer(&raw)))
	case reuseMapI8Str:
		clearMap(*(*map[int8]string)(unsafe.Pointer(&raw)))
	case reuseMapStrListI64:
		clearMap(*(*map[string][]int64)(unsafe.Pointer(&raw)))
	case reuseMapStrListI32:
		clearMap(*(*map[string][]int32)(unsafe.Pointer(&raw)))
	case reuseMapStrListF64:
		clearMap(*(*map[string][]float64)(unsafe.Pointer(&raw)))
	case reuseMapStrListBool:
		clearMap(*(*map[string][]bool)(unsafe.Pointer(&raw)))
	case reuseMapI64ListI64:
		clearMap(*(*map[int64][]int64)(unsafe.Pointer(&raw)))
	case reuseMapI64ListI32:
		clearMap(*(*map[int64][]int32)(unsafe.Pointer(&raw)))
	case reuseMapI64ListF64:
		clearMap(*(*map[int64][]float64)(unsafe.Pointer(&raw)))
	case reuseMapI64ListBool:
		clearMap(*(*map[int64][]bool)(unsafe.Pointer(&raw)))
	}
}

func harvestMap(mi *reuseMapInfo, raw unsafe.Pointer, stash *reuseStash, depth int) {
	if raw == nil || !stash.markSeen(raw) {
		return
	}
	keepMap := stash.totalMaps < maxStashMaps
	switch mi.kind {
	case reuseMapStrListStr:
		m := *(*map[string][]string)(unsafe.Pointer(&raw))
		if stash.totalSlices < maxStashSlices {
			for _, v := range m {
				clearAndPushStrSlice(v, stash)
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapI64ListStr:
		m := *(*map[int64][]string)(unsafe.Pointer(&raw))
		if stash.totalSlices < maxStashSlices {
			for _, v := range m {
				clearAndPushStrSlice(v, stash)
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapI32ListStr:
		m := *(*map[int32][]string)(unsafe.Pointer(&raw))
		if stash.totalSlices < maxStashSlices {
			for _, v := range m {
				clearAndPushStrSlice(v, stash)
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapI64Ptr:
		m := *(*map[int64]unsafe.Pointer)(unsafe.Pointer(&raw))
		if mi.vPtrPlan != nil && (mi.vPtrPlan.hasContainers || (len(m) <= 8 && stash.totalStructs < maxStashStructs)) {
			for _, vp := range m {
				if vp != nil {
					harvestPtrStruct(mi.vPtrPlan, vp, stash, depth+1)
				}
			}
		} else if mi.vMapInfo != nil && depth < maxHarvestDepth {
			for _, vp := range m {
				if vp != nil {
					harvestMap(mi.vMapInfo, vp, stash, depth+1)
				}
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapI32Ptr:
		m := *(*map[int32]unsafe.Pointer)(unsafe.Pointer(&raw))
		if mi.vPtrPlan != nil && (mi.vPtrPlan.hasContainers || (len(m) <= 8 && stash.totalStructs < maxStashStructs)) {
			for _, vp := range m {
				if vp != nil {
					harvestPtrStruct(mi.vPtrPlan, vp, stash, depth+1)
				}
			}
		} else if mi.vMapInfo != nil && depth < maxHarvestDepth {
			for _, vp := range m {
				if vp != nil {
					harvestMap(mi.vMapInfo, vp, stash, depth+1)
				}
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapI64ListPtr:
		m := *(*map[int64][]unsafe.Pointer)(unsafe.Pointer(&raw))
		if mi.vListPtrPlan != nil {
			for _, s := range m {
				if len(s) > 0 {
					for _, vp := range s {
						if vp != nil {
							harvestPtrStruct(mi.vListPtrPlan, vp, stash, depth+1)
						}
					}
				}
				if c := cap(s); c > 0 && stash.totalSlices < maxStashSlices {
					data := unsafe.Pointer(unsafe.SliceData(s))
					if data != nil && stash.markSeen(data) && !stash.overlapsSlice(data, c, unsafe.Sizeof(unsafe.Pointer(nil))) {
						clearSlice(s)
						stash.pushSlice(mi.vListElemKey, data, c, unsafe.Sizeof(unsafe.Pointer(nil)))
					}
				}
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapStrListPtr:
		m := *(*map[string][]unsafe.Pointer)(unsafe.Pointer(&raw))
		if mi.vListPtrPlan != nil {
			for _, s := range m {
				if len(s) > 0 {
					for _, vp := range s {
						if vp != nil {
							harvestPtrStruct(mi.vListPtrPlan, vp, stash, depth+1)
						}
					}
				}
				if c := cap(s); c > 0 && stash.totalSlices < maxStashSlices {
					data := unsafe.Pointer(unsafe.SliceData(s))
					if data != nil && stash.markSeen(data) && !stash.overlapsSlice(data, c, unsafe.Sizeof(unsafe.Pointer(nil))) {
						clearSlice(s)
						stash.pushSlice(mi.vListElemKey, data, c, unsafe.Sizeof(unsafe.Pointer(nil)))
					}
				}
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapStrPtr:
		m := *(*map[string]unsafe.Pointer)(unsafe.Pointer(&raw))
		if mi.vPtrPlan != nil && (mi.vPtrPlan.hasContainers || (len(m) <= 8 && stash.totalStructs < maxStashStructs)) {
			for _, vp := range m {
				if vp != nil {
					harvestPtrStruct(mi.vPtrPlan, vp, stash, depth+1)
				}
			}
		} else if mi.vMapInfo != nil && depth < maxHarvestDepth {
			for _, vp := range m {
				if vp != nil {
					harvestMap(mi.vMapInfo, vp, stash, depth+1)
				}
			}
		}
		if keepMap {
			clearMap(m)
		}
	case reuseMapGeneric:
		var mv reflect.Value
		if !stash.mapIterBusy {
			stash.tmpPtr = raw
			mv = reflect.NewAt(mi.rt, unsafe.Pointer(&stash.tmpPtr)).Elem()
		} else {
			tmp := raw
			mv = reflect.NewAt(mi.rt, unsafe.Pointer(&tmp)).Elem()
		}
		mlen := mv.Len()
		harvestK := mi.kPtrPlan != nil && (mi.kPtrPlan.hasContainers || (mlen <= 8 && stash.totalStructs < maxStashStructs))
		harvestV := mi.vPtrPlan != nil && (mi.vPtrPlan.hasContainers || (mlen <= 8 && stash.totalStructs < maxStashStructs))
		harvestVL := mi.vListPtrPlan != nil && depth < maxHarvestDepth
		harvestVM := mi.vMapInfo != nil && depth < maxHarvestDepth
		if harvestK || harvestV || harvestVL || harvestVM {
			var iter *reflect.MapIter
			useOwned := !stash.mapIterBusy
			if useOwned {
				stash.mapIterBusy = true
				stash.mapIter.Reset(mv)
				iter = &stash.mapIter
			} else {
				iter = mv.MapRange()
			}
			for iter.Next() {
				if harvestK {
					if kp := iter.Key().UnsafePointer(); kp != nil {
						harvestPtrStruct(mi.kPtrPlan, kp, stash, depth+1)
					}
				}
				if harvestV {
					if vp := iter.Value().UnsafePointer(); vp != nil {
						harvestPtrStruct(mi.vPtrPlan, vp, stash, depth+1)
					}
				} else if harvestVL {
					sv := iter.Value()
					for j, n := 0, sv.Len(); j < n; j++ {
						if vp := sv.Index(j).UnsafePointer(); vp != nil {
							harvestPtrStruct(mi.vListPtrPlan, vp, stash, depth+1)
						}
					}
				} else if harvestVM {
					if vp := iter.Value().UnsafePointer(); vp != nil {
						harvestMap(mi.vMapInfo, vp, stash, depth+1)
					}
				}
			}
			if useOwned {
				stash.mapIter.Reset(reflect.Value{})
				stash.mapIterBusy = false
				stash.tmpPtr = raw
			}
		}
		if keepMap {
			keepMap = clearReflectMap(mv)
		}
		if !stash.mapIterBusy {
			stash.tmpPtr = nil
		}
	default:
		if !keepMap {
			return
		}
		clearSimpleMap(mi.kind, raw)
	}
	if keepMap {
		stash.pushMap(mi.rtKey, raw)
	}
}

func zeroStruct(plan *reusePlan, ptr unsafe.Pointer) {
	if plan.isNoscan {
		if plan.size > 0 {
			clearSlice(unsafe.Slice((*byte)(ptr), plan.size))
		}
		return
	}
	if !plan.hasOpaquePtr {
		for _, off := range plan.ptrOffs {
			p := (*unsafe.Pointer)(unsafe.Add(ptr, off))
			if *p != nil {
				*p = nil
			}
		}
		for _, sp := range plan.zeroSpans {
			if sp.size == 8 {
				*(*uint64)(unsafe.Add(ptr, sp.off)) = 0
			} else {
				clearSlice(unsafe.Slice((*byte)(unsafe.Add(ptr, sp.off)), sp.size))
			}
		}
		return
	}
	reflect.NewAt(plan.vt, ptr).Elem().SetZero()
}

func harvestPtrStruct(plan *reusePlan, ptr unsafe.Pointer, stash *reuseStash, depth int) {
	if ptr == nil || !stash.markSeen(ptr) {
		return
	}
	if depth < maxHarvestDepth && plan.hasContainers {
		harvestFields(plan, ptr, stash, depth)
	}
	if stash.totalStructs < maxStashStructs {
		zeroStruct(plan, ptr)
		stash.pushStruct(plan.rtKey, ptr)
	}
}

func harvestFields(plan *reusePlan, base unsafe.Pointer, stash *reuseStash, depth int) {
	for i := range plan.fields {
		f := &plan.fields[i]
		fieldPtr := unsafe.Add(base, f.offset)
		switch f.kind {
		case reuseFieldMap:
			raw := *(*unsafe.Pointer)(fieldPtr)
			if raw != nil {
				harvestMap(f.mapInfo, raw, stash, depth)
			}
		case reuseFieldSlice:
			hdr := (*sliceHeader)(fieldPtr)
			if hdr.cap <= 0 || hdr.data == nil {
				continue
			}
			if f.sliceKind == reuseSliceString {
				if u := uintptr(hdr.data); u >= stash.strBufStart && u < stash.strBufEnd {
					continue
				}
			}
			if !stash.markSeen(hdr.data) {
				continue
			}
			keepSlice := stash.totalSlices < maxStashSlices && !stash.overlapsSlice(hdr.data, hdr.cap, f.elemSize)
			switch f.sliceKind {
			case reuseSliceNoscan:
				// Noscan elements contain 0 GC pointers and ExitAllocSlice overwrites [0:cnt].
			case reuseSliceString:
				if !keepSlice {
					continue
				}
				if hdr.len > 0 {
					clearSlice(unsafe.Slice((*string)(hdr.data), hdr.len))
				}
			case reuseSliceBinary:
				if !keepSlice {
					continue
				}
				if hdr.len > 0 {
					clearSlice(unsafe.Slice((*[]byte)(hdr.data), hdr.len))
				}
			case reuseSlicePtrStruct:
				if hdr.len > 0 {
					s := unsafe.Slice((*unsafe.Pointer)(hdr.data), hdr.len)
					sub := f.subPlan
					elemSz := sub.size
					// Fast path: ONLY preserve as a contiguous backing array if s[0] is a
					// verified contiguous backing handed out by this ReusableDecoder in the
					// previous call (prevents mistaking adjacent individual new(T) objects
					// in the same Go heap span for a single contiguous array!).
					knownCap := 0
					if len(s) >= 2 && s[0] != nil && elemSz > 0 && stash.totalBackings < maxStashSlices {
						knownCap = stash.knownBackingCap(uintptr(s[0]))
					}
					contiguous := knownCap >= len(s)
					if contiguous {
						baseAddr := uintptr(s[0])
						for j := 1; j < len(s); j++ {
							if uintptr(s[j]) != baseAddr+uintptr(j)*elemSz {
								contiguous = false
								break
							}
						}
					}
					if contiguous && !stash.overlapsSlice(s[0], knownCap, elemSz) {
						allUnseen := true
						seenCount := 0
						for j := 0; j < len(s); j++ {
							if !stash.markSeen(s[j]) {
								allUnseen = false
								break
							}
							seenCount++
						}
						if allUnseen {
							if depth < maxHarvestDepth && sub.hasContainers {
								for _, p := range s {
									harvestFields(sub, p, stash, depth+1)
								}
							}
							for _, p := range s {
								zeroStruct(sub, p)
							}
							stash.pushBacking(sub.rtKey, s[0], len(s), elemSz)
						} else {
							// Partial overlap/alias: harvest already-marked elements individually,
							// then continue with remaining elements via harvestPtrStruct.
							for j := 0; j < seenCount; j++ {
								if depth < maxHarvestDepth && sub.hasContainers {
									harvestFields(sub, s[j], stash, depth+1)
								}
								if stash.totalStructs < maxStashStructs {
									zeroStruct(sub, s[j])
									stash.pushStruct(sub.rtKey, s[j])
								}
							}
							for j := seenCount; j < len(s); j++ {
								if s[j] != nil {
									harvestPtrStruct(sub, s[j], stash, depth+1)
								}
							}
						}
					} else if sub.hasContainers || stash.totalStructs < maxStashStructs {
						for _, p := range s {
							if p != nil {
								harvestPtrStruct(sub, p, stash, depth+1)
							}
						}
					}
					if keepSlice {
						clearSlice(s)
					}
				}
			case reuseSliceStruct:
				sv := reflect.NewAt(f.ft, fieldPtr).Elem().Slice(0, hdr.cap)
				if keepSlice {
					for j := 0; j < hdr.cap; j++ {
						ev := sv.Index(j)
						if j < hdr.len && depth < maxHarvestDepth && f.subPlan.hasContainers {
							harvestFields(f.subPlan, unsafe.Pointer(ev.UnsafeAddr()), stash, depth+1)
						}
						ev.SetZero()
					}
				} else if depth < maxHarvestDepth && f.subPlan.hasContainers {
					for j := 0; j < hdr.len; j++ {
						harvestFields(f.subPlan, unsafe.Pointer(sv.Index(j).UnsafeAddr()), stash, depth+1)
					}
				}
			case reuseSliceMap:
				if hdr.len > 0 {
					s := unsafe.Slice((*unsafe.Pointer)(hdr.data), hdr.len)
					for _, raw := range s {
						if raw != nil && depth < maxHarvestDepth {
							harvestMap(f.mapInfo, raw, stash, depth+1)
						}
					}
					if keepSlice {
						clearSlice(s)
					}
				}
			default:
				if !keepSlice {
					continue
				}
				if hdr.len > 0 {
					sv := reflect.NewAt(f.ft, fieldPtr).Elem()
					for j := 0; j < hdr.len; j++ {
						sv.Index(j).SetZero()
					}
				}
			}
			if keepSlice {
				stash.pushSlice(f.elemKey, hdr.data, hdr.cap, f.elemSize)
			}
		case reuseFieldPtrStruct:
			subPtr := *(*unsafe.Pointer)(fieldPtr)
			if subPtr != nil {
				harvestPtrStruct(f.subPlan, subPtr, stash, depth+1)
			}
		case reuseFieldInlineStruct:
			if depth < maxHarvestDepth {
				harvestFields(f.subPlan, fieldPtr, stash, depth+1)
			}
		}
	}
}

func harvestAndZeroRoot(plan *reusePlan, root unsafe.Pointer, stash *reuseStash) {
	stash.markSeen(root)
	harvestFields(plan, root, stash, 0)
	zeroStruct(plan, root)
}

// ReusableDecoder is a stateful decoder owning a reusable byte arena,
// container stash, and decode context buffer.
type ReusableDecoder struct {
	slab  noscanSlab
	ctx   decCtxBuf
	stash reuseStash
}

// NewReusableDecoder creates a new ReusableDecoder with an initial 4 KiB arena.
func NewReusableDecoder() *ReusableDecoder {
	d := &ReusableDecoder{
		slab: noscanSlab{
			buf:      make([]byte, defaultSlabSize),
			reusable: true,
		},
	}
	d.ctx.init()
	return d
}

// Reset releases the internal byte arena, string slot buffer, stash, and context buffers.
func (d *ReusableDecoder) Reset() {
	d.slab.buf = nil
	d.slab.pos = 0
	if d.slab.strPos > 0 {
		clearSlice(d.slab.strBuf[:d.slab.strPos])
	}
	d.slab.strBuf = nil
	d.slab.strPos = 0
	d.slab.ptrBuf = nil
	d.slab.ptrPos = 0
	d.slab.swiss.reset()
	d.stash.reset()
	d.ctx = decCtxBuf{}
	d.ctx.init()
}

// DecodeObject deserializes buf into val (must be a non-nil pointer),
// recycling maps, slices, nested pointer sub-structs, and the internal byte arena
// while resetting every field absent from buf to its exact zero/default value.
func (d *ReusableDecoder) DecodeObject(buf []byte, val interface{}) (int, error) {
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

	if d.slab.buf == nil {
		d.slab.buf = make([]byte, defaultSlabSize)
		d.slab.reusable = true
	}
	if d.ctx.ctx.WriteCap == 0 {
		d.ctx.init()
	}
	d.slab.pos = 0
	if d.slab.strPos > 0 {
		clearSlice(d.slab.strBuf[:d.slab.strPos])
		d.slab.strPos = 0
	}

	plan := getReusePlan(prog)
	var stash *reuseStash
	if plan.hasContainers {
		d.stash.nextGen()
		if len(d.slab.strBuf) > 0 {
			d.stash.strBufStart = uintptr(unsafe.Pointer(unsafe.SliceData(d.slab.strBuf)))
			d.stash.strBufEnd = d.stash.strBufStart + uintptr(len(d.slab.strBuf))*unsafe.Sizeof("")
		} else {
			d.stash.strBufStart = 0
			d.stash.strBufEnd = 0
		}
		stash = &d.stash
		harvestAndZeroRoot(plan, data, stash)
	} else {
		zeroStruct(plan, data)
	}

	n, err := runDecode(prog, buf, data, &d.slab, &d.ctx, 0, stash)
	if stash != nil {
		stash.wipe()
	}
	runtime.KeepAlive(val)
	runtime.KeepAlive(buf)
	return n, err
}
