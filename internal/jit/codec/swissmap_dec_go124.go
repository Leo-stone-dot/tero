//go:build go1.24 && !race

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
	"hash/maphash"
	"math"
	"math/bits"
	"reflect"
	"sync/atomic"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/jit/vm"
)

// swissMapDecFastReady is set to true in init() only after strict runtime
// self-verification confirms Go's SwissMap layout, abi.MapType descriptor,
// h2 encoding, and bidirectional runtime interop (lookup, range, delete,
// growToTable, clear, and single-group reuse).
var swissMapDecFastReady bool

const (
	swissDecCtrlEmpty      = 0x80
	swissDecBitsetLSB      = 0x0101010101010101
	swissDecBitsetMSB      = 0x8080808080808080
	swissMapBundleCap      = 16
	swissMapSmallBundleCap = 8

	swissMapFlagIndirectKey  = 1 << 2
	swissMapFlagIndirectElem = 1 << 3
)

// Full 48-byte mirror of internal/runtime/maps.Map (64-bit, Go 1.24-1.27).
type swissMapHdr struct {
	used              uint64
	seed              uintptr
	dirPtr            unsafe.Pointer
	dirLen            int
	globalDepth       uint8
	globalShift       uint8
	writing           uint8
	tombstonePossible bool
	_                 uint32
	clearSeq          uint64
}

type swissDecSlot[K comparable, V any] struct {
	key  K
	elem V
}

type swissDecGroup[K comparable, V any] struct {
	ctrls uint64
	slots [8]swissDecSlot[K, V]
}

type swissMapBundle[K comparable, V any] struct {
	hdr swissMapHdr
	grp swissDecGroup[K, V]
}

type swissBundleSlab struct {
	ssBundles []swissMapBundle[string, string]
	ssPos     int
	extra     *swissExtraBundles
}

type swissExtraBundles struct {
	si64Bundles  []swissMapBundle[string, int64]
	si64Pos      int
	i64sBundles  []swissMapBundle[int64, string]
	i64sPos      int
	i64iBundles  []swissMapBundle[int64, int64]
	i64iPos      int
	spBundles    []swissMapBundle[string, unsafe.Pointer]
	spPos        int
	i64pBundles  []swissMapBundle[int64, unsafe.Pointer]
	i64pPos      int
	slsBundles   []swissMapBundle[string, []string]
	slsPos       int
	slpBundles   []swissMapBundle[string, []unsafe.Pointer]
	slpPos       int
	i64lpBundles []swissMapBundle[int64, []unsafe.Pointer]
	i64lpPos     int
}

func (b *swissBundleSlab) getExtra() *swissExtraBundles {
	if b.extra == nil {
		b.extra = &swissExtraBundles{}
	}
	return b.extra
}

func (b *swissBundleSlab) reset() {
	b.ssBundles = nil
	b.ssPos = 0
	b.extra = nil
}

// Mirror of internal/abi.Type (64-bit).
type swissABIType struct {
	Size_       uintptr
	PtrBytes    uintptr
	Hash        uint32
	TFlag       uint8
	Align_      uint8
	FieldAlign_ uint8
	Kind_       uint8
	Equal       func(unsafe.Pointer, unsafe.Pointer) bool
	GCData      *byte
	Str         int32
	PtrToThis   int32
}

// Mirror of internal/abi.MapType (64-bit, Go 1.26+/1.27 interleaved layout).
type swissMapType struct {
	swissABIType
	Key        *swissABIType
	Elem       *swissABIType
	Group      *swissABIType
	Hasher     func(unsafe.Pointer, uintptr) uintptr
	GroupSize  uintptr
	KeysOff    uintptr
	KeyStride  uintptr
	ElemsOff   uintptr
	ElemStride uintptr
	ElemOff    uintptr
	Flags      uint32
}

var (
	swissSeedCounter atomic.Uint64

	swissHashStr func(unsafe.Pointer, uintptr) uintptr
	swissHashI64 func(unsafe.Pointer, uintptr) uintptr
	swissHashI32 func(unsafe.Pointer, uintptr) uintptr
)

func (s *noscanSlab) nextSwissSeed() uintptr {
	if s.mapSeed == 0 {
		s.mapSeed = swissSeedCounter.Add(0x9e3779b97f4a7c15)
	}
	s.mapSeed += 0x9e3779b97f4a7c15
	return uintptr(s.mapSeed)
}

func swissExtractMapType[K comparable, V any]() (*swissMapType, bool) {
	var m map[K]V
	var iface any = m
	ef := (*[2]unsafe.Pointer)(unsafe.Pointer(&iface))
	if ef[0] == nil {
		return nil, false
	}
	mt := (*swissMapType)(ef[0])
	if mt.Hasher == nil || mt.Group == nil {
		return nil, false
	}
	var g swissDecGroup[K, V]
	var slot swissDecSlot[K, V]
	var k K
	wantKeysOff := unsafe.Offsetof(g.slots)
	wantKeyStride := unsafe.Sizeof(slot)
	wantElemsOff := wantKeysOff + unsafe.Offsetof(slot.elem)
	wantGroupSize := unsafe.Sizeof(g)
	if wantKeysOff != 8 || unsafe.Offsetof(slot.elem) != unsafe.Sizeof(k) {
		return nil, false
	}
	if mt.KeysOff != 8 ||
		mt.ElemsOff != wantElemsOff ||
		mt.KeyStride != wantKeyStride ||
		mt.ElemStride != mt.KeyStride ||
		mt.GroupSize != 8+8*mt.KeyStride ||
		mt.GroupSize != wantGroupSize ||
		mt.Group.Size_ != mt.GroupSize ||
		mt.Flags&(swissMapFlagIndirectKey|swissMapFlagIndirectElem) != 0 {
		return nil, false
	}
	return mt, true
}

func swissVerifyRealSmallH2[K comparable, V any](m map[K]V, hasher func(unsafe.Pointer, uintptr) uintptr) bool {
	raw := *(*unsafe.Pointer)(unsafe.Pointer(&m))
	if raw == nil {
		return false
	}
	hdr := (*swissMapHdr)(raw)
	if hdr.dirLen != 0 || hdr.dirPtr == nil || int(hdr.used) != len(m) || hdr.writing != 0 {
		return false
	}
	grp := (*swissDecGroup[K, V])(hdr.dirPtr)
	found := 0
	for i := 0; i < 8; i++ {
		c := uint8(grp.ctrls >> (uint(i) * 8))
		if c&swissDecCtrlEmpty != 0 {
			continue
		}
		h := hasher(unsafe.Pointer(&grp.slots[i].key), hdr.seed)
		if c != uint8(h&0x7f) {
			return false
		}
		found++
	}
	return found == len(m)
}

func swissVerifyInteropStrStr(hasher func(unsafe.Pointer, uintptr) uintptr) bool {
	b := new(swissMapBundle[string, string])
	b.hdr.seed = uintptr(swissSeedCounter.Add(0x9e3779b97f4a7c15))
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, "alpha", "one", b.hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, "beta", "two", b.hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, "gamma", "three", b.hdr.seed, hasher)
	// Duplicate overwrite test:
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, "beta", "two_v2", b.hdr.seed, hasher)
	b.grp.ctrls = ctrl
	b.hdr.used = uint64(filled)

	raw := unsafe.Pointer(&b.hdr)
	m := *(*map[string]string)(unsafe.Pointer(&raw))

	if len(m) != 3 {
		return false
	}
	if m["alpha"] != "one" || m["beta"] != "two_v2" || m["gamma"] != "three" {
		return false
	}
	if _, ok := m["missing"]; ok {
		return false
	}
	// Verify range iteration.
	seen := 0
	for k, v := range m {
		if m[k] != v {
			return false
		}
		seen++
	}
	if seen != 3 {
		return false
	}
	// Verify delete.
	delete(m, "beta")
	if len(m) != 2 {
		return false
	}
	if _, ok := m["beta"]; ok {
		return false
	}
	// Verify clear + single-group reuse.
	clear(m)
	if len(m) != 0 {
		return false
	}
	hdr := (*swissMapHdr)(raw)
	if hdr.dirLen != 0 || hdr.dirPtr == nil || hdr.used != 0 || hdr.writing != 0 {
		return false
	}
	grp := (*swissDecGroup[string, string])(hdr.dirPtr)
	ctrl = swissDecBitsetMSB
	filled = 0
	ctrl, filled = swissInsertSmall(grp, ctrl, filled, "x", "1", hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(grp, ctrl, filled, "y", "2", hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(grp, ctrl, filled, "z", "3", hdr.seed, hasher)
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	if len(m) != 3 || m["x"] != "1" || m["y"] != "2" || m["z"] != "3" {
		return false
	}
	// Verify growToTable (3 -> 20 entries).
	for i := 0; i < 17; i++ {
		k := fmt.Sprintf("grow_%d", i)
		m[k] = fmt.Sprintf("val_%d", i)
	}
	if len(m) != 20 || m["x"] != "1" || m["grow_16"] != "val_16" {
		return false
	}
	clear(m)
	return len(m) == 0
}

func swissVerifyInteropI64I64(hasher func(unsafe.Pointer, uintptr) uintptr) bool {
	b := new(swissMapBundle[int64, int64])
	b.hdr.seed = uintptr(swissSeedCounter.Add(0x9e3779b97f4a7c15))
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, 10, 100, b.hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, -20, 200, b.hdr.seed, hasher)
	ctrl, filled = swissInsertSmall(&b.grp, ctrl, filled, 30, 300, b.hdr.seed, hasher)
	b.grp.ctrls = ctrl
	b.hdr.used = uint64(filled)

	raw := unsafe.Pointer(&b.hdr)
	m := *(*map[int64]int64)(unsafe.Pointer(&raw))
	if len(m) != 3 || m[10] != 100 || m[-20] != 200 || m[30] != 300 {
		return false
	}
	delete(m, -20)
	if len(m) != 2 {
		return false
	}
	for i := int64(100); i < 118; i++ {
		m[i] = i * 2
	}
	if len(m) != 20 || m[10] != 100 || m[117] != 234 {
		return false
	}
	clear(m)
	return len(m) == 0
}

func swissMapTypeFromReflect(rt reflect.Type) *swissMapType {
	if rt == nil || rt.Kind() != reflect.Map {
		return nil
	}
	e := (*eface)(unsafe.Pointer(&rt))
	if e.data == nil {
		return nil
	}
	return (*swissMapType)(e.data)
}

func swissVerifyConcreteLayout[K comparable, V any](mt *swissMapType, wantElemPtrBytes uintptr) bool {
	if mt == nil || mt.Hasher == nil || mt.Group == nil || mt.Key == nil || mt.Elem == nil {
		return false
	}
	var g swissDecGroup[K, V]
	var slot swissDecSlot[K, V]
	var k K
	var v V
	wantKeysOff := unsafe.Offsetof(g.slots)
	wantKeyStride := unsafe.Sizeof(slot)
	wantElemsOff := wantKeysOff + unsafe.Offsetof(slot.elem)
	wantGroupSize := unsafe.Sizeof(g)
	if wantKeysOff != 8 || unsafe.Offsetof(slot.elem) != unsafe.Sizeof(k) {
		return false
	}
	return mt.Key.Size_ == unsafe.Sizeof(k) &&
		mt.Elem.Size_ == unsafe.Sizeof(v) &&
		mt.Elem.PtrBytes == wantElemPtrBytes &&
		mt.KeysOff == 8 &&
		mt.ElemsOff == wantElemsOff &&
		mt.KeyStride == wantKeyStride &&
		mt.ElemStride == mt.KeyStride &&
		mt.GroupSize == 8+8*mt.KeyStride &&
		mt.GroupSize == wantGroupSize &&
		mt.Group.Size_ == mt.GroupSize &&
		mt.Flags&(swissMapFlagIndirectKey|swissMapFlagIndirectElem) == 0
}

func swissVerifyMapDesc(rt reflect.Type, fast mapFastKind) bool {
	if !swissMapDecFastReady {
		return false
	}
	mt := swissMapTypeFromReflect(rt)
	if mt == nil {
		return false
	}
	switch fast {
	case mapFastStrStr:
		return swissVerifyConcreteLayout[string, string](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	case mapFastStrPtr:
		return swissVerifyConcreteLayout[string, unsafe.Pointer](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	case mapFastI64Ptr:
		return swissVerifyConcreteLayout[int64, unsafe.Pointer](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	case mapFastStrListStr:
		return swissVerifyConcreteLayout[string, []string](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	case mapFastStrListPtr:
		return swissVerifyConcreteLayout[string, []unsafe.Pointer](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	case mapFastI64ListPtr:
		return swissVerifyConcreteLayout[int64, []unsafe.Pointer](mt, unsafe.Sizeof(unsafe.Pointer(nil)))
	default:
		return false
	}
}

func swissVerifyInteropPtr(hasherStr, hasherI64 func(unsafe.Pointer, uintptr) uintptr) bool {
	type ptrVal struct {
		ID   int64
		Name string
	}
	v1 := &ptrVal{ID: 1, Name: "one"}
	v2 := &ptrVal{ID: 2, Name: "two"}
	v3 := &ptrVal{ID: 3, Name: "three"}

	// Verify map[string]*ptrVal interop using swissDecGroup[string, unsafe.Pointer].
	bs := new(swissMapBundle[string, unsafe.Pointer])
	bs.hdr.seed = uintptr(swissSeedCounter.Add(0x9e3779b97f4a7c15))
	bs.hdr.dirPtr = unsafe.Pointer(&bs.grp)
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	ctrl, filled = swissInsertSmall(&bs.grp, ctrl, filled, "a", unsafe.Pointer(v1), bs.hdr.seed, hasherStr)
	ctrl, filled = swissInsertSmall(&bs.grp, ctrl, filled, "b", unsafe.Pointer(v2), bs.hdr.seed, hasherStr)
	ctrl, filled = swissInsertSmall(&bs.grp, ctrl, filled, "b", unsafe.Pointer(v3), bs.hdr.seed, hasherStr)
	bs.grp.ctrls = ctrl
	bs.hdr.used = uint64(filled)
	rawS := unsafe.Pointer(&bs.hdr)
	ms := *(*map[string]*ptrVal)(unsafe.Pointer(&rawS))
	if len(ms) != 2 || ms["a"] != v1 || ms["b"] != v3 {
		return false
	}
	for i := 0; i < 12; i++ {
		ms[fmt.Sprintf("g%d", i)] = &ptrVal{ID: int64(i)}
	}
	if len(ms) != 14 || ms["a"] != v1 {
		return false
	}
	clear(ms)
	if len(ms) != 0 {
		return false
	}

	// Verify map[int64][]*ptrVal interop using swissDecGroup[int64, []unsafe.Pointer].
	bi := new(swissMapBundle[int64, []unsafe.Pointer])
	bi.hdr.seed = uintptr(swissSeedCounter.Add(0x9e3779b97f4a7c15))
	bi.hdr.dirPtr = unsafe.Pointer(&bi.grp)
	ctrl = swissDecBitsetMSB
	filled = 0
	ctrl, filled = swissInsertSmall(&bi.grp, ctrl, filled, 10, []unsafe.Pointer{unsafe.Pointer(v1), unsafe.Pointer(v2)}, bi.hdr.seed, hasherI64)
	ctrl, filled = swissInsertSmall(&bi.grp, ctrl, filled, 20, []unsafe.Pointer{unsafe.Pointer(v3)}, bi.hdr.seed, hasherI64)
	bi.grp.ctrls = ctrl
	bi.hdr.used = uint64(filled)
	rawI := unsafe.Pointer(&bi.hdr)
	mi := *(*map[int64][]*ptrVal)(unsafe.Pointer(&rawI))
	if len(mi) != 2 || len(mi[10]) != 2 || mi[10][0] != v1 || mi[10][1] != v2 || len(mi[20]) != 1 || mi[20][0] != v3 {
		return false
	}
	for i := int64(100); i < 112; i++ {
		mi[i] = []*ptrVal{v1}
	}
	if len(mi) != 14 || mi[10][0] != v1 {
		return false
	}
	clear(mi)
	return len(mi) == 0
}

func init() {
	if unsafe.Sizeof(swissMapHdr{}) != 48 {
		return
	}
	var bSS swissMapBundle[string, string]
	if unsafe.Sizeof(bSS) != swissStrStrBundleSize ||
		unsafe.Offsetof(bSS.grp) != 48 ||
		unsafe.Offsetof(bSS.grp.slots) != 8 ||
		unsafe.Sizeof(bSS.grp.slots[0]) != swissStrStrSlotStride ||
		unsafe.Sizeof(pendingSwissStrStr{}) != pendingSwissStrStrSz {
		return
	}
	swissSeedCounter.Store(maphash.Bytes(maphash.MakeSeed(), nil))

	mtSS, ok := swissExtractMapType[string, string]()
	if !ok {
		return
	}
	mtSI64, ok := swissExtractMapType[string, int64]()
	if !ok {
		return
	}
	mtI64I64, ok := swissExtractMapType[int64, int64]()
	if !ok {
		return
	}
	mtI64S, ok := swissExtractMapType[int64, string]()
	if !ok {
		return
	}
	mtSI32, ok := swissExtractMapType[string, int32]()
	if !ok {
		return
	}
	mtI32I32, ok := swissExtractMapType[int32, int32]()
	if !ok {
		return
	}
	mtI64I32, ok := swissExtractMapType[int64, int32]()
	if !ok {
		return
	}
	mtSF64, ok := swissExtractMapType[string, float64]()
	if !ok {
		return
	}
	mtI64F64, ok := swissExtractMapType[int64, float64]()
	if !ok {
		return
	}
	mtSPtr, ok := swissExtractMapType[string, unsafe.Pointer]()
	if !ok {
		return
	}
	mtI64Ptr, ok := swissExtractMapType[int64, unsafe.Pointer]()
	if !ok {
		return
	}
	mtSLStr, ok := swissExtractMapType[string, []string]()
	if !ok {
		return
	}
	mtSLPtr, ok := swissExtractMapType[string, []unsafe.Pointer]()
	if !ok {
		return
	}
	mtI64LPtr, ok := swissExtractMapType[int64, []unsafe.Pointer]()
	if !ok {
		return
	}

	// Verify h2(hash) == uint8(hash & 0x7f) against real runtime-constructed maps.
	if !swissVerifyRealSmallH2(map[string]string{"a": "1", "b": "2", "c": "3"}, mtSS.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[string]int64{"a": 1, "b": 2}, mtSI64.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64]int64{1: 10, -2: 20, 3: 30}, mtI64I64.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64]string{1: "a", 2: "b"}, mtI64S.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[string]int32{"a": 1, "b": 2}, mtSI32.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int32]int32{1: 10, -2: 20, 3: 30}, mtI32I32.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64]int32{1: 10, 2: 20}, mtI64I32.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[string]float64{"a": 1.5, "b": 2.5}, mtSF64.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64]float64{1: 1.5, 2: 2.5}, mtI64F64.Hasher) {
		return
	}
	var dummyA, dummyB int
	if !swissVerifyRealSmallH2(map[string]unsafe.Pointer{"a": unsafe.Pointer(&dummyA), "b": unsafe.Pointer(&dummyB)}, mtSPtr.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64]unsafe.Pointer{1: unsafe.Pointer(&dummyA), 2: unsafe.Pointer(&dummyB)}, mtI64Ptr.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[string][]string{"a": {"x"}, "b": {"y"}}, mtSLStr.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[string][]unsafe.Pointer{"a": {unsafe.Pointer(&dummyA)}, "b": {unsafe.Pointer(&dummyB)}}, mtSLPtr.Hasher) {
		return
	}
	if !swissVerifyRealSmallH2(map[int64][]unsafe.Pointer{1: {unsafe.Pointer(&dummyA)}, 2: {unsafe.Pointer(&dummyB)}}, mtI64LPtr.Hasher) {
		return
	}

	// Verify bidirectional runtime interop.
	if !swissVerifyInteropStrStr(mtSS.Hasher) {
		return
	}
	if !swissVerifyInteropI64I64(mtI64I64.Hasher) {
		return
	}
	if !swissVerifyInteropPtr(mtSS.Hasher, mtI64I64.Hasher) {
		return
	}

	swissHashStr = mtSS.Hasher
	swissHashI64 = mtI64I64.Hasher
	swissHashI32 = mtI32I32.Hasher
	swissMapDecFastReady = true
}

func swissInsertSmall[K comparable, V any](
	grp *swissDecGroup[K, V],
	ctrl uint64,
	filled int,
	k K,
	val V,
	seed uintptr,
	hasher func(unsafe.Pointer, uintptr) uintptr,
) (uint64, int) {
	slot := &grp.slots[filled]
	slot.key = k
	h := hasher(unsafe.Pointer(&slot.key), seed)
	h2Byte := uint8(h & 0x7f)
	if filled > 0 {
		v := ctrl ^ (swissDecBitsetLSB * uint64(h2Byte))
		match := (v - swissDecBitsetLSB) &^ v & swissDecBitsetMSB
		for match != 0 {
			idx := bits.TrailingZeros64(match) >> 3
			if grp.slots[idx].key == k {
				var zeroK K
				slot.key = zeroK
				grp.slots[idx].elem = val
				return ctrl, filled
			}
			match &= match - 1
		}
	}
	slot.elem = val
	shift := uint(filled) << 3
	ctrl = (ctrl &^ (0xff << shift)) | (uint64(h2Byte) << shift)
	return ctrl, filled + 1
}

func swissAcquireSmallBatched[K comparable, V any](
	slab *noscanSlab,
	stash *reuseStash,
	rtKey uintptr,
	bundles *[]swissMapBundle[K, V],
	pos *int,
	batchCap int,
) (unsafe.Pointer, *swissMapHdr, *swissDecGroup[K, V], bool) {
	if stash != nil {
		if raw := stash.popMap(rtKey); raw != nil {
			hdr := (*swissMapHdr)(raw)
			if hdr.dirLen == 0 && hdr.dirPtr != nil && hdr.used == 0 && hdr.writing == 0 {
				return raw, hdr, (*swissDecGroup[K, V])(hdr.dirPtr), true
			}
			stash.pushMap(rtKey, raw)
			return nil, nil, nil, false
		}
	}
	if *pos >= len(*bundles) {
		*bundles = make([]swissMapBundle[K, V], batchCap)
		*pos = 0
	}
	b := &(*bundles)[*pos]
	*pos++
	b.hdr.seed = slab.nextSwissSeed()
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	return unsafe.Pointer(&b.hdr), &b.hdr, &b.grp, true
}

func swissAcquireSmallStrStr(slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, *swissMapHdr, *swissDecGroup[string, string], bool) {
	if stash != nil {
		if raw := stash.popMap(rtKey); raw != nil {
			hdr := (*swissMapHdr)(raw)
			if hdr.dirLen == 0 && hdr.dirPtr != nil && hdr.used == 0 && hdr.writing == 0 {
				return raw, hdr, (*swissDecGroup[string, string])(hdr.dirPtr), true
			}
			stash.pushMap(rtKey, raw)
			return nil, nil, nil, false
		}
	}
	if slab.swiss.ssPos >= len(slab.swiss.ssBundles) {
		slab.swiss.ssBundles = make([]swissMapBundle[string, string], swissMapBundleCap)
		slab.swiss.ssPos = 0
	}
	b := &slab.swiss.ssBundles[slab.swiss.ssPos]
	slab.swiss.ssPos++
	b.hdr.seed = slab.nextSwissSeed()
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	return unsafe.Pointer(&b.hdr), &b.hdr, &b.grp, true
}

func syncMapSlabCtx(ctx *vm.DecodeCtx, slab *noscanSlab) {
	if slab.swiss.ssPos >= len(slab.swiss.ssBundles) {
		slab.swiss.ssBundles = make([]swissMapBundle[string, string], swissMapBundleCap)
		slab.swiss.ssPos = 0
	}
	ctx.MapSlabPtr = uintptr(unsafe.Pointer(&slab.swiss.ssBundles[0]))
	ctx.MapSlabPos = int64(slab.swiss.ssPos) * swissStrStrBundleSize
	ctx.MapSlabEnd = int64(len(slab.swiss.ssBundles)) * swissStrStrBundleSize
}

func syncMapSlabPosFromCtx(ctx *vm.DecodeCtx, slab *noscanSlab) {
	if ctx.MapSlabEnd != 0 {
		slab.swiss.ssPos = int(ctx.MapSlabPos / swissStrStrBundleSize)
	}
}

// finalizePendingSwissStrStr completes all JIT-decoded small map[string]string
// bundles in a single tight Go loop: hashes keys, resolves duplicates, fills
// SwissMap ctrl/header fields, and writes the map header pointer into each
// destination field with a standard Go write barrier.
func finalizePendingSwissStrStr(pend []pendingSwissStrStr, objs []unsafe.Pointer, slab *noscanSlab, arenaBase unsafe.Pointer) {
	bundles := slab.swiss.ssBundles
	if len(bundles) == 0 {
		return
	}
	base := unsafe.Pointer(&bundles[0])
	hasher := swissHashStr
	for idx := range pend {
		p := &pend[idx]
		b := (*swissMapBundle[string, string])(unsafe.Add(base, uintptr(p.bundlePos)))
		cnt := int(b.hdr.used)
		seed := slab.nextSwissSeed()
		b.hdr.seed = seed
		b.hdr.dirPtr = unsafe.Pointer(&b.grp)
		grp := &b.grp
		ctrl := uint64(swissDecBitsetMSB)
		filled := 0
		for i := 0; i < cnt; i++ {
			h := hasher(unsafe.Pointer(&grp.slots[i].key), seed)
			h2Byte := uint8(h & 0x7f)
			if filled > 0 {
				v := ctrl ^ (swissDecBitsetLSB * uint64(h2Byte))
				match := (v - swissDecBitsetLSB) &^ v & swissDecBitsetMSB
				dup := false
				for match != 0 {
					slotIdx := bits.TrailingZeros64(match) >> 3
					if grp.slots[slotIdx].key == grp.slots[i].key {
						grp.slots[slotIdx].elem = grp.slots[i].elem
						dup = true
						break
					}
					match &= match - 1
				}
				if dup {
					continue
				}
			}
			if filled != i {
				grp.slots[filled] = grp.slots[i]
			}
			shift := uint(filled) << 3
			ctrl = (ctrl &^ (0xff << shift)) | (uint64(h2Byte) << shift)
			filled++
		}
		for j := filled; j < cnt; j++ {
			grp.slots[j] = swissDecSlot[string, string]{}
		}
		grp.ctrls = ctrl
		b.hdr.used = uint64(filled)
		dst := unsafe.Add(resolveObjBase(objs, slab, arenaBase, p.objIdx), uintptr(p.fieldOff))
		*(*unsafe.Pointer)(dst) = unsafe.Pointer(&b.hdr)
	}
}

func swissAcquireSmall[K comparable, V any](slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, *swissMapHdr, *swissDecGroup[K, V], bool) {
	if stash != nil {
		if raw := stash.popMap(rtKey); raw != nil {
			hdr := (*swissMapHdr)(raw)
			if hdr.dirLen == 0 && hdr.dirPtr != nil && hdr.used == 0 && hdr.writing == 0 {
				return raw, hdr, (*swissDecGroup[K, V])(hdr.dirPtr), true
			}
			stash.pushMap(rtKey, raw)
			return nil, nil, nil, false
		}
	}
	b := new(swissMapBundle[K, V])
	b.hdr.seed = slab.nextSwissSeed()
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	return unsafe.Pointer(&b.hdr), &b.hdr, &b.grp, true
}

func swissDecodeStrStrSmall(buf []byte, pos, cnt int, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	raw, hdr, grp, ok := swissAcquireSmallStrStr(slab, stash, rtKey)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	bufLen := len(buf)
	slabBuf := slab.buf
	slabPos := slab.pos
	slabCap := len(slabBuf)
	for i := 0; i < cnt; i++ {
		if pos+4 > bufLen {
			slab.pos = slabPos
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, fmt.Errorf("frugal: unexpected EOF reading string length")
		}
		klen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if klen < 0 || pos+klen > bufLen {
			slab.pos = slabPos
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, fmt.Errorf("frugal: invalid string length %d", klen)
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
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, fmt.Errorf("frugal: unexpected EOF reading string length")
		}
		vlen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if vlen < 0 || pos+vlen > bufLen {
			slab.pos = slabPos
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, fmt.Errorf("frugal: invalid string length %d", vlen)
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
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
	}
	slab.pos = slabPos
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeStrI64Small(buf []byte, pos, cnt int, vIsEnum bool, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, rtKey, &ex.si64Bundles, &ex.si64Pos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	if vIsEnum {
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
			}
			if p2+4 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, fmt.Errorf("frugal: unexpected EOF in map<string:enum>")
			}
			v := int64(int32(binary.BigEndian.Uint32(buf[p2:])))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos = p2 + 4
		}
	} else {
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
			}
			if p2+8 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, fmt.Errorf("frugal: unexpected EOF in map<string:i64>")
			}
			v := int64(binary.BigEndian.Uint64(buf[p2:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos = p2 + 8
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeI64I64Small(buf []byte, pos, cnt int, kIsEnum, vIsEnum bool, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, rtKey, &ex.i64iBundles, &ex.i64iPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	switch {
	case !kIsEnum && !vIsEnum:
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := int64(binary.BigEndian.Uint64(buf[pos+8:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 16
		}
	case kIsEnum && vIsEnum:
		for i := 0; i < cnt; i++ {
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			v := int64(int32(binary.BigEndian.Uint32(buf[pos+4:])))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 8
		}
	case kIsEnum:
		for i := 0; i < cnt; i++ {
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			v := int64(binary.BigEndian.Uint64(buf[pos+4:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 12
		}
	default:
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := int64(int32(binary.BigEndian.Uint32(buf[pos+8:])))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 12
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true
}

func swissDecodeI64StrSmall(buf []byte, pos, cnt int, kIsEnum bool, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, rtKey, &ex.i64sBundles, &ex.i64sPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	if kIsEnum {
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<enum:string>")
			}
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			v, p2, err := readStr(buf, pos+4, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos = p2
		}
	} else {
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<i64:string>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v, p2, err := readStr(buf, pos+8, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos = p2
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeStrI32Small(buf []byte, pos, cnt int, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	raw, hdr, grp, ok := swissAcquireSmall[string, int32](slab, stash, rtKey)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	for i := 0; i < cnt; i++ {
		k, p2, err := readStr(buf, pos, slab)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, err
		}
		if p2+4 > len(buf) {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, fmt.Errorf("frugal: unexpected EOF in map<string:i32>")
		}
		v := int32(binary.BigEndian.Uint32(buf[p2:]))
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
		pos = p2 + 4
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeI32I32Small(buf []byte, pos, cnt int, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool) {
	raw, hdr, grp, ok := swissAcquireSmall[int32, int32](slab, stash, rtKey)
	if !ok {
		return nil, pos, false
	}
	seed := hdr.seed
	hasher := swissHashI32
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	for i := 0; i < cnt; i++ {
		k := int32(binary.BigEndian.Uint32(buf[pos:]))
		v := int32(binary.BigEndian.Uint32(buf[pos+4:]))
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
		pos += 8
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true
}

func swissDecodeI64I32Small(buf []byte, pos, cnt int, kIsEnum bool, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool) {
	raw, hdr, grp, ok := swissAcquireSmall[int64, int32](slab, stash, rtKey)
	if !ok {
		return nil, pos, false
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	if kIsEnum {
		for i := 0; i < cnt; i++ {
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			v := int32(binary.BigEndian.Uint32(buf[pos+4:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 8
		}
	} else {
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := int32(binary.BigEndian.Uint32(buf[pos+8:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 12
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true
}

func swissDecodeStrF64Small(buf []byte, pos, cnt int, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	raw, hdr, grp, ok := swissAcquireSmall[string, float64](slab, stash, rtKey)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	for i := 0; i < cnt; i++ {
		k, p2, err := readStr(buf, pos, slab)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, err
		}
		if p2+8 > len(buf) {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, fmt.Errorf("frugal: unexpected EOF in map<string:double>")
		}
		v := math.Float64frombits(binary.BigEndian.Uint64(buf[p2:]))
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
		pos = p2 + 8
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeI64F64Small(buf []byte, pos, cnt int, kIsEnum bool, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool) {
	raw, hdr, grp, ok := swissAcquireSmall[int64, float64](slab, stash, rtKey)
	if !ok {
		return nil, pos, false
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	if kIsEnum {
		for i := 0; i < cnt; i++ {
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+4:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 12
		}
	} else {
		for i := 0; i < cnt; i++ {
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			v := math.Float64frombits(binary.BigEndian.Uint64(buf[pos+8:]))
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
			pos += 16
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true
}

func swissDecodeStrPtrSmall(md *mapDesc, buf []byte, pos, cnt int, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, md.rtKey, &ex.spBundles, &ex.spPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	if md.vBacking != nil {
		vProg, err := md.resolveDecProg(false)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, err
		}
		var vBase unsafe.Pointer
		var vIdx int
		vStride := md.v.V.S.Size()
		child := cur.getChild(depth)
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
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
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos + consumed, true, err
			}
			pos += consumed
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, ep, seed, hasher)
		}
		grp.ctrls = ctrl
		hdr.used = uint64(filled)
		return raw, pos, true, nil
	}
	if md.v.T == defs.T_map {
		for i := 0; i < cnt; i++ {
			k, p2, err := readStr(buf, pos, slab)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, p2, true, err
			}
			pos = p2
			var subMapPtr unsafe.Pointer
			subMapPtr, pos, err = decodeMap(md.vMapDesc, buf, pos, slab, cur, depth, stash)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, subMapPtr, seed, hasher)
		}
		grp.ctrls = ctrl
		hdr.used = uint64(filled)
		return raw, pos, true, nil
	}
	for i := 0; i < cnt; i++ {
		k, p2, err := readStr(buf, pos, slab)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, err
		}
		pos = p2
		var vp unsafe.Pointer
		vp, pos, err = decodePtrElem(md.v, buf, pos, slab, md.opts, cur, depth, stash)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, err
		}
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, vp, seed, hasher)
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeI64PtrSmall(md *mapDesc, buf []byte, pos, cnt int, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, md.rtKey, &ex.i64pBundles, &ex.i64pPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	kSize := 8
	if md.kIsEnum {
		kSize = 4
	}
	if md.vBacking != nil {
		vProg, err := md.resolveDecProg(false)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, err
		}
		var vBase unsafe.Pointer
		var vIdx int
		vStride := md.v.V.S.Size()
		child := cur.getChild(depth)
		for i := 0; i < cnt; i++ {
			if pos+kSize > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<i64:*struct>")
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
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos + consumed, true, err
			}
			pos += consumed
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, ep, seed, hasher)
		}
		grp.ctrls = ctrl
		hdr.used = uint64(filled)
		return raw, pos, true, nil
	}
	if md.v.T == defs.T_map {
		for i := 0; i < cnt; i++ {
			if pos+kSize > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<i64:map>")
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
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, subMapPtr, seed, hasher)
		}
		grp.ctrls = ctrl
		hdr.used = uint64(filled)
		return raw, pos, true, nil
	}
	for i := 0; i < cnt; i++ {
		if pos+kSize > len(buf) {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<i64:ptr>")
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
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, err
		}
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, vp, seed, hasher)
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeStrListStrSmall(buf []byte, pos, cnt int, slab *noscanSlab, stash *reuseStash, rtKey uintptr) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, rtKey, &ex.slsBundles, &ex.slsPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	for i := 0; i < cnt; i++ {
		k, p2, err := readStr(buf, pos, slab)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, err
		}
		v, p3, err := readStrSlice(buf, p2, slab, stash)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p3, true, err
		}
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, v, seed, hasher)
		pos = p3
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeStrListPtrSmall(md *mapDesc, buf []byte, pos, cnt int, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, md.rtKey, &ex.slpBundles, &ex.slpPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	vProg, err := md.resolveDecProg(false)
	if err != nil {
		grp.ctrls = swissDecBitsetMSB
		hdr.used = 0
		return nil, pos, true, err
	}
	seed := hdr.seed
	hasher := swissHashStr
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	child := cur.getChild(depth)
	for i := 0; i < cnt; i++ {
		k, p2, err := readStr(buf, pos, slab)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, p2, true, err
		}
		pos = p2
		var list []unsafe.Pointer
		list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
		if err != nil {
			grp.ctrls = ctrl
			hdr.used = uint64(filled)
			return nil, pos, true, err
		}
		ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, list, seed, hasher)
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}

func swissDecodeI64ListPtrSmall(md *mapDesc, buf []byte, pos, cnt int, slab *noscanSlab, cur *decCtxBuf, depth int, stash *reuseStash) (unsafe.Pointer, int, bool, error) {
	ex := slab.swiss.getExtra()
	raw, hdr, grp, ok := swissAcquireSmallBatched(slab, stash, md.rtKey, &ex.i64lpBundles, &ex.i64lpPos, swissMapSmallBundleCap)
	if !ok {
		return nil, pos, false, nil
	}
	vProg, err := md.resolveDecProg(false)
	if err != nil {
		grp.ctrls = swissDecBitsetMSB
		hdr.used = 0
		return nil, pos, true, err
	}
	seed := hdr.seed
	hasher := swissHashI64
	ctrl := uint64(swissDecBitsetMSB)
	filled := 0
	child := cur.getChild(depth)
	if md.kIsEnum {
		for i := 0; i < cnt; i++ {
			if pos+4 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<enum:list<*struct>>")
			}
			k := int64(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			var list []unsafe.Pointer
			list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, list, seed, hasher)
		}
	} else {
		for i := 0; i < cnt; i++ {
			if pos+8 > len(buf) {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, fmt.Errorf("frugal: unexpected EOF in map<i64:list<*struct>>")
			}
			k := int64(binary.BigEndian.Uint64(buf[pos:]))
			pos += 8
			var list []unsafe.Pointer
			list, pos, err = readPtrStructSlice(md, vProg, buf, pos, slab, child, depth, stash)
			if err != nil {
				grp.ctrls = ctrl
				hdr.used = uint64(filled)
				return nil, pos, true, err
			}
			ctrl, filled = swissInsertSmall(grp, ctrl, filled, k, list, seed, hasher)
		}
	}
	grp.ctrls = ctrl
	hdr.used = uint64(filled)
	return raw, pos, true, nil
}
