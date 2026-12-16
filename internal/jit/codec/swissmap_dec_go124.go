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
	"sync/atomic"
	"unsafe"
)

// swissMapDecFastReady is set to true in init() only after strict runtime
// self-verification confirms Go's SwissMap layout, abi.MapType descriptor,
// h2 encoding, and bidirectional runtime interop (lookup, range, delete,
// growToTable, clear, and single-group reuse).
var swissMapDecFastReady bool

const (
	swissDecCtrlEmpty = 0x80
	swissDecBitsetLSB = 0x0101010101010101
	swissDecBitsetMSB = 0x8080808080808080
	swissMapBundleCap = 16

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

type swissMapBundleStrStr = swissMapBundle[string, string]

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

func init() {
	if unsafe.Sizeof(swissMapHdr{}) != 48 {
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

	// Verify bidirectional runtime interop.
	if !swissVerifyInteropStrStr(mtSS.Hasher) {
		return
	}
	if !swissVerifyInteropI64I64(mtI64I64.Hasher) {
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
	if slab.ssBundlePos >= len(slab.ssBundles) {
		slab.ssBundles = make([]swissMapBundleStrStr, swissMapBundleCap)
		slab.ssBundlePos = 0
	}
	b := &slab.ssBundles[slab.ssBundlePos]
	slab.ssBundlePos++
	b.hdr.seed = slab.nextSwissSeed()
	b.hdr.dirPtr = unsafe.Pointer(&b.grp)
	return unsafe.Pointer(&b.hdr), &b.hdr, &b.grp, true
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
	raw, hdr, grp, ok := swissAcquireSmall[string, int64](slab, stash, rtKey)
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
	raw, hdr, grp, ok := swissAcquireSmall[int64, int64](slab, stash, rtKey)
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
	raw, hdr, grp, ok := swissAcquireSmall[int64, string](slab, stash, rtKey)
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
