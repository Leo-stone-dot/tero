//go:build (arm64 || amd64) && go1.24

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
	"math"
	"math/bits"
	"strconv"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/gopkg/protocol/thrift"
)

// swissMapFastReady is set to true in init() only after strict runtime
// self-verification confirms Go's SwissMap layout matches our read-only
// header mirrors (small single-group maps and multi-table directory maps).
// If any probe fails (e.g. GOEXPERIMENT=mapsplitgroup or future Go layout
// change), it stays false and encoding falls back to standard Go `for range`.
var (
	swissMapFastReady bool
	swissMapJITReady  bool
)

// swissJITSpec describes the verified single-group SwissMap slot layout and
// Thrift wire encoding sizes for inline JIT measure/encode (dirLen == 0).
type swissJITSpec struct {
	slotStride int64 // bytes per swissSlot[K, V] (8, 16, 24, or 32)
	valOff     int64 // byte offset of elem within swissSlot[K, V]
	keyWire    int64 // 0 = string, 4 = i32/enum, 8 = i64
	valWire    int64 // 0 = string, 4 = i32/enum, 8 = i64/f64
}

func swissJITSpecFor(md *mapDesc) (swissJITSpec, bool) {
	if !swissMapJITReady || md == nil {
		return swissJITSpec{}, false
	}
	kW := int64(8)
	if md.kIsEnum {
		kW = 4
	}
	vW := int64(8)
	if md.vIsEnum {
		vW = 4
	}
	switch md.fast {
	case mapFastStrStr:
		return swissJITSpec{slotStride: 32, valOff: 16, keyWire: 0, valWire: 0}, true
	case mapFastI64I64:
		return swissJITSpec{slotStride: 16, valOff: 8, keyWire: kW, valWire: vW}, true
	case mapFastStrI64:
		return swissJITSpec{slotStride: 24, valOff: 16, keyWire: 0, valWire: vW}, true
	case mapFastI64Str:
		return swissJITSpec{slotStride: 24, valOff: 8, keyWire: kW, valWire: 0}, true
	case mapFastI32I32:
		return swissJITSpec{slotStride: 8, valOff: 4, keyWire: 4, valWire: 4}, true
	case mapFastI64F64:
		return swissJITSpec{slotStride: 16, valOff: 8, keyWire: kW, valWire: 8}, true
	case mapFastStrF64:
		return swissJITSpec{slotStride: 24, valOff: 16, keyWire: 0, valWire: 8}, true
	case mapFastStrI32:
		return swissJITSpec{slotStride: 24, valOff: 16, keyWire: 0, valWire: 4}, true
	case mapFastI64I32:
		return swissJITSpec{slotStride: 16, valOff: 8, keyWire: kW, valWire: 4}, true
	default:
		return swissJITSpec{}, false
	}
}

func swissVerifyJITSlot[K comparable, V comparable](m map[K]V, wantStride, wantValOff uintptr) bool {
	if unsafe.Offsetof(swissGroup[K, V]{}.ctrls) != 0 ||
		unsafe.Offsetof(swissGroup[K, V]{}.slots) != 8 ||
		unsafe.Sizeof(swissSlot[K, V]{}) != wantStride ||
		unsafe.Offsetof(swissSlot[K, V]{}.key) != 0 ||
		unsafe.Offsetof(swissSlot[K, V]{}.elem) != wantValOff {
		return false
	}
	raw := *(*unsafe.Pointer)(unsafe.Pointer(&m))
	if raw == nil {
		return false
	}
	hdr := (*swissMap)(raw)
	if hdr.dirLen != 0 || hdr.dirPtr == nil {
		return false
	}
	return swissVerifyMap(m)
}

const (
	swissCtrlEmpty   = 0x80
	swissCtrlDeleted = 0xfe
	swissBitsetMSB   = 0x8080808080808080
)

// Read-only prefix mirror of internal/runtime/maps.Map (64-bit).
type swissMap struct {
	used   uint64
	seed   uintptr
	dirPtr unsafe.Pointer
	dirLen int
}

// Read-only mirror of internal/runtime/maps.groupsReference (64-bit).
type swissGroupsRef struct {
	data       unsafe.Pointer
	lengthMask uint64
}

// Read-only mirror of internal/runtime/maps.table (64-bit).
type swissTable struct {
	used       uint16
	capacity   uint16
	growthLeft uint16
	localDepth uint8
	_          uint8
	index      int
	groups     swissGroupsRef
}

type swissSlot[K, V any] struct {
	key  K
	elem V
}

type swissGroup[K, V any] struct {
	ctrls uint64
	slots [8]swissSlot[K, V]
}

// swissGroupIter linearly walks all non-empty groups of a SwissMap without
// invoking chacha8rand or maps.(*Iter). All pointer arithmetic stays in
// unsafe.Pointer via unsafe.Add so -d=checkptr=2 passes natively.
type swissGroupIter[K, V any] struct {
	dirPtr   unsafe.Pointer
	dirLen   int
	dirIdx   int
	tabData  unsafe.Pointer
	tabMask  uint64
	groupIdx uint64
}

func swissStart[K, V any](rawMap unsafe.Pointer) (swissGroupIter[K, V], *swissGroup[K, V], int) {
	if rawMap == nil {
		return swissGroupIter[K, V]{}, nil, 0
	}
	m := (*swissMap)(rawMap)
	if m.used == 0 {
		return swissGroupIter[K, V]{}, nil, 0
	}
	if m.dirLen == 0 {
		return swissGroupIter[K, V]{}, (*swissGroup[K, V])(m.dirPtr), int(m.used)
	}
	it := swissGroupIter[K, V]{
		dirPtr: m.dirPtr,
		dirLen: m.dirLen,
	}
	return it, it.next(), int(m.used)
}

func (it *swissGroupIter[K, V]) next() *swissGroup[K, V] {
	if it.tabData != nil {
		it.groupIdx++
		if it.groupIdx <= it.tabMask {
			return (*swissGroup[K, V])(unsafe.Add(it.tabData, uintptr(it.groupIdx)*unsafe.Sizeof(swissGroup[K, V]{})))
		}
		it.tabData = nil
	}
	for it.dirIdx < it.dirLen {
		idx := it.dirIdx
		it.dirIdx++
		t := *(**swissTable)(unsafe.Add(it.dirPtr, uintptr(idx)*unsafe.Sizeof(uintptr(0))))
		// In SwissMap, a single table may occupy multiple contiguous directory
		// slots; t.index is always its first directory slot.
		if t.index != idx || t.used == 0 {
			continue
		}
		it.tabData = t.groups.data
		it.tabMask = t.groups.lengthMask
		it.groupIdx = 0
		return (*swissGroup[K, V])(it.tabData)
	}
	return nil
}

func swissVerifyMap[K comparable, V comparable](m map[K]V) bool {
	raw := *(*unsafe.Pointer)(unsafe.Pointer(&m))
	if len(m) == 0 {
		it, g, cnt := swissStart[K, V](raw)
		return cnt == 0 && g == nil && it.next() == nil
	}
	if raw == nil {
		return false
	}
	hdr := (*swissMap)(raw)
	if int(hdr.used) != len(m) || hdr.dirPtr == nil || hdr.dirLen < 0 {
		return false
	}
	seen := make(map[K]struct{}, len(m))
	it, g, cnt := swissStart[K, V](raw)
	if cnt != len(m) {
		return false
	}
	visited := 0
	for ; g != nil; g = it.next() {
		for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
			slot := &g.slots[bits.TrailingZeros64(mask)>>3]
			want, ok := m[slot.key]
			if !ok || want != slot.elem {
				return false
			}
			if _, dup := seen[slot.key]; dup {
				return false
			}
			seen[slot.key] = struct{}{}
			visited++
		}
	}
	return visited == len(m)
}

func init() {
	// 1. map[string]string: nil, empty, 2-entry small map, 32-entry multi-table
	//    (with tombstones), and 1500-entry multi-directory map.
	var nilSS map[string]string
	if !swissVerifyMap(nilSS) {
		return
	}
	if !swissVerifyMap(make(map[string]string)) {
		return
	}
	smallSS := map[string]string{"alpha": "one", "beta": "two"}
	if !swissVerifyMap(smallSS) {
		return
	}
	midSS := make(map[string]string, 40)
	for i := 0; i < 40; i++ {
		midSS["k"+strconv.Itoa(i)] = "v" + strconv.Itoa(i)
	}
	for i := 0; i < 8; i++ {
		delete(midSS, "k"+strconv.Itoa(i*3))
	}
	if !swissVerifyMap(midSS) {
		return
	}
	bigSS := make(map[string]string, 1500)
	for i := 0; i < 1500; i++ {
		bigSS["key_"+strconv.Itoa(i)] = "val_" + strconv.Itoa(i)
	}
	for i := 0; i < 200; i += 5 {
		delete(bigSS, "key_"+strconv.Itoa(i))
	}
	if !swissVerifyMap(bigSS) {
		return
	}

	// 2. map[int64]int64: small + multi-table with deletions.
	smallII := map[int64]int64{1: 10, -2: 20}
	if !swissVerifyMap(smallII) {
		return
	}
	midII := make(map[int64]int64, 40)
	for i := int64(0); i < 40; i++ {
		midII[i*7] = i*100 + 1
	}
	for i := int64(0); i < 8; i++ {
		delete(midII, i*21)
	}
	if !swissVerifyMap(midII) {
		return
	}

	// 3. map[int64]unsafe.Pointer: small + multi-table.
	var anchors [40]int64
	smallIP := map[int64]unsafe.Pointer{
		1: unsafe.Pointer(&anchors[0]),
		2: nil,
	}
	if !swissVerifyMap(smallIP) {
		return
	}
	midIP := make(map[int64]unsafe.Pointer, 32)
	for i := 0; i < 32; i++ {
		if i%5 == 0 {
			midIP[int64(i)] = nil
		} else {
			midIP[int64(i)] = unsafe.Pointer(&anchors[i])
		}
	}
	if !swissVerifyMap(midIP) {
		return
	}

	// 4. map[string]unsafe.Pointer: small + multi-table.
	smallSP := map[string]unsafe.Pointer{
		"a": unsafe.Pointer(&anchors[1]),
		"b": nil,
	}
	if !swissVerifyMap(smallSP) {
		return
	}
	midSP := make(map[string]unsafe.Pointer, 32)
	for i := 0; i < 32; i++ {
		midSP["p"+strconv.Itoa(i)] = unsafe.Pointer(&anchors[i])
	}
	if !swissVerifyMap(midSP) {
		return
	}

	swissMapFastReady = true

	// 5. Verify exact header offsets and single-group (dirLen == 0) slot layouts
	//    for all 9 inline-JIT map types (including tombstone deletions).
	if unsafe.Offsetof(swissMap{}.used) != 0 ||
		unsafe.Offsetof(swissMap{}.dirPtr) != 16 ||
		unsafe.Offsetof(swissMap{}.dirLen) != 24 {
		return
	}
	mSS := map[string]string{"a": "1", "b": "2", "c": "3"}
	delete(mSS, "b")
	mII := map[int64]int64{1: 10, 2: 20, 3: 30}
	delete(mII, 2)
	mSI64 := map[string]int64{"a": 1, "b": 2, "c": 3}
	delete(mSI64, "b")
	mI64S := map[int64]string{1: "a", 2: "b", 3: "c"}
	delete(mI64S, 2)
	mI32I32 := map[int32]int32{1: 10, 2: 20, 3: 30}
	delete(mI32I32, 2)
	mI64F64 := map[int64]float64{1: 1.5, 2: 2.5, 3: 3.5}
	delete(mI64F64, 2)
	mSF64 := map[string]float64{"a": 1.5, "b": 2.5, "c": 3.5}
	delete(mSF64, "b")
	mSI32 := map[string]int32{"a": 1, "b": 2, "c": 3}
	delete(mSI32, "b")
	mI64I32 := map[int64]int32{1: 10, 2: 20, 3: 30}
	delete(mI64I32, 2)

	if swissVerifyJITSlot(mSS, 32, 16) &&
		swissVerifyJITSlot(mII, 16, 8) &&
		swissVerifyJITSlot(mSI64, 24, 16) &&
		swissVerifyJITSlot(mI64S, 24, 8) &&
		swissVerifyJITSlot(mI32I32, 8, 4) &&
		swissVerifyJITSlot(mI64F64, 16, 8) &&
		swissVerifyJITSlot(mSF64, 24, 16) &&
		swissVerifyJITSlot(mSI32, 24, 16) &&
		swissVerifyJITSlot(mI64I32, 16, 8) {
		swissMapJITReady = true
	}
}

func swissMeasureStrStr(rawMap unsafe.Pointer) int {
	it, g, _ := swissStart[string, string](rawMap)
	sz := 6
	for ; g != nil; g = it.next() {
		for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
			slot := &g.slots[bits.TrailingZeros64(mask)>>3]
			sz += 8 + len(slot.key) + len(slot.elem)
		}
	}
	return sz
}

func swissMeasureMapRaw(md *mapDesc, rawMap unsafe.Pointer) (int, bool, error) {
	switch md.fast {
	case mapFastStrStr:
		return swissMeasureStrStr(rawMap), true, nil

	case mapFastStrI64:
		it, g, cnt := swissStart[string, int64](rawMap)
		vSize := 8
		if md.vIsEnum {
			vSize = 4
		}
		sz := 6 + cnt*vSize
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.key)
			}
		}
		return sz, true, nil

	case mapFastStrI32:
		it, g, cnt := swissStart[string, int32](rawMap)
		sz := 6 + cnt*4
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.key)
			}
		}
		return sz, true, nil

	case mapFastStrBool:
		it, g, cnt := swissStart[string, bool](rawMap)
		sz := 6 + cnt
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.key)
			}
		}
		return sz, true, nil

	case mapFastStrF64:
		it, g, cnt := swissStart[string, float64](rawMap)
		sz := 6 + cnt*8
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.key)
			}
		}
		return sz, true, nil

	case mapFastI64Str:
		it, g, cnt := swissStart[int64, string](rawMap)
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + cnt*kSize
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.elem)
			}
		}
		return sz, true, nil

	case mapFastI64Ptr:
		it, g, cnt := swissStart[int64, unsafe.Pointer](rawMap)
		if cnt == 0 {
			return 6, true, nil
		}
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + cnt*kSize
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					v := g.slots[bits.TrailingZeros64(mask)>>3].elem
					n, err := measureMapRaw(md.vMapDesc, v)
					if err != nil {
						return sz, true, err
					}
					sz += n
				}
			}
			return sz, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, true, err
		}
		if vProg.flatMeasure {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					v := g.slots[bits.TrailingZeros64(mask)>>3].elem
					if v == nil {
						sz++
						continue
					}
					sz += measureFlat(vProg, v)
				}
			}
			return sz, true, nil
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				v := g.slots[bits.TrailingZeros64(mask)>>3].elem
				if v == nil {
					sz++
					continue
				}
				n, err := runEncode(vProg, nil, nil, uintptr(v))
				if err != nil {
					return sz, true, err
				}
				sz += n
			}
		}
		return sz, true, nil

	case mapFastI32Ptr:
		it, g, cnt := swissStart[int32, unsafe.Pointer](rawMap)
		if cnt == 0 {
			return 6, true, nil
		}
		sz := 6 + cnt*4
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					v := g.slots[bits.TrailingZeros64(mask)>>3].elem
					n, err := measureMapRaw(md.vMapDesc, v)
					if err != nil {
						return sz, true, err
					}
					sz += n
				}
			}
			return sz, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, true, err
		}
		if vProg.flatMeasure {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					v := g.slots[bits.TrailingZeros64(mask)>>3].elem
					if v == nil {
						sz++
						continue
					}
					sz += measureFlat(vProg, v)
				}
			}
			return sz, true, nil
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				v := g.slots[bits.TrailingZeros64(mask)>>3].elem
				if v == nil {
					sz++
					continue
				}
				n, err := runEncode(vProg, nil, nil, uintptr(v))
				if err != nil {
					return sz, true, err
				}
				sz += n
			}
		}
		return sz, true, nil

	case mapFastStrPtr:
		it, g, cnt := swissStart[string, unsafe.Pointer](rawMap)
		if cnt == 0 {
			return 6, true, nil
		}
		sz := 6
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					n, err := measureMapRaw(md.vMapDesc, slot.elem)
					if err != nil {
						return sz, true, err
					}
					sz += 4 + len(slot.key) + n
				}
			}
			return sz, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, true, err
		}
		if vProg.flatMeasure {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					sz += 4 + len(slot.key)
					if slot.elem == nil {
						sz++
						continue
					}
					sz += measureFlat(vProg, slot.elem)
				}
			}
			return sz, true, nil
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 4 + len(slot.key)
				if slot.elem == nil {
					sz++
					continue
				}
				n, err := runEncode(vProg, nil, nil, uintptr(slot.elem))
				if err != nil {
					return sz, true, err
				}
				sz += n
			}
		}
		return sz, true, nil

	case mapFastI64ListPtr:
		it, g, cnt := swissStart[int64, []unsafe.Pointer](rawMap)
		if cnt == 0 {
			return 6, true, nil
		}
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		sz := 6 + cnt*(kSize+5)
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, true, err
		}
		if vProg.flatMeasure {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					for _, ep := range g.slots[bits.TrailingZeros64(mask)>>3].elem {
						if ep == nil {
							sz++
							continue
						}
						sz += measureFlat(vProg, ep)
					}
				}
			}
			return sz, true, nil
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				for _, ep := range g.slots[bits.TrailingZeros64(mask)>>3].elem {
					if ep == nil {
						sz++
						continue
					}
					n, err := runEncode(vProg, nil, nil, uintptr(ep))
					if err != nil {
						return sz, true, err
					}
					sz += n
				}
			}
		}
		return sz, true, nil

	case mapFastStrListPtr:
		it, g, cnt := swissStart[string, []unsafe.Pointer](rawMap)
		if cnt == 0 {
			return 6, true, nil
		}
		sz := 6
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return sz, true, err
		}
		if vProg.flatMeasure {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					sz += 9 + len(slot.key)
					for _, ep := range slot.elem {
						if ep == nil {
							sz++
							continue
						}
						sz += measureFlat(vProg, ep)
					}
				}
			}
			return sz, true, nil
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += 9 + len(slot.key)
				for _, ep := range slot.elem {
					if ep == nil {
						sz++
						continue
					}
					n, err := runEncode(vProg, nil, nil, uintptr(ep))
					if err != nil {
						return sz, true, err
					}
					sz += n
				}
			}
		}
		return sz, true, nil

	case mapFastStrListStr:
		it, g, cnt := swissStart[string, []string](rawMap)
		sz := 6 + cnt*9
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += len(slot.key)
				for _, s := range slot.elem {
					sz += 4 + len(s)
				}
			}
		}
		return sz, true, nil

	case mapFastStrListI64:
		it, g, cnt := swissStart[string, []int64](rawMap)
		elemSz := 8
		if md.vElemIsEnum {
			elemSz = 4
		}
		sz := 6 + cnt*9
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				sz += len(slot.key) + len(slot.elem)*elemSz
			}
		}
		return sz, true, nil

	case mapFastI64ListI64:
		it, g, cnt := swissStart[int64, []int64](rawMap)
		kSz := 8
		if md.kIsEnum {
			kSz = 4
		}
		elemSz := 8
		if md.vElemIsEnum {
			elemSz = 4
		}
		sz := 6 + cnt*(kSz+5)
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				sz += len(g.slots[bits.TrailingZeros64(mask)>>3].elem) * elemSz
			}
		}
		return sz, true, nil
	}

	return 0, false, nil
}

func swissEncodeStrStr(buf []byte, rawMap unsafe.Pointer) (int, error) {
	it, g, cnt := swissStart[string, string](rawMap)
	binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
	pos := 6
	for ; g != nil; g = it.next() {
		for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
			slot := &g.slots[bits.TrailingZeros64(mask)>>3]
			k, v := slot.key, slot.elem
			if pos+8+len(k)+len(v) > len(buf) {
				return pos, errNoMem
			}
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
			pos += 4
			pos += copy(buf[pos:], k)
			binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
			pos += 4
			pos += copy(buf[pos:], v)
		}
	}
	return pos, nil
}

func swissEncodeMapRaw(md *mapDesc, buf []byte, w thrift.NocopyWriter, rawMap unsafe.Pointer) (int, bool, error) {
	switch md.fast {
	case mapFastStrStr:
		n, err := swissEncodeStrStr(buf, rawMap)
		return n, true, err

	case mapFastStrI64:
		it, g, cnt := swissStart[string, int64](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		if md.vIsEnum {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					k, v := slot.key, slot.elem
					if pos+8+len(k) > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
					pos += 4
					pos += copy(buf[pos:], k)
					binary.BigEndian.PutUint32(buf[pos:], uint32(v))
					pos += 4
				}
			}
		} else {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					k, v := slot.key, slot.elem
					if pos+12+len(k) > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
					pos += 4
					pos += copy(buf[pos:], k)
					binary.BigEndian.PutUint64(buf[pos:], uint64(v))
					pos += 8
				}
			}
		}
		return pos, true, nil

	case mapFastStrI32:
		it, g, cnt := swissStart[string, int32](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+8+len(k) > len(buf) {
					return pos, true, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				binary.BigEndian.PutUint32(buf[pos:], uint32(v))
				pos += 4
			}
		}
		return pos, true, nil

	case mapFastStrBool:
		it, g, cnt := swissStart[string, bool](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+5+len(k) > len(buf) {
					return pos, true, errNoMem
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
		}
		return pos, true, nil

	case mapFastStrF64:
		it, g, cnt := swissStart[string, float64](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+12+len(k) > len(buf) {
					return pos, true, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				binary.BigEndian.PutUint64(buf[pos:], math.Float64bits(v))
				pos += 8
			}
		}
		return pos, true, nil

	case mapFastI64Str:
		it, g, cnt := swissStart[int64, string](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		if md.kIsEnum {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					k, v := slot.key, slot.elem
					if pos+8+len(v) > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(k))
					pos += 4
					binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
					pos += 4
					pos += copy(buf[pos:], v)
				}
			}
		} else {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					k, v := slot.key, slot.elem
					if pos+12+len(v) > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint64(buf[pos:], uint64(k))
					pos += 8
					binary.BigEndian.PutUint32(buf[pos:], uint32(len(v)))
					pos += 4
					pos += copy(buf[pos:], v)
				}
			}
		}
		return pos, true, nil

	case mapFastI64I64:
		it, g, cnt := swissStart[int64, int64](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		switch {
		case !md.kIsEnum && !md.vIsEnum:
			if pos+cnt*16 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
					binary.BigEndian.PutUint64(buf[pos+8:], uint64(slot.elem))
					pos += 16
				}
			}
		case md.kIsEnum && md.vIsEnum:
			if pos+cnt*8 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
					binary.BigEndian.PutUint32(buf[pos+4:], uint32(slot.elem))
					pos += 8
				}
			}
		case md.kIsEnum:
			if pos+cnt*12 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
					binary.BigEndian.PutUint64(buf[pos+4:], uint64(slot.elem))
					pos += 12
				}
			}
		default:
			if pos+cnt*12 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
					binary.BigEndian.PutUint32(buf[pos+8:], uint32(slot.elem))
					pos += 12
				}
			}
		}
		return pos, true, nil

	case mapFastI64I32:
		it, g, cnt := swissStart[int64, int32](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		if md.kIsEnum {
			if pos+cnt*8 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
					binary.BigEndian.PutUint32(buf[pos+4:], uint32(slot.elem))
					pos += 8
				}
			}
		} else {
			if pos+cnt*12 > len(buf) {
				return pos, true, errNoMem
			}
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
					binary.BigEndian.PutUint32(buf[pos+8:], uint32(slot.elem))
					pos += 12
				}
			}
		}
		return pos, true, nil

	case mapFastI64Ptr:
		it, g, cnt := swissStart[int64, unsafe.Pointer](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		if cnt == 0 {
			return 6, true, nil
		}
		pos := 6
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					if pos+kSize > len(buf) {
						return pos, true, errNoMem
					}
					if md.kIsEnum {
						binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
					} else {
						binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
					}
					pos += kSize
					n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, slot.elem)
					if err != nil {
						return pos + n, true, err
					}
					pos += n
				}
			}
			return pos, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, true, err
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				if pos+kSize > len(buf) {
					return pos, true, errNoMem
				}
				if md.kIsEnum {
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
				} else {
					binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
				}
				pos += kSize
				v := slot.elem
				if v == nil {
					if pos >= len(buf) {
						return pos, true, errNoMem
					}
					buf[pos] = 0
					pos++
					continue
				}
				n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
				if err != nil {
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil

	case mapFastI32Ptr:
		it, g, cnt := swissStart[int32, unsafe.Pointer](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		if cnt == 0 {
			return 6, true, nil
		}
		pos := 6
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					if pos+4 > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
					pos += 4
					n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, slot.elem)
					if err != nil {
						return pos + n, true, err
					}
					pos += n
				}
			}
			return pos, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, true, err
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				if pos+4 > len(buf) {
					return pos, true, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
				pos += 4
				v := slot.elem
				if v == nil {
					if pos >= len(buf) {
						return pos, true, errNoMem
					}
					buf[pos] = 0
					pos++
					continue
				}
				n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
				if err != nil {
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil

	case mapFastStrPtr:
		it, g, cnt := swissStart[string, unsafe.Pointer](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		if cnt == 0 {
			return 6, true, nil
		}
		pos := 6
		if md.v.T == defs.T_map {
			for ; g != nil; g = it.next() {
				for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
					slot := &g.slots[bits.TrailingZeros64(mask)>>3]
					k := slot.key
					if pos+4+len(k) > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
					pos += 4
					pos += copy(buf[pos:], k)
					n, err := encodeMapRaw(md.vMapDesc, buf[pos:], w, slot.elem)
					if err != nil {
						return pos + n, true, err
					}
					pos += n
				}
			}
			return pos, true, nil
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, true, err
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+4+len(k) > len(buf) {
					return pos, true, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				if v == nil {
					if pos >= len(buf) {
						return pos, true, errNoMem
					}
					buf[pos] = 0
					pos++
					continue
				}
				n, err := runEncode(vProg, buf[pos:], w, uintptr(v))
				if err != nil {
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil

	case mapFastI64ListPtr:
		it, g, cnt := swissStart[int64, []unsafe.Pointer](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		if cnt == 0 {
			return 6, true, nil
		}
		pos := 6
		kSize := 8
		if md.kIsEnum {
			kSize = 4
		}
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, true, err
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				if pos+kSize+5 > len(buf) {
					return pos, true, errNoMem
				}
				if md.kIsEnum {
					binary.BigEndian.PutUint32(buf[pos:], uint32(slot.key))
				} else {
					binary.BigEndian.PutUint64(buf[pos:], uint64(slot.key))
				}
				pos += kSize
				list := slot.elem
				buf[pos] = byte(defs.T_struct)
				binary.BigEndian.PutUint32(buf[pos+1:], uint32(len(list)))
				pos += 5
				for _, ep := range list {
					if ep == nil {
						if pos >= len(buf) {
							return pos, true, errNoMem
						}
						buf[pos] = 0
						pos++
						continue
					}
					n, err := runEncode(vProg, buf[pos:], w, uintptr(ep))
					if err != nil {
						return pos + n, true, err
					}
					pos += n
				}
			}
		}
		return pos, true, nil

	case mapFastStrListPtr:
		it, g, cnt := swissStart[string, []unsafe.Pointer](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		if cnt == 0 {
			return 6, true, nil
		}
		pos := 6
		vProg, err := md.resolveEncProg(false)
		if err != nil {
			return pos, true, err
		}
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, list := slot.key, slot.elem
				if pos+9+len(k) > len(buf) {
					return pos, true, errNoMem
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
							return pos, true, errNoMem
						}
						buf[pos] = 0
						pos++
						continue
					}
					n, err := runEncode(vProg, buf[pos:], w, uintptr(ep))
					if err != nil {
						return pos + n, true, err
					}
					pos += n
				}
			}
		}
		return pos, true, nil

	case mapFastStrListStr:
		it, g, cnt := swissStart[string, []string](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+4+len(k) > len(buf) {
					return pos, true, errNoMem
				}
				binary.BigEndian.PutUint32(buf[pos:], uint32(len(k)))
				pos += 4
				pos += copy(buf[pos:], k)
				n, err := encodeStrSlice(buf[pos:], v, md.vIsSet)
				if err != nil {
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil

	case mapFastStrListI64:
		it, g, cnt := swissStart[string, []int64](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if pos+4+len(k) > len(buf) {
					return pos, true, errNoMem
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
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil

	case mapFastI64ListI64:
		it, g, cnt := swissStart[int64, []int64](rawMap)
		binary.BigEndian.PutUint32(buf[2:], uint32(cnt))
		pos := 6
		for ; g != nil; g = it.next() {
			for mask := (^g.ctrls) & swissBitsetMSB; mask != 0; mask &= mask - 1 {
				slot := &g.slots[bits.TrailingZeros64(mask)>>3]
				k, v := slot.key, slot.elem
				if md.kIsEnum {
					if pos+4 > len(buf) {
						return pos, true, errNoMem
					}
					binary.BigEndian.PutUint32(buf[pos:], uint32(int32(k)))
					pos += 4
				} else {
					if pos+8 > len(buf) {
						return pos, true, errNoMem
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
					return pos + n, true, err
				}
				pos += n
			}
		}
		return pos, true, nil
	}

	return 0, false, nil
}
