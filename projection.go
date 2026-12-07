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

package frugal

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
)

const (
	projMaxFastID = 64
	projMaxDepth  = 64
)

var (
	errProjNilTarget   = errors.New("frugal: DecodeProjected target must be a non-nil struct pointer")
	errProjNilMask     = errors.New("frugal: DecodeProjected mask must not be nil")
	errProjNegLength   = errors.New("frugal: negative length in Thrift wire data")
	errProjDepthLimit  = errors.New("frugal: skip depth limit exceeded")
	errProjInvalidType = errors.New("frugal: invalid Thrift wire type")
)

// FieldMask specifies which Thrift field IDs to extract during DecodeProjected.
// It supports optional nested struct projection via WithSubMask and selective
// map[string]string key extraction via WithMapKeys. A FieldMask is immutable
// once created and safe for concurrent reuse across goroutines.
type FieldMask struct {
	ids       []uint16
	fastBits  uint64                // bitmask for field IDs 0..63
	extraSet  map[uint16]struct{}   // field IDs >= 64
	subMasks  map[uint16]*FieldMask // optional nested struct masks (nil when unused)
	mapKeys   map[uint16][]string   // optional map[string]string key filters (nil when unused)
	noCopy    bool                  // zero-copy strings/[]byte referencing buf directly
	earlyExit bool                  // stop scanning as soon as all masked fields are decoded
	hasNested bool                  // true when subMasks or mapKeys is configured
}

// MaskOption configures a FieldMask.
type MaskOption func(*FieldMask)

// WithMaskCopy disables zero-copy string/binary slicing and copies decoded
// strings and byte slices into fresh heap memory.
func WithMaskCopy() MaskOption {
	return func(m *FieldMask) { m.noCopy = false }
}

// WithFullFrameScan disables early exit so DecodeProjected scans until the
// Thrift STOP byte, returning the full struct wire length and honoring
// last-write-wins for duplicate field IDs.
func WithFullFrameScan() MaskOption {
	return func(m *FieldMask) { m.earlyExit = false }
}

// WithSubMask attaches a nested FieldMask to struct field fieldID, enabling
// recursive projection and early exit inside nested structs. It automatically
// includes fieldID in the parent FieldMask.
func WithSubMask(fieldID uint16, sub *FieldMask) MaskOption {
	return func(m *FieldMask) {
		m.addFieldID(fieldID)
		if sub != nil {
			if m.subMasks == nil {
				m.subMasks = make(map[uint16]*FieldMask)
			}
			m.subMasks[fieldID] = sub
			m.hasNested = true
		}
	}
}

// WithMapKeys configures selective key extraction for a map[string]string
// field with the given fieldID, skipping unselected map entries in O(1)
// without allocating. It automatically includes fieldID in the parent FieldMask.
func WithMapKeys(fieldID uint16, keys ...string) MaskOption {
	return func(m *FieldMask) {
		m.addFieldID(fieldID)
		if m.mapKeys == nil {
			m.mapKeys = make(map[uint16][]string)
		}
		dedup := m.mapKeys[fieldID]
		if dedup == nil {
			dedup = make([]string, 0, len(keys))
		}
		for _, k := range keys {
			found := false
			for _, existing := range dedup {
				if existing == k {
					found = true
					break
				}
			}
			if !found {
				dedup = append(dedup, k)
			}
		}
		m.mapKeys[fieldID] = dedup
		m.hasNested = true
	}
}

func (m *FieldMask) addFieldID(id uint16) {
	if id < projMaxFastID {
		bit := uint64(1) << id
		if m.fastBits&bit != 0 {
			return
		}
		m.fastBits |= bit
		m.ids = append(m.ids, id)
		return
	}
	if m.extraSet == nil {
		m.extraSet = make(map[uint16]struct{})
	} else if _, dup := m.extraSet[id]; dup {
		return
	}
	m.extraSet[id] = struct{}{}
	m.ids = append(m.ids, id)
}

// NewFieldMask builds a reusable FieldMask for the given Thrift field IDs.
// By default, zero-copy slicing and early-exit scanning are enabled for
// maximum speed and 0 allocs/op on scalar/string/binary fields.
func NewFieldMask(fieldIDs []uint16, opts ...MaskOption) *FieldMask {
	m := &FieldMask{
		noCopy:    true,
		earlyExit: true,
	}
	for _, id := range fieldIDs {
		m.addFieldID(id)
	}
	for _, fn := range opts {
		fn(m)
	}
	return m
}

var projMapStrStrType = reflect.TypeOf((map[string]string)(nil))

// projField is a pre-resolved descriptor for one struct field.
type projField struct {
	offset      uintptr
	elemTypeKey uintptr
	wireTag     defs.Tag
	defTag      defs.Tag
	elemTag     defs.Tag // for T_pointer: underlying tag
	elemType    reflect.Type
	isPtr       bool
	isEnum      bool
	isBinary    bool
	isMapStrStr bool
	present     bool
}

type projStructPlan struct {
	rt     reflect.Type
	fast   [projMaxFastID]projField // O(1) lookup for field IDs 0..63
	extra  map[uint16]projField     // fallback for field IDs >= 64
}

// --- Lock-free inlined cache: ptrTypeKey -> *projStructPlan ---

type projCacheEntry struct {
	key uintptr
	val unsafe.Pointer
}

type projCacheTable struct {
	mask uint32
	n    uint32
	ents []projCacheEntry
}

var (
	projCacheMu  sync.Mutex
	projCachePtr unsafe.Pointer
)

func init() {
	t := &projCacheTable{
		mask: 1023,
		ents: make([]projCacheEntry, 1024),
	}
	atomic.StorePointer(&projCachePtr, unsafe.Pointer(t))
}

func projGetPlanFast(k uintptr) (*projStructPlan, bool) {
	t := (*projCacheTable)(atomic.LoadPointer(&projCachePtr))
	e := &t.ents[uint32((k>>4)^(k>>14))&t.mask]
	if atomic.LoadUintptr(&e.key) == k {
		return (*projStructPlan)(e.val), true
	}
	return nil, false
}

//go:noinline
func projGetOrBuildPlan(ptrKey uintptr, val interface{}) (*projStructPlan, error) {
	if plan, ok := projProbePlan(ptrKey); ok {
		return plan, nil
	}
	vt := reflect.TypeOf(val)
	if vt == nil || vt.Kind() != reflect.Pointer || vt.Elem().Kind() != reflect.Struct {
		return nil, errProjNilTarget
	}
	return projBuildAndCachePlan(ptrKey, vt.Elem())
}

//go:noinline
func projGetOrBuildPlanByType(typeKey uintptr, rt reflect.Type) (*projStructPlan, error) {
	if plan, ok := projProbePlan(typeKey); ok {
		return plan, nil
	}
	if rt == nil || rt.Kind() != reflect.Struct {
		return nil, errProjNilTarget
	}
	return projBuildAndCachePlan(typeKey, rt)
}

func projProbePlan(key uintptr) (*projStructPlan, bool) {
	t := (*projCacheTable)(atomic.LoadPointer(&projCachePtr))
	idx := uint32((key>>4)^(key>>14)) & t.mask
	for i := uint32(0); i <= t.mask; i++ {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == key {
			return (*projStructPlan)(t.ents[idx].val), true
		}
		if ek == 0 {
			break
		}
		idx = (idx + 1) & t.mask
	}
	return nil, false
}

func projBuildAndCachePlan(cacheKey uintptr, rt reflect.Type) (*projStructPlan, error) {
	projCacheMu.Lock()
	defer projCacheMu.Unlock()

	if plan, ok := projProbePlan(cacheKey); ok {
		return plan, nil
	}

	fvs, err := defs.ResolveFields(rt)
	if err != nil {
		return nil, err
	}
	plan := &projStructPlan{rt: rt}
	for _, fv := range fvs {
		pf := projField{
			offset:      uintptr(fv.F),
			wireTag:     fv.Type.Tag(),
			defTag:      fv.Type.T,
			isPtr:       fv.Type.T == defs.T_pointer,
			isEnum:      fv.Type.IsEnum(),
			isBinary:    fv.Type.T == defs.T_binary || (fv.Type.T == defs.T_pointer && fv.Type.V.T == defs.T_binary),
			isMapStrStr: fv.Type.T == defs.T_map && fv.Type.S == projMapStrStrType,
			present:     true,
		}
		if pf.isPtr {
			pf.elemTag = fv.Type.V.T
			pf.elemType = fv.Type.V.S
		} else {
			pf.elemTag = fv.Type.T
			pf.elemType = fv.Type.S
		}
		if pf.elemType != nil {
			pf.elemTypeKey = uintptr((*projEface)(unsafe.Pointer(&pf.elemType)).data)
		}
		if fv.ID < projMaxFastID {
			plan.fast[fv.ID] = pf
		} else {
			if plan.extra == nil {
				plan.extra = make(map[uint16]projField)
			}
			plan.extra[fv.ID] = pf
		}
	}

	t := (*projCacheTable)(atomic.LoadPointer(&projCachePtr))
	if int(t.n+1)*2 > len(t.ents) {
		nt := &projCacheTable{
			mask: uint32(len(t.ents)*2 - 1),
			ents: make([]projCacheEntry, len(t.ents)*2),
		}
		for i := range t.ents {
			if ek := atomic.LoadUintptr(&t.ents[i].key); ek != 0 {
				projInsert(nt, ek, (*projStructPlan)(t.ents[i].val))
			}
		}
		projInsert(nt, cacheKey, plan)
		atomic.StorePointer(&projCachePtr, unsafe.Pointer(nt))
	} else {
		projInsert(t, cacheKey, plan)
	}
	return plan, nil
}

func projInsert(t *projCacheTable, k uintptr, p *projStructPlan) {
	idx := uint32((k>>4)^(k>>14)) & t.mask
	for {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			return
		}
		if ek == 0 {
			t.ents[idx].val = unsafe.Pointer(p)
			t.n++
			atomic.StoreUintptr(&t.ents[idx].key, k)
			return
		}
		idx = (idx + 1) & t.mask
	}
}

type projEface struct {
	typ  uintptr
	data unsafe.Pointer
}

// DecodeProjected deserializes only the fields selected by mask (including
// nested structs via WithSubMask and selective map[string]string keys via
// WithMapKeys) from buf into val (a non-nil pointer to a Thrift struct),
// skipping all unselected fields with zero heap allocations.
//
// By default, projected strings and binary slices may refer to buf. Keep buf
// unchanged and out of reuse until those values are no longer used. Use
// WithMaskCopy when the caller needs to reuse buf while keeping the result.
//
// When mask has early-exit enabled (default), decoding stops immediately once
// all masked fields have been extracted, avoiding scanning the remainder of
// large payloads. The returned count is the wire offset where scanning stops.
// Use WithFullFrameScan when the caller needs the complete struct length.
func DecodeProjected(buf []byte, val interface{}, mask *FieldMask) (int, error) {
	if mask == nil {
		return 0, errProjNilMask
	}
	ef := (*projEface)(unsafe.Pointer(&val))
	if ef.typ == 0 || ef.data == nil {
		return 0, errProjNilTarget
	}
	plan, ok := projGetPlanFast(ef.typ)
	if !ok {
		var err error
		plan, err = projGetOrBuildPlan(ef.typ, val)
		if err != nil {
			return 0, err
		}
	}

	if mask.hasNested {
		return decodeProjNested(buf, val, ef.data, plan, mask)
	}

	wantCount := len(mask.ids)
	if wantCount == 0 && mask.earlyExit {
		return 0, nil
	}

	base := ef.data
	pos := 0
	n := len(buf)
	var seenFast uint64
	var seenExtraBuf [8]uint16
	seenExtraLen := 0
	var seenExtraMap map[uint16]struct{}
	found := 0

	for {
		if pos >= n {
			return pos, io.ErrUnexpectedEOF
		}
		wireTag := defs.Tag(buf[pos])
		if wireTag == 0 {
			pos++
			runtime.KeepAlive(val)
			return pos, nil
		}
		if pos+3 > n {
			return pos, io.ErrUnexpectedEOF
		}
		fid := binary.BigEndian.Uint16(buf[pos+1:])
		pos += 3

		// Check if fid is in mask.
		var wanted bool
		var pf *projField
		if fid < projMaxFastID {
			if (mask.fastBits & (uint64(1) << fid)) != 0 {
				wanted = true
				if plan.fast[fid].present {
					pf = &plan.fast[fid]
				}
			}
		} else if mask.extraSet != nil {
			if _, ok := mask.extraSet[fid]; ok {
				wanted = true
				if f, ok2 := plan.extra[fid]; ok2 {
					pf = &f
				}
			}
		}

		if !wanted || pf == nil || pf.wireTag != wireTag {
			var err error
			pos, err = skipWireValue(buf, pos, wireTag, projMaxDepth)
			if err != nil {
				return pos, err
			}
			continue
		}

		// Decode the wanted field!
		var err error
		pos, err = decodeProjField(buf, pos, base, pf, mask.noCopy, projMaxDepth)
		if err != nil {
			return pos, err
		}

		// Track completion for early exit.
		if mask.earlyExit {
			if fid < projMaxFastID {
				bit := uint64(1) << fid
				if seenFast&bit == 0 {
					seenFast |= bit
					found++
					if found == wantCount {
						runtime.KeepAlive(val)
						return pos, nil
					}
				}
			} else {
				already := false
				if seenExtraMap != nil {
					_, already = seenExtraMap[fid]
				} else {
					for i := 0; i < seenExtraLen; i++ {
						if seenExtraBuf[i] == fid {
							already = true
							break
						}
					}
				}
				if !already {
					if seenExtraMap != nil {
						seenExtraMap[fid] = struct{}{}
					} else if seenExtraLen < len(seenExtraBuf) {
						seenExtraBuf[seenExtraLen] = fid
						seenExtraLen++
					} else {
						seenExtraMap = make(map[uint16]struct{}, len(mask.extraSet))
						for i := 0; i < seenExtraLen; i++ {
							seenExtraMap[seenExtraBuf[i]] = struct{}{}
						}
						seenExtraMap[fid] = struct{}{}
					}
					found++
					if found == wantCount {
						runtime.KeepAlive(val)
						return pos, nil
					}
				}
			}
		}
	}
}

//go:noinline
func decodeProjNested(buf []byte, val interface{}, base unsafe.Pointer, plan *projStructPlan, mask *FieldMask) (int, error) {
	pos, err := decodeProjStruct(buf, 0, base, plan, mask, mask.earlyExit, mask.noCopy, projMaxDepth)
	runtime.KeepAlive(val)
	return pos, err
}

func decodeProjStruct(buf []byte, pos int, base unsafe.Pointer, plan *projStructPlan, mask *FieldMask, earlyExit bool, noCopy bool, depth int) (int, error) {
	if depth <= 0 {
		return pos, errProjDepthLimit
	}
	wantCount := len(mask.ids)
	if wantCount == 0 && earlyExit {
		return pos, nil
	}

	n := len(buf)
	var seenFast uint64
	var seenExtraBuf [8]uint16
	seenExtraLen := 0
	var seenExtraMap map[uint16]struct{}
	found := 0

	for {
		if pos >= n {
			return pos, io.ErrUnexpectedEOF
		}
		wireTag := defs.Tag(buf[pos])
		if wireTag == 0 {
			return pos + 1, nil
		}
		if pos+3 > n {
			return pos, io.ErrUnexpectedEOF
		}
		fid := binary.BigEndian.Uint16(buf[pos+1:])
		pos += 3

		// Check if fid is in mask.
		var wanted bool
		var pf *projField
		if fid < projMaxFastID {
			if (mask.fastBits & (uint64(1) << fid)) != 0 {
				wanted = true
				if plan.fast[fid].present {
					pf = &plan.fast[fid]
				}
			}
		} else if mask.extraSet != nil {
			if _, ok := mask.extraSet[fid]; ok {
				wanted = true
				if f, ok2 := plan.extra[fid]; ok2 {
					pf = &f
				}
			}
		}

		if !wanted || pf == nil || pf.wireTag != wireTag {
			switch wireTag {
			case defs.T_bool, defs.T_i8:
				if pos+1 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos++
			case defs.T_i16:
				if pos+2 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 2
			case defs.T_i32:
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 4
			case defs.T_i64, defs.T_double:
				if pos+8 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 8
			case defs.T_string:
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if l < 0 {
					return pos, errProjNegLength
				}
				if pos+l > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += l
			default:
				var err error
				pos, err = skipWireValue(buf, pos, wireTag, depth)
				if err != nil {
					return pos, err
				}
			}
			continue
		}

		// Decode the wanted field!
		var err error
		if wireTag == defs.T_struct && mask.subMasks != nil {
			if sub := mask.subMasks[fid]; sub != nil {
				rem := wantCount - found
				if earlyExit && !projFieldAlreadySeen(fid, seenFast, &seenExtraBuf, seenExtraLen, seenExtraMap) {
					rem--
				}
				subEarlyExit := earlyExit && sub.earlyExit && rem == 0
				subNoCopy := noCopy && sub.noCopy
				pos, err = decodeProjSubStruct(buf, pos, base, pf, sub, subEarlyExit, subNoCopy, depth-1)
			} else {
				pos, err = decodeProjField(buf, pos, base, pf, noCopy, depth)
			}
		} else if wireTag == defs.T_map && mask.mapKeys != nil {
			if wantKeys, ok := mask.mapKeys[fid]; ok {
				rem := wantCount - found
				if earlyExit && !projFieldAlreadySeen(fid, seenFast, &seenExtraBuf, seenExtraLen, seenExtraMap) {
					rem--
				}
				mapEarlyExit := earlyExit && rem == 0
				pos, err = decodeProjMapStrStr(buf, pos, unsafe.Add(base, pf.offset), pf, wantKeys, mapEarlyExit, noCopy, depth)
			} else {
				pos, err = decodeProjField(buf, pos, base, pf, noCopy, depth)
			}
		} else {
			pos, err = decodeProjField(buf, pos, base, pf, noCopy, depth)
		}
		if err != nil {
			return pos, err
		}

		// Track completion for early exit.
		if earlyExit {
			if fid < projMaxFastID {
				bit := uint64(1) << fid
				if seenFast&bit == 0 {
					seenFast |= bit
					found++
					if found == wantCount {
						return pos, nil
					}
				}
			} else {
				already := false
				if seenExtraMap != nil {
					_, already = seenExtraMap[fid]
				} else {
					for i := 0; i < seenExtraLen; i++ {
						if seenExtraBuf[i] == fid {
							already = true
							break
						}
					}
				}
				if !already {
					if seenExtraMap != nil {
						seenExtraMap[fid] = struct{}{}
					} else if seenExtraLen < len(seenExtraBuf) {
						seenExtraBuf[seenExtraLen] = fid
						seenExtraLen++
					} else {
						seenExtraMap = make(map[uint16]struct{}, len(mask.extraSet))
						for i := 0; i < seenExtraLen; i++ {
							seenExtraMap[seenExtraBuf[i]] = struct{}{}
						}
						seenExtraMap[fid] = struct{}{}
					}
					found++
					if found == wantCount {
						return pos, nil
					}
				}
			}
		}
	}
}

func projFieldAlreadySeen(fid uint16, seenFast uint64, seenExtraBuf *[8]uint16, seenExtraLen int, seenExtraMap map[uint16]struct{}) bool {
	if fid < projMaxFastID {
		return (seenFast & (uint64(1) << fid)) != 0
	}
	if seenExtraMap != nil {
		_, ok := seenExtraMap[fid]
		return ok
	}
	for i := 0; i < seenExtraLen; i++ {
		if seenExtraBuf[i] == fid {
			return true
		}
	}
	return false
}

func decodeProjSubStruct(buf []byte, pos int, base unsafe.Pointer, pf *projField, sub *FieldMask, earlyExit bool, noCopy bool, depth int) (int, error) {
	dst := unsafe.Add(base, pf.offset)
	if pf.isPtr {
		ptrSlot := (*unsafe.Pointer)(dst)
		subPtr := *ptrSlot
		if subPtr == nil {
			subPtr = reflect.New(pf.elemType).UnsafePointer()
			*ptrSlot = subPtr
		}
		dst = subPtr
	}
	subPlan, ok := projGetPlanFast(pf.elemTypeKey)
	if !ok {
		var err error
		subPlan, err = projGetOrBuildPlanByType(pf.elemTypeKey, pf.elemType)
		if err != nil {
			return pos, err
		}
	}
	return decodeProjStruct(buf, pos, dst, subPlan, sub, earlyExit, noCopy, depth)
}

func decodeProjMapStrStr(buf []byte, pos int, dst unsafe.Pointer, pf *projField, wantKeys []string, earlyExit bool, noCopy bool, depth int) (int, error) {
	if !pf.isMapStrStr {
		return skipWireValue(buf, pos, defs.T_map, depth)
	}
	n := len(buf)
	if pos+6 > n {
		return pos, io.ErrUnexpectedEOF
	}
	kt := defs.Tag(buf[pos])
	vt := defs.Tag(buf[pos+1])
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+2:])))
	if cnt < 0 {
		return pos + 6, errProjNegLength
	}
	if kt != defs.T_string || vt != defs.T_string {
		return skipWireValue(buf, pos, defs.T_map, depth)
	}
	pos += 6

	wantLen := len(wantKeys)
	mapSlot := (*map[string]string)(dst)
	m := *mapSlot
	if len(m) > 0 {
		for k := range m {
			delete(m, k)
		}
	}
	if wantLen == 0 {
		if earlyExit {
			return pos, nil
		}
		for i := 0; i < cnt; i++ {
			if pos+4 > n {
				return pos, io.ErrUnexpectedEOF
			}
			kLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if kLen < 0 {
				return pos, errProjNegLength
			}
			if pos+kLen > n {
				return pos, io.ErrUnexpectedEOF
			}
			pos += kLen
			if pos+4 > n {
				return pos, io.ErrUnexpectedEOF
			}
			vLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if vLen < 0 {
				return pos, errProjNegLength
			}
			if pos+vLen > n {
				return pos, io.ErrUnexpectedEOF
			}
			pos += vLen
		}
		return pos, nil
	}

	// Fast path for single-key lookup (e.g. trace/routing header):
	// hoist key & length outside loop so mismatches reject in 1 integer compare.
	if wantLen == 1 {
		wk0 := wantKeys[0]
		wk0Len := len(wk0)
		for i := 0; i < cnt; i++ {
			if pos+4 > n {
				return pos, io.ErrUnexpectedEOF
			}
			kLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if uint(kLen) > uint(n-pos) {
				if kLen < 0 {
					return pos, errProjNegLength
				}
				return pos, io.ErrUnexpectedEOF
			}
			matched := kLen == wk0Len && string(buf[pos:pos+kLen]) == wk0
			pos += kLen

			if pos+4 > n {
				return pos, io.ErrUnexpectedEOF
			}
			vLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if uint(vLen) > uint(n-pos) {
				if vLen < 0 {
					return pos, errProjNegLength
				}
				return pos, io.ErrUnexpectedEOF
			}
			if !matched {
				pos += vLen
				continue
			}

			var valStr string
			if vLen == 0 {
				valStr = ""
			} else if noCopy {
				valStr = unsafe.String(&buf[pos], vLen)
			} else {
				valStr = string(buf[pos : pos+vLen])
			}
			pos += vLen

			if m == nil {
				m = make(map[string]string, 1)
				*mapSlot = m
			}
			m[wk0] = valStr
			if earlyExit {
				return pos, nil
			}
		}
		return pos, nil
	}

	var matchedBits uint64
	var matchedExtra map[int]struct{}
	matchedCount := 0

	for i := 0; i < cnt; i++ {
		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		kLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if kLen < 0 {
			return pos, errProjNegLength
		}
		if pos+kLen > n {
			return pos, io.ErrUnexpectedEOF
		}
		kBytes := buf[pos : pos+kLen]
		pos += kLen

		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		vLen := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if vLen < 0 {
			return pos, errProjNegLength
		}
		if pos+vLen > n {
			return pos, io.ErrUnexpectedEOF
		}

		matchIdx := -1
		for j, wk := range wantKeys {
			if len(wk) == kLen && string(kBytes) == wk {
				matchIdx = j
				break
			}
		}
		if matchIdx < 0 {
			pos += vLen
			continue
		}

		var valStr string
		if vLen == 0 {
			valStr = ""
		} else if noCopy {
			valStr = unsafe.String(&buf[pos], vLen)
		} else {
			valStr = string(buf[pos : pos+vLen])
		}
		pos += vLen

		if m == nil {
			m = make(map[string]string, wantLen)
			*mapSlot = m
		}
		m[wantKeys[matchIdx]] = valStr

		if earlyExit {
			if matchIdx < 64 {
				bit := uint64(1) << uint(matchIdx)
				if matchedBits&bit == 0 {
					matchedBits |= bit
					matchedCount++
					if matchedCount == wantLen {
						return pos, nil
					}
				}
			} else {
				if matchedExtra == nil {
					matchedExtra = make(map[int]struct{}, wantLen-64)
				}
				if _, dup := matchedExtra[matchIdx]; !dup {
					matchedExtra[matchIdx] = struct{}{}
					matchedCount++
					if matchedCount == wantLen {
						return pos, nil
					}
				}
			}
		}
	}
	return pos, nil
}

func decodeProjField(buf []byte, pos int, base unsafe.Pointer, pf *projField, noCopy bool, depth int) (int, error) {
	dst := unsafe.Add(base, pf.offset)
	n := len(buf)

	if pf.isPtr {
		// Handle pointer to struct via full DecodeObject on the sub-struct.
		if pf.elemTag == defs.T_struct {
			ptrSlot := (*unsafe.Pointer)(dst)
			sub := *ptrSlot
			if sub == nil {
				rv := reflect.New(pf.elemType)
				sub = rv.UnsafePointer()
				*ptrSlot = sub
				consumed, err := DecodeObject(buf[pos:], rv.Interface())
				return pos + consumed, err
			}
			rv := reflect.NewAt(pf.elemType, sub)
			consumed, err := DecodeObject(buf[pos:], rv.Interface())
			return pos + consumed, err
		}
		// Pointer to scalar / string / binary.
		ptrSlot := (*unsafe.Pointer)(dst)
		elemPtr := *ptrSlot
		if elemPtr == nil {
			elemPtr = reflect.New(pf.elemType).UnsafePointer()
			*ptrSlot = elemPtr
		}
		dst = elemPtr
	}

	switch pf.wireTag {
	case defs.T_bool:
		if pos+1 > n {
			return pos, io.ErrUnexpectedEOF
		}
		*(*bool)(dst) = buf[pos] != 0
		return pos + 1, nil
	case defs.T_i8:
		if pos+1 > n {
			return pos, io.ErrUnexpectedEOF
		}
		*(*int8)(dst) = int8(buf[pos])
		return pos + 1, nil
	case defs.T_i16:
		if pos+2 > n {
			return pos, io.ErrUnexpectedEOF
		}
		*(*int16)(dst) = int16(binary.BigEndian.Uint16(buf[pos:]))
		return pos + 2, nil
	case defs.T_i32:
		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		v := int32(binary.BigEndian.Uint32(buf[pos:]))
		if pf.isEnum {
			*(*int64)(dst) = int64(v)
		} else {
			*(*int32)(dst) = v
		}
		return pos + 4, nil
	case defs.T_i64:
		if pos+8 > n {
			return pos, io.ErrUnexpectedEOF
		}
		*(*int64)(dst) = int64(binary.BigEndian.Uint64(buf[pos:]))
		return pos + 8, nil
	case defs.T_double:
		if pos+8 > n {
			return pos, io.ErrUnexpectedEOF
		}
		*(*float64)(dst) = math.Float64frombits(binary.BigEndian.Uint64(buf[pos:]))
		return pos + 8, nil
	case defs.T_string:
		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if l < 0 {
			return pos, errProjNegLength
		}
		if pos+l > n {
			return pos, io.ErrUnexpectedEOF
		}
		if pf.isBinary {
			if l == 0 {
				*(*[]byte)(dst) = []byte{}
			} else if noCopy {
				*(*[]byte)(dst) = buf[pos : pos+l : pos+l]
			} else {
				cp := make([]byte, l)
				copy(cp, buf[pos:pos+l])
				*(*[]byte)(dst) = cp
			}
		} else {
			if l == 0 {
				*(*string)(dst) = ""
			} else if noCopy {
				*(*string)(dst) = unsafe.String(&buf[pos], l)
			} else {
				*(*string)(dst) = string(buf[pos : pos+l])
			}
		}
		return pos + l, nil
	case defs.T_struct:
		rv := reflect.NewAt(pf.elemType, dst)
		consumed, err := DecodeObject(buf[pos:], rv.Interface())
		return pos + consumed, err
	default:
		// Complex container (list/set/map) selected in mask: skip wire value.
		return skipWireValue(buf, pos, pf.wireTag, depth)
	}
}

var projFixedWireSize = [16]int{
	defs.T_bool:   1,
	defs.T_i8:     1,
	defs.T_double: 8,
	defs.T_i16:    2,
	defs.T_i32:    4,
	defs.T_i64:    8,
}

// skipWireValue skips one Thrift Binary value starting at buf[pos:] with O(1)
// fast paths for strings, fixed-size lists/sets, and fixed-size maps.
func skipWireValue(buf []byte, pos int, tag defs.Tag, depth int) (int, error) {
	if depth <= 0 {
		return pos, errProjDepthLimit
	}
	n := len(buf)
	switch tag {
	case defs.T_bool, defs.T_i8:
		if pos+1 > n {
			return pos, io.ErrUnexpectedEOF
		}
		return pos + 1, nil
	case defs.T_i16:
		if pos+2 > n {
			return pos, io.ErrUnexpectedEOF
		}
		return pos + 2, nil
	case defs.T_i32:
		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		return pos + 4, nil
	case defs.T_i64, defs.T_double:
		if pos+8 > n {
			return pos, io.ErrUnexpectedEOF
		}
		return pos + 8, nil
	case defs.T_string:
		if pos+4 > n {
			return pos, io.ErrUnexpectedEOF
		}
		l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if l < 0 {
			return pos, errProjNegLength
		}
		if pos+l > n {
			return pos, io.ErrUnexpectedEOF
		}
		return pos + l, nil
	case defs.T_struct:
		for {
			if pos >= n {
				return pos, io.ErrUnexpectedEOF
			}
			ft := defs.Tag(buf[pos])
			if ft == 0 {
				return pos + 1, nil
			}
			if depth <= 1 {
				return pos, errProjDepthLimit
			}
			if pos+3 > n {
				return pos, io.ErrUnexpectedEOF
			}
			pos += 3
			switch ft {
			case defs.T_bool, defs.T_i8:
				if pos+1 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos++
			case defs.T_i16:
				if pos+2 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 2
			case defs.T_i32:
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 4
			case defs.T_i64, defs.T_double:
				if pos+8 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += 8
			case defs.T_string:
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if l < 0 {
					return pos, errProjNegLength
				}
				if pos+l > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += l
			default:
				var err error
				pos, err = skipWireValue(buf, pos, ft, depth-1)
				if err != nil {
					return pos, err
				}
			}
		}
	case defs.T_list, defs.T_set:
		if pos+5 > n {
			return pos, io.ErrUnexpectedEOF
		}
		et := defs.Tag(buf[pos])
		cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
		pos += 5
		if cnt < 0 {
			return pos, errProjNegLength
		}
		if int(et) < len(projFixedWireSize) {
			if sz := projFixedWireSize[et]; sz > 0 {
				if cnt > (n-pos)/sz {
					return pos, io.ErrUnexpectedEOF
				}
				return pos + cnt*sz, nil
			}
		}
		if et == defs.T_string {
			for i := 0; i < cnt; i++ {
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if uint(l) > uint(n-pos) {
					if l < 0 {
						return pos, errProjNegLength
					}
					return pos, io.ErrUnexpectedEOF
				}
				pos += l
			}
			return pos, nil
		}
		if et == defs.T_struct {
			if cnt > 0 && depth <= 1 {
				return pos, errProjDepthLimit
			}
			for i := 0; i < cnt; i++ {
				for {
					if pos >= n {
						return pos, io.ErrUnexpectedEOF
					}
					ft := defs.Tag(buf[pos])
					if ft == 0 {
						pos++
						break
					}
					if depth <= 2 {
						return pos, errProjDepthLimit
					}
					if pos+3 > n {
						return pos, io.ErrUnexpectedEOF
					}
					pos += 3
					switch ft {
					case defs.T_bool, defs.T_i8:
						if pos+1 > n {
							return pos, io.ErrUnexpectedEOF
						}
						pos++
					case defs.T_i16:
						if pos+2 > n {
							return pos, io.ErrUnexpectedEOF
						}
						pos += 2
					case defs.T_i32:
						if pos+4 > n {
							return pos, io.ErrUnexpectedEOF
						}
						pos += 4
					case defs.T_i64, defs.T_double:
						if pos+8 > n {
							return pos, io.ErrUnexpectedEOF
						}
						pos += 8
					case defs.T_string:
						if pos+4 > n {
							return pos, io.ErrUnexpectedEOF
						}
						l := int(int32(binary.BigEndian.Uint32(buf[pos:])))
						pos += 4
						if uint(l) > uint(n-pos) {
							if l < 0 {
								return pos, errProjNegLength
							}
							return pos, io.ErrUnexpectedEOF
						}
						pos += l
					default:
						var err error
						pos, err = skipWireValue(buf, pos, ft, depth-2)
						if err != nil {
							return pos, err
						}
					}
				}
			}
			return pos, nil
		}
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = skipWireValue(buf, pos, et, depth-1)
			if err != nil {
				return pos, err
			}
		}
		return pos, nil
	case defs.T_map:
		if pos+6 > n {
			return pos, io.ErrUnexpectedEOF
		}
		kt := defs.Tag(buf[pos])
		vt := defs.Tag(buf[pos+1])
		cnt := int(int32(binary.BigEndian.Uint32(buf[pos+2:])))
		pos += 6
		if cnt < 0 {
			return pos, errProjNegLength
		}
		ks, vs := 0, 0
		if int(kt) < len(projFixedWireSize) {
			ks = projFixedWireSize[kt]
		}
		if int(vt) < len(projFixedWireSize) {
			vs = projFixedWireSize[vt]
		}
		if ks > 0 && vs > 0 {
			pair := ks + vs
			if cnt > (n-pos)/pair {
				return pos, io.ErrUnexpectedEOF
			}
			return pos + cnt*pair, nil
		}
		if kt == defs.T_string && vt == defs.T_string {
			for i := 0; i < cnt; i++ {
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				kl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if uint(kl) > uint(n-pos) {
					if kl < 0 {
						return pos, errProjNegLength
					}
					return pos, io.ErrUnexpectedEOF
				}
				pos += kl
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				vl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if uint(vl) > uint(n-pos) {
					if vl < 0 {
						return pos, errProjNegLength
					}
					return pos, io.ErrUnexpectedEOF
				}
				pos += vl
			}
			return pos, nil
		}
		if ks > 0 && vt == defs.T_string {
			for i := 0; i < cnt; i++ {
				if pos+ks+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += ks
				vl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if vl < 0 {
					return pos, errProjNegLength
				}
				if pos+vl > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += vl
			}
			return pos, nil
		}
		if kt == defs.T_string && vs > 0 {
			for i := 0; i < cnt; i++ {
				if pos+4 > n {
					return pos, io.ErrUnexpectedEOF
				}
				kl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if kl < 0 {
					return pos, errProjNegLength
				}
				if pos+kl+vs > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += kl + vs
			}
			return pos, nil
		}
		for i := 0; i < cnt; i++ {
			var err error
			pos, err = skipWireValue(buf, pos, kt, depth-1)
			if err != nil {
				return pos, err
			}
			pos, err = skipWireValue(buf, pos, vt, depth-1)
			if err != nil {
				return pos, err
			}
		}
		return pos, nil
	default:
		return pos, fmt.Errorf("%w: %d", errProjInvalidType, tag)
	}
}
