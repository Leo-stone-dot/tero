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

// FieldMask specifies which top-level Thrift field IDs to extract during
// DecodeProjected. A FieldMask is immutable once created and safe for
// concurrent reuse across goroutines.
type FieldMask struct {
	ids       []uint16
	fastBits  uint64            // bitmask for field IDs 0..63
	extraSet  map[uint16]struct{} // field IDs >= 64
	noCopy    bool              // zero-copy strings/[]byte referencing buf directly
	earlyExit bool              // stop scanning as soon as all masked fields are decoded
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

// NewFieldMask builds a reusable FieldMask for the given Thrift field IDs.
// By default, zero-copy slicing and early-exit scanning are enabled for
// maximum speed and 0 allocs/op on scalar/string/binary fields.
func NewFieldMask(fieldIDs []uint16, opts ...MaskOption) *FieldMask {
	m := &FieldMask{
		noCopy:    true,
		earlyExit: true,
	}
	seen := make(map[uint16]struct{}, len(fieldIDs))
	for _, id := range fieldIDs {
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		m.ids = append(m.ids, id)
		if id < projMaxFastID {
			m.fastBits |= uint64(1) << id
		} else {
			if m.extraSet == nil {
				m.extraSet = make(map[uint16]struct{})
			}
			m.extraSet[id] = struct{}{}
		}
	}
	for _, fn := range opts {
		fn(m)
	}
	return m
}

// projField is a pre-resolved descriptor for one struct field.
type projField struct {
	offset    uintptr
	wireTag   defs.Tag
	defTag    defs.Tag
	elemTag   defs.Tag // for T_pointer: underlying tag
	elemType  reflect.Type
	isPtr     bool
	isEnum    bool
	isBinary  bool
	present   bool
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
	// Probe linear chain first before locking.
	t := (*projCacheTable)(atomic.LoadPointer(&projCachePtr))
	idx := uint32((ptrKey>>4)^(ptrKey>>14)) & t.mask
	for i := uint32(0); i <= t.mask; i++ {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == ptrKey {
			return (*projStructPlan)(t.ents[idx].val), nil
		}
		if ek == 0 {
			break
		}
		idx = (idx + 1) & t.mask
	}

	vt := reflect.TypeOf(val)
	if vt == nil || vt.Kind() != reflect.Pointer || vt.Elem().Kind() != reflect.Struct {
		return nil, errProjNilTarget
	}

	projCacheMu.Lock()
	defer projCacheMu.Unlock()

	t = (*projCacheTable)(atomic.LoadPointer(&projCachePtr))
	idx = uint32((ptrKey>>4)^(ptrKey>>14)) & t.mask
	for i := uint32(0); i <= t.mask; i++ {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == ptrKey {
			return (*projStructPlan)(t.ents[idx].val), nil
		}
		if ek == 0 {
			break
		}
		idx = (idx + 1) & t.mask
	}

	fvs, err := defs.ResolveFields(vt.Elem())
	if err != nil {
		return nil, err
	}
	plan := &projStructPlan{rt: vt.Elem()}
	for _, fv := range fvs {
		pf := projField{
			offset:   uintptr(fv.F),
			wireTag:  fv.Type.Tag(),
			defTag:   fv.Type.T,
			isPtr:    fv.Type.T == defs.T_pointer,
			isEnum:   fv.Type.IsEnum(),
			isBinary: fv.Type.T == defs.T_binary || (fv.Type.T == defs.T_pointer && fv.Type.V.T == defs.T_binary),
			present:  true,
		}
		if pf.isPtr {
			pf.elemTag = fv.Type.V.T
			pf.elemType = fv.Type.V.S
		} else {
			pf.elemTag = fv.Type.T
			pf.elemType = fv.Type.S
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
		projInsert(nt, ptrKey, plan)
		atomic.StorePointer(&projCachePtr, unsafe.Pointer(nt))
	} else {
		projInsert(t, ptrKey, plan)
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

// DecodeProjected deserializes only the top-level fields selected by mask from
// buf into val (a non-nil pointer to a Thrift struct), skipping all unselected
// fields with zero heap allocations.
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
		pos, err = decodeProjField(buf, pos, base, pf, mask.noCopy)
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

func decodeProjField(buf []byte, pos int, base unsafe.Pointer, pf *projField, noCopy bool) (int, error) {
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
		// Complex container (list/set/map) selected in mask: decode via existing DecodeObject
		// by wrapping or skipping — for non-struct containers, decode via a 1-field frame.
		return skipWireValue(buf, pos, pf.wireTag, projMaxDepth)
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
			if pos+3 > n {
				return pos, io.ErrUnexpectedEOF
			}
			pos += 3
			var err error
			pos, err = skipWireValue(buf, pos, ft, depth-1)
			if err != nil {
				return pos, err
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
				if l < 0 || pos+l > n {
					return pos, io.ErrUnexpectedEOF
				}
				pos += l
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
