/*
 * Copyright 2026 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package frugal

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/cloudwego/frugal/internal/defs"
)

var (
	errPatchEmptyPath    = errors.New("frugal: wire patch path must not be empty")
	errPatchNotInPlace   = errors.New("frugal: wire patch requires resizing (use PatchWire)")
	errPatchNotFound     = errors.New("frugal: wire patch target field not found")
	errPatchTypeMismatch = errors.New("frugal: wire patch field wire type mismatch")
)

type wirePatchKind uint8

const (
	patchSetScalar wirePatchKind = iota
	patchSetBytes
	patchDelete
)

// WirePatchOp describes a single Thrift Binary wire-level field modification.
// Path is a non-empty sequence of Thrift field IDs descending through nested structs.
type WirePatchOp struct {
	inlinePath [4]uint16
	extraPath  []uint16
	pathLen    uint8
	kind       wirePatchKind
	tag        defs.Tag
	scalarVal  uint64
	bytesVal   []byte
	strVal     string
	useStr     bool
}

func makeWirePatchOp(kind wirePatchKind, tag defs.Tag, scalarVal uint64, strVal string, bytesVal []byte, useStr bool, path []uint16) WirePatchOp {
	op := WirePatchOp{
		kind:      kind,
		tag:       tag,
		scalarVal: scalarVal,
		strVal:    strVal,
		bytesVal:  bytesVal,
		useStr:    useStr,
	}
	if len(path) <= len(op.inlinePath) {
		op.pathLen = uint8(len(path))
		copy(op.inlinePath[:], path)
	} else {
		op.extraPath = path
	}
	return op
}

func (op *WirePatchOp) pathDepth() int {
	if op.extraPath != nil {
		return len(op.extraPath)
	}
	return int(op.pathLen)
}

func (op *WirePatchOp) pathAt(idx int) uint16 {
	if op.extraPath != nil {
		return op.extraPath[idx]
	}
	return op.inlinePath[idx]
}

// PatchBool creates a wire patch setting a Thrift bool field at path.
func PatchBool(v bool, path ...uint16) WirePatchOp {
	var u uint64
	if v {
		u = 1
	}
	return makeWirePatchOp(patchSetScalar, defs.T_bool, u, "", nil, false, path)
}

// PatchI8 creates a wire patch setting a Thrift i8/byte field at path.
func PatchI8(v int8, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetScalar, defs.T_i8, uint64(uint8(v)), "", nil, false, path)
}

// PatchI16 creates a wire patch setting a Thrift i16 field at path.
func PatchI16(v int16, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetScalar, defs.T_i16, uint64(uint16(v)), "", nil, false, path)
}

// PatchI32 creates a wire patch setting a Thrift i32/enum field at path.
func PatchI32(v int32, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetScalar, defs.T_i32, uint64(uint32(v)), "", nil, false, path)
}

// PatchI64 creates a wire patch setting a Thrift i64 field at path.
func PatchI64(v int64, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetScalar, defs.T_i64, uint64(v), "", nil, false, path)
}

// PatchDouble creates a wire patch setting a Thrift double field at path.
func PatchDouble(v float64, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetScalar, defs.T_double, math.Float64bits(v), "", nil, false, path)
}

// PatchString creates a wire patch setting a Thrift string field at path.
func PatchString(v string, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetBytes, defs.T_string, 0, v, nil, true, path)
}

// PatchBinary creates a wire patch setting a Thrift binary field at path.
func PatchBinary(v []byte, path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchSetBytes, defs.T_string, 0, "", v, false, path)
}

// PatchDelete creates a wire patch removing all occurrences of the field at path.
func PatchDelete(path ...uint16) WirePatchOp {
	return makeWirePatchOp(patchDelete, 0, 0, "", nil, false, path)
}

func fixedTagWidth(tag defs.Tag) int {
	switch tag {
	case defs.T_bool, defs.T_i8:
		return 1
	case defs.T_i16:
		return 2
	case defs.T_i32:
		return 4
	case defs.T_i64, defs.T_double:
		return 8
	default:
		return 0
	}
}

func putScalarAt(buf []byte, pos int, tag defs.Tag, val uint64) {
	switch tag {
	case defs.T_bool, defs.T_i8:
		buf[pos] = byte(val)
	case defs.T_i16:
		binary.BigEndian.PutUint16(buf[pos:], uint16(val))
	case defs.T_i32:
		binary.BigEndian.PutUint32(buf[pos:], uint32(val))
	case defs.T_i64, defs.T_double:
		binary.BigEndian.PutUint64(buf[pos:], val)
	}
}

func appendWirePatchField(dst []byte, fieldID uint16, op *WirePatchOp) []byte {
	dst = append(dst, byte(op.tag), byte(fieldID>>8), byte(fieldID))
	switch op.kind {
	case patchSetScalar:
		w := fixedTagWidth(op.tag)
		base := len(dst)
		dst = append(dst, make([]byte, w)...)
		putScalarAt(dst, base, op.tag, op.scalarVal)
	case patchSetBytes:
		if op.useStr {
			n := len(op.strVal)
			dst = append(dst, byte(n>>24), byte(n>>16), byte(n>>8), byte(n))
			dst = append(dst, op.strVal...)
		} else {
			n := len(op.bytesVal)
			dst = append(dst, byte(n>>24), byte(n>>16), byte(n>>8), byte(n))
			dst = append(dst, op.bytesVal...)
		}
	}
	return dst
}

// PatchWireInPlace applies fixed-width scalar (or equal-length string/binary) patches
// directly inside buf with zero allocations and without deserializing untouched fields.
// For a single top-level field, it stops scanning as soon as the struct STOP byte is reached
// (honoring duplicate field IDs by updating every matching occurrence).
func PatchWireInPlace(buf []byte, ops ...WirePatchOp) error {
	if len(ops) == 0 {
		return nil
	}
	for i := range ops {
		op := &ops[i]
		if op.pathDepth() == 0 {
			return errPatchEmptyPath
		}
		if op.kind == patchDelete {
			return errPatchNotInPlace
		}
	}
	// Fast path: single top-level op (most common gateway/router case).
	if len(ops) == 1 && ops[0].pathDepth() == 1 {
		return patchSingleTopInPlace(buf, &ops[0])
	}
	for i := range ops {
		if err := patchPathInPlace(buf, 0, 0, &ops[i]); err != nil {
			return err
		}
	}
	return nil
}

func patchSingleTopInPlace(buf []byte, op *WirePatchOp) error {
	targetID := op.pathAt(0)
	pos := 0
	bufLen := len(buf)
	found := false
	for {
		if pos >= bufLen {
			return fmt.Errorf("frugal: unexpected EOF at offset %d", pos)
		}
		ft := defs.Tag(buf[pos])
		pos++
		if ft == 0 {
			if !found {
				return errPatchNotFound
			}
			return nil
		}
		if pos+2 > bufLen {
			return fmt.Errorf("frugal: unexpected EOF reading field header at offset %d", pos)
		}
		fid := binary.BigEndian.Uint16(buf[pos:])
		pos += 2
		if fid == targetID {
			if ft != op.tag {
				return errPatchTypeMismatch
			}
			if op.kind == patchSetScalar {
				w := fixedTagWidth(op.tag)
				if pos+w > bufLen {
					return fmt.Errorf("frugal: unexpected EOF at offset %d", pos)
				}
				putScalarAt(buf, pos, op.tag, op.scalarVal)
				pos += w
				found = true
				continue
			}
			// patchSetBytes: allowed in-place only if exact same wire length.
			if pos+4 > bufLen {
				return fmt.Errorf("frugal: unexpected EOF reading string length at offset %d", pos)
			}
			ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if ln < 0 || pos+ln > bufLen {
				return fmt.Errorf("frugal: invalid string length %d at offset %d", ln, pos)
			}
			var wantLen int
			if op.useStr {
				wantLen = len(op.strVal)
			} else {
				wantLen = len(op.bytesVal)
			}
			if ln != wantLen {
				return errPatchNotInPlace
			}
			if op.useStr {
				copy(buf[pos:pos+ln], op.strVal)
			} else {
				copy(buf[pos:pos+ln], op.bytesVal)
			}
			pos += ln
			found = true
			continue
		}
		nextPos, err := skipWireValue(buf, pos, ft, projMaxDepth)
		if err != nil {
			return err
		}
		pos = nextPos
	}
}

func patchPathInPlace(buf []byte, pos int, pathIdx int, op *WirePatchOp) error {
	targetID := op.pathAt(pathIdx)
	isLeaf := pathIdx+1 == op.pathDepth()
	bufLen := len(buf)
	found := false
	for {
		if pos >= bufLen {
			return fmt.Errorf("frugal: unexpected EOF at offset %d", pos)
		}
		ft := defs.Tag(buf[pos])
		pos++
		if ft == 0 {
			if !found {
				return errPatchNotFound
			}
			return nil
		}
		if pos+2 > bufLen {
			return fmt.Errorf("frugal: unexpected EOF reading field header at offset %d", pos)
		}
		fid := binary.BigEndian.Uint16(buf[pos:])
		pos += 2
		if fid == targetID {
			if !isLeaf {
				if ft != defs.T_struct {
					return errPatchTypeMismatch
				}
				if err := patchPathInPlace(buf, pos, pathIdx+1, op); err != nil {
					return err
				}
				nextPos, err := skipWireValue(buf, pos, defs.T_struct, projMaxDepth)
				if err != nil {
					return err
				}
				pos = nextPos
				found = true
				continue
			}
			if ft != op.tag {
				return errPatchTypeMismatch
			}
			if op.kind == patchSetScalar {
				w := fixedTagWidth(op.tag)
				if pos+w > bufLen {
					return fmt.Errorf("frugal: unexpected EOF at offset %d", pos)
				}
				putScalarAt(buf, pos, op.tag, op.scalarVal)
				pos += w
				found = true
				continue
			}
			if pos+4 > bufLen {
				return fmt.Errorf("frugal: unexpected EOF reading string length at offset %d", pos)
			}
			ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
			pos += 4
			if ln < 0 || pos+ln > bufLen {
				return fmt.Errorf("frugal: invalid string length %d at offset %d", ln, pos)
			}
			var wantLen int
			if op.useStr {
				wantLen = len(op.strVal)
			} else {
				wantLen = len(op.bytesVal)
			}
			if ln != wantLen {
				return errPatchNotInPlace
			}
			if op.useStr {
				copy(buf[pos:pos+ln], op.strVal)
			} else {
				copy(buf[pos:pos+ln], op.bytesVal)
			}
			pos += ln
			found = true
			continue
		}
		nextPos, err := skipWireValue(buf, pos, ft, projMaxDepth)
		if err != nil {
			return err
		}
		pos = nextPos
	}
}

// PatchWire applies arbitrary wire-level patches (scalar replace, variable-length
// string/binary replace, insert missing field, delete field, and nested struct paths)
// to a Thrift Binary struct frame in src, appending the patched frame to dst.
// Untouched fields are bulk-copied verbatim without deserializing them.
func PatchWire(dst, src []byte, ops ...WirePatchOp) ([]byte, error) {
	base := len(dst)
	if len(ops) == 0 {
		return append(dst, src...), nil
	}
	for i := range ops {
		if ops[i].pathDepth() == 0 {
			return dst[:base], errPatchEmptyPath
		}
	}
	if cap(dst)-base < len(src)+32 {
		next := make([]byte, base, base+len(src)+64)
		copy(next, dst)
		dst = next
	}
	out, _, err := patchStructWire(dst, src, 0, ops, 0)
	if err != nil {
		return dst[:base], err
	}
	return out, nil
}

func patchStructWire(dst, src []byte, pos int, ops []WirePatchOp, depth int) ([]byte, int, error) {
	if depth > projMaxDepth {
		return dst, pos, errProjDepthLimit
	}
	bufLen := len(src)
	copyStart := pos
	var handled uint64 // tracks up to 64 ops at this level
	var handledExtra []bool
	if len(ops) > 64 {
		handledExtra = make([]bool, len(ops))
	}
	markHandled := func(i int) {
		if i < 64 {
			handled |= 1 << uint(i)
		} else {
			handledExtra[i] = true
		}
	}
	isHandled := func(i int) bool {
		if i < 64 {
			return handled&(1<<uint(i)) != 0
		}
		return handledExtra[i]
	}

	for {
		if pos >= bufLen {
			return dst, pos, fmt.Errorf("frugal: unexpected EOF at offset %d", pos)
		}
		fieldStart := pos
		ft := defs.Tag(src[pos])
		pos++
		if ft == 0 {
			// Flush untouched bytes up to (excluding) STOP.
			dst = append(dst, src[copyStart:fieldStart]...)
			// Insert any missing fields before STOP.
			for i := range ops {
				if isHandled(i) || ops[i].kind == patchDelete {
					continue
				}
				if ops[i].pathDepth() == 1 {
					dst = appendWirePatchField(dst, ops[i].pathAt(0), &ops[i])
				} else {
					dst = appendNestedPatchField(dst, &ops[i])
				}
			}
			dst = append(dst, 0)
			return dst, pos, nil
		}
		if pos+2 > bufLen {
			return dst, pos, fmt.Errorf("frugal: unexpected EOF reading field header at offset %d", pos)
		}
		fid := binary.BigEndian.Uint16(src[pos:])
		pos += 2

		// Check if any op targets this field ID.
		leafIdx := -1
		hasNested := false
		for i := range ops {
			if ops[i].pathAt(0) == fid {
				if ops[i].pathDepth() == 1 {
					leafIdx = i
				} else {
					hasNested = true
				}
			}
		}

		if leafIdx >= 0 {
			// Flush untouched bytes before this field.
			dst = append(dst, src[copyStart:fieldStart]...)
			endPos, err := skipWireValue(src, pos, ft, projMaxDepth-depth)
			if err != nil {
				return dst, endPos, err
			}
			op := &ops[leafIdx]
			if op.kind != patchDelete && !isHandled(leafIdx) {
				dst = appendWirePatchField(dst, fid, op)
			}
			markHandled(leafIdx)
			pos = endPos
			copyStart = pos
			continue
		}

		if hasNested {
			if ft != defs.T_struct {
				return dst, pos, errPatchTypeMismatch
			}
			// Collect child ops for this nested struct.
			var subOps []WirePatchOp
			for i := range ops {
				d := ops[i].pathDepth()
				if ops[i].pathAt(0) == fid && d > 1 {
					sub := ops[i]
					if sub.extraPath != nil {
						sub.extraPath = sub.extraPath[1:]
					} else {
						copy(sub.inlinePath[:], sub.inlinePath[1:d])
						sub.pathLen = uint8(d - 1)
					}
					subOps = append(subOps, sub)
					markHandled(i)
				}
			}
			// Flush untouched bytes including this field's 3-byte header.
			dst = append(dst, src[copyStart:pos]...)
			var err error
			dst, pos, err = patchStructWire(dst, src, pos, subOps, depth+1)
			if err != nil {
				return dst, pos, err
			}
			copyStart = pos
			continue
		}

		nextPos, err := skipWireValue(src, pos, ft, projMaxDepth-depth)
		if err != nil {
			return dst, nextPos, err
		}
		pos = nextPos
	}
}

func appendNestedPatchField(dst []byte, op *WirePatchOp) []byte {
	d := op.pathDepth()
	for i := 0; i < d-1; i++ {
		id := op.pathAt(i)
		dst = append(dst, byte(defs.T_struct), byte(id>>8), byte(id))
	}
	dst = appendWirePatchField(dst, op.pathAt(d-1), op)
	for i := 0; i < d-1; i++ {
		dst = append(dst, 0)
	}
	return dst
}
