/*
 * Copyright 2024 CloudWeGo Authors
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

package reflect

import (
	"encoding/binary"
	"fmt"
	"io"
	"reflect"
	"sync"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/gopkg/protocol/thrift"
)

var (
	zerob   = make([]byte, 0)
	zerostr = ""

	// for slice, Data should points to zerobase var in `runtime`
	// so that it can represent as []type{} instead of []type(nil)
	zeroSliceHeader = *(*sliceHeader)(unsafe.Pointer(&zerob))

	// for string, all fields should be zero
	zeroStrHeader = *(*stringHeader)(unsafe.Pointer(&zerostr))
)

const maxDepthLimit = 1023

var decoderPool = sync.Pool{
	New: func() interface{} {
		d := &tDecoder{}
		d.s.init()
		return d
	},
}

type tDecoder struct {
	// noscan span
	// for bool, int8, int16, int32, int64, float64
	// for string, we only use it for (*sliceHeader).Data, not for []string, coz it contains pointer
	s span
}

func (d *tDecoder) MallocBytes(n, align int) unsafe.Pointer {
	if n > defaultDecoderMemSize/8 {
		b := make([]byte, n)
		return unsafe.Pointer(unsafe.SliceData(b))
	}
	return d.s.Malloc(n, align)
}

func (d *tDecoder) MallocType(rt reflect.Type, count int) unsafe.Pointer {
	if count == 1 {
		return unsafe.Pointer(reflect.New(rt).Pointer())
	}
	return unsafe.Pointer(reflect.MakeSlice(reflect.SliceOf(rt), count, count).Pointer())
}

func (d *tDecoder) mallocIfPointer(t *tType, p unsafe.Pointer) (ret unsafe.Pointer) {
	if t.IsPointer {
		// we need to malloc the type first before assigning a value to it
		if t.V.MallocAbiType != 0 {
			ret = d.MallocType(t.V.RT, 1)
		} else {
			ret = d.MallocBytes(t.V.Size, t.V.Align)
		}
		*(*unsafe.Pointer)(p) = ret // *p = new(type)
		return
	}
	return p
}

func (d *tDecoder) Decode(b []byte, base unsafe.Pointer, sd *structDesc, maxdepth int) (int, error) {
	if maxdepth == 0 {
		return 0, errDepthLimitExceeded
	}
	var bs *bitset
	if len(sd.requiredFieldIDs) > 0 {
		bs = bitsetPool.Get().(*bitset)
		defer bitsetPool.Put(bs)
		for _, f := range sd.requiredFieldIDs {
			bs.unset(f)
		}
	}

	var ufs *unknownFields
	if sd.hasUnknownFields {
		ufs = unknownFieldsPool.Get().(*unknownFields)
		defer unknownFieldsPool.Put(ufs)
		ufs.Reset()
	}

	i := 0
	for {
		if i >= len(b) {
			return i, io.ErrUnexpectedEOF
		}
		tp := ttype(b[i])
		i++
		if tp == tSTOP {
			break
		}
		if i+2 > len(b) {
			return i, io.ErrUnexpectedEOF
		}
		fid := binary.BigEndian.Uint16(b[i:])
		i += 2

		f := sd.GetField(fid)
		if f == nil {
			n, err := thrift.Binary.Skip(b[i:], thrift.TType(tp))
			if err != nil {
				return i, fmt.Errorf("skip unknown field %d of struct %s err: %w", fid, sd.rt.String(), err)
			}
			if ufs != nil {
				ufs.Add(i-fieldHeaderLen, n+fieldHeaderLen) // save off and sz, and copy later
			}
			i += n
			continue
		}
		t := f.Type
		if t.WT != tp {
			return i, newTypeMismatch(t.WT, tp)
		}
		p := unsafe.Add(base, f.Offset) // pointer to the field
		p = d.mallocIfPointer(t, p)
		if t.FixedSize > 0 {
			if i+t.FixedSize > len(b) {
				return i, io.ErrUnexpectedEOF
			}
			i += decodeFixedSizeTypes(t.T, b[i:], p)
		} else {
			n, err := d.decodeType(t, b[i:], p, maxdepth-1)
			if err != nil {
				return i, fmt.Errorf("decode field %d of struct %s err: %w", fid, sd.rt.String(), err)
			}
			i += n
		}
		if bs != nil {
			bs.set(f.ID)
		}
	}
	for _, fid := range sd.requiredFieldIDs {
		if !bs.test(fid) {
			return i, newRequiredFieldNotSetException(lookupFieldName(sd.rt, sd.GetField(fid).Offset))
		}
	}
	if ufs != nil && ufs.Size() > 0 {
		*(*[]byte)(unsafe.Add(base, sd.unknownFieldsOffset)) = ufs.Copy(b)
	}
	return i, nil
}

func decodeFixedSizeTypes(t ttype, b []byte, p unsafe.Pointer) int {
	switch t {
	case tBOOL, tBYTE:
		*(*byte)(p) = b[0] // XXX: for tBOOL 1->true, 2->true/false
		return 1
	case tDOUBLE, tI64:
		*(*uint64)(p) = binary.BigEndian.Uint64(b)
		return 8
	case tI16:
		*(*int16)(p) = int16(binary.BigEndian.Uint16(b))
		return 2
	case tI32:
		*(*int32)(p) = int32(binary.BigEndian.Uint32(b))
		return 4
	case tENUM:
		*(*int64)(p) = int64(int32(binary.BigEndian.Uint32(b)))
		return 4
	default:
		panic("bug")
	}
}

func (d *tDecoder) decodeType(t *tType, b []byte, p unsafe.Pointer, maxdepth int) (int, error) {
	if maxdepth == 0 {
		return 0, errDepthLimitExceeded
	}
	if t.FixedSize > 0 {
		if t.FixedSize > len(b) {
			return 0, io.ErrUnexpectedEOF
		}
		return decodeFixedSizeTypes(t.T, b, p), nil
	}
	switch t.T {
	case tSTRING:
		if len(b) < 4 {
			return 0, io.ErrUnexpectedEOF
		}
		l := int(int32(binary.BigEndian.Uint32(b)))
		if l < 0 {
			return 0, errNegativeSize
		}
		i := 4
		if i+l > len(b) {
			return 0, io.ErrUnexpectedEOF
		}
		if l == 0 {
			if t.Tag == defs.T_binary {
				*(*sliceHeader)(p) = zeroSliceHeader
			} else {
				*(*stringHeader)(p) = zeroStrHeader
			}
			return i, nil
		}
		x := d.MallocBytes(l, 1)
		if t.Tag == defs.T_binary {
			h := (*sliceHeader)(p)
			h.Data = uintptr(x)
			h.Len = l
			h.Cap = l
		} else { //  convert to str
			h := (*stringHeader)(p)
			h.Data = uintptr(x)
			h.Len = l
		}
		copyn(x, b[i:], l)
		i += l
		return i, nil
	case tMAP:
		// map header
		if len(b) < 6 {
			return 0, io.ErrUnexpectedEOF
		}
		t0, t1, l := ttype(b[0]), ttype(b[1]), int(int32(binary.BigEndian.Uint32(b[2:])))
		if l < 0 {
			return 0, errNegativeSize
		}
		if l > (len(b)-6)/2 {
			return 0, io.ErrUnexpectedEOF
		}

		// check types
		kt := t.K
		vt := t.V
		if t0 != kt.WT || t1 != vt.WT {
			return 0, newTypeMismatchKV(kt.WT, vt.WT, t0, t1)
		}

		// decode map

		// tmp vars
		// tmpk = decode(b)
		// tmpv = decode(b)
		// map[tmpk] = tmpv
		tmp := t.MapTmpVarsPool.Get().(*tmpMapVars)
		k := tmp.k
		v := tmp.v
		kp := tmp.kp
		vp := tmp.vp
		m := reflect.MakeMapWithSize(t.RT, l)
		*((*uintptr)(p)) = m.Pointer() // p = make(t.RT, l)

		// pre-allocate space for keys and values if they're pointers
		// like
		// kp = &sliceK[i], decode(b, kp)
		// instead of
		// kp = new(type), decode(b, kp)
		var sliceK unsafe.Pointer
		if kt.IsPointer && l > 0 {
			sliceK = d.MallocType(kt.V.RT, l)
		}
		var sliceV unsafe.Pointer
		if vt.IsPointer && l > 0 {
			sliceV = d.MallocType(vt.V.RT, l)
		}

		var n int
		var err error
		i := 6
		for j := 0; j < l; j++ {
			p = kp
			if kt.IsPointer { // p = &sliceK[j]
				if j != 0 {
					sliceK = unsafe.Add(sliceK, kt.V.Size) // next
				}
				*(*unsafe.Pointer)(p) = sliceK
				p = sliceK
			}
			if kt.FixedSize > 0 {
				if i+kt.FixedSize > len(b) {
					err = io.ErrUnexpectedEOF
					break
				}
				i += decodeFixedSizeTypes(kt.T, b[i:], p)
			} else {
				if n, err = d.decodeType(kt, b[i:], p, maxdepth-1); err != nil {
					break
				} else {
					i += n
				}
			}
			p = vp
			if vt.IsPointer { // p = &sliceV[j]
				if j != 0 { // next
					sliceV = unsafe.Add(sliceV, vt.V.Size)
				}
				*(*unsafe.Pointer)(p) = sliceV
				p = sliceV
			}
			if vt.FixedSize > 0 {
				if i+vt.FixedSize > len(b) {
					err = io.ErrUnexpectedEOF
					break
				}
				i += decodeFixedSizeTypes(vt.T, b[i:], p)
			} else {
				if n, err = d.decodeType(vt, b[i:], p, maxdepth-1); err != nil {
					break
				} else {
					i += n
				}
			}
			m.SetMapIndex(k, v)
		}
		t.MapTmpVarsPool.Put(tmp) // no defer, it may be in hot path
		return i, err
	case tLIST, tSET: // NOTE: for tSET, it may be map in the future
		// list header
		if len(b) < 5 {
			return 0, io.ErrUnexpectedEOF
		}
		tp, l := ttype(b[0]), int(int32(binary.BigEndian.Uint32(b[1:])))
		if l < 0 {
			return 0, errNegativeSize
		}
		if l > len(b)-5 {
			return 0, io.ErrUnexpectedEOF
		}
		// check types
		et := t.V
		if et.WT != tp {
			return 0, newTypeMismatch(et.WT, tp)
		}

		i := 5

		// decode list
		h := (*sliceHeader)(p) // update the slice field
		h.Data = 0
		h.Len = l
		h.Cap = l
		if l <= 0 {
			*(*sliceHeader)(p) = zeroSliceHeader
			return i, nil
		}
		var x unsafe.Pointer
		if et.MallocAbiType != 0 {
			x = d.MallocType(et.RT, l)
		} else {
			x = d.MallocBytes(l*et.Size, et.Align)
		}
		h.Data = uintptr(x)

		// pre-allocate space for elements if they're pointers
		var sliceData unsafe.Pointer
		if et.IsPointer {
			sliceData = d.MallocType(et.V.RT, l)
		}

		p = x // point to the 1st element, and then decode one by one
		for j := 0; j < l; j++ {
			if j != 0 {
				p = unsafe.Add(p, et.Size) // next element
			}
			vp := p // v[j]

			// p = &sliceData[j], see comment of sliceData above
			if et.IsPointer {
				if j != 0 {
					sliceData = unsafe.Add(sliceData, et.V.Size) // next
				}
				*(*unsafe.Pointer)(p) = sliceData // v[j] = &sliceData[i]
				vp = sliceData                    // &v[j]
			}

			if et.FixedSize > 0 {
				if i+et.FixedSize > len(b) {
					return i, io.ErrUnexpectedEOF
				}
				i += decodeFixedSizeTypes(et.T, b[i:], vp)
			} else {
				n, err := d.decodeType(et, b[i:], vp, maxdepth-1)
				if err != nil {
					return i, err
				}
				i += n
			}
		}
		return i, nil
	case tSTRUCT:
		if t.Sd.hasInitFunc {
			f := t.Sd.initFunc // copy on write, reuse itab of iface
			updateIface(unsafe.Pointer(&f), p)
			f.InitDefault()
		}
		return d.Decode(b, p, t.Sd, maxdepth-1)
	}
	return 0, fmt.Errorf("unknown type: %d", t.T)
}
