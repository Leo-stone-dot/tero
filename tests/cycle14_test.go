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

package tests

import (
	"encoding/binary"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/cloudwego/frugal"
	"github.com/cloudwego/gopkg/protocol/thrift"
	"github.com/stretchr/testify/require"
)

// --- 1. 80 *string fields (forces ExitFlushStrSlab mid-struct) ---

type StrPtr80 struct {
	S01 *string `frugal:"1,optional,string"`
	S02 *string `frugal:"2,optional,string"`
	S03 *string `frugal:"3,optional,string"`
	S04 *string `frugal:"4,optional,string"`
	S05 *string `frugal:"5,optional,string"`
	S06 *string `frugal:"6,optional,string"`
	S07 *string `frugal:"7,optional,string"`
	S08 *string `frugal:"8,optional,string"`
	S09 *string `frugal:"9,optional,string"`
	S10 *string `frugal:"10,optional,string"`
	S11 *string `frugal:"11,optional,string"`
	S12 *string `frugal:"12,optional,string"`
	S13 *string `frugal:"13,optional,string"`
	S14 *string `frugal:"14,optional,string"`
	S15 *string `frugal:"15,optional,string"`
	S16 *string `frugal:"16,optional,string"`
	S17 *string `frugal:"17,optional,string"`
	S18 *string `frugal:"18,optional,string"`
	S19 *string `frugal:"19,optional,string"`
	S20 *string `frugal:"20,optional,string"`
	S21 *string `frugal:"21,optional,string"`
	S22 *string `frugal:"22,optional,string"`
	S23 *string `frugal:"23,optional,string"`
	S24 *string `frugal:"24,optional,string"`
	S25 *string `frugal:"25,optional,string"`
	S26 *string `frugal:"26,optional,string"`
	S27 *string `frugal:"27,optional,string"`
	S28 *string `frugal:"28,optional,string"`
	S29 *string `frugal:"29,optional,string"`
	S30 *string `frugal:"30,optional,string"`
	S31 *string `frugal:"31,optional,string"`
	S32 *string `frugal:"32,optional,string"`
	S33 *string `frugal:"33,optional,string"`
	S34 *string `frugal:"34,optional,string"`
	S35 *string `frugal:"35,optional,string"`
	S36 *string `frugal:"36,optional,string"`
	S37 *string `frugal:"37,optional,string"`
	S38 *string `frugal:"38,optional,string"`
	S39 *string `frugal:"39,optional,string"`
	S40 *string `frugal:"40,optional,string"`
	S41 *string `frugal:"41,optional,string"`
	S42 *string `frugal:"42,optional,string"`
	S43 *string `frugal:"43,optional,string"`
	S44 *string `frugal:"44,optional,string"`
	S45 *string `frugal:"45,optional,string"`
	S46 *string `frugal:"46,optional,string"`
	S47 *string `frugal:"47,optional,string"`
	S48 *string `frugal:"48,optional,string"`
	S49 *string `frugal:"49,optional,string"`
	S50 *string `frugal:"50,optional,string"`
	S51 *string `frugal:"51,optional,string"`
	S52 *string `frugal:"52,optional,string"`
	S53 *string `frugal:"53,optional,string"`
	S54 *string `frugal:"54,optional,string"`
	S55 *string `frugal:"55,optional,string"`
	S56 *string `frugal:"56,optional,string"`
	S57 *string `frugal:"57,optional,string"`
	S58 *string `frugal:"58,optional,string"`
	S59 *string `frugal:"59,optional,string"`
	S60 *string `frugal:"60,optional,string"`
	S61 *string `frugal:"61,optional,string"`
	S62 *string `frugal:"62,optional,string"`
	S63 *string `frugal:"63,optional,string"`
	S64 *string `frugal:"64,optional,string"`
	S65 *string `frugal:"65,optional,string"`
	S66 *string `frugal:"66,optional,string"`
	S67 *string `frugal:"67,optional,string"`
	S68 *string `frugal:"68,optional,string"`
	S69 *string `frugal:"69,optional,string"`
	S70 *string `frugal:"70,optional,string"`
	S71 *string `frugal:"71,optional,string"`
	S72 *string `frugal:"72,optional,string"`
	S73 *string `frugal:"73,optional,string"`
	S74 *string `frugal:"74,optional,string"`
	S75 *string `frugal:"75,optional,string"`
	S76 *string `frugal:"76,optional,string"`
	S77 *string `frugal:"77,optional,string"`
	S78 *string `frugal:"78,optional,string"`
	S79 *string `frugal:"79,optional,string"`
	S80 *string `frugal:"80,optional,string"`
}

func TestCycle14_StrPtr80FlushMidStruct(t *testing.T) {
	in := &StrPtr80{}
	rv := reflect.ValueOf(in).Elem()
	for i := 0; i < rv.NumField(); i++ {
		var s string
		switch {
		case i%11 == 0:
			s = "" // empty *string
		case i%13 == 0:
			s = strings.Repeat(fmt.Sprintf("long-%02d-", i+1), 20) // forces noscanSlab refill too
		default:
			s = fmt.Sprintf("field-str-ptr-%02d", i+1)
		}
		v := s
		rv.Field(i).Set(reflect.ValueOf(&v))
	}

	sz := frugal.EncodedSize(in)
	buf := make([]byte, sz)
	n, err := frugal.EncodeObject(buf, nil, in)
	require.NoError(t, err)
	require.Equal(t, sz, n)

	// Decode multiple times to exercise slab pool reuse across StrSlab flushes.
	for iter := 0; iter < 5; iter++ {
		var out StrPtr80
		dn, err := frugal.DecodeObject(buf, &out)
		require.NoError(t, err)
		require.Equal(t, n, dn)
		require.True(t, reflect.DeepEqual(in, &out), "mismatch at iter %d", iter)
	}

	// ReusableDecoder compatibility.
	rd := frugal.NewReusableDecoder()
	for iter := 0; iter < 3; iter++ {
		var out StrPtr80
		dn, err := rd.DecodeObject(buf, &out)
		require.NoError(t, err)
		require.Equal(t, n, dn)
		require.True(t, reflect.DeepEqual(in, &out))
		rd.Reset()
	}
}

// --- 2. >64 Required Fields (70 and 260 required fields) ---

func makeDynamicReqStructType(n int) reflect.Type {
	fields := make([]reflect.StructField, n)
	for i := 0; i < n; i++ {
		fields[i] = reflect.StructField{
			Name: fmt.Sprintf("F%03d", i+1),
			Type: reflect.TypeOf(int64(0)),
			Tag:  reflect.StructTag(fmt.Sprintf(`frugal:"%d,required,i64"`, i+1)),
		}
	}
	return reflect.StructOf(fields)
}

func encodeReqFields(n int, skipID int) []byte {
	bp := thrift.BinaryProtocol{}
	var buf []byte
	for i := 1; i <= n; i++ {
		if i == skipID {
			continue
		}
		buf = bp.AppendFieldBegin(buf, thrift.I64, int16(i))
		buf = bp.AppendI64(buf, int64(i*100))
	}
	buf = bp.AppendFieldStop(buf)
	return buf
}

func TestCycle14_WideRequiredBitmap(t *testing.T) {
	for _, tc := range []struct {
		name     string
		numReq   int
		missing  []int
	}{
		{"70_required_wide_2words", 70, []int{1, 64, 65, 70}},
		{"130_required_wide_3words", 130, []int{1, 65, 128, 129, 130}},
		{"256_required_wide_4words", 256, []int{1, 65, 193, 256}},
		{"260_required_multi_fallback", 260, []int{1, 130, 257, 260}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := makeDynamicReqStructType(tc.numReq)

			// Complete payload should succeed.
			fullWire := encodeReqFields(tc.numReq, -1)
			dst := reflect.New(st)
			n, err := frugal.DecodeObject(fullWire, dst.Interface())
			require.NoError(t, err)
			require.Equal(t, len(fullWire), n)
			for i := 0; i < tc.numReq; i++ {
				require.Equal(t, int64((i+1)*100), dst.Elem().Field(i).Int())
			}

			// Missing each target required field should fail with the exact field ID.
			for _, skip := range tc.missing {
				wire := encodeReqFields(tc.numReq, skip)
				dst2 := reflect.New(st)
				_, err := frugal.DecodeObject(wire, dst2.Interface())
				require.Error(t, err, "expected missing required field %d", skip)
				msg := err.Error()
				wantJIT := fmt.Sprintf("missing required field %d", skip)
				wantRef := fmt.Sprintf("F%03d", skip)
				require.True(t, strings.Contains(msg, wantJIT) || strings.Contains(msg, wantRef),
					"unexpected missing required error %q (want %q or %q)", msg, wantJIT, wantRef)
			}
		})
	}
}

// --- 3. Zero-Reflection Maps: map[i64/enum][]*Struct, map[string][]*Struct, map[*K]*V ---

type C14MapItem struct {
	ID   int64  `frugal:"1,default,i64"`
	Name string `frugal:"2,default,string"`
}

type C14MapKey struct {
	K int32 `frugal:"1,default,i32"`
}

type C14MapHolder struct {
	I64ListPtr  map[int64][]*C14MapItem               `frugal:"1,optional,map<i64:list<C14MapItem>>"`
	EnumListPtr map[ArchEnum][]*C14MapItem            `frugal:"2,optional,map<ArchEnum:list<C14MapItem>>"`
	StrListPtr  map[string][]*C14MapItem              `frugal:"3,optional,map<string:list<C14MapItem>>"`
	PtrPtr      map[*C14MapKey]*C14MapItem            `frugal:"4,optional,map<C14MapKey:C14MapItem>"`
	PtrMap      map[*C14MapKey]map[string]string      `frugal:"5,optional,map<C14MapKey:map<string:string>>"`
}

func TestCycle14_ZeroReflectMaps(t *testing.T) {
	t.Run("non_empty_roundtrip", func(t *testing.T) {
		k1 := &C14MapKey{K: 10}
		k2 := &C14MapKey{K: 20}
		in := &C14MapHolder{
			I64ListPtr: map[int64][]*C14MapItem{
				1: {{ID: 11, Name: "a"}, {ID: 12, Name: "b"}},
				2: {},
			},
			EnumListPtr: map[ArchEnum][]*C14MapItem{
				ArchEnum(7):  {{ID: 71, Name: "e7"}},
				ArchEnum(-3): {{ID: 72, Name: "eneg"}, {ID: 73, Name: ""}},
			},
			StrListPtr: map[string][]*C14MapItem{
				"alpha": {{ID: 1, Name: "x"}, {ID: 2, Name: "y"}},
				"empty": {},
			},
			PtrPtr: map[*C14MapKey]*C14MapItem{
				k1: {ID: 100, Name: "v1"},
				k2: {ID: 200, Name: "v2"},
			},
			PtrMap: map[*C14MapKey]map[string]string{
				k1: {"a": "1", "b": "2"},
			},
		}

		sz := frugal.EncodedSize(in)
		buf := make([]byte, sz)
		n, err := frugal.EncodeObject(buf, nil, in)
		require.NoError(t, err)
		require.Equal(t, sz, n)

		var out C14MapHolder
		dn, err := frugal.DecodeObject(buf, &out)
		require.NoError(t, err)
		require.Equal(t, n, dn)
		require.Equal(t, in.I64ListPtr, out.I64ListPtr)
		require.Equal(t, in.EnumListPtr, out.EnumListPtr)
		require.Equal(t, in.StrListPtr, out.StrListPtr)

		// Pointer-keyed maps: compare by dereferenced key values.
		require.Len(t, out.PtrPtr, 2)
		gotPtrPtr := map[int32]*C14MapItem{}
		for k, v := range out.PtrPtr {
			require.NotNil(t, k)
			gotPtrPtr[k.K] = v
		}
		require.Equal(t, map[int32]*C14MapItem{
			10: {ID: 100, Name: "v1"},
			20: {ID: 200, Name: "v2"},
		}, gotPtrPtr)

		require.Len(t, out.PtrMap, 1)
		for k, v := range out.PtrMap {
			require.NotNil(t, k)
			require.Equal(t, int32(10), k.K)
			require.Equal(t, map[string]string{"a": "1", "b": "2"}, v)
		}

		// ReusableDecoder roundtrip.
		rd := frugal.NewReusableDecoder()
		for i := 0; i < 3; i++ {
			var rOut C14MapHolder
			dn, err := rd.DecodeObject(buf, &rOut)
			require.NoError(t, err)
			require.Equal(t, n, dn)
			require.Equal(t, in.I64ListPtr, rOut.I64ListPtr)
			require.Equal(t, in.EnumListPtr, rOut.EnumListPtr)
			require.Equal(t, in.StrListPtr, rOut.StrListPtr)
			require.Len(t, rOut.PtrPtr, 2)
			rd.Reset()
		}
	})

	t.Run("empty_maps_and_nil_elements", func(t *testing.T) {
		in := &C14MapHolder{
			I64ListPtr:  map[int64][]*C14MapItem{99: {nil, {ID: 5, Name: "ok"}}},
			EnumListPtr: map[ArchEnum][]*C14MapItem{},
			StrListPtr:  map[string][]*C14MapItem{"nil_el": {nil}},
			PtrPtr:      map[*C14MapKey]*C14MapItem{},
			PtrMap:      map[*C14MapKey]map[string]string{},
		}
		sz := frugal.EncodedSize(in)
		buf := make([]byte, sz)
		n, err := frugal.EncodeObject(buf, nil, in)
		require.NoError(t, err)
		require.Equal(t, sz, n)

		var out C14MapHolder
		dn, err := frugal.DecodeObject(buf, &out)
		require.NoError(t, err)
		require.Equal(t, n, dn)
		require.Len(t, out.I64ListPtr[99], 2)
		require.Equal(t, &C14MapItem{}, out.I64ListPtr[99][0])
		require.Equal(t, &C14MapItem{ID: 5, Name: "ok"}, out.I64ListPtr[99][1])
		require.NotNil(t, out.EnumListPtr)
		require.Empty(t, out.EnumListPtr)
		require.Len(t, out.StrListPtr["nil_el"], 1)
		require.Equal(t, &C14MapItem{}, out.StrListPtr["nil_el"][0])
		require.NotNil(t, out.PtrPtr)
		require.Empty(t, out.PtrPtr)
	})

	t.Run("malformed_wire", func(t *testing.T) {
		bp := thrift.BinaryProtocol{}
		// Field 1: map<i64:list<struct>> with wrong list elem tag (I32 instead of STRUCT).
		var badTag []byte
		badTag = bp.AppendFieldBegin(badTag, thrift.MAP, 1)
		badTag = bp.AppendMapBegin(badTag, thrift.I64, thrift.LIST, 1)
		badTag = bp.AppendI64(badTag, 42)
		badTag = bp.AppendListBegin(badTag, thrift.I32, 1)
		badTag = bp.AppendI32(badTag, 1)
		badTag = bp.AppendFieldStop(badTag)
		var out C14MapHolder
		_, err := frugal.DecodeObject(badTag, &out)
		require.Error(t, err)

		// Oversized list count.
		var badCnt []byte
		badCnt = bp.AppendFieldBegin(badCnt, thrift.MAP, 3)
		badCnt = bp.AppendMapBegin(badCnt, thrift.STRING, thrift.LIST, 1)
		badCnt = bp.AppendString(badCnt, "k")
		badCnt = append(badCnt, byte(thrift.STRUCT))
		badCnt = binary.BigEndian.AppendUint32(badCnt, 0x7fffffff)
		badCnt = bp.AppendFieldStop(badCnt)
		_, err = frugal.DecodeObject(badCnt, &out)
		require.Error(t, err)
	})
}

// --- 4. Speculative Scalar Fusion + Deopt Matrix ---

type C14ScalarFused struct {
	B1  bool     `frugal:"1,required,bool"`
	I8  int8     `frugal:"2,default,i8"`
	I16 int16    `frugal:"3,default,i16"`
	I32 int32    `frugal:"4,required,i32"`
	I64 int64    `frugal:"5,default,i64"`
	F64 float64  `frugal:"6,default,double"`
	En  ArchEnum `frugal:"7,default,ArchEnum"`
	Str string   `frugal:"8,optional,string"`
	A   int32    `frugal:"9,default,i32"`
	B   int64    `frugal:"10,required,i64"`
	C   bool     `frugal:"11,default,bool"`
}

func TestCycle14_SpeculativeScalarFusionDeoptMatrix(t *testing.T) {
	bp := thrift.BinaryProtocol{}
	encodeField := func(id int16, v interface{}) []byte {
		var b []byte
		switch x := v.(type) {
		case bool:
			b = bp.AppendFieldBegin(b, thrift.BOOL, id)
			b = bp.AppendBool(b, x)
		case int8:
			b = bp.AppendFieldBegin(b, thrift.BYTE, id)
			b = bp.AppendByte(b, x)
		case int16:
			b = bp.AppendFieldBegin(b, thrift.I16, id)
			b = bp.AppendI16(b, x)
		case int32:
			b = bp.AppendFieldBegin(b, thrift.I32, id)
			b = bp.AppendI32(b, x)
		case int64:
			b = bp.AppendFieldBegin(b, thrift.I64, id)
			b = bp.AppendI64(b, x)
		case float64:
			b = bp.AppendFieldBegin(b, thrift.DOUBLE, id)
			b = bp.AppendDouble(b, x)
		case ArchEnum:
			b = bp.AppendFieldBegin(b, thrift.I32, id)
			b = bp.AppendI32(b, int32(x))
		case string:
			b = bp.AppendFieldBegin(b, thrift.STRING, id)
			b = bp.AppendString(b, x)
		}
		return b
	}

	want := &C14ScalarFused{
		B1:  true,
		I8:  -19,
		I16: -12345,
		I32: -987654321,
		I64: 1234567890123456,
		F64: 3.1415926535,
		En:  ArchEnum(-42),
		Str: "middle-string",
		A:   777,
		B:   -8888888888,
		C:   true,
	}

	chunks := [][]byte{
		encodeField(1, want.B1),
		encodeField(2, want.I8),
		encodeField(3, want.I16),
		encodeField(4, want.I32),
		encodeField(5, want.I64),
		encodeField(6, want.F64),
		encodeField(7, want.En),
		encodeField(8, want.Str),
		encodeField(9, want.A),
		encodeField(10, want.B),
		encodeField(11, want.C),
	}

	build := func(order []int, extra ...[]byte) []byte {
		var b []byte
		for _, idx := range order {
			b = append(b, chunks[idx]...)
		}
		for _, ex := range extra {
			b = append(b, ex...)
		}
		return bp.AppendFieldStop(b)
	}

	// 1. In-order (full batch fusion happy path).
	inOrder := build([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
	var out C14ScalarFused
	n, err := frugal.DecodeObject(inOrder, &out)
	require.NoError(t, err)
	require.Equal(t, len(inOrder), n)
	require.Equal(t, want, &out)

	// 2. Reversed order.
	rev := build([]int{10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0})
	out = C14ScalarFused{}
	n, err = frugal.DecodeObject(rev, &out)
	require.NoError(t, err)
	require.Equal(t, len(rev), n)
	require.Equal(t, want, &out)

	// 3. Shuffled order (mid-batch deopt).
	shuf := build([]int{0, 1, 5, 2, 4, 3, 7, 6, 10, 8, 9})
	out = C14ScalarFused{}
	n, err = frugal.DecodeObject(shuf, &out)
	require.NoError(t, err)
	require.Equal(t, len(shuf), n)
	require.Equal(t, want, &out)

	// 4. Missing optional field (field 8 omitted) + partial batch.
	noOpt := build([]int{0, 3, 9})
	out = C14ScalarFused{}
	n, err = frugal.DecodeObject(noOpt, &out)
	require.NoError(t, err)
	require.Equal(t, len(noOpt), n)
	require.Equal(t, &C14ScalarFused{B1: true, I32: want.I32, B: want.B}, &out)

	// 5. Duplicate fields (last wins) + unknown field (skipped) + wrong-type field (skipped).
	dupAndUnk := build(
		[]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
		encodeField(99, "unknown-skip-me"),
		encodeField(5, int64(55555)),
		encodeField(3, "wrong-type-for-i16-should-skip"),
	)
	out = C14ScalarFused{}
	n, err = frugal.DecodeObject(dupAndUnk, &out)
	require.NoError(t, err)
	require.Equal(t, len(dupAndUnk), n)
	wantDup := *want
	wantDup.I64 = 55555
	require.Equal(t, &wantDup, &out)

	// 6. Truncated at every single byte offset 0..len(inOrder)-1.
	for cut := 0; cut < len(inOrder); cut++ {
		var truncOut C14ScalarFused
		_, err := frugal.DecodeObject(inOrder[:cut], &truncOut)
		require.Error(t, err, "expected error for truncation at byte %d/%d", cut, len(inOrder))
	}
}
