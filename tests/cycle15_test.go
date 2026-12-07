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
	"bytes"
	"fmt"
	"math"
	"testing"

	"github.com/cloudwego/frugal"
	fdebug "github.com/cloudwego/frugal/debug"
	freflect "github.com/cloudwego/frugal/internal/reflect"
	"github.com/stretchr/testify/require"
)

type cycle15SIMDSlices struct {
	LBool []bool     `frugal:"1,default,list<bool>"`
	LI8   []int8     `frugal:"2,default,list<i8>"`
	LI16  []int16    `frugal:"3,default,list<i16>"`
	LI32  []int32    `frugal:"4,default,list<i32>"`
	LI64  []int64    `frugal:"5,default,list<i64>"`
	LF64  []float64  `frugal:"6,default,list<double>"`
	LEnum []ArchEnum `frugal:"7,default,list<ArchEnum>"`
}

func makeCycle15SIMDSlices(n int) *cycle15SIMDSlices {
	s := &cycle15SIMDSlices{
		LBool: make([]bool, n),
		LI8:   make([]int8, n),
		LI16:  make([]int16, n),
		LI32:  make([]int32, n),
		LI64:  make([]int64, n),
		LF64:  make([]float64, n),
		LEnum: make([]ArchEnum, n),
	}
	for i := 0; i < n; i++ {
		s.LBool[i] = (i%3 == 0)
		s.LI8[i] = int8((i*37 - 128) & 0xff)
		s.LI16[i] = int16((i*257 - 32000) ^ 0x5a5a)
		s.LI32[i] = int32((i*0x01020304 - 0x40000000) ^ 0x13579bdf)
		s.LI64[i] = int64(i)*0x0102030405060708 ^ -0x123456789abcdef0
		s.LF64[i] = math.Float64frombits(uint64(0x3ff0000000000000) | uint64(i*0x000102030405))
		s.LEnum[i] = ArchEnum(int32(i*17 - 500))
	}
	return s
}

func TestCycle15_SIMDScalarSlices_AllLengths(t *testing.T) {
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257}
	dec := frugal.NewReusableDecoder()

	for _, n := range lengths {
		n := n
		t.Run(fmt.Sprintf("len_%d", n), func(t *testing.T) {
			in := makeCycle15SIMDSlices(n)

			sz := frugal.EncodedSize(in)
			encBuf := make([]byte, sz)
			wn, err := frugal.EncodeObject(encBuf, nil, in)
			require.NoError(t, err)
			require.Equal(t, sz, wn)

			appBuf, err := frugal.AppendObject(nil, in)
			require.NoError(t, err)
			require.Equal(t, encBuf, appBuf, "AppendObject must match EncodeObject bit-for-bit")

			refSz := freflect.EncodedSize(in)
			require.Equal(t, refSz, sz)
			refBuf, err := freflect.Append(make([]byte, 0, refSz), in)
			require.NoError(t, err)
			require.Equal(t, refBuf, encBuf, "JIT EncodeObject must match freflect bit-for-bit")

			var out cycle15SIMDSlices
			dn, err := frugal.DecodeObject(encBuf, &out)
			require.NoError(t, err)
			require.Equal(t, sz, dn)
			require.Equal(t, *in, out)

			var outReuse cycle15SIMDSlices
			rn, err := dec.DecodeObject(encBuf, &outReuse)
			require.NoError(t, err)
			require.Equal(t, sz, rn)
			require.Equal(t, *in, outReuse)

			var outRef cycle15SIMDSlices
			rdn, err := freflect.Decode(encBuf, &outRef)
			require.NoError(t, err)
			require.Equal(t, sz, rdn)
			require.Equal(t, outRef, out)
		})
	}
}

// cycle15InterleavedScalars tests fused scalar batches interleaved with optional/default/string fields,
// negative field-offset deltas (Go struct layout order != Thrift field ID order), and >4 KiB struct offsets.
type cycle15InterleavedScalars struct {
	// Intentionally reverse Go field offsets relative to Thrift field IDs to exercise negative deltas.
	F8  int64    `frugal:"8,required,i64"`
	F7  ArchEnum `frugal:"7,default,ArchEnum"`
	F6  float64  `frugal:"6,required,double"`
	F5  string   `frugal:"5,default,string"`
	F4  int32    `frugal:"4,optional,i32" default:"42"`
	F3  int16    `frugal:"3,required,i16"`
	F2  int8     `frugal:"2,default,i8"`
	F1  bool     `frugal:"1,required,bool"`
	Pad [4200]byte
	F9  int64    `frugal:"9,default,i64"`
	F10 int32    `frugal:"10,required,i32"`
	F11 int16    `frugal:"11,default,i16"`
	F12 bool     `frugal:"12,default,bool"`
	F13 int8     `frugal:"13,default,i8"`
	F14 float64  `frugal:"14,default,double"`
	F15 ArchEnum `frugal:"15,default,ArchEnum"`
}

func TestCycle15_EncoderFusedScalarBatch(t *testing.T) {
	cases := []struct {
		name    string
		val     interface{}
		newV    func() interface{}
		hasMaps bool
	}{
		{
			name: "ScalarAndRequiredDense",
			val:  makeArchScalarAndRequiredDense(),
			newV: func() interface{} { return new(ArchScalarAndRequiredDense) },
		},
		{
			name:    "UltraWideSparse_136F",
			val:     makeArchUltraWideSparse(),
			newV:    func() interface{} { return new(ArchUltraWideSparse) },
			hasMaps: true,
		},
		{
			name: "Interleaved_DefaultOmitted",
			val: &cycle15InterleavedScalars{
				F1: true, F2: -19, F3: -12345, F4: 42, F5: "mid-string",
				F6: 3.141592653589793, F7: ArchEnum(-999), F8: -0x123456789abcdef,
				F9: 0x0fedcba987654321, F10: -0x76543210, F11: 32767, F12: true,
				F13: 127, F14: -2.718281828, F15: ArchEnum(123456),
			},
			newV: func() interface{} { return new(cycle15InterleavedScalars) },
		},
		{
			name: "Interleaved_DefaultPresent",
			val: &cycle15InterleavedScalars{
				F1: false, F2: 77, F3: 23456, F4: 999, F5: "",
				F6: -0.5, F7: ArchEnum(3), F8: 1,
				F9: -1, F10: 2, F11: -3, F12: false,
				F13: -128, F14: 1e100, F15: ArchEnum(-1),
			},
			newV: func() interface{} { return new(cycle15InterleavedScalars) },
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			sz := frugal.EncodedSize(tc.val)
			encBuf := make([]byte, sz)
			wn, err := frugal.EncodeObject(encBuf, nil, tc.val)
			require.NoError(t, err)
			require.Equal(t, sz, wn)

			appBuf, err := frugal.AppendObject(nil, tc.val)
			require.NoError(t, err)
			require.Equal(t, sz, len(appBuf))
			if !tc.hasMaps {
				require.Equal(t, encBuf, appBuf)
			}

			refSz := freflect.EncodedSize(tc.val)
			require.Equal(t, refSz, sz)
			refBuf, err := freflect.Append(make([]byte, 0, refSz), tc.val)
			require.NoError(t, err)
			require.Equal(t, refSz, len(refBuf))
			if !tc.hasMaps {
				require.Equal(t, refBuf, encBuf, "fused scalar batch wire bytes must match freflect")
			}

			dst := tc.newV()
			dn, err := frugal.DecodeObject(encBuf, dst)
			require.NoError(t, err)
			require.Equal(t, sz, dn)

			appDst := tc.newV()
			appDecN, err := frugal.DecodeObject(appBuf, appDst)
			require.NoError(t, err)
			require.Equal(t, sz, appDecN)
			require.Equal(t, dst, appDst)

			refDst := tc.newV()
			rdn, err := freflect.Decode(encBuf, refDst)
			require.NoError(t, err)
			require.Equal(t, sz, rdn)
			require.Equal(t, refDst, dst)
		})
	}
}

type cycle15LargeStrBin struct {
	Head   string  `frugal:"1,default,string"`
	BigBin []byte  `frugal:"2,default,binary"`
	Mid    string  `frugal:"3,default,string"`
	BigStr string  `frugal:"4,default,string"`
	BigPtr *string `frugal:"5,optional,string"`
	Tail1  string  `frugal:"6,default,string"`
	Tail2  []byte  `frugal:"7,default,binary"`
}

func TestCycle15_LargeStringAndBinaryAlloc(t *testing.T) {
	sizes := []int{2048, 2049, 4096, 8192, 65536}
	dec := frugal.NewReusableDecoder()

	for _, n := range sizes {
		n := n
		t.Run(fmt.Sprintf("size_%d", n), func(t *testing.T) {
			bigBin := make([]byte, n)
			bigStrBytes := make([]byte, n)
			bigPtrBytes := make([]byte, n)
			for i := 0; i < n; i++ {
				bigBin[i] = byte((i*31 + 7) & 0xff)
				bigStrBytes[i] = byte('a' + (i % 26))
				bigPtrBytes[i] = byte('A' + ((i * 3) % 26))
			}
			bigPtr := string(bigPtrBytes)
			in := &cycle15LargeStrBin{
				Head:   "head-small",
				BigBin: bigBin,
				Mid:    "mid-small",
				BigStr: string(bigStrBytes),
				BigPtr: &bigPtr,
				Tail1:  "tail-small-str",
				Tail2:  []byte("tail-small-bin"),
			}

			sz := frugal.EncodedSize(in)
			buf := make([]byte, sz)
			wn, err := frugal.EncodeObject(buf, nil, in)
			require.NoError(t, err)
			require.Equal(t, sz, wn)

			var out cycle15LargeStrBin
			dn, err := frugal.DecodeObject(buf, &out)
			require.NoError(t, err)
			require.Equal(t, sz, dn)
			require.Equal(t, in.Head, out.Head)
			require.True(t, bytes.Equal(in.BigBin, out.BigBin))
			require.Equal(t, in.Mid, out.Mid)
			require.Equal(t, in.BigStr, out.BigStr)
			require.NotNil(t, out.BigPtr)
			require.Equal(t, *in.BigPtr, *out.BigPtr)
			require.Equal(t, in.Tail1, out.Tail1)
			require.True(t, bytes.Equal(in.Tail2, out.Tail2))

			// Verify ReusableDecoder also decodes identically.
			var outReuse cycle15LargeStrBin
			rn, err := dec.DecodeObject(buf, &outReuse)
			require.NoError(t, err)
			require.Equal(t, sz, rn)
			require.Equal(t, out, outReuse)
		})
	}

	// Verify BinaryPayload_4KB stateless DecodeObject allocates < 5000 B/op (down from ~8269 B/op) when JIT is active.
	t.Run("BinaryPayload_4KB_AllocBudget", func(t *testing.T) {
		val := makeArchBinaryPayload()
		sz := frugal.EncodedSize(val)
		buf := make([]byte, sz)
		_, err := frugal.EncodeObject(buf, nil, val)
		require.NoError(t, err)

		// Warm up JIT and slabPool.
		var warm ArchBinaryPayload
		_, err = frugal.DecodeObject(buf, &warm)
		require.NoError(t, err)

		stats := fdebug.GetStats()
		if stats.Memory.Count == 0 {
			t.Skip("JIT disabled (FRUGAL_NO_JIT=1 or -race)")
		}

		res := testing.Benchmark(func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				var out ArchBinaryPayload
				_, err := frugal.DecodeObject(buf, &out)
				if err != nil {
					b.Fatal(err)
				}
			}
		})
		allocBytes := res.AllocedBytesPerOp()
		t.Logf("BinaryPayload_4KB DecodeObject: %d B/op, %d allocs/op", allocBytes, res.AllocsPerOp())
		require.Less(t, allocBytes, int64(5000), "expected exact-size large binary alloc to keep BinaryPayload_4KB < 5000 B/op")
	})
}
