//go:build (arm64 || amd64) && !race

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
	"bytes"
	"reflect"
	"runtime"
	"runtime/pprof"
	"sync"
	"testing"

	"github.com/cloudwego/frugal/internal/opts"
	"github.com/cloudwego/gopkg/protocol/thrift"
	"github.com/stretchr/testify/require"
	"golang.org/x/arch/x86/x86asm"
)

type testEnum int64

type testSub struct {
	Name string `frugal:"1,default,string"`
	Val  int64  `frugal:"2,default,i64"`
}

type testAllTypes struct {
	B      bool                  `frugal:"1,default,bool"`
	I8     int8                  `frugal:"2,default,i8"`
	I16    int16                 `frugal:"3,default,i16"`
	I32    int32                 `frugal:"4,default,i32"`
	I64    int64                 `frugal:"5,default,i64"`
	F64    float64               `frugal:"6,default,double"`
	Str    string                `frugal:"7,default,string"`
	Bin    []byte                `frugal:"8,default,binary"`
	Enum   testEnum              `frugal:"9,default,testEnum"`
	OptB   *bool                 `frugal:"10,optional,bool"`
	OptI8  *int8                 `frugal:"11,optional,i8"`
	OptI16 *int16                `frugal:"12,optional,i16"`
	OptI32 *int32                `frugal:"13,optional,i32"`
	OptI64 *int64                `frugal:"14,optional,i64"`
	OptF64 *float64              `frugal:"15,optional,double"`
	OptStr *string               `frugal:"16,optional,string"`
	OptEn  *testEnum             `frugal:"17,optional,testEnum"`
	Sub    *testSub              `frugal:"18,default,testSub"`
	OptSub *testSub              `frugal:"19,optional,testSub"`
	LBool  []bool                `frugal:"20,default,list<bool>"`
	LI16   []int16               `frugal:"21,default,list<i16>"`
	LI32   []int32               `frugal:"22,default,list<i32>"`
	LI64   []int64               `frugal:"23,default,list<i64>"`
	LF64   []float64             `frugal:"24,default,list<double>"`
	LEnum  []testEnum            `frugal:"25,default,list<testEnum>"`
	LStr   []string              `frugal:"26,default,list<string>"`
	LSub   []*testSub            `frugal:"27,default,list<testSub>"`
	MSS    map[string]string     `frugal:"28,default,map<string:string>"`
	MI64S  map[int64]string      `frugal:"29,default,map<i64:string>"`
	MSI64  map[string]int64      `frugal:"30,default,map<string:i64>"`
	MEnum  map[testEnum]int64    `frugal:"31,default,map<testEnum:i64>"`
	MSub   map[string]*testSub   `frugal:"32,default,map<string:testSub>"`
	NoCpS  string                `frugal:"33,default,string,nocopy"`
	NoCpB  []byte                `frugal:"34,default,binary,nocopy"`
	SetStr []string              `frugal:"35,default,set<string>"`
	SetI64 []int64               `frugal:"36,default,set<i64>"`
}

func ptr[T any](v T) *T { return &v }

func TestLeafJIT_AllTypesRoundTrip(t *testing.T) {
	in := &testAllTypes{
		B:      true,
		I8:     -42,
		I16:    -12345,
		I32:    -987654321,
		I64:    -1234567890123456789,
		F64:    3.141592653589793,
		Str:    "hello leaf-frame jit on go 1.27!",
		Bin:    []byte{0, 1, 2, 255, 128, 64},
		Enum:   testEnum(-3948394),
		OptB:   ptr(true),
		OptI8:  ptr(int8(-7)),
		OptI16: ptr(int16(30000)),
		OptI32: ptr(int32(-999)),
		OptI64: ptr(int64(1 << 50)),
		OptF64: ptr(-2.718281828),
		OptStr: ptr("optional-string-value"),
		OptEn:  ptr(testEnum(-123456)),
		Sub:    &testSub{Name: "child", Val: 99},
		OptSub: &testSub{Name: "opt-child", Val: -77},
		LBool:  []bool{true, false, true, true},
		LI16:   []int16{-1, 0, 1, 32767, -32768},
		LI32:   []int32{-100, 0, 100, 0x12345678},
		LI64:   []int64{-1 << 60, 0, 1 << 60},
		LF64:   []float64{-1.5, 0, 2.5},
		LEnum:  []testEnum{-3948394, 0, 1, 42},
		LStr:   []string{"alpha", "", "gamma", "delta"},
		LSub:   []*testSub{{Name: "s0", Val: 0}, {Name: "s1", Val: 1}, {Name: "s2", Val: 2}},
		MSS:    map[string]string{"k1": "v1", "k2": "", "k3": "v3"},
		MI64S:  map[int64]string{-1: "neg", 0: "zero", 42: "ans"},
		MSI64:  map[string]int64{"a": 1, "b": -2},
		MEnum:  map[testEnum]int64{testEnum(-3948394): -123, testEnum(7): 777},
		MSub:   map[string]*testSub{"foo": {Name: "bar", Val: 123}, "baz": {Name: "qux", Val: -456}},
		NoCpS:  "zero-copy-string",
		NoCpB:  []byte("zero-copy-bytes"),
		SetStr: []string{"u1", "u2", "u3"},
		SetI64: []int64{10, 20, 30, -40},
	}

	sz := EncodedSize(in)
	buf := make([]byte, sz)
	n, err := EncodeObject(buf, nil, in)
	require.NoError(t, err)
	require.Equal(t, sz, n)

	var out testAllTypes
	dn, err := DecodeObject(buf, &out)
	require.NoError(t, err)
	require.Equal(t, sz, dn)
	require.Equal(t, in, &out)
}

func TestLeafJIT_SparseAndRequiredFields(t *testing.T) {
	type sparse struct {
		A int16 `frugal:"30000,required,i16"`
		B int16 `frugal:"400,required,i16"`
		C int16 `frugal:"800,default,i16"`
		D int16 `frugal:"3,default,i16"`
		E int16 `frugal:"802,default,i16"`
	}
	var wire []byte
	for _, id := range []int16{30001, 802, 799, 3, 0, 800, 401, 400, 30000} {
		wire = thrift.Binary.AppendFieldBegin(wire, thrift.I16, id)
		wire = thrift.Binary.AppendI16(wire, id)
	}
	wire = thrift.Binary.AppendFieldStop(wire)
	var out sparse
	n, err := DecodeObject(wire, &out)
	require.NoError(t, err)
	require.Equal(t, len(wire), n)
	require.Equal(t, sparse{30000, 400, 800, 3, 802}, out)

	// Missing required field checks (both single-word and multi-word).
	type oneWord struct {
		First int16 `frugal:"64,required,i16"`
		Last  int16 `frugal:"127,required,i16"`
	}
	type twoWords struct {
		First int16 `frugal:"1,required,i16"`
		Last  int16 `frugal:"127,required,i16"`
	}
	makeWire := func(ids ...int16) []byte {
		var b []byte
		for _, id := range ids {
			b = thrift.Binary.AppendFieldBegin(b, thrift.I16, id)
			b = thrift.Binary.AppendI16(b, id)
		}
		return thrift.Binary.AppendFieldStop(b)
	}
	var o1 oneWord
	_, err = DecodeObject(makeWire(127), &o1)
	require.ErrorContains(t, err, "missing required field 64")
	var o2 twoWords
	_, err = DecodeObject(makeWire(127), &o2)
	require.ErrorContains(t, err, "missing required field 1")
	_, err = DecodeObject(makeWire(1, 127), &o2)
	require.NoError(t, err)
	require.Equal(t, twoWords{1, 127}, o2)
}

type testRecursive struct {
	ID   int64          `frugal:"1,default,i64"`
	Next *testRecursive `frugal:"2,optional,testRecursive"`
}

func TestLeafJIT_DeepRecursive(t *testing.T) {
	// Deeper than DecInlineStackCap (8) to test ExitGrowStack + ExitEncodeDefer/ExitDecodeDefer.
	root := &testRecursive{ID: 0}
	cur := root
	for i := 1; i <= 80; i++ {
		cur.Next = &testRecursive{ID: int64(i)}
		cur = cur.Next
	}
	sz := EncodedSize(root)
	buf := make([]byte, sz)
	n, err := EncodeObject(buf, nil, root)
	require.NoError(t, err)
	require.Equal(t, sz, n)

	var out testRecursive
	dn, err := DecodeObject(buf, &out)
	require.NoError(t, err)
	require.Equal(t, sz, dn)
	require.Equal(t, root, &out)
}

func TestLeafJIT_DuplicateSetAndOversizedWire(t *testing.T) {
	type withSet struct {
		S []string `frugal:"1,default,set<string>"`
	}
	v := &withSet{S: []string{"a", "b", "a"}}
	buf := make([]byte, EncodedSize(v))
	_, err := EncodeObject(buf, nil, v)
	require.Error(t, err)

	// Malformed wire claiming 1 billion strings in a 10-byte buffer must fail without OOM.
	type withList struct {
		L []string `frugal:"1,default,list<string>"`
	}
	bad := []byte{15, 0, 1, 11, 0x3b, 0x9a, 0xca, 0x00, 0}
	var out withList
	_, err = DecodeObject(bad, &out)
	require.Error(t, err)
}

func TestLeafJIT_AMD64CodegenDisassembly(t *testing.T) {
	// Verify AMD64 Leaf-Frame emitter generates valid x86-64 instructions cleanly even when running on ARM64.
	vt := reflect.TypeOf(testAllTypes{})
	eIR, _, err := compileEncoderIR(vt, opts.GetDefaultOptions())
	require.NoError(t, err)
	eCode, err := emitEncoderAMD64(eIR)
	require.NoError(t, err)
	require.NotEmpty(t, eCode)

	dIR, _, err := compileDecoderIR(vt, opts.GetDefaultOptions())
	require.NoError(t, err)
	dCode, err := emitDecoderAMD64(dIR)
	require.NoError(t, err)
	require.NotEmpty(t, dCode)

	// Decode every instruction in encoder code to verify 100% valid x86-64 encodings.
	count := 0
	for off := 0; off < len(eCode); {
		inst, err := x86asm.Decode(eCode[off:], 64)
		require.NoError(t, err, "invalid amd64 encoder instruction at offset %d", off)
		off += inst.Len
		count++
	}
	t.Logf("AMD64 encoder codegen verified: %d bytes, %d instructions; decoder: %d bytes", len(eCode), count, len(dCode))
}

func TestLeafJIT_GCAndPprofStress(t *testing.T) {
	in := &testAllTypes{
		B:     true,
		I64:   99999999999,
		Str:   "pprof-gc-stress-string",
		Bin:   bytes.Repeat([]byte("abc"), 100),
		LI64:  []int64{1, 2, 3, 4, 5, 6, 7, 8},
		LStr:  []string{"one", "two", "three", "four"},
		LSub:  []*testSub{{Name: "a", Val: 1}, {Name: "b", Val: 2}},
		MSS:   map[string]string{"x": "y", "z": "w"},
		MSub:  map[string]*testSub{"m": {Name: "n", Val: 42}},
		Sub:   &testSub{Name: "sub", Val: 7},
		NoCpS: "nocopy",
	}
	sz := EncodedSize(in)
	wire := make([]byte, sz)
	_, err := EncodeObject(wire, nil, in)
	require.NoError(t, err)

	var prof bytes.Buffer
	require.NoError(t, pprof.StartCPUProfile(&prof))
	stopGC := make(chan struct{})
	go func() {
		for {
			select {
			case <-stopGC:
				return
			default:
				runtime.GC()
			}
		}
	}()

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, sz)
			for i := 0; i < 5000; i++ {
				n, err := EncodeObject(buf, nil, in)
				if err != nil || n != sz {
					t.Errorf("encode failed: n=%d err=%v", n, err)
					return
				}
				var out testAllTypes
				dn, err := DecodeObject(buf, &out)
				if err != nil || dn != sz {
					t.Errorf("decode failed at iter %d: sz=%d dn=%d err=%v", i, sz, dn, err)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(stopGC)
	pprof.StopCPUProfile()
}

func TestLeafJIT_Cycle2FastMapsAndSlices(t *testing.T) {
	type fastMapsAndSlices struct {
		MSLS    map[string][]string  `frugal:"1,default,map<string:list<string>>"`
		MSSS    map[string][]string  `frugal:"2,default,map<string:set<string>>"`
		MI64LS  map[int64][]string   `frugal:"3,default,map<i64:list<string>>"`
		MI32LS  map[int32][]string   `frugal:"4,default,map<i32:list<string>>"`
		MSLI64  map[string][]int64   `frugal:"5,default,map<string:list<i64>>"`
		MSLI32  map[string][]int32   `frugal:"6,default,map<string:list<i32>>"`
		MI64LI6 map[int64][]int64    `frugal:"7,default,map<i64:list<i64>>"`
		MI64LI3 map[int64][]int32    `frugal:"8,default,map<i64:list<i32>>"`
		MI64B   map[int64]bool       `frugal:"9,default,map<i64:bool>"`
		MI64F   map[int64]float64    `frugal:"10,default,map<i64:double>"`
		MI32B   map[int32]bool       `frugal:"11,default,map<i32:bool>"`
		MI32F   map[int32]float64    `frugal:"12,default,map<i32:double>"`
		MI64Bin map[int64][]byte     `frugal:"13,default,map<i64:binary>"`
		MI32Bin map[int32][]byte     `frugal:"14,default,map<i32:binary>"`
		EmptyS  []string             `frugal:"15,default,list<string>"`
		EmptyB  [][]byte             `frugal:"16,default,list<binary>"`
		EmptyP  []*testSub           `frugal:"17,default,list<testSub>"`
		OneP    []*testSub           `frugal:"18,default,list<testSub>"`
		OneMap  map[string]*testSub  `frugal:"19,default,map<string:testSub>"`
		OptBin  *[]byte              `frugal:"20,optional,binary"`
	}
	binVal := []byte{1, 2, 3, 4}
	in := &fastMapsAndSlices{
		MSLS:    map[string][]string{"a": {"x", "y"}, "empty": {}},
		MSSS:    map[string][]string{"u": {"p", "q"}},
		MI64LS:  map[int64][]string{100: {"hello", ""}},
		MI32LS:  map[int32][]string{-5: {"neg"}},
		MSLI64:  map[string][]int64{"ids": {1, -2, 3}, "z": {}},
		MSLI32:  map[string][]int32{"k": {7, 8, -9}},
		MI64LI6: map[int64][]int64{42: {100, 200}},
		MI64LI3: map[int64][]int32{42: {10, 20}},
		MI64B:   map[int64]bool{1: true, 2: false},
		MI64F:   map[int64]float64{1: 1.25, -2: -3.5},
		MI32B:   map[int32]bool{3: true, 4: false},
		MI32F:   map[int32]float64{3: 2.5},
		MI64Bin: map[int64][]byte{7: {0xde, 0xad}, 8: {}},
		MI32Bin: map[int32][]byte{9: {0xbe, 0xef}},
		EmptyS:  []string{},
		EmptyB:  [][]byte{},
		EmptyP:  []*testSub{},
		OneP:    []*testSub{{Name: "solo", Val: 1}},
		OneMap:  map[string]*testSub{"only": {Name: "one", Val: 2}},
		OptBin:  &binVal,
	}

	sz := EncodedSize(in)
	buf := make([]byte, sz)
	n, err := EncodeObject(buf, nil, in)
	require.NoError(t, err)
	require.Equal(t, sz, n)

	var out fastMapsAndSlices
	dn, err := DecodeObject(buf, &out)
	require.NoError(t, err)
	require.Equal(t, sz, dn)
	require.Equal(t, in, &out)
	require.NotNil(t, out.EmptyS)
	require.NotNil(t, out.EmptyB)
	require.NotNil(t, out.EmptyP)
	require.NotNil(t, out.MSLS["empty"])
	require.NotNil(t, out.MSLI64["z"])

	// Verify set uniqueness check inside fast map<string:set<string>>!
	dup := &fastMapsAndSlices{
		MSSS: map[string][]string{"u": {"dup", "dup"}},
	}
	dupBuf := make([]byte, EncodedSize(dup))
	_, err = EncodeObject(dupBuf, nil, dup)
	require.Error(t, err)
}
