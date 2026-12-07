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

func TestDerefArenaBoundsRetainedSize(t *testing.T) {
	type small struct{ Value int64 }
	type large struct{ Padding [2000]byte }
	smallType := reflect.TypeOf(small{})
	largeType := reflect.TypeOf(large{})

	sparse := []derefDesc{{rt: smallType}, {rt: largeType}}
	require.Nil(t, buildDerefArena(sparse))

	dense := []derefDesc{{rt: smallType}, {rt: largeType}, {rt: smallType}, {rt: smallType}}
	arena := buildDerefArena(dense)
	require.NotNil(t, arena)
	require.Equal(t, 3*smallType.Size(), arena.Size())
	require.True(t, dense[0].inArena)
	require.False(t, dense[1].inArena)
	require.True(t, dense[2].inArena)
	require.True(t, dense[3].inArena)
}

func TestLeafJIT_LeftwardOverlappingBinaryEncode(t *testing.T) {
	type record struct {
		Data []byte `frugal:"1,required,binary"`
	}

	// Leave room for the field header and length before either payload.
	// Test each native copy boundary and both partial and full vector tails.
	const payload = 7
	for n := 0; n <= 260; n++ {
		for _, shift := range []int{1, 3, 17, 31} {
			backing := make([]byte, payload+n+shift+1)
			input := backing[payload+shift : payload+shift+n]
			for i := range input {
				input[i] = byte(i*37 + 13)
			}
			want := bytes.Clone(input)
			value := &record{Data: input}
			wire := backing[:EncodedSize(value)]
			written, err := EncodeObject(wire, nil, value)
			require.NoError(t, err)
			require.Equal(t, len(wire), written)
			require.True(t, bytes.Equal(want, wire[payload:payload+n]),
				"payload differs at length %d and shift %d", n, shift)
		}
	}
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

type testEnum2 int64

type testFastPtrEnumMaps struct {
	I64Ptr   map[int64]*testSub                `frugal:"1,default,map<i64:testSub>"`
	I32Ptr   map[int32]*testSub                `frugal:"2,default,map<i32:testSub>"`
	StrPtr   map[string]*testSub               `frugal:"3,default,map<string:testSub>"`
	EnumPtr  map[testEnum]*testSub             `frugal:"4,default,map<testEnum:testSub>"`
	Nested   map[testEnum]map[testEnum2]*testSub `frugal:"5,default,map<testEnum:map<testEnum2:testSub>>"`
	I64Enum  map[int64]testEnum                `frugal:"6,default,map<i64:testEnum>"`
	EnumStr  map[testEnum]string               `frugal:"7,default,map<testEnum:string>"`
	I64I16   map[int64]int16                   `frugal:"8,default,map<i64:i16>"`
	StrEnum  map[string]testEnum               `frugal:"9,default,map<string:testEnum>"`
	I32Enum  map[int32]testEnum                `frugal:"10,default,map<i32:testEnum>"`
	EnumEnum map[testEnum]testEnum2            `frugal:"11,default,map<testEnum:testEnum2>"`
	EnumI16  map[testEnum]int16                `frugal:"12,default,map<testEnum:i16>"`
}

func TestFastPtrAndEnumMaps(t *testing.T) {
	src := &testFastPtrEnumMaps{
		I64Ptr: map[int64]*testSub{
			-100: {Name: "neg", Val: -1},
			42:   {Name: "pos", Val: 42},
		},
		I32Ptr: map[int32]*testSub{
			-7: {Name: "i32a", Val: 7},
			9:  {Name: "i32b", Val: 9},
		},
		StrPtr: map[string]*testSub{
			"alpha": {Name: "a", Val: 1},
			"beta":  {Name: "b", Val: 2},
		},
		EnumPtr: map[testEnum]*testSub{
			-5:  {Name: "eneg", Val: -5},
			100: {Name: "epos", Val: 100},
		},
		Nested: map[testEnum]map[testEnum2]*testSub{
			-1: {
				-2: {Name: "deep1", Val: 11},
				3:  {Name: "deep2", Val: 22},
			},
			10: {},
		},
		I64Enum:  map[int64]testEnum{1: -3, 2: 99},
		EnumStr:  map[testEnum]string{-10: "minus", 20: "plus"},
		I64I16:   map[int64]int16{1: -32000, 2: 32000},
		StrEnum:  map[string]testEnum{"neg": -42, "pos": 77},
		I32Enum:  map[int32]testEnum{-1: -99, 5: 55},
		EnumEnum: map[testEnum]testEnum2{-3: -4, 5: 6},
		EnumI16:  map[testEnum]int16{-8: -123, 8: 456},
	}

	sz := EncodedSize(src)
	buf := make([]byte, sz)
	n, err := EncodeObject(buf, nil, src)
	require.NoError(t, err)
	require.Equal(t, sz, n)

	var dst testFastPtrEnumMaps
	dn, err := DecodeObject(buf, &dst)
	require.NoError(t, err)
	require.Equal(t, sz, dn)
	require.Equal(t, src, &dst)

	// Empty and single-entry (cnt == 1) maps.
	one := &testFastPtrEnumMaps{
		I64Ptr:  map[int64]*testSub{1: {Name: "only", Val: 1}},
		I32Ptr:  map[int32]*testSub{},
		StrPtr:  map[string]*testSub{"k": {Name: "v", Val: 3}},
		EnumPtr: map[testEnum]*testSub{-1: {Name: "e", Val: -1}},
		Nested:  map[testEnum]map[testEnum2]*testSub{1: {2: {Name: "n", Val: 2}}},
		I64Enum: map[int64]testEnum{},
		EnumStr: map[testEnum]string{},
		I64I16:  map[int64]int16{},
		StrEnum: map[string]testEnum{},
		I32Enum: map[int32]testEnum{},
		EnumEnum: map[testEnum]testEnum2{},
		EnumI16:  map[testEnum]int16{},
	}
	sz1 := EncodedSize(one)
	buf1 := make([]byte, sz1)
	n1, err := EncodeObject(buf1, nil, one)
	require.NoError(t, err)
	require.Equal(t, sz1, n1)
	var dst1 testFastPtrEnumMaps
	dn1, err := DecodeObject(buf1, &dst1)
	require.NoError(t, err)
	require.Equal(t, sz1, dn1)
	require.Equal(t, one, &dst1)

	// Nil pointer value inside map encodes as empty struct (tSTOP).
	withNil := &testFastPtrEnumMaps{
		I64Ptr: map[int64]*testSub{7: nil},
	}
	szn := EncodedSize(withNil)
	bufn := make([]byte, szn)
	nn, err := EncodeObject(bufn, nil, withNil)
	require.NoError(t, err)
	require.Equal(t, szn, nn)
	var dstn testFastPtrEnumMaps
	_, err = DecodeObject(bufn, &dstn)
	require.NoError(t, err)
	require.NotNil(t, dstn.I64Ptr[7])
	require.Equal(t, &testSub{}, dstn.I64Ptr[7])

	// GC stress across repeated decodes.
	results := make([]testFastPtrEnumMaps, 0, 200)
	for i := 0; i < 200; i++ {
		var out testFastPtrEnumMaps
		_, err := DecodeObject(buf, &out)
		require.NoError(t, err)
		results = append(results, out)
		if i%25 == 0 {
			runtime.GC()
		}
	}
	runtime.GC()
	for i := range results {
		require.Equal(t, src, &results[i])
	}
}

type testFallthroughStruct struct {
	A int64   `frugal:"1,optional,i64"`
	B *string `frugal:"2,optional,string"`
	C int32   `frugal:"3,optional,i32"`
	D string  `frugal:"4,optional,string"`
}

func TestSpeculativeFallthroughDecode(t *testing.T) {
	// 1. Out-of-order fields: 4, 1, 3, STOP (field 2 missing).
	var buf []byte
	buf = thrift.Binary.AppendFieldBegin(buf, thrift.STRING, 4)
	buf = thrift.Binary.AppendString(buf, "four")
	buf = thrift.Binary.AppendFieldBegin(buf, thrift.I64, 1)
	buf = thrift.Binary.AppendI64(buf, 111)
	buf = thrift.Binary.AppendFieldBegin(buf, thrift.I32, 3)
	buf = thrift.Binary.AppendI32(buf, 33)
	buf = thrift.Binary.AppendFieldStop(buf)

	var out testFallthroughStruct
	n, err := DecodeObject(buf, &out)
	require.NoError(t, err)
	require.Equal(t, len(buf), n)
	require.Equal(t, int64(111), out.A)
	require.Nil(t, out.B)
	require.Equal(t, int32(33), out.C)
	require.Equal(t, "four", out.D)

	// 2. Unknown field (id=99) + type mismatch on field 2 (i32 instead of string) + valid fields 1, 4.
	var buf2 []byte
	buf2 = thrift.Binary.AppendFieldBegin(buf2, thrift.I64, 1)
	buf2 = thrift.Binary.AppendI64(buf2, 777)
	buf2 = thrift.Binary.AppendFieldBegin(buf2, thrift.STRING, 99)
	buf2 = thrift.Binary.AppendString(buf2, "skip-me")
	buf2 = thrift.Binary.AppendFieldBegin(buf2, thrift.I32, 2)
	buf2 = thrift.Binary.AppendI32(buf2, 999)
	buf2 = thrift.Binary.AppendFieldBegin(buf2, thrift.STRING, 4)
	buf2 = thrift.Binary.AppendString(buf2, "ok")
	buf2 = thrift.Binary.AppendFieldStop(buf2)

	var out2 testFallthroughStruct
	n2, err := DecodeObject(buf2, &out2)
	require.NoError(t, err)
	require.Equal(t, len(buf2), n2)
	require.Equal(t, int64(777), out2.A)
	require.Nil(t, out2.B)
	require.Equal(t, int32(0), out2.C)
	require.Equal(t, "ok", out2.D)

	// 3. Truncated buffer (missing STOP byte) must return EOF error.
	var out3 testFallthroughStruct
	_, err = DecodeObject(buf[:len(buf)-1], &out3)
	require.Error(t, err)

	// 4. Optional *string strSlab decode + GC stress.
	sVal := "hello-str-slab"
	in4 := &testFallthroughStruct{A: 1, B: &sVal, C: 3, D: "end"}
	b4 := make([]byte, EncodedSize(in4))
	_, err = EncodeObject(b4, nil, in4)
	require.NoError(t, err)
	var strs []*string
	for i := 0; i < 150; i++ {
		var o testFallthroughStruct
		_, err := DecodeObject(b4, &o)
		require.NoError(t, err)
		require.NotNil(t, o.B)
		require.Equal(t, sVal, *o.B)
		strs = append(strs, o.B)
	}
	runtime.GC()
	for _, sp := range strs {
		require.Equal(t, sVal, *sp)
	}
}

func TestCycle14_AMD64EmitDisassembly(t *testing.T) {
	// Verify AMD64 codegen produces valid x86-64 machine code for all Cycle 14 IR ops:
	// dStrPtr, dBatchCheck, dExpectScalarAt, dScalarAt, dReqWideInit, dReqWideMark, dReqWideCheck.
	fields := make([]reflect.StructField, 70)
	for i := 0; i < 68; i++ {
		var ft reflect.Type
		var tag string
		switch i % 7 {
		case 0:
			ft, tag = reflect.TypeOf(false), "bool"
		case 1:
			ft, tag = reflect.TypeOf(int8(0)), "i8"
		case 2:
			ft, tag = reflect.TypeOf(int16(0)), "i16"
		case 3:
			ft, tag = reflect.TypeOf(int32(0)), "i32"
		case 4:
			ft, tag = reflect.TypeOf(int64(0)), "i64"
		case 5:
			ft, tag = reflect.TypeOf(float64(0)), "double"
		default:
			ft, tag = reflect.TypeOf(testEnum(0)), "testEnum"
		}
		fields[i] = reflect.StructField{
			Name: "F" + string(rune('A'+i/26)) + string(rune('A'+i%26)),
			Type: ft,
			Tag:  reflect.StructTag("frugal:\"" + string(rune('0'+(i+1)/10)) + string(rune('0'+(i+1)%10)) + ",required," + tag + "\""),
		}
	}
	fields[68] = reflect.StructField{
		Name: "SP1",
		Type: reflect.TypeOf((*string)(nil)),
		Tag:  `frugal:"69,optional,string"`,
	}
	fields[69] = reflect.StructField{
		Name: "SP2",
		Type: reflect.TypeOf((*string)(nil)),
		Tag:  `frugal:"70,optional,string"`,
	}
	st := reflect.StructOf(fields)
	ir, _, err := compileDecoderIR(st, opts.GetDefaultOptions())
	require.NoError(t, err)

	var seenStrPtr, seenBatch, seenExpectScalar, seenScalarAt, seenWideInit, seenWideMark, seenWideCheck bool
	for _, in := range ir.ins {
		switch in.op {
		case dStrPtr:
			seenStrPtr = true
		case dBatchCheck:
			seenBatch = true
		case dExpectScalarAt:
			seenExpectScalar = true
		case dScalarAt:
			seenScalarAt = true
		case dReqWideInit:
			seenWideInit = true
		case dReqWideMark:
			seenWideMark = true
		case dReqWideCheck:
			seenWideCheck = true
		}
	}
	require.True(t, seenStrPtr, "expected dStrPtr in IR")
	require.True(t, seenBatch, "expected dBatchCheck in IR")
	require.True(t, seenExpectScalar, "expected dExpectScalarAt in IR")
	require.True(t, seenScalarAt, "expected dScalarAt in IR")
	require.True(t, seenWideInit, "expected dReqWideInit in IR")
	require.True(t, seenWideMark, "expected dReqWideMark in IR")
	require.True(t, seenWideCheck, "expected dReqWideCheck in IR")

	code, err := emitDecoderAMD64(ir)
	require.NoError(t, err)
	require.NotEmpty(t, code)

	// Disassemble up to the trailing jump tables (everything before first RET-padded table,
	// checking at least the first 100 instructions decode cleanly as valid x86-64).
	off := 0
	decoded := 0
	for off < len(code) && decoded < 200 {
		inst, err := x86asm.Decode(code[off:], 64)
		require.NoError(t, err, "invalid x86-64 encoding at offset %d", off)
		require.Greater(t, inst.Len, 0)
		off += inst.Len
		decoded++
	}
	require.GreaterOrEqual(t, decoded, 100)
}

func TestCycle15_AMD64SIMDDisassembly(t *testing.T) {
	origSSSE3 := x64HasSSSE3
	x64HasSSSE3 = true
	defer func() { x64HasSSSE3 = origSSSE3 }()

	type simdAndBatchStruct struct {
		B    bool       `frugal:"1,default,bool"`
		I8   int8       `frugal:"2,default,i8"`
		I16  int16      `frugal:"3,default,i16"`
		I32  int32      `frugal:"4,default,i32"`
		I64  int64      `frugal:"5,default,i64"`
		F64  float64    `frugal:"6,default,double"`
		En   testEnum   `frugal:"7,default,testEnum"`
		LI16 []int16    `frugal:"8,default,list<i16>"`
		LI32 []int32    `frugal:"9,default,list<i32>"`
		LI64 []int64    `frugal:"10,default,list<i64>"`
		LF64 []float64  `frugal:"11,default,list<double>"`
		LEn  []testEnum `frugal:"12,default,list<testEnum>"`
		Str  string     `frugal:"13,default,string"`
		Bin  []byte     `frugal:"14,default,binary"`
		PStr *string    `frugal:"15,optional,string"`
	}

	st := reflect.TypeOf(simdAndBatchStruct{})
	encIR, _, err := compileEncoderIR(st, opts.GetDefaultOptions())
	require.NoError(t, err)

	var seenFusedScalar int
	for _, in := range encIR.ins {
		if in.op == eWriteFieldScalarAt {
			seenFusedScalar++
		}
	}
	require.Equal(t, 7, seenFusedScalar, "expected all 7 consecutive scalars to use eWriteFieldScalarAt")

	encCode, err := emitEncoderAMD64(encIR)
	require.NoError(t, err)
	require.NotEmpty(t, encCode)

	var encMovdqu, encPshufb int
	for off := 0; off < len(encCode); {
		inst, err := x86asm.Decode(encCode[off:], 64)
		require.NoError(t, err, "invalid x86-64 encoder encoding at offset %d", off)
		require.Greater(t, inst.Len, 0)
		switch inst.Op {
		case x86asm.MOVDQU:
			encMovdqu++
		case x86asm.PSHUFB:
			encPshufb++
		}
		off += inst.Len
	}
	// 4 SIMD slice types (i16, i32, i64, f64) * 3 PSHUFB (2 in 32B loop + 1 in 16B tail) = 12 PSHUFB.
	require.Equal(t, 12, encPshufb, "expected 12 PSHUFB instructions in AMD64 encoder")
	require.GreaterOrEqual(t, encMovdqu, 24, "expected MOVDQU loads/stores in AMD64 encoder")

	decIR, _, err := compileDecoderIR(st, opts.GetDefaultOptions())
	require.NoError(t, err)
	decCode, err := emitDecoderAMD64(decIR)
	require.NoError(t, err)
	require.NotEmpty(t, decCode)

	var decMovdqu, decPshufb int
	// Stop before trailing dense jump table if any: decode until we've seen all PSHUFBs and valid instructions.
	for off := 0; off < len(decCode); {
		inst, err := x86asm.Decode(decCode[off:], 64)
		if err != nil {
			// Trailing jump table data after code epilogue.
			break
		}
		require.Greater(t, inst.Len, 0)
		switch inst.Op {
		case x86asm.MOVDQU:
			decMovdqu++
		case x86asm.PSHUFB:
			decPshufb++
		}
		off += inst.Len
	}
	require.Equal(t, 12, decPshufb, "expected 12 PSHUFB instructions in AMD64 decoder")
	require.GreaterOrEqual(t, decMovdqu, 24, "expected MOVDQU loads/stores in AMD64 decoder")
}
