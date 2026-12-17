//go:build (arm64 || amd64) && go1.24 && !race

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
	"math"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/cloudwego/frugal/internal/defs"
)

type swissDecEnum int64

type swissDecAllMaps struct {
	SS     map[string]string       `frugal:"1,default,map<string:string>"`
	SI64   map[string]int64        `frugal:"2,default,map<string:i64>"`
	I64I64 map[int64]int64         `frugal:"3,default,map<i64:i64>"`
	I64S   map[int64]string        `frugal:"4,default,map<i64:string>"`
	SI32   map[string]int32        `frugal:"5,default,map<string:i32>"`
	I32I32 map[int32]int32         `frugal:"6,default,map<i32:i32>"`
	I64I32 map[int64]int32         `frugal:"7,default,map<i64:i32>"`
	SF64   map[string]float64      `frugal:"8,default,map<string:double>"`
	I64F64 map[int64]float64       `frugal:"9,default,map<i64:double>"`
	SEnum  map[string]swissDecEnum `frugal:"10,default,map<string:swissDecEnum>"`
	EnumS  map[swissDecEnum]string `frugal:"11,default,map<swissDecEnum:string>"`
	EnumE  map[swissDecEnum]swissDecEnum `frugal:"12,default,map<swissDecEnum:swissDecEnum>"`
}

func makeSwissDecAllMaps(n int) *swissDecAllMaps {
	m := &swissDecAllMaps{
		SS:     make(map[string]string, n),
		SI64:   make(map[string]int64, n),
		I64I64: make(map[int64]int64, n),
		I64S:   make(map[int64]string, n),
		SI32:   make(map[string]int32, n),
		I32I32: make(map[int32]int32, n),
		I64I32: make(map[int64]int32, n),
		SF64:   make(map[string]float64, n),
		I64F64: make(map[int64]float64, n),
		SEnum:  make(map[string]swissDecEnum, n),
		EnumS:  make(map[swissDecEnum]string, n),
		EnumE:  make(map[swissDecEnum]swissDecEnum, n),
	}
	for i := 0; i < n; i++ {
		ks := fmt.Sprintf("key_%d", i)
		vs := fmt.Sprintf("val_%d", i)
		m.SS[ks] = vs
		m.SI64[ks] = int64(i*100 - 50)
		m.I64I64[int64(i*7-13)] = int64(i * 1000)
		m.I64S[int64(i*11-3)] = vs
		m.SI32[ks] = int32(i*3 - 10)
		m.I32I32[int32(i*5-7)] = int32(i * 9)
		m.I64I32[int64(i*13+1)] = int32(i - 4)
		m.SF64[ks] = float64(i) + 0.25
		m.I64F64[int64(i*17)] = float64(i) * -1.5
		m.SEnum[ks] = swissDecEnum(i + 1)
		m.EnumS[swissDecEnum(i+1)] = vs
		m.EnumE[swissDecEnum(i+1)] = swissDecEnum(i + 100)
	}
	return m
}

func TestSwissMapDecFastReady(t *testing.T) {
	if !swissMapDecFastReady {
		t.Fatalf("expected swissMapDecFastReady == true on arm64/amd64 Go 1.24+ non-race")
	}
}

func TestSwissMapDecParityAndReuse(t *testing.T) {
	sizes := []int{0, 1, 2, 7, 8, 9, 20}
	reusable := NewReusableDecoder()
	var reuseDst swissDecAllMaps

	for _, n := range sizes {
		src := makeSwissDecAllMaps(n)
		sz := EncodedSize(src)
		buf := make([]byte, sz)
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("EncodeObject(n=%d): %v", n, err)
		}
		buf = buf[:wn]

		// 1. Fresh DecodeObject (SwissMap fast path).
		var fastDst swissDecAllMaps
		rn, err := DecodeObject(buf, &fastDst)
		if err != nil {
			t.Fatalf("DecodeObject fast (n=%d): %v", n, err)
		}
		if rn != len(buf) {
			t.Fatalf("DecodeObject fast (n=%d): read %d != %d", n, rn, len(buf))
		}
		if !reflect.DeepEqual(src, &fastDst) {
			t.Fatalf("DecodeObject fast (n=%d) mismatch:\ngot  %+v\nwant %+v", n, &fastDst, src)
		}

		// 2. Compare against fallback path (swissMapDecFastReady = false).
		prevReady := swissMapDecFastReady
		swissMapDecFastReady = false
		var refDst swissDecAllMaps
		rn2, err := DecodeObject(buf, &refDst)
		swissMapDecFastReady = prevReady
		if err != nil {
			t.Fatalf("DecodeObject fallback (n=%d): %v", n, err)
		}
		if rn2 != rn || !reflect.DeepEqual(&fastDst, &refDst) {
			t.Fatalf("fast vs fallback mismatch (n=%d)", n)
		}

		// 3. ReusableDecoder across varying sizes (exercises fresh, single-group reuse, and multi-table fallback).
		for iter := 0; iter < 3; iter++ {
			rn3, err := reusable.DecodeObject(buf, &reuseDst)
			if err != nil {
				t.Fatalf("ReusableDecoder (n=%d, iter=%d): %v", n, iter, err)
			}
			if rn3 != len(buf) {
				t.Fatalf("ReusableDecoder (n=%d, iter=%d): read %d != %d", n, iter, rn3, len(buf))
			}
			if !reflect.DeepEqual(src, &reuseDst) {
				t.Fatalf("ReusableDecoder (n=%d, iter=%d) mismatch", n, iter)
			}
		}
	}

	// Transition back from 20 -> 5 -> 1 -> 8 on ReusableDecoder.
	for _, n := range []int{5, 1, 8} {
		src := makeSwissDecAllMaps(n)
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("EncodeObject(n=%d): %v", n, err)
		}
		if _, err := reusable.DecodeObject(buf[:wn], &reuseDst); err != nil {
			t.Fatalf("ReusableDecoder transition (n=%d): %v", n, err)
		}
		if !reflect.DeepEqual(src, &reuseDst) {
			t.Fatalf("ReusableDecoder transition (n=%d) mismatch", n)
		}
	}
	reusable.Reset()
}

func appendThriftStr(b []byte, s string) []byte {
	b = binary.BigEndian.AppendUint32(b, uint32(len(s)))
	return append(b, s...)
}

func TestSwissMapDecDuplicateKeys(t *testing.T) {
	// Manually build Thrift Binary payload for swissDecAllMaps with duplicate keys in:
	// field 1: map<string:string> (6 wire entries -> 3 unique keys)
	// field 3: map<i64:i64> (8 wire entries -> 2 unique keys)
	// field 6: map<i32:i32> (5 wire entries -> 1 unique key)
	// field 8: map<string:double> (4 wire entries -> 2 unique keys)
	var buf []byte

	// Field 1: SS (6 entries)
	buf = append(buf, byte(defs.T_map), 0, 1, byte(defs.T_string), byte(defs.T_string))
	buf = binary.BigEndian.AppendUint32(buf, 6)
	ssPairs := [][2]string{
		{"dup", "v1"},
		{"keep", "only"},
		{"dup", "v2"},
		{"other", "a"},
		{"dup", "v3_final"},
		{"other", "b_final"},
	}
	for _, p := range ssPairs {
		buf = appendThriftStr(buf, p[0])
		buf = appendThriftStr(buf, p[1])
	}

	// Field 3: I64I64 (8 entries -> 2 unique)
	buf = append(buf, byte(defs.T_map), 0, 3, byte(defs.T_i64), byte(defs.T_i64))
	buf = binary.BigEndian.AppendUint32(buf, 8)
	for i := int64(0); i < 8; i++ {
		k := i % 2
		buf = binary.BigEndian.AppendUint64(buf, uint64(k))
		buf = binary.BigEndian.AppendUint64(buf, uint64(i*10))
	}

	// Field 6: I32I32 (5 entries -> 1 unique)
	buf = append(buf, byte(defs.T_map), 0, 6, byte(defs.T_i32), byte(defs.T_i32))
	buf = binary.BigEndian.AppendUint32(buf, 5)
	for i := int32(1); i <= 5; i++ {
		buf = binary.BigEndian.AppendUint32(buf, 42)
		buf = binary.BigEndian.AppendUint32(buf, uint32(i*100))
	}

	// Field 8: SF64 (4 entries -> 2 unique)
	buf = append(buf, byte(defs.T_map), 0, 8, byte(defs.T_string), byte(defs.T_double))
	buf = binary.BigEndian.AppendUint32(buf, 4)
	sfPairs := []struct {
		k string
		v float64
	}{
		{"pi", 3.0},
		{"e", 2.0},
		{"pi", 3.14159},
		{"e", 2.71828},
	}
	for _, p := range sfPairs {
		buf = appendThriftStr(buf, p.k)
		buf = binary.BigEndian.AppendUint64(buf, math.Float64bits(p.v))
	}

	// Stop byte
	buf = append(buf, 0)

	var fastDst, refDst, reuseDst swissDecAllMaps
	if _, err := DecodeObject(buf, &fastDst); err != nil {
		t.Fatalf("DecodeObject fast dup: %v", err)
	}
	prevReady := swissMapDecFastReady
	swissMapDecFastReady = false
	_, err := DecodeObject(buf, &refDst)
	swissMapDecFastReady = prevReady
	if err != nil {
		t.Fatalf("DecodeObject ref dup: %v", err)
	}

	if !reflect.DeepEqual(&fastDst, &refDst) {
		t.Fatalf("dup keys mismatch:\ngot  %+v\nwant %+v", &fastDst, &refDst)
	}
	if len(fastDst.SS) != 3 || fastDst.SS["dup"] != "v3_final" || fastDst.SS["other"] != "b_final" || fastDst.SS["keep"] != "only" {
		t.Fatalf("unexpected SS: %+v", fastDst.SS)
	}
	if len(fastDst.I64I64) != 2 || fastDst.I64I64[0] != 60 || fastDst.I64I64[1] != 70 {
		t.Fatalf("unexpected I64I64: %+v", fastDst.I64I64)
	}
	if len(fastDst.I32I32) != 1 || fastDst.I32I32[42] != 500 {
		t.Fatalf("unexpected I32I32: %+v", fastDst.I32I32)
	}
	if len(fastDst.SF64) != 2 || fastDst.SF64["pi"] != 3.14159 || fastDst.SF64["e"] != 2.71828 {
		t.Fatalf("unexpected SF64: %+v", fastDst.SF64)
	}

	// Also verify under ReusableDecoder (2 iterations so 2nd uses in-place reuse).
	dec := NewReusableDecoder()
	for iter := 0; iter < 2; iter++ {
		if _, err := dec.DecodeObject(buf, &reuseDst); err != nil {
			t.Fatalf("ReusableDecoder dup iter %d: %v", iter, err)
		}
		if !reflect.DeepEqual(&reuseDst, &refDst) {
			t.Fatalf("ReusableDecoder dup iter %d mismatch", iter)
		}
	}
}

func TestSwissMapDecPostDecodeMapOps(t *testing.T) {
	src := makeSwissDecAllMaps(8)
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	var dst swissDecAllMaps
	if _, err := DecodeObject(buf, &dst); err != nil {
		t.Fatalf("DecodeObject: %v", err)
	}

	// Lookup, range, delete, grow 8 -> 32, clear on map[string]string.
	if len(dst.SS) != 8 {
		t.Fatalf("expected len 8, got %d", len(dst.SS))
	}
	seen := 0
	for k, v := range dst.SS {
		if dst.SS[k] != v {
			t.Fatalf("range/lookup mismatch for %q", k)
		}
		seen++
	}
	if seen != 8 {
		t.Fatalf("range visited %d != 8", seen)
	}
	delete(dst.SS, "key_3")
	if len(dst.SS) != 7 {
		t.Fatalf("after delete expected len 7, got %d", len(dst.SS))
	}
	if _, ok := dst.SS["key_3"]; ok {
		t.Fatalf("deleted key still present")
	}
	for i := 8; i < 33; i++ {
		dst.SS["key_"+strconv.Itoa(i)] = "val_" + strconv.Itoa(i)
	}
	if len(dst.SS) != 32 {
		t.Fatalf("after grow expected len 32, got %d", len(dst.SS))
	}
	for i := 0; i < 33; i++ {
		if i == 3 {
			continue
		}
		k := "key_" + strconv.Itoa(i)
		want := "val_" + strconv.Itoa(i)
		if got := dst.SS[k]; got != want {
			t.Fatalf("after grow dst.SS[%q] = %q, want %q", k, got, want)
		}
	}
	clear(dst.SS)
	if len(dst.SS) != 0 {
		t.Fatalf("after clear expected len 0, got %d", len(dst.SS))
	}
	dst.SS["after_clear"] = "ok"
	if len(dst.SS) != 1 || dst.SS["after_clear"] != "ok" {
		t.Fatalf("insert after clear failed: %+v", dst.SS)
	}

	// Same grow 8 -> 32 & clear on map[int64]int64.
	delete(dst.I64I64, int64(2*7-13))
	for i := int64(100); i < 125; i++ {
		dst.I64I64[i] = i * 3
	}
	if len(dst.I64I64) != 32 || dst.I64I64[124] != 372 {
		t.Fatalf("I64I64 grow failed: len=%d", len(dst.I64I64))
	}
	clear(dst.I64I64)
	if len(dst.I64I64) != 0 {
		t.Fatalf("I64I64 clear failed")
	}
}

func TestSwissMapDecTruncatedErrorParity(t *testing.T) {
	src := makeSwissDecAllMaps(5)
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	// Test various truncation cut points across the encoded payload.
	for cut := 1; cut < len(buf); cut += 7 {
		var fastDst, refDst swissDecAllMaps
		_, fastErr := DecodeObject(buf[:cut], &fastDst)
		prevReady := swissMapDecFastReady
		swissMapDecFastReady = false
		_, refErr := DecodeObject(buf[:cut], &refDst)
		swissMapDecFastReady = prevReady
		if (fastErr == nil) != (refErr == nil) {
			t.Fatalf("cut=%d: fastErr=%v refErr=%v", cut, fastErr, refErr)
		}
	}
}

func TestSwissMapDecGCStress(t *testing.T) {
	src := makeSwissDecAllMaps(6)
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	var stop atomic.Bool
	var gcWG sync.WaitGroup
	gcWG.Add(1)
	go func() {
		defer gcWG.Done()
		for !stop.Load() {
			runtime.GC()
		}
	}()

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			dec := NewReusableDecoder()
			var reuseDst swissDecAllMaps
			for i := 0; i < 200; i++ {
				var dst swissDecAllMaps
				if _, err := DecodeObject(buf, &dst); err != nil {
					t.Errorf("g=%d i=%d DecodeObject: %v", id, i, err)
					return
				}
				if dst.SS["key_5"] != "val_5" || dst.I64I64[int64(5*7-13)] != 5000 {
					t.Errorf("g=%d i=%d corrupted fresh decode", id, i)
					return
				}
				if _, err := dec.DecodeObject(buf, &reuseDst); err != nil {
					t.Errorf("g=%d i=%d ReusableDecoder: %v", id, i, err)
					return
				}
				if reuseDst.SS["key_5"] != "val_5" || reuseDst.I64I64[int64(5*7-13)] != 5000 {
					t.Errorf("g=%d i=%d corrupted reuse decode", id, i)
					return
				}
			}
		}(g)
	}

	wg.Wait()
	stop.Store(true)
	gcWG.Wait()
}

type swissDecSubVal struct {
	ID    int64   `frugal:"1,default,i64"`
	Name  string  `frugal:"2,default,string"`
	Score float64 `frugal:"3,default,double"`
}

type swissDecPtrAndSliceMaps struct {
	StrPtr       map[string]*swissDecSubVal       `frugal:"1,optional,map<string:swissDecSubVal>"`
	I64Ptr       map[int64]*swissDecSubVal        `frugal:"2,optional,map<i64:swissDecSubVal>"`
	EnumPtr      map[swissDecEnum]*swissDecSubVal `frugal:"3,optional,map<swissDecEnum:swissDecSubVal>"`
	StrListStr   map[string][]string              `frugal:"4,optional,map<string:list<string>>"`
	StrListPtr   map[string][]*swissDecSubVal     `frugal:"5,optional,map<string:list<swissDecSubVal>>"`
	I64ListPtr   map[int64][]*swissDecSubVal      `frugal:"6,optional,map<i64:list<swissDecSubVal>>"`
	EnumListPtr  map[swissDecEnum][]*swissDecSubVal `frugal:"7,optional,map<swissDecEnum:list<swissDecSubVal>>"`
	NestedStrMap map[string]map[string]string     `frugal:"8,optional,map<string:map<string:string>>"`
}

func makeSwissDecPtrAndSliceMaps(n int) *swissDecPtrAndSliceMaps {
	m := &swissDecPtrAndSliceMaps{
		StrPtr:       make(map[string]*swissDecSubVal, n),
		I64Ptr:       make(map[int64]*swissDecSubVal, n),
		EnumPtr:      make(map[swissDecEnum]*swissDecSubVal, n),
		StrListStr:   make(map[string][]string, n),
		StrListPtr:   make(map[string][]*swissDecSubVal, n),
		I64ListPtr:   make(map[int64][]*swissDecSubVal, n),
		EnumListPtr:  make(map[swissDecEnum][]*swissDecSubVal, n),
		NestedStrMap: make(map[string]map[string]string, n),
	}
	for i := 0; i < n; i++ {
		ks := fmt.Sprintf("pk_%d", i)
		m.StrPtr[ks] = &swissDecSubVal{ID: int64(i + 1), Name: fmt.Sprintf("sp_%d", i), Score: float64(i) + 0.5}
		m.I64Ptr[int64(100+i)] = &swissDecSubVal{ID: int64(200 + i), Name: fmt.Sprintf("ip_%d", i), Score: float64(i) * 1.25}
		m.EnumPtr[swissDecEnum(i+1)] = &swissDecSubVal{ID: int64(300 + i), Name: fmt.Sprintf("ep_%d", i), Score: 0.75}
		m.StrListStr[ks] = []string{"a", fmt.Sprintf("b_%d", i), fmt.Sprintf("c_%d", i)}
		m.StrListPtr[ks] = []*swissDecSubVal{
			{ID: int64(i*2 + 1), Name: "slpA", Score: 1.0},
			{ID: int64(i*2 + 2), Name: "slpB", Score: 2.0},
		}
		m.I64ListPtr[int64(500+i)] = []*swissDecSubVal{
			{ID: int64(i*3 + 1), Name: "ilpA", Score: 3.0},
			{ID: int64(i*3 + 2), Name: "ilpB", Score: 4.0},
		}
		m.EnumListPtr[swissDecEnum(10+i)] = []*swissDecSubVal{
			{ID: int64(i*4 + 1), Name: "elpA", Score: 5.0},
		}
		m.NestedStrMap[ks] = map[string]string{"x": "1", "y": fmt.Sprintf("%d", i)}
	}
	return m
}

func TestSwissMapDecPtrAndSliceParityAndReuse(t *testing.T) {
	sizes := []int{0, 1, 2, 7, 8, 9, 14}
	reusable := NewReusableDecoder()
	var reuseDst swissDecPtrAndSliceMaps

	for _, n := range sizes {
		src := makeSwissDecPtrAndSliceMaps(n)
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("EncodeObject(n=%d): %v", n, err)
		}
		buf = buf[:wn]

		// 1. Fresh DecodeObject (SwissMap fast path + ptrBuf/strBuf slab).
		var fastDst swissDecPtrAndSliceMaps
		rn, err := DecodeObject(buf, &fastDst)
		if err != nil {
			t.Fatalf("DecodeObject fast (n=%d): %v", n, err)
		}
		if rn != len(buf) || !reflect.DeepEqual(src, &fastDst) {
			t.Fatalf("DecodeObject fast (n=%d) mismatch:\ngot  %+v\nwant %+v", n, &fastDst, src)
		}

		// 2. ReusableDecoder across varying sizes.
		for iter := 0; iter < 3; iter++ {
			rn3, err := reusable.DecodeObject(buf, &reuseDst)
			if err != nil {
				t.Fatalf("ReusableDecoder (n=%d, iter=%d): %v", n, iter, err)
			}
			if rn3 != len(buf) || !reflect.DeepEqual(src, &reuseDst) {
				t.Fatalf("ReusableDecoder (n=%d, iter=%d) mismatch", n, iter)
			}
		}
	}

	// Transition back from 14 -> 5 -> 1 -> 8 on ReusableDecoder.
	for _, n := range []int{5, 1, 8} {
		src := makeSwissDecPtrAndSliceMaps(n)
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("EncodeObject(n=%d): %v", n, err)
		}
		if _, err := reusable.DecodeObject(buf[:wn], &reuseDst); err != nil {
			t.Fatalf("ReusableDecoder transition (n=%d): %v", n, err)
		}
		if !reflect.DeepEqual(src, &reuseDst) {
			t.Fatalf("ReusableDecoder transition (n=%d) mismatch", n)
		}
	}
	reusable.Reset()
}

func appendSwissSubVal(b []byte, id int64, name string, score float64) []byte {
	b = append(b, byte(defs.T_i64), 0, 1)
	b = binary.BigEndian.AppendUint64(b, uint64(id))
	b = append(b, byte(defs.T_string), 0, 2)
	b = appendThriftStr(b, name)
	b = append(b, byte(defs.T_double), 0, 3)
	b = binary.BigEndian.AppendUint64(b, math.Float64bits(score))
	return append(b, 0)
}

func TestSwissMapDecPtrAndSliceDuplicateKeys(t *testing.T) {
	var buf []byte

	// Field 1: map<string:*struct> (4 wire entries -> 2 unique keys)
	buf = append(buf, byte(defs.T_map), 0, 1, byte(defs.T_string), byte(defs.T_struct))
	buf = binary.BigEndian.AppendUint32(buf, 4)
	buf = appendThriftStr(buf, "dup")
	buf = appendSwissSubVal(buf, 1, "old", 1.0)
	buf = appendThriftStr(buf, "keep")
	buf = appendSwissSubVal(buf, 2, "kept", 2.0)
	buf = appendThriftStr(buf, "dup")
	buf = appendSwissSubVal(buf, 3, "new", 3.0)
	buf = appendThriftStr(buf, "dup")
	buf = appendSwissSubVal(buf, 4, "final", 4.0)

	// Field 2: map<i64:*struct> (3 wire entries -> 2 unique keys)
	buf = append(buf, byte(defs.T_map), 0, 2, byte(defs.T_i64), byte(defs.T_struct))
	buf = binary.BigEndian.AppendUint32(buf, 3)
	buf = binary.BigEndian.AppendUint64(buf, 77)
	buf = appendSwissSubVal(buf, 10, "v1", 1.5)
	buf = binary.BigEndian.AppendUint64(buf, 88)
	buf = appendSwissSubVal(buf, 20, "v2", 2.5)
	buf = binary.BigEndian.AppendUint64(buf, 77)
	buf = appendSwissSubVal(buf, 30, "v3", 3.5)

	// Field 4: map<string:list<string>> (3 wire entries -> 2 unique keys)
	buf = append(buf, byte(defs.T_map), 0, 4, byte(defs.T_string), byte(defs.T_list))
	buf = binary.BigEndian.AppendUint32(buf, 3)
	buf = appendThriftStr(buf, "k")
	buf = append(buf, byte(defs.T_string))
	buf = binary.BigEndian.AppendUint32(buf, 1)
	buf = appendThriftStr(buf, "old")
	buf = appendThriftStr(buf, "other")
	buf = append(buf, byte(defs.T_string))
	buf = binary.BigEndian.AppendUint32(buf, 2)
	buf = appendThriftStr(buf, "x")
	buf = appendThriftStr(buf, "y")
	buf = appendThriftStr(buf, "k")
	buf = append(buf, byte(defs.T_string))
	buf = binary.BigEndian.AppendUint32(buf, 2)
	buf = appendThriftStr(buf, "new1")
	buf = appendThriftStr(buf, "new2")

	// Field 5: map<string:list<*struct>> (3 wire entries -> 2 unique keys)
	buf = append(buf, byte(defs.T_map), 0, 5, byte(defs.T_string), byte(defs.T_list))
	buf = binary.BigEndian.AppendUint32(buf, 3)
	buf = appendThriftStr(buf, "s")
	buf = append(buf, byte(defs.T_struct))
	buf = binary.BigEndian.AppendUint32(buf, 1)
	buf = appendSwissSubVal(buf, 1, "stale", 0)
	buf = appendThriftStr(buf, "t")
	buf = append(buf, byte(defs.T_struct))
	buf = binary.BigEndian.AppendUint32(buf, 1)
	buf = appendSwissSubVal(buf, 2, "ok", 0)
	buf = appendThriftStr(buf, "s")
	buf = append(buf, byte(defs.T_struct))
	buf = binary.BigEndian.AppendUint32(buf, 1)
	buf = appendSwissSubVal(buf, 3, "fresh", 0)

	// Field 6: map<i64:list<*struct>> (3 wire entries -> 1 unique key)
	buf = append(buf, byte(defs.T_map), 0, 6, byte(defs.T_i64), byte(defs.T_list))
	buf = binary.BigEndian.AppendUint32(buf, 3)
	for i := int64(1); i <= 3; i++ {
		buf = binary.BigEndian.AppendUint64(buf, 99)
		buf = append(buf, byte(defs.T_struct))
		buf = binary.BigEndian.AppendUint32(buf, 1)
		buf = appendSwissSubVal(buf, i, fmt.Sprintf("i_%d", i), float64(i))
	}

	buf = append(buf, 0)

	var dst swissDecPtrAndSliceMaps
	if _, err := DecodeObject(buf, &dst); err != nil {
		t.Fatalf("DecodeObject dup ptr/slice maps: %v", err)
	}
	if len(dst.StrPtr) != 2 || dst.StrPtr["dup"].ID != 4 || dst.StrPtr["dup"].Name != "final" || dst.StrPtr["keep"].ID != 2 {
		t.Fatalf("unexpected StrPtr: %+v", dst.StrPtr)
	}
	if len(dst.I64Ptr) != 2 || dst.I64Ptr[77].ID != 30 || dst.I64Ptr[88].ID != 20 {
		t.Fatalf("unexpected I64Ptr: %+v", dst.I64Ptr)
	}
	if len(dst.StrListStr) != 2 || !reflect.DeepEqual(dst.StrListStr["k"], []string{"new1", "new2"}) {
		t.Fatalf("unexpected StrListStr: %+v", dst.StrListStr)
	}
	if len(dst.StrListPtr) != 2 || len(dst.StrListPtr["s"]) != 1 || dst.StrListPtr["s"][0].ID != 3 {
		t.Fatalf("unexpected StrListPtr: %+v", dst.StrListPtr)
	}
	if len(dst.I64ListPtr) != 1 || len(dst.I64ListPtr[99]) != 1 || dst.I64ListPtr[99][0].ID != 3 {
		t.Fatalf("unexpected I64ListPtr: %+v", dst.I64ListPtr)
	}
}

func TestSwissMapDecPtrAndSlicePostOpsAndAppendSafety(t *testing.T) {
	src := makeSwissDecPtrAndSliceMaps(8)
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	var dst swissDecPtrAndSliceMaps
	if _, err := DecodeObject(buf, &dst); err != nil {
		t.Fatalf("DecodeObject: %v", err)
	}

	// Verify 3-index slab slice cap prevents append aliasing between sibling slices.
	origSiblingStr := append([]string(nil), dst.StrListStr["pk_1"]...)
	origSiblingPtr := dst.StrListPtr["pk_1"][0]
	dst.StrListStr["pk_0"] = append(dst.StrListStr["pk_0"], "appended_str")
	dst.StrListPtr["pk_0"] = append(dst.StrListPtr["pk_0"], &swissDecSubVal{ID: 999, Name: "appended"})
	if !reflect.DeepEqual(dst.StrListStr["pk_1"], origSiblingStr) {
		t.Fatalf("append on StrListStr[pk_0] corrupted sibling StrListStr[pk_1]")
	}
	if dst.StrListPtr["pk_1"][0] != origSiblingPtr {
		t.Fatalf("append on StrListPtr[pk_0] corrupted sibling StrListPtr[pk_1]")
	}

	// Verify delete, grow past 8 -> 24, range, and clear on all 5 new map types.
	delete(dst.StrPtr, "pk_2")
	for i := 8; i < 25; i++ {
		dst.StrPtr[fmt.Sprintf("pk_%d", i)] = &swissDecSubVal{ID: int64(i)}
	}
	if len(dst.StrPtr) != 24 || dst.StrPtr["pk_24"].ID != 24 {
		t.Fatalf("StrPtr grow failed: len=%d", len(dst.StrPtr))
	}
	clear(dst.StrPtr)
	if len(dst.StrPtr) != 0 {
		t.Fatalf("StrPtr clear failed")
	}

	delete(dst.I64Ptr, 102)
	for i := int64(200); i < 217; i++ {
		dst.I64Ptr[i] = &swissDecSubVal{ID: i}
	}
	if len(dst.I64Ptr) != 24 || dst.I64Ptr[216].ID != 216 {
		t.Fatalf("I64Ptr grow failed: len=%d", len(dst.I64Ptr))
	}
	clear(dst.I64Ptr)
	if len(dst.I64Ptr) != 0 {
		t.Fatalf("I64Ptr clear failed")
	}

	delete(dst.StrListStr, "pk_3")
	for i := 8; i < 25; i++ {
		dst.StrListStr[fmt.Sprintf("pk_%d", i)] = []string{"g"}
	}
	if len(dst.StrListStr) != 24 {
		t.Fatalf("StrListStr grow failed: len=%d", len(dst.StrListStr))
	}
	clear(dst.StrListStr)

	delete(dst.StrListPtr, "pk_4")
	for i := 8; i < 25; i++ {
		dst.StrListPtr[fmt.Sprintf("pk_%d", i)] = []*swissDecSubVal{{ID: int64(i)}}
	}
	if len(dst.StrListPtr) != 24 || dst.StrListPtr["pk_24"][0].ID != 24 {
		t.Fatalf("StrListPtr grow failed: len=%d", len(dst.StrListPtr))
	}
	clear(dst.StrListPtr)

	delete(dst.I64ListPtr, 505)
	for i := int64(600); i < 617; i++ {
		dst.I64ListPtr[i] = []*swissDecSubVal{{ID: i}}
	}
	if len(dst.I64ListPtr) != 24 || dst.I64ListPtr[616][0].ID != 216+400 {
		t.Fatalf("I64ListPtr grow failed: len=%d", len(dst.I64ListPtr))
	}
	clear(dst.I64ListPtr)
}

func TestSwissMapDecPtrAndSliceGCStress(t *testing.T) {
	src := makeSwissDecPtrAndSliceMaps(6)
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	var stop atomic.Bool
	var gcWG sync.WaitGroup
	gcWG.Add(1)
	go func() {
		defer gcWG.Done()
		for !stop.Load() {
			runtime.GC()
		}
	}()

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			dec := NewReusableDecoder()
			var reuseDst swissDecPtrAndSliceMaps
			for i := 0; i < 150; i++ {
				var dst swissDecPtrAndSliceMaps
				if _, err := DecodeObject(buf, &dst); err != nil {
					t.Errorf("g=%d i=%d DecodeObject: %v", id, i, err)
					return
				}
				if dst.StrPtr["pk_5"].ID != 6 || dst.I64Ptr[105].ID != 205 || len(dst.I64ListPtr[505]) != 2 || dst.NestedStrMap["pk_5"]["y"] != "5" {
					t.Errorf("g=%d i=%d corrupted fresh decode", id, i)
					return
				}
				if _, err := dec.DecodeObject(buf, &reuseDst); err != nil {
					t.Errorf("g=%d i=%d ReusableDecoder: %v", id, i, err)
					return
				}
				if reuseDst.StrPtr["pk_5"].ID != 6 || reuseDst.I64Ptr[105].ID != 205 || len(reuseDst.I64ListPtr[505]) != 2 {
					t.Errorf("g=%d i=%d corrupted reuse decode", id, i)
					return
				}
			}
		}(g)
	}

	wg.Wait()
	stop.Store(true)
	gcWG.Wait()
}

type swissH6Item struct {
	ID   int64             `frugal:"1,default,i64"`
	Meta map[string]string `frugal:"2,default,map<string:string>"`
	Note string            `frugal:"3,default,string"`
}

type swissH6List struct {
	Items []*swissH6Item `frugal:"1,default,list<swissH6Item>"`
}

func appendWireStrStrMapField(b []byte, fid uint16, kTag, vTag byte, pairs [][2]string) []byte {
	b = append(b, 13, byte(fid>>8), byte(fid)) // T_map = 13
	b = append(b, kTag, vTag)
	b = binary.BigEndian.AppendUint32(b, uint32(len(pairs)))
	for _, kv := range pairs {
		b = binary.BigEndian.AppendUint32(b, uint32(len(kv[0])))
		b = append(b, kv[0]...)
		b = binary.BigEndian.AppendUint32(b, uint32(len(kv[1])))
		b = append(b, kv[1]...)
	}
	return b
}

func TestSwissMapDecH6ZeroExitEdgeCases(t *testing.T) {
	// 1. Sizes n = 0, 1, 2, 7, 8, 9, 20.
	for _, n := range []int{0, 1, 2, 7, 8, 9, 20} {
		src := &swissH6Item{
			ID:   int64(n),
			Meta: make(map[string]string, n),
			Note: "tail",
		}
		for i := 0; i < n; i++ {
			src.Meta[fmt.Sprintf("k_%d", i)] = fmt.Sprintf("v_%d", i)
		}
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("n=%d EncodeObject: %v", n, err)
		}
		var dst swissH6Item
		rn, err := DecodeObject(buf[:wn], &dst)
		if err != nil || rn != wn {
			t.Fatalf("n=%d DecodeObject: rn=%d wn=%d err=%v", n, rn, wn, err)
		}
		if !reflect.DeepEqual(src, &dst) {
			t.Fatalf("n=%d mismatch:\ngot:  %#v\nwant: %#v", n, dst, *src)
		}
		// Interop check: mutate & grow decoded map.
		dst.Meta["extra_new"] = "ok"
		if dst.Meta["extra_new"] != "ok" || len(dst.Meta) != n+1 {
			t.Fatalf("n=%d post-decode map mutation failed", n)
		}
	}

	// 2. Duplicate keys on wire: 8 entries collapsing to 2 unique keys (with compaction).
	{
		pairs := [][2]string{
			{"a", "1"}, {"b", "2"}, {"a", "3"}, {"b", "4"},
			{"a", "5"}, {"b", "6"}, {"a", "7"}, {"b", "8"},
		}
		wire := appendWireStrStrMapField(nil, 2, 11, 11, pairs)
		wire = append(wire, 0) // T_stop
		var dst swissH6Item
		if _, err := DecodeObject(wire, &dst); err != nil {
			t.Fatalf("dup 8->2 decode failed: %v", err)
		}
		want := map[string]string{"a": "7", "b": "8"}
		if !reflect.DeepEqual(dst.Meta, want) {
			t.Fatalf("dup 8->2 got %#v want %#v", dst.Meta, want)
		}
		// Verify grow + range on compacted map.
		for i := 0; i < 12; i++ {
			dst.Meta[fmt.Sprintf("g%d", i)] = "x"
		}
		if len(dst.Meta) != 14 || dst.Meta["a"] != "7" || dst.Meta["b"] != "8" {
			t.Fatalf("dup 8->2 grow failed: len=%d", len(dst.Meta))
		}
	}

	// 3. Duplicate keys followed by unique key (tests compaction & trailing zeroing).
	{
		pairs := [][2]string{
			{"dup", "old"}, {"dup", "new"}, {"after", "val"},
		}
		wire := appendWireStrStrMapField(nil, 2, 11, 11, pairs)
		wire = append(wire, 0)
		var dst swissH6Item
		if _, err := DecodeObject(wire, &dst); err != nil {
			t.Fatalf("dup+unique decode failed: %v", err)
		}
		want := map[string]string{"dup": "new", "after": "val"}
		if !reflect.DeepEqual(dst.Meta, want) {
			t.Fatalf("dup+unique got %#v want %#v", dst.Meta, want)
		}
	}

	// 4. Empty keys and empty values.
	{
		pairs := [][2]string{
			{"", ""}, {"nonempty", ""}, {"", "override"}, {"k2", "v2"},
		}
		wire := appendWireStrStrMapField(nil, 2, 11, 11, pairs)
		wire = append(wire, 0)
		var dst swissH6Item
		if _, err := DecodeObject(wire, &dst); err != nil {
			t.Fatalf("empty strings decode failed: %v", err)
		}
		want := map[string]string{"": "override", "nonempty": "", "k2": "v2"}
		if !reflect.DeepEqual(dst.Meta, want) {
			t.Fatalf("empty strings got %#v want %#v", dst.Meta, want)
		}
	}

	// 5. Long strings (>4KB) triggering slab fallback.
	{
		bigVal := strings.Repeat("Z", 5000)
		src := &swissH6Item{
			ID:   42,
			Meta: map[string]string{"big": bigVal, "small": "ok"},
			Note: "after-big",
		}
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("long string encode: %v", err)
		}
		var dst swissH6Item
		if _, err := DecodeObject(buf[:wn], &dst); err != nil {
			t.Fatalf("long string decode: %v", err)
		}
		if !reflect.DeepEqual(src, &dst) {
			t.Fatalf("long string mismatch")
		}
	}

	// 6. Truncated wire mid-map at every byte boundary.
	{
		pairs := [][2]string{{"alpha", "one"}, {"beta", "two"}, {"gamma", "three"}}
		wire := appendWireStrStrMapField(nil, 2, 11, 11, pairs)
		wire = append(wire, 0)
		for cut := 1; cut < len(wire); cut++ {
			var dst swissH6Item
			if _, err := DecodeObject(wire[:cut], &dst); err == nil {
				t.Fatalf("cut=%d expected EOF error, got nil", cut)
			}
		}
		// Verify subsequent valid decode is uncorrupted.
		var okDst swissH6Item
		if _, err := DecodeObject(wire, &okDst); err != nil {
			t.Fatalf("post-EOF decode failed: %v", err)
		}
		if len(okDst.Meta) != 3 || okDst.Meta["gamma"] != "three" {
			t.Fatalf("post-EOF decode corrupted: %#v", okDst.Meta)
		}
	}

	// 7. Wrong key/val wire tags & negative string length.
	{
		badTagWire := appendWireStrStrMapField(nil, 2, 8, 11, [][2]string{{"a", "b"}}) // key tag = T_i32 (8)
		badTagWire = append(badTagWire, 0)
		var dst swissH6Item
		if _, err := DecodeObject(badTagWire, &dst); err == nil {
			t.Fatalf("expected type error for wrong key tag")
		}

		badValTagWire := appendWireStrStrMapField(nil, 2, 11, 8, [][2]string{{"a", "b"}})
		badValTagWire = append(badValTagWire, 0)
		if _, err := DecodeObject(badValTagWire, &dst); err == nil {
			t.Fatalf("expected type error for wrong val tag")
		}

		negLenWire := []byte{13, 0, 2, 11, 11, 0, 0, 0, 1, 0xff, 0xff, 0xff, 0xf0, 0}
		if _, err := DecodeObject(negLenWire, &dst); err == nil {
			t.Fatalf("expected error for negative string length")
		}
	}

	// 8. Same map field repeated twice on wire (second overwrites first).
	{
		wire := appendWireStrStrMapField(nil, 2, 11, 11, [][2]string{{"first", "1"}})
		wire = appendWireStrStrMapField(wire, 2, 11, 11, [][2]string{{"second", "2"}, {"third", "3"}})
		wire = append(wire, 0)
		var dst swissH6Item
		if _, err := DecodeObject(wire, &dst); err != nil {
			t.Fatalf("repeated field decode: %v", err)
		}
		want := map[string]string{"second": "2", "third": "3"}
		if !reflect.DeepEqual(dst.Meta, want) {
			t.Fatalf("repeated field got %#v want %#v", dst.Meta, want)
		}
	}

	// 9. ListOfPtrStructs with 64 and 100 maps (exceeds both 16-bundle MapSlab & 64-entry pendMaps).
	for _, listLen := range []int{64, 100} {
		src := &swissH6List{Items: make([]*swissH6Item, listLen)}
		for i := 0; i < listLen; i++ {
			m := make(map[string]string, (i%8)+1)
			for j := 0; j < (i%8)+1; j++ {
				m[fmt.Sprintf("k%d_%d", i, j)] = fmt.Sprintf("v%d_%d", i, j)
			}
			src.Items[i] = &swissH6Item{
				ID:   int64(i),
				Meta: m,
				Note: fmt.Sprintf("item_%d", i),
			}
		}
		buf := make([]byte, EncodedSize(src))
		wn, err := EncodeObject(buf, nil, src)
		if err != nil {
			t.Fatalf("listLen=%d EncodeObject: %v", listLen, err)
		}
		var dst swissH6List
		rn, err := DecodeObject(buf[:wn], &dst)
		if err != nil || rn != wn {
			t.Fatalf("listLen=%d DecodeObject: rn=%d wn=%d err=%v", listLen, rn, wn, err)
		}
		if !reflect.DeepEqual(src, &dst) {
			t.Fatalf("listLen=%d mismatch", listLen)
		}
	}
}

func TestSwissMapDecH6GCStress(t *testing.T) {
	src := &swissH6List{Items: make([]*swissH6Item, 80)}
	for i := range src.Items {
		src.Items[i] = &swissH6Item{
			ID: int64(i),
			Meta: map[string]string{
				"env":   "prod",
				"trace": fmt.Sprintf("tr-%04d", i),
				"zone":  fmt.Sprintf("z-%d", i%4),
				"empty": "",
			},
			Note: strings.Repeat("x", (i%5)*32),
		}
	}
	buf := make([]byte, EncodedSize(src))
	wn, err := EncodeObject(buf, nil, src)
	if err != nil {
		t.Fatalf("EncodeObject: %v", err)
	}
	buf = buf[:wn]

	var stop atomic.Bool
	var gcWG sync.WaitGroup
	gcWG.Add(1)
	go func() {
		defer gcWG.Done()
		for !stop.Load() {
			runtime.GC()
		}
	}()

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for iter := 0; iter < 80; iter++ {
				var dst swissH6List
				if _, err := DecodeObject(buf, &dst); err != nil {
					t.Errorf("g=%d iter=%d DecodeObject: %v", id, iter, err)
					return
				}
				if len(dst.Items) != 80 {
					t.Errorf("g=%d iter=%d len=%d", id, iter, len(dst.Items))
					return
				}
				for i, it := range dst.Items {
					if it.Meta["env"] != "prod" || it.Meta["trace"] != fmt.Sprintf("tr-%04d", i) || it.Meta["empty"] != "" {
						t.Errorf("g=%d iter=%d item=%d corrupted: %#v", id, iter, i, it.Meta)
						return
					}
				}
			}
		}(g)
	}

	wg.Wait()
	stop.Store(true)
	gcWG.Wait()
}
