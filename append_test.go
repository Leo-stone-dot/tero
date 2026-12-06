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
	"bytes"
	"strings"
	"sync"
	"testing"

	"github.com/cloudwego/frugal/internal/assert"
)

type appendFlatStruct struct {
	ID   int64  `frugal:"1,default,i64"`
	Name string `frugal:"2,default,string"`
	Data []byte `frugal:"3,default,binary"`
}

type appendComplexStruct struct {
	ID    int64             `frugal:"1,default,i64"`
	Name  string            `frugal:"2,default,string"`
	Items []int32           `frugal:"3,default,list<i32>"`
	Tags  map[string]string `frugal:"4,default,map<string:string>"`
	Sub   *appendFlatStruct `frugal:"5,optional,appendFlatStruct"`
}

type appendDirectIfaceStruct struct {
	Sub *appendFlatStruct `frugal:"1,optional,appendFlatStruct"`
}

func makeAppendFlatSample() *appendFlatStruct {
	return &appendFlatStruct{
		ID:   42,
		Name: "hello-frugal-append",
		Data: []byte("0123456789abcdef"),
	}
}

func makeAppendComplexSample() *appendComplexStruct {
	return &appendComplexStruct{
		ID:    999999,
		Name:  strings.Repeat("complex-payload-", 20),
		Items: []int32{1, 2, 3, 4, 5, 6, 7, 8},
		Tags: map[string]string{
			"k1": "value-one",
			"k2": "value-two",
			"k3": strings.Repeat("v", 128),
		},
		Sub: makeAppendFlatSample(),
	}
}

func encodeReference(t *testing.T, v interface{}) []byte {
	t.Helper()
	sz := EncodedSize(v)
	buf := make([]byte, sz)
	n, err := EncodeObject(buf, nil, v)
	assert.Nil(t, err)
	assert.Equal(t, sz, n)
	return buf[:n]
}

func assertDecodeComplexEqual(t *testing.T, data []byte, want *appendComplexStruct) {
	t.Helper()
	var got appendComplexStruct
	n, err := DecodeObject(data, &got)
	assert.Nil(t, err)
	assert.Equal(t, len(data), n)
	assert.DeepEqual(t, want, &got)
}

func TestAppendObjectBufferVariants(t *testing.T) {
	flat := makeAppendFlatSample()
	flatRef := encodeReference(t, flat)

	complexVal := makeAppendComplexSample()
	complexRef := encodeReference(t, complexVal)

	// Fresh complex type for overflow + hint learning.
	type overflowStruct struct {
		A int64             `frugal:"1,default,i64"`
		B string            `frugal:"2,default,string"`
		M map[string]string `frugal:"3,default,map<string:string>"`
	}
	ov := &overflowStruct{
		A: 12345,
		B: strings.Repeat("x", 400),
		M: map[string]string{"a": strings.Repeat("y", 100)},
	}
	ovRef := encodeReference(t, ov)

	cases := []struct {
		name string
		dst  []byte
		val  interface{}
		want []byte
	}{
		{"nil_dst_flat", nil, flat, flatRef},
		{"empty_dst_flat", []byte{}, flat, flatRef},
		{"cap1_dst_flat", make([]byte, 0, 1), flat, flatRef},
		{"cap15_dst_flat", make([]byte, 0, 15), flat, flatRef},
		{"exact_dst_flat", make([]byte, 0, len(flatRef)), flat, flatRef},
		{"oversized_dst_flat", make([]byte, 0, len(flatRef)+128), flat, flatRef},
		{"nil_dst_complex", nil, complexVal, complexRef},
		{"empty_dst_complex", []byte{}, complexVal, complexRef},
		{"cap1_dst_complex", make([]byte, 0, 1), complexVal, complexRef},
		{"cap15_dst_complex", make([]byte, 0, 15), complexVal, complexRef},
		{"exact_dst_complex", make([]byte, 0, len(complexRef)), complexVal, complexRef},
		{"oversized_dst_complex", make([]byte, 0, len(complexRef)+256), complexVal, complexRef},
		{"cap15_overflow_learn", make([]byte, 0, 15), ov, ovRef},
		{"nil_after_learn", nil, ov, ovRef},
		{"value_struct", nil, *flat, flatRef},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := AppendObject(tc.dst, tc.val)
			assert.Nil(t, err)
			if tc.val == complexVal {
				assert.Equal(t, len(tc.want), len(got))
				assertDecodeComplexEqual(t, got, complexVal)
			} else if tc.val == ov {
				assert.Equal(t, len(tc.want), len(got))
				var decoded overflowStruct
				n, err := DecodeObject(got, &decoded)
				assert.Nil(t, err)
				assert.Equal(t, len(got), n)
				assert.DeepEqual(t, ov, &decoded)
			} else {
				assert.True(t, bytes.Equal(tc.want, got))
			}
		})
	}
}

func TestAppendObjectPrefixPreserved(t *testing.T) {
	flat := makeAppendFlatSample()
	flatRef := encodeReference(t, flat)
	prefix := []byte("HDR:")

	// Grow path: cap == len(prefix)
	dstGrow := make([]byte, len(prefix))
	copy(dstGrow, prefix)
	gotGrow, err := AppendObject(dstGrow, flat)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(prefix, gotGrow[:len(prefix)]))
	assert.True(t, bytes.Equal(flatRef, gotGrow[len(prefix):]))

	// No-grow path: ample capacity after prefix
	dstNoGrow := make([]byte, len(prefix), len(prefix)+len(flatRef)+256)
	copy(dstNoGrow, prefix)
	gotNoGrow, err := AppendObject(dstNoGrow, flat)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(prefix, gotNoGrow[:len(prefix)]))
	assert.True(t, bytes.Equal(flatRef, gotNoGrow[len(prefix):]))
	// Backing array should be unchanged on no-grow path.
	assert.Equal(t, &dstNoGrow[0], &gotNoGrow[0])

	// Prefix + small tail capacity (triggers pre-grow or overflow)
	dstSmallTail := make([]byte, len(prefix), len(prefix)+8)
	copy(dstSmallTail, prefix)
	gotSmallTail, err := AppendObject(dstSmallTail, flat)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(prefix, gotSmallTail[:len(prefix)]))
	assert.True(t, bytes.Equal(flatRef, gotSmallTail[len(prefix):]))
}

func TestAppendObjectNilAndDirectIface(t *testing.T) {
	prefix := []byte("HDR:")

	// Nil interface returns error and preserves prefix.
	got, err := AppendObject(prefix, nil)
	assert.True(t, err != nil)
	assert.True(t, bytes.Equal(prefix, got))

	// Typed nil pointer appends 0 bytes and preserves prefix.
	var nilPtr *appendFlatStruct
	got, err = AppendObject(prefix, nilPtr)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(prefix, got))

	got, err = AppendObject(nil, nilPtr)
	assert.Nil(t, err)
	assert.Equal(t, 0, len(got))

	// Direct-interface single-pointer-field struct passed by value.
	di := appendDirectIfaceStruct{Sub: makeAppendFlatSample()}
	diRef := encodeReference(t, di)
	got, err = AppendObject(nil, di)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(diRef, got))
}

func TestAppendObjectZeroAllocReusedBuf(t *testing.T) {
	if isNoJIT() {
		t.Skip("zero-alloc JIT check skipped in no-JIT mode")
	}
	flat := makeAppendFlatSample()
	complexVal := makeAppendComplexSample()

	// Warm up both types (including hint learning).
	_, err := AppendObject(nil, flat)
	assert.Nil(t, err)
	_, err = AppendObject(nil, complexVal)
	assert.Nil(t, err)

	flatBuf := make([]byte, 0, EncodedSize(flat)+64)
	encBuf := make([]byte, EncodedSize(flat))
	// Under -gcflags=all=-d=checkptr=2, checkptr instrumentation forces stack
	// variables passed to unsafe.Pointer onto the heap in both EncodeObject and
	// AppendObject. Measure EncodeObject baseline so normal builds strictly assert
	// 0 allocs and checkptr builds assert 0 extra allocs.
	encAllocs := testing.AllocsPerRun(100, func() {
		if _, e := EncodeObject(encBuf, nil, flat); e != nil {
			t.Fatal(e)
		}
	})
	origPtr := &flatBuf[:1][0]
	allocs := testing.AllocsPerRun(100, func() {
		var e error
		flatBuf, e = AppendObject(flatBuf[:0], flat)
		if e != nil {
			t.Fatal(e)
		}
	})
	assert.Equal(t, origPtr, &flatBuf[0])
	assert.True(t, allocs <= encAllocs)

	// Exact-fit buffer should also be 0 allocs even after hint learned with headroom.
	exactBuf := make([]byte, 0, EncodedSize(complexVal))
	complexEncBuf := make([]byte, EncodedSize(complexVal))
	complexEncAllocs := testing.AllocsPerRun(100, func() {
		if _, e := EncodeObject(complexEncBuf, nil, complexVal); e != nil {
			t.Fatal(e)
		}
	})
	exactOrigPtr := &exactBuf[:1][0]
	allocs = testing.AllocsPerRun(100, func() {
		var e error
		exactBuf, e = AppendObject(exactBuf[:0], complexVal)
		if e != nil {
			t.Fatal(e)
		}
	})
	assert.Equal(t, exactOrigPtr, &exactBuf[0])
	assert.True(t, allocs <= complexEncAllocs)
}

func TestAppendObjectLargeOutlierDoesNotBloatHint(t *testing.T) {
	if isNoJIT() {
		t.Skip("adaptive hint test skipped in no-JIT mode")
	}
	// Case 1: Outlier > 1MB maxAdaptiveEncHint never updates hint at all.
	type hugeOutlierStruct struct {
		Data []byte `frugal:"1,default,binary"`
	}
	huge := &hugeOutlierStruct{Data: make([]byte, 1500*1024)}
	gotHuge, err := AppendObject(nil, huge)
	assert.Nil(t, err)
	assert.Equal(t, EncodedSize(huge), len(gotHuge))

	tiny := &hugeOutlierStruct{Data: []byte("tiny")}
	gotTiny, err := AppendObject(nil, tiny)
	assert.Nil(t, err)
	assert.Equal(t, EncodedSize(tiny), len(gotTiny))
	assert.True(t, cap(gotTiny) <= 4096)

	// Case 2: 500KB outlier (<= 1MB) learns hint, then immediately decays on the first small call.
	type decayOutlierStruct struct {
		Data []byte `frugal:"1,default,binary"`
	}
	medBig := &decayOutlierStruct{Data: make([]byte, 500*1024)}
	gotMedBig, err := AppendObject(nil, medBig)
	assert.Nil(t, err)
	assert.Equal(t, EncodedSize(medBig), len(gotMedBig))

	small := &decayOutlierStruct{Data: []byte("tiny")}
	// First small call triggers fast decay (n < hint/2).
	gotSmall1, err := AppendObject(nil, small)
	assert.Nil(t, err)
	assert.Equal(t, EncodedSize(small), len(gotSmall1))

	// Second small call uses the decayed hint (exact small size, no bloat).
	gotSmall2, err := AppendObject(nil, small)
	assert.Nil(t, err)
	assert.Equal(t, EncodedSize(small), len(gotSmall2))
	assert.True(t, cap(gotSmall2) <= 64)
}

func TestAppendObjectNoJITParity(t *testing.T) {
	flat := makeAppendFlatSample()
	prefix := []byte("HDR:")

	jitOut, err := AppendObject(append([]byte(nil), prefix...), flat)
	assert.Nil(t, err)

	prev := isNoJIT()
	setNoJIT(true)
	defer setNoJIT(prev)

	// Normal struct with prefix
	nojitOut, err := AppendObject(append([]byte(nil), prefix...), flat)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(jitOut, nojitOut))

	// Nil interface
	gotNil, err := AppendObject(prefix, nil)
	assert.True(t, err != nil)
	assert.True(t, bytes.Equal(prefix, gotNil))

	// Typed nil pointer
	var nilPtr *appendFlatStruct
	gotNilPtr, err := AppendObject(prefix, nilPtr)
	assert.Nil(t, err)
	assert.True(t, bytes.Equal(prefix, gotNilPtr))
}

func TestAppendObjectConcurrent(t *testing.T) {
	val := makeAppendComplexSample()
	expectedSize := EncodedSize(val)

	const goroutines = 16
	const iters = 100
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := 0; g < goroutines; g++ {
		go func(id int) {
			defer wg.Done()
			var buf []byte
			for i := 0; i < iters; i++ {
				var dst []byte
				if (id+i)%3 == 0 {
					dst = nil
				} else if (id+i)%3 == 1 {
					dst = make([]byte, 0, 15)
				} else {
					dst = buf[:0]
				}
				out, err := AppendObject(dst, val)
				if err != nil {
					t.Errorf("AppendObject failed: %v", err)
					return
				}
				if len(out) != expectedSize {
					t.Errorf("unexpected size: got %d, want %d", len(out), expectedSize)
					return
				}
				buf = out
			}
		}(g)
	}
	wg.Wait()
}
