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

package codec_test

import (
	"reflect"
	"runtime"
	"testing"
	"unsafe"

	"github.com/cloudwego/frugal"
)

type reuseGenericLeaf struct {
	ID   int64             `frugal:"1,default,i64"`
	Name string            `frugal:"2,default,string"`
	Tags map[string]string `frugal:"3,default,map<string:string>"`
}

type reuseGenericMapListRoot struct {
	Direct map[int32][]*reuseGenericLeaf            `frugal:"1,default,map<i32:list<reuseGenericLeaf>>"`
	Nested map[string]map[int32][]*reuseGenericLeaf `frugal:"2,default,map<string:map<i32:list<reuseGenericLeaf>>>"`
}

func TestReusableDecoder_GenericMapListPtrStruct(t *testing.T) {
	src := &reuseGenericMapListRoot{
		Direct: map[int32][]*reuseGenericLeaf{
			1: {
				{ID: 10, Name: "a", Tags: map[string]string{"k1": "v1"}},
				{ID: 20, Name: "b", Tags: map[string]string{"k2": "v2"}},
			},
		},
		Nested: map[string]map[int32][]*reuseGenericLeaf{
			"outer": {
				7: {
					{ID: 99, Name: "nested", Tags: map[string]string{"x": "y"}},
				},
			},
		},
	}

	buf, err := frugal.AppendObject(nil, src)
	if err != nil {
		t.Fatalf("AppendObject: %v", err)
	}

	dec := frugal.NewReusableDecoder()
	dst := &reuseGenericMapListRoot{}
	for i := 0; i < 4; i++ {
		if _, err := dec.DecodeObject(buf, dst); err != nil {
			t.Fatalf("DecodeObject iter %d: %v", i, err)
		}
		if !reflect.DeepEqual(src, dst) {
			t.Fatalf("iter %d mismatch:\ngot  %+v\nwant %+v", i, dst, src)
		}
	}
}

type reuse480Leaf struct {
	ID   int64  `frugal:"1,default,i64"`
	Name string `frugal:"2,default,string"`
	pad  [57]int64
}

type reuse480Root struct {
	Items []*reuse480Leaf `frugal:"1,default,list<reuse480Leaf>"`
}

func TestReusableDecoder_AdjacentIndividualPtrStructsNoZombie(t *testing.T) {
	// Allocate individual *reuse480Leaf objects until we find 2 adjacent in the same Go span.
	elemSz := unsafe.Sizeof(reuse480Leaf{})
	seen := make(map[uintptr]*reuse480Leaf, 64)
	var pair []*reuse480Leaf
	for i := 0; i < 512 && pair == nil; i++ {
		p := &reuse480Leaf{ID: int64(i), Name: "x"}
		addr := uintptr(unsafe.Pointer(p))
		if prev, ok := seen[addr-elemSz]; ok {
			pair = []*reuse480Leaf{prev, p}
			break
		}
		if next, ok := seen[addr+elemSz]; ok {
			pair = []*reuse480Leaf{p, next}
			break
		}
		seen[addr] = p
	}
	if pair == nil {
		t.Skip("could not find two adjacent heap allocations")
	}
	// Drop the map so pair[0] and pair[1] are the ONLY references to these two objects.
	seen = nil

	want := &reuse480Root{
		Items: []*reuse480Leaf{
			{ID: 101, Name: "first"},
			{ID: 202, Name: "second"},
		},
	}
	wire, err := frugal.AppendObject(nil, want)
	if err != nil {
		t.Fatalf("AppendObject: %v", err)
	}

	dec := frugal.NewReusableDecoder()
	// Pre-populate dst with two separately-allocated adjacent objects.
	dst := &reuse480Root{Items: pair}
	pair = nil

	// Call 1: harvests dst.Items; if mistaken for a single contiguous backing,
	// pair[1] loses its only GC root!
	if _, err := dec.DecodeObject(wire, dst); err != nil {
		t.Fatalf("DecodeObject 1: %v", err)
	}
	runtime.GC()
	runtime.GC()

	// Call 2: re-decodes and triggers GC again; if pair[1] was freed and resurrected,
	// runtime.GC() / checkptr=2 crashes immediately with "found pointer to free object".
	if _, err := dec.DecodeObject(wire, dst); err != nil {
		t.Fatalf("DecodeObject 2: %v", err)
	}
	runtime.GC()
	runtime.GC()

	if !reflect.DeepEqual(want, dst) {
		t.Fatalf("mismatch:\ngot  %+v\nwant %+v", dst, want)
	}
}
