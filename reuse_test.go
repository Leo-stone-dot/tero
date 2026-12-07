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
	"math"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type reuseSub struct {
	ID   int64             `frugal:"1,default,i64"`
	Name string            `frugal:"2,default,string"`
	Tags map[string]string `frugal:"3,optional,map<string:string>"`
	Nums []string          `frugal:"4,optional,list<string>"`
}

type reuseRich struct {
	B           bool                         `frugal:"1,default,bool"`
	I8          int8                         `frugal:"2,default,byte"`
	I16         int16                        `frugal:"3,default,i16"`
	I32         int32                        `frugal:"4,default,i32"`
	I64         int64                        `frugal:"5,default,i64"`
	F64         float64                      `frugal:"6,default,double"`
	Str         string                       `frugal:"7,default,string"`
	Bin         []byte                       `frugal:"8,default,binary"`
	OptI64      *int64                       `frugal:"9,optional,i64"`
	OptStr      *string                      `frugal:"10,optional,string"`
	Sub         *reuseSub                    `frugal:"11,optional,reuseSub"`
	Sub2        *reuseSub                    `frugal:"12,optional,reuseSub"`
	ListStr     []string                     `frugal:"13,optional,list<string>"`
	ListBin     [][]byte                     `frugal:"14,optional,list<binary>"`
	ListI64     []int64                      `frugal:"15,optional,list<i64>"`
	ListSub     []*reuseSub                  `frugal:"16,optional,list<reuseSub>"`
	ListValSub  []reuseSub                   `frugal:"17,optional,list<reuseSub>"`
	MapStrStr   map[string]string            `frugal:"18,optional,map<string:string>"`
	MapStrI64   map[string]int64             `frugal:"19,optional,map<string:i64>"`
	MapI64Str   map[int64]string             `frugal:"20,optional,map<i64:string>"`
	MapI32I64   map[int32]int64              `frugal:"21,optional,map<i32:i64>"`
	MapStrSub   map[string]*reuseSub         `frugal:"22,optional,map<string:reuseSub>"`
	MapI64Sub   map[int64]*reuseSub          `frugal:"23,optional,map<i64:reuseSub>"`
	MapNested   map[string]map[string]string `frugal:"24,optional,map<string:map<string:string>>"`
	MapStrList  map[string][]string          `frugal:"25,optional,map<string:list<string>>"`
	MapPtrPtr   map[*reuseSub]*reuseSub      `frugal:"26,optional,map<reuseSub:reuseSub>"`
	InlineSub   reuseSub                     `frugal:"27,default,reuseSub"`
	DefWithInit int32                        `frugal:"28,default,i32"`
}

func (r *reuseRich) InitDefault() {
	r.DefWithInit = 777
}

func makeDirtyReuseRich() *reuseRich {
	optI := int64(999)
	optS := "dirty-opt"
	return &reuseRich{
		B:      true,
		I8:     12,
		I16:    345,
		I32:    6789,
		I64:    123456789,
		F64:    3.14159,
		Str:    strings.Repeat("dirty-string-", 256), // > 4KiB to test arena growth!
		Bin:    []byte(strings.Repeat("dirty-binary-", 256)),
		OptI64: &optI,
		OptStr: &optS,
		Sub: &reuseSub{
			ID:   10,
			Name: "sub1",
			Tags: map[string]string{"a": "1", "b": "2"},
			Nums: []string{"x", "y"},
		},
		Sub2: &reuseSub{
			ID:   20,
			Name: "sub2",
			Tags: map[string]string{"c": "3"},
			Nums: []string{"z"},
		},
		ListStr: []string{"s1", "s2", "s3"},
		ListBin: [][]byte{[]byte("b1"), []byte("b2")},
		ListI64: []int64{1, 2, 3},
		ListSub: []*reuseSub{
			{ID: 1, Name: "ls1", Tags: map[string]string{"k1": "v1"}},
			{ID: 2, Name: "ls2", Tags: map[string]string{"k2": "v2"}},
		},
		ListValSub: []reuseSub{
			{ID: 3, Name: "vs1", Tags: map[string]string{"vk1": "vv1"}},
			{ID: 4, Name: "vs2"},
		},
		MapStrStr: map[string]string{"k1": "v1", "k2": "v2", "k3": "v3"},
		MapStrI64: map[string]int64{"a": 1, "b": 2},
		MapI64Str: map[int64]string{1: "one", 2: "two"},
		MapI32I64: map[int32]int64{10: 100, 20: 200},
		MapStrSub: map[string]*reuseSub{
			"m1": {ID: 101, Name: "ms1", Tags: map[string]string{"t": "1"}},
			"m2": {ID: 102, Name: "ms2", Tags: map[string]string{"t": "2"}},
		},
		MapI64Sub: map[int64]*reuseSub{
			1: {ID: 201, Name: "mi1"},
			2: {ID: 202, Name: "mi2"},
		},
		MapNested: map[string]map[string]string{
			"outer1": {"in1": "val1", "in2": "val2"},
			"outer2": {"in3": "val3"},
		},
		MapStrList: map[string][]string{
			"l1": {"a", "b"},
			"l2": {"c", "d", "e"},
		},
		MapPtrPtr: map[*reuseSub]*reuseSub{
			{ID: 301, Name: "pk1"}: {ID: 401, Name: "pv1"},
			{ID: 302, Name: "pk2"}: {ID: 402, Name: "pv2"},
		},
		InlineSub: reuseSub{
			ID:   500,
			Name: "inline-dirty",
			Tags: map[string]string{"ik": "iv"},
		},
		DefWithInit: 42,
	}
}

func makeSparseReuseRich() *reuseRich {
	return &reuseRich{
		I32: 99,
		Str: "sparse-only",
		Sub: &reuseSub{
			ID: 7,
		},
		ListStr: []string{"only-one"},
		ListValSub: []reuseSub{
			{ID: 999},
		},
		MapStrStr: map[string]string{"only": "entry"},
		MapStrSub: map[string]*reuseSub{
			"s": {ID: 55},
		},
		MapNested: map[string]map[string]string{
			"o": {"i": "v"},
		},
		MapStrList: map[string][]string{
			"k": {"v"},
		},
		DefWithInit: 777,
	}
}

func encodeHelper(t *testing.T, v interface{}) []byte {
	t.Helper()
	buf := make([]byte, EncodedSize(v))
	n, err := EncodeObject(buf, nil, v)
	if err != nil {
		t.Fatalf("EncodeObject failed: %v", err)
	}
	return buf[:n]
}

func TestReusableDecoder_DirtyToSparse(t *testing.T) {
	dec := NewReusableDecoder()
	sparseBuf := encodeHelper(t, makeSparseReuseRich())

	want := new(reuseRich)
	nWant, err := DecodeObject(sparseBuf, want)
	if err != nil {
		t.Fatalf("DecodeObject failed: %v", err)
	}

	got := makeDirtyReuseRich()
	nGot, err := dec.DecodeObject(sparseBuf, got)
	if err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject failed: %v", err)
	}
	if nGot != nWant {
		t.Fatalf("consumed mismatch: got %d, want %d", nGot, nWant)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("dirty->sparse mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}

	// Second pass: sparse -> full (grows arena) -> sparse.
	fullBuf := encodeHelper(t, makeDirtyReuseRich())
	wantFull := new(reuseRich)
	if _, err := DecodeObject(fullBuf, wantFull); err != nil {
		t.Fatalf("DecodeObject full failed: %v", err)
	}
	if _, err := dec.DecodeObject(fullBuf, got); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject full failed: %v", err)
	}
	gotPtrMap := got.MapPtrPtr
	wantPtrMap := wantFull.MapPtrPtr
	got.MapPtrPtr = nil
	wantFull.MapPtrPtr = nil
	if !reflect.DeepEqual(got, wantFull) {
		t.Fatalf("sparse->full mismatch:\ngot:  %+v\nwant: %+v", got, wantFull)
	}
	if len(gotPtrMap) != len(wantPtrMap) {
		t.Fatalf("MapPtrPtr len mismatch: got %d, want %d", len(gotPtrMap), len(wantPtrMap))
	}
	got.MapPtrPtr = gotPtrMap

	if _, err := dec.DecodeObject(sparseBuf, got); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject 2nd sparse failed: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("full->sparse mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}

	// Reset and decode again cleanly.
	dec.Reset()
	if _, err := dec.DecodeObject(sparseBuf, got); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject after Reset failed: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("post-Reset decode mismatch")
	}
}

func TestReusableDecoder_DirtyToEmpty(t *testing.T) {
	dec := NewReusableDecoder()
	emptyWire := []byte{0} // Thrift T_STOP

	want := new(reuseRich)
	nWant, err := DecodeObject(emptyWire, want)
	if err != nil {
		t.Fatalf("DecodeObject empty failed: %v", err)
	}

	got := makeDirtyReuseRich()
	nGot, err := dec.DecodeObject(emptyWire, got)
	if err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject empty failed: %v", err)
	}
	if nGot != nWant {
		t.Fatalf("consumed mismatch: got %d, want %d", nGot, nWant)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("dirty->empty mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}
	if !isNoJIT() && got.DefWithInit != 777 {
		t.Fatalf("InitDefault not applied: got %d, want 777", got.DefWithInit)
	}
}

type reuseNode struct {
	Val  int64      `frugal:"1,default,i64"`
	Next *reuseNode `frugal:"2,optional,reuseNode"`
}

func TestReusableDecoder_AliasedAndCyclic(t *testing.T) {
	dec := NewReusableDecoder()

	// 1. Aliased sub-structs, maps, and resliced slices.
	sharedSub := &reuseSub{ID: 1, Name: "shared", Tags: map[string]string{"a": "b"}}
	sharedMap := map[string]string{"x": "y"}
	dirty := &reuseRich{
		Sub:       sharedSub,
		Sub2:      sharedSub,
		MapStrStr: sharedMap,
		ListStr:   []string{"a", "b", "c", "d"}[:1],
		ListValSub: []reuseSub{
			{ID: 1, Name: "keep"},
			{ID: 2, Name: "hidden-past-len"},
		}[:1],
	}
	target := &reuseRich{
		Sub:  &reuseSub{ID: 11, Name: "first"},
		Sub2: &reuseSub{ID: 22, Name: "second"},
		ListValSub: []reuseSub{
			{ID: 10},
			{ID: 20},
		},
		DefWithInit: 777,
	}
	buf := encodeHelper(t, target)
	want := new(reuseRich)
	if _, err := DecodeObject(buf, want); err != nil {
		t.Fatalf("DecodeObject failed: %v", err)
	}
	if _, err := dec.DecodeObject(buf, dirty); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject aliased failed: %v", err)
	}
	if !reflect.DeepEqual(dirty, want) {
		t.Fatalf("aliased decode mismatch:\ngot:  %+v\nwant: %+v", dirty, want)
	}
	if dirty.Sub == dirty.Sub2 {
		t.Fatalf("aliased pointers were not deduplicated: Sub == Sub2")
	}

	// 2. Self-referential cyclic pointer graph and deep chain > maxHarvestDepth.
	cyclic := &reuseNode{Val: 99}
	cyclic.Next = cyclic
	wireNode := encodeHelper(t, &reuseNode{Val: 1, Next: &reuseNode{Val: 2}})
	if _, err := dec.DecodeObject(wireNode, cyclic); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject cyclic failed: %v", err)
	}
	if cyclic.Val != 1 || cyclic.Next == nil || cyclic.Next.Val != 2 || cyclic.Next.Next != nil {
		t.Fatalf("cyclic decode wrong: %+v", cyclic)
	}

	head := &reuseNode{Val: 0}
	cur := head
	for i := 1; i <= 24; i++ {
		cur.Next = &reuseNode{Val: int64(i)}
		cur = cur.Next
	}
	if _, err := dec.DecodeObject([]byte{0}, head); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject deep chain failed: %v", err)
	}
	if head.Val != 0 || head.Next != nil {
		t.Fatalf("deep chain not zeroed: %+v", head)
	}
	// 3. Partially overlapping slices sharing a backing array at different offsets.
	type overlapPair struct {
		A []string `frugal:"1,optional,list<string>"`
		B []string `frugal:"2,optional,list<string>"`
	}
	backing := []string{"x0", "x1", "x2", "x3"}
	ovDst := &overlapPair{
		A: backing[0:2],
		B: backing[1:3],
	}
	ovWire := encodeHelper(t, &overlapPair{
		A: []string{"a0", "a1"},
		B: []string{"b0", "b1"},
	})
	if _, err := dec.DecodeObject(ovWire, ovDst); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject overlapping slices failed: %v", err)
	}
	if !reflect.DeepEqual(ovDst.A, []string{"a0", "a1"}) || !reflect.DeepEqual(ovDst.B, []string{"b0", "b1"}) {
		t.Fatalf("overlapping slices corrupted: A=%v B=%v", ovDst.A, ovDst.B)
	}

	// Reverse order: B (higher offset) first, A (lower offset) second.
	backing2 := []string{"y0", "y1", "y2", "y3"}
	ovDst2 := &overlapPair{
		A: backing2[1:3],
		B: backing2[0:2],
	}
	if _, err := dec.DecodeObject(ovWire, ovDst2); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject reverse overlapping slices failed: %v", err)
	}
	if !reflect.DeepEqual(ovDst2.A, []string{"a0", "a1"}) || !reflect.DeepEqual(ovDst2.B, []string{"b0", "b1"}) {
		t.Fatalf("reverse overlapping slices corrupted: A=%v B=%v", ovDst2.A, ovDst2.B)
	}

	// 4. Float map with NaN key across two consecutive frames (Go 1.20 clearReflectMap safety).
	type floatMapBox struct {
		M map[float64]int32 `frugal:"1,optional,map<double:i32>"`
	}
	nanFrame := encodeHelper(t, &floatMapBox{
		M: map[float64]int32{
			math.NaN(): 9,
			1.75:       11,
		},
	})
	cleanFrame := encodeHelper(t, &floatMapBox{
		M: map[float64]int32{
			2.5: 22,
		},
	})
	fDst := new(floatMapBox)
	if _, err := dec.DecodeObject(nanFrame, fDst); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject NaN frame failed: %v", err)
	}
	if len(fDst.M) != 2 {
		t.Fatalf("expected 2 entries in NaN frame, got %d (%v)", len(fDst.M), fDst.M)
	}
	if _, err := dec.DecodeObject(cleanFrame, fDst); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject post-NaN frame failed: %v", err)
	}
	if len(fDst.M) != 1 || fDst.M[2.5] != 22 {
		t.Fatalf("stale NaN key leaked across frames: got %v, want map[2.5:22]", fDst.M)
	}
}

func TestReusableDecoder_AllocsReduction(t *testing.T) {
	if isNoJIT() {
		t.Skip("skipping JIT alloc reduction check in no-JIT mode")
	}
	// Under -gcflags=all=-d=checkptr=2, unsafe.Pointer instrumentation forces
	// extra heap escapes inside reflect/unsafe helpers. Pre-allocate both wire
	// and boxed pointer outside AllocsPerRun so normal builds measure 0 allocs
	// and always execute the assertion below.
	probeDec := NewReusableDecoder()
	emptyWire := []byte{0}
	probeNode := new(reuseNode)
	var probeIface interface{} = probeNode
	if _, err := probeDec.DecodeObject(emptyWire, probeIface); err != nil {
		t.Fatalf("empty warmup failed: %v", err)
	}
	if testing.AllocsPerRun(10, func() {
		_, _ = probeDec.DecodeObject(emptyWire, probeIface)
	}) > 0 {
		t.Skip("skipping alloc count check under checkptr instrumentation")
	}
	src := makeDirtyReuseRich()
	src.MapPtrPtr = nil
	buf := encodeHelper(t, src)

	dec := NewReusableDecoder()
	reuseObj := new(reuseRich)
	// Warm up arena growth + container stash to steady state.
	for i := 0; i < 4; i++ {
		if _, err := dec.DecodeObject(buf, reuseObj); err != nil {
			t.Fatalf("warmup failed: %v", err)
		}
	}
	freshObj := new(reuseRich)
	if _, err := DecodeObject(buf, freshObj); err != nil {
		t.Fatalf("fresh warmup failed: %v", err)
	}

	freshAllocs := testing.AllocsPerRun(50, func() {
		v := new(reuseRich)
		if _, err := DecodeObject(buf, v); err != nil {
			t.Fatal(err)
		}
	})
	reuseAllocs := testing.AllocsPerRun(50, func() {
		if _, err := dec.DecodeObject(buf, reuseObj); err != nil {
			t.Fatal(err)
		}
	})
	t.Logf("allocs/op: DecodeObject=%.1f, ReusableDecoder=%.1f", freshAllocs, reuseAllocs)
	if reuseAllocs >= freshAllocs {
		t.Fatalf("expected ReusableDecoder allocs (%.1f) < DecodeObject (%.1f)", reuseAllocs, freshAllocs)
	}
}

func TestReusableDecoder_RetainedHeapAndReset(t *testing.T) {
	if isNoJIT() {
		t.Skip("skipping JIT stash retention test in no-JIT mode")
	}
	dec := NewReusableDecoder()
	var finalized atomic.Bool
	run := func() {
		v := makeDirtyReuseRich()
		sentinel := v.Sub
		runtime.SetFinalizer(sentinel, func(_ *reuseSub) {
			finalized.Store(true)
		})
		if _, err := dec.DecodeObject([]byte{0}, v); err != nil {
			t.Fatalf("ReusableDecoder.DecodeObject failed: %v", err)
		}
		if v.Sub != nil {
			t.Fatalf("expected v.Sub == nil")
		}
		runtime.KeepAlive(v)
	}
	run()
	for i := 0; i < 20 && !finalized.Load(); i++ {
		runtime.GC()
		time.Sleep(5 * time.Millisecond)
	}
	if !finalized.Load() {
		t.Fatalf("sentinel sub-struct was retained by ReusableDecoder after DecodeObject returned")
	}
	dec.Reset()
	runtime.KeepAlive(dec)
}

func TestReusableDecoder_InvalidArgsAndMalformedWire(t *testing.T) {
	dec := NewReusableDecoder()
	if _, err := dec.DecodeObject([]byte{0}, nil); err == nil {
		t.Fatalf("expected error for nil interface")
	}
	if _, err := dec.DecodeObject([]byte{0}, reuseRich{}); err == nil {
		t.Fatalf("expected error for non-pointer")
	}
	var nilPtr *reuseRich
	if _, err := dec.DecodeObject([]byte{0}, nilPtr); err == nil {
		t.Fatalf("expected error for nil pointer")
	}

	fullBuf := encodeHelper(t, makeDirtyReuseRich())
	v := makeDirtyReuseRich()
	if _, err := dec.DecodeObject(fullBuf[:len(fullBuf)/2], v); err == nil {
		t.Fatalf("expected error for truncated wire")
	}
	sparseBuf := encodeHelper(t, makeSparseReuseRich())
	want := new(reuseRich)
	if _, err := DecodeObject(sparseBuf, want); err != nil {
		t.Fatalf("DecodeObject failed: %v", err)
	}
	if _, err := dec.DecodeObject(sparseBuf, v); err != nil {
		t.Fatalf("ReusableDecoder.DecodeObject after error failed: %v", err)
	}
	if !reflect.DeepEqual(v, want) {
		t.Fatalf("post-error decode mismatch")
	}
}

func TestReusableDecoder_ConcurrentPerGoroutine(t *testing.T) {
	fullSrc := makeDirtyReuseRich()
	fullSrc.MapPtrPtr = nil
	fullBuf := encodeHelper(t, fullSrc)
	sparseBuf := encodeHelper(t, makeSparseReuseRich())
	emptyBuf := []byte{0}

	wantFull := new(reuseRich)
	if _, err := DecodeObject(fullBuf, wantFull); err != nil {
		t.Fatal(err)
	}
	wantSparse := new(reuseRich)
	if _, err := DecodeObject(sparseBuf, wantSparse); err != nil {
		t.Fatal(err)
	}
	wantEmpty := new(reuseRich)
	if _, err := DecodeObject(emptyBuf, wantEmpty); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			dec := NewReusableDecoder()
			obj := new(reuseRich)
			for i := 0; i < 100; i++ {
				switch (i + id) % 3 {
				case 0:
					if _, err := dec.DecodeObject(fullBuf, obj); err != nil {
						t.Errorf("full err: %v", err)
						return
					}
					if !reflect.DeepEqual(obj, wantFull) {
						t.Errorf("full mismatch")
						return
					}
				case 1:
					if _, err := dec.DecodeObject(sparseBuf, obj); err != nil {
						t.Errorf("sparse err: %v", err)
						return
					}
					if !reflect.DeepEqual(obj, wantSparse) {
						t.Errorf("sparse mismatch")
						return
					}
				case 2:
					if _, err := dec.DecodeObject(emptyBuf, obj); err != nil {
						t.Errorf("empty err: %v", err)
						return
					}
					if !reflect.DeepEqual(obj, wantEmpty) {
						t.Errorf("empty mismatch")
						return
					}
				}
			}
			dec.Reset()
		}(g)
	}
	wg.Wait()
}
