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
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/cloudwego/frugal"
)

type h7Sub struct {
	A string  `frugal:"1,default,string"`
	B *string `frugal:"2,optional,string"`
	C []int64 `frugal:"3,default,list<i64>"`
}

type h7Root struct {
	Str      string   `frugal:"1,default,string"`
	EmptyStr string   `frugal:"2,default,string"`
	Bin      []byte   `frugal:"3,default,binary"`
	EmptyBin []byte   `frugal:"4,default,binary"`
	NoCpStr  string   `frugal:"5,default,string,nocopy"`
	NoCpBin  []byte   `frugal:"6,default,binary,nocopy"`
	OptStr   *string  `frugal:"7,optional,string"`
	OptEmpty *string  `frugal:"8,optional,string"`
	OptI64   *int64   `frugal:"9,optional,i64"`
	OptBool  *bool    `frugal:"10,optional,bool"`
	LStr     []string `frugal:"11,default,list<string>"`
	LI64     []int64  `frugal:"12,default,list<i64>"`
	EmptyLI  []int64  `frugal:"13,default,list<i64>"`
	Sub1     *h7Sub   `frugal:"14,optional,h7Sub"`
	Sub2     *h7Sub   `frugal:"15,optional,h7Sub"`
}

func makeH7Sample(iter int) h7Root {
	optS := fmt.Sprintf("opt-str-%d-%s", iter, strings.Repeat("x", iter%37+1))
	optE := ""
	optI := int64(iter*1000 + 42)
	optB := iter%2 == 0
	subS1 := fmt.Sprintf("sub1-opt-%d", iter)
	subS2 := fmt.Sprintf("sub2-opt-%d", iter)
	return h7Root{
		Str:      fmt.Sprintf("root-str-%d-%s", iter, strings.Repeat("a", iter%29+1)),
		EmptyStr: "",
		Bin:      []byte(fmt.Sprintf("root-bin-%d", iter)),
		EmptyBin: []byte{},
		NoCpStr:  fmt.Sprintf("nocopy-str-%d", iter),
		NoCpBin:  []byte(fmt.Sprintf("nocopy-bin-%d", iter)),
		OptStr:   &optS,
		OptEmpty: &optE,
		OptI64:   &optI,
		OptBool:  &optB,
		LStr:     []string{fmt.Sprintf("ls0-%d", iter), "", fmt.Sprintf("ls2-%d", iter)},
		LI64:     []int64{int64(iter), -int64(iter), 1<<40 + int64(iter)},
		EmptyLI:  []int64{},
		Sub1: &h7Sub{
			A: fmt.Sprintf("sub1-a-%d", iter),
			B: &subS1,
			C: []int64{1, 2, int64(iter)},
		},
		Sub2: &h7Sub{
			A: fmt.Sprintf("sub2-a-%d", iter),
			B: &subS2,
			C: []int64{9, 8, int64(iter)},
		},
	}
}

func makeDirtyH7Root(iter int) h7Root {
	s1 := strings.Repeat("D", 24) + fmt.Sprintf("-%d", iter)
	s2 := strings.Repeat("E", 24) + fmt.Sprintf("-%d", iter)
	i1 := int64(-999999 - iter)
	b1 := true
	subS := strings.Repeat("S", 16) + fmt.Sprintf("-%d", iter)
	return h7Root{
		Str:      strings.Repeat("P", 32) + fmt.Sprintf("-%d", iter),
		EmptyStr: strings.Repeat("Q", 32) + fmt.Sprintf("-%d", iter),
		Bin:      []byte(strings.Repeat("B", 32)),
		EmptyBin: []byte(strings.Repeat("C", 32)),
		NoCpStr:  strings.Repeat("N", 32),
		NoCpBin:  []byte(strings.Repeat("M", 32)),
		OptStr:   &s1,
		OptEmpty: &s2,
		OptI64:   &i1,
		OptBool:  &b1,
		LStr:     []string{"dirty-0", "dirty-1", "dirty-2", "dirty-3"},
		LI64:     []int64{99, 88, 77},
		EmptyLI:  []int64{66, 55},
		Sub1: &h7Sub{
			A: "dirty-sub1",
			B: &subS,
			C: []int64{11, 22},
		},
		Sub2: &h7Sub{
			A: "dirty-sub2",
			B: &subS,
			C: []int64{33, 44},
		},
	}
}

func startGCStorm() func() {
	var stop atomic.Bool
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for !stop.Load() {
			runtime.GC()
		}
	}()
	return func() {
		stop.Store(true)
		wg.Wait()
	}
}

func TestH7DirectNilSlotGCStress(t *testing.T) {
	const workers = 4
	const iters = 300

	wires := make([][]byte, 16)
	wants := make([]h7Root, 16)
	for i := range wires {
		wants[i] = makeH7Sample(i)
		sz := frugal.EncodedSize(wants[i])
		buf := make([]byte, sz)
		n, err := frugal.EncodeObject(buf, nil, wants[i])
		if err != nil {
			t.Fatalf("encode %d: %v", i, err)
		}
		wires[i] = buf[:n]
	}

	stopGC := startGCStorm()
	defer stopGC()

	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			// Retain a ring of decoded objects across GC cycles to catch any barrier bug.
			ring := make([]*h7Root, 32)
			ringIdx := make([]int, 32)
			for i := 0; i < iters; i++ {
				idx := (wid*7 + i) % len(wires)
				dst := new(h7Root)
				n, err := frugal.DecodeObject(wires[idx], dst)
				if err != nil {
					errCh <- fmt.Errorf("w=%d i=%d decode err: %v", wid, i, err)
					return
				}
				if n != len(wires[idx]) {
					errCh <- fmt.Errorf("w=%d i=%d short decode: %d != %d", wid, i, n, len(wires[idx]))
					return
				}
				slot := i % len(ring)
				if ring[slot] != nil {
					if !reflect.DeepEqual(*ring[slot], wants[ringIdx[slot]]) {
						errCh <- fmt.Errorf("w=%d i=%d post-GC mismatch:\ngot:  %+v\nwant: %+v", wid, i, *ring[slot], wants[ringIdx[slot]])
						return
					}
				}
				ring[slot] = dst
				ringIdx[slot] = idx
			}
			runtime.GC()
			for s, obj := range ring {
				if obj != nil && !reflect.DeepEqual(*obj, wants[ringIdx[s]]) {
					errCh <- fmt.Errorf("w=%d final post-GC mismatch at slot %d", wid, s)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func TestH7DirtyRootStructGCStress(t *testing.T) {
	const workers = 4
	const iters = 200

	wires := make([][]byte, 8)
	wants := make([]h7Root, 8)
	for i := range wires {
		wants[i] = makeH7Sample(i + 100)
		sz := frugal.EncodedSize(wants[i])
		buf := make([]byte, sz)
		n, err := frugal.EncodeObject(buf, nil, wants[i])
		if err != nil {
			t.Fatalf("encode %d: %v", i, err)
		}
		wires[i] = buf[:n]
	}

	stopGC := startGCStorm()
	defer stopGC()

	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				idx := (wid*3 + i) % len(wires)
				dst := makeDirtyH7Root(i)
				n, err := frugal.DecodeObject(wires[idx], &dst)
				if err != nil {
					errCh <- fmt.Errorf("w=%d i=%d dirty decode err: %v", wid, i, err)
					return
				}
				if n != len(wires[idx]) {
					errCh <- fmt.Errorf("w=%d i=%d dirty short decode: %d != %d", wid, i, n, len(wires[idx]))
					return
				}
				if !reflect.DeepEqual(dst, wants[idx]) {
					errCh <- fmt.Errorf("w=%d i=%d dirty mismatch:\ngot:  %+v\nwant: %+v", wid, i, dst, wants[idx])
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

// h7Wide72 has 72 string fields (> 2x InlineWriteCap=32) to exercise both zero-flush
// direct nil-slot stores and multi-flush dirty-slot PtrWrite paths.
type h7Wide72 struct {
	F01 string `frugal:"1,default,string"`
	F02 string `frugal:"2,default,string"`
	F03 string `frugal:"3,default,string"`
	F04 string `frugal:"4,default,string"`
	F05 string `frugal:"5,default,string"`
	F06 string `frugal:"6,default,string"`
	F07 string `frugal:"7,default,string"`
	F08 string `frugal:"8,default,string"`
	F09 string `frugal:"9,default,string"`
	F10 string `frugal:"10,default,string"`
	F11 string `frugal:"11,default,string"`
	F12 string `frugal:"12,default,string"`
	F13 string `frugal:"13,default,string"`
	F14 string `frugal:"14,default,string"`
	F15 string `frugal:"15,default,string"`
	F16 string `frugal:"16,default,string"`
	F17 string `frugal:"17,default,string"`
	F18 string `frugal:"18,default,string"`
	F19 string `frugal:"19,default,string"`
	F20 string `frugal:"20,default,string"`
	F21 string `frugal:"21,default,string"`
	F22 string `frugal:"22,default,string"`
	F23 string `frugal:"23,default,string"`
	F24 string `frugal:"24,default,string"`
	F25 string `frugal:"25,default,string"`
	F26 string `frugal:"26,default,string"`
	F27 string `frugal:"27,default,string"`
	F28 string `frugal:"28,default,string"`
	F29 string `frugal:"29,default,string"`
	F30 string `frugal:"30,default,string"`
	F31 string `frugal:"31,default,string"`
	F32 string `frugal:"32,default,string"`
	F33 string `frugal:"33,default,string"`
	F34 string `frugal:"34,default,string"`
	F35 string `frugal:"35,default,string"`
	F36 string `frugal:"36,default,string"`
	F37 string `frugal:"37,default,string"`
	F38 string `frugal:"38,default,string"`
	F39 string `frugal:"39,default,string"`
	F40 string `frugal:"40,default,string"`
	F41 string `frugal:"41,default,string"`
	F42 string `frugal:"42,default,string"`
	F43 string `frugal:"43,default,string"`
	F44 string `frugal:"44,default,string"`
	F45 string `frugal:"45,default,string"`
	F46 string `frugal:"46,default,string"`
	F47 string `frugal:"47,default,string"`
	F48 string `frugal:"48,default,string"`
	F49 string `frugal:"49,default,string"`
	F50 string `frugal:"50,default,string"`
	F51 string `frugal:"51,default,string"`
	F52 string `frugal:"52,default,string"`
	F53 string `frugal:"53,default,string"`
	F54 string `frugal:"54,default,string"`
	F55 string `frugal:"55,default,string"`
	F56 string `frugal:"56,default,string"`
	F57 string `frugal:"57,default,string"`
	F58 string `frugal:"58,default,string"`
	F59 string `frugal:"59,default,string"`
	F60 string `frugal:"60,default,string"`
	F61 string `frugal:"61,default,string"`
	F62 string `frugal:"62,default,string"`
	F63 string `frugal:"63,default,string"`
	F64 string `frugal:"64,default,string"`
	F65 string `frugal:"65,default,string"`
	F66 string `frugal:"66,default,string"`
	F67 string `frugal:"67,default,string"`
	F68 string `frugal:"68,default,string"`
	F69 string `frugal:"69,default,string"`
	F70 string `frugal:"70,default,string"`
	F71 string `frugal:"71,default,string"`
	F72 string `frugal:"72,default,string"`
}

func fillWide72(prefix string) h7Wide72 {
	var w h7Wide72
	rv := reflect.ValueOf(&w).Elem()
	for i := 0; i < rv.NumField(); i++ {
		rv.Field(i).SetString(fmt.Sprintf("%s-field-%02d", prefix, i+1))
	}
	return w
}

func TestH7WideStructOverWriteCap(t *testing.T) {
	want := fillWide72("wire")
	buf := make([]byte, frugal.EncodedSize(want))
	n, err := frugal.EncodeObject(buf, nil, want)
	if err != nil {
		t.Fatalf("encode wide: %v", err)
	}
	wire := buf[:n]

	stopGC := startGCStorm()
	defer stopGC()

	for i := 0; i < 100; i++ {
		// 1. Fresh zeroed root struct (72 direct nil-slot stores, 0 InlineWrites).
		var fresh h7Wide72
		gotN, err := frugal.DecodeObject(wire, &fresh)
		if err != nil || gotN != len(wire) {
			t.Fatalf("fresh iter %d: n=%d err=%v", i, gotN, err)
		}
		if fresh != want {
			t.Fatalf("fresh iter %d mismatch", i)
		}

		// 2. Fully dirty root struct (72 non-nil slots -> >2 InlineWriteCap flushes).
		dirty := fillWide72(fmt.Sprintf("dirty-%d", i))
		gotN, err = frugal.DecodeObject(wire, &dirty)
		if err != nil || gotN != len(wire) {
			t.Fatalf("dirty iter %d: n=%d err=%v", i, gotN, err)
		}
		if dirty != want {
			t.Fatalf("dirty iter %d mismatch", i)
		}
	}
}
