/*
 * Copyright 2026 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package frugal

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/cloudwego/frugal/internal/defs"
)

func TestWireMapStrStr_ThriftEquivalence(t *testing.T) {
	type box struct {
		Attrs map[string]string `frugal:"1,default,map<string:string>"`
	}
	src := &box{Attrs: map[string]string{"src": "feed", "cat": "c3", "empty": ""}}
	wire, err := AppendObject(nil, src)
	if err != nil {
		t.Fatalf("AppendObject: %v", err)
	}
	// Field 1 header is 3 bytes ([T_map=13, 0, 1]), followed by map wire bytes, followed by STOP(0).
	wm, next, err := ParseWireMapStrStr(wire, 3)
	if err != nil {
		t.Fatalf("ParseWireMapStrStr: %v", err)
	}
	if next != len(wire)-1 || wire[next] != 0 {
		t.Fatalf("unexpected next offset %d vs %d", next, len(wire)-1)
	}
	if wm.Len() != 3 {
		t.Fatalf("Len=%d want 3", wm.Len())
	}
	if v, ok := wm.Get("src"); !ok || v != "feed" {
		t.Fatalf("Get(src)=%q,%v", v, ok)
	}
	if v, ok := wm.Get("empty"); !ok || v != "" {
		t.Fatalf("Get(empty)=%q,%v", v, ok)
	}
	if _, ok := wm.Get("missing"); ok {
		t.Fatalf("expected missing key false")
	}

	// Re-wrap in a Thrift struct frame and decode with standard frugal.DecodeObject.
	rebuilt := append([]byte{byte(defs.T_map), 0, 1}, wm.WireBytes()...)
	rebuilt = append(rebuilt, 0)
	var dst box
	n, err := DecodeObject(rebuilt, &dst)
	if err != nil || n != len(rebuilt) {
		t.Fatalf("DecodeObject rebuilt: n=%d/%d err=%v", n, len(rebuilt), err)
	}
	if len(dst.Attrs) != 3 || dst.Attrs["src"] != "feed" || dst.Attrs["cat"] != "c3" || dst.Attrs["empty"] != "" {
		t.Fatalf("decoded mismatch: %+v", dst.Attrs)
	}
}

func BenchmarkWireMap_vs_GoMap_64Maps(b *testing.B) {
	type item struct {
		Attrs map[string]string `frugal:"1,default,map<string:string>"`
	}
	type batch struct {
		Items []*item `frugal:"1,default,list<item>"`
	}
	items := make([]*item, 64)
	for i := range items {
		items[i] = &item{Attrs: map[string]string{
			"src": "feed",
			"cat": fmt.Sprintf("c%d", i%5),
		}}
	}
	src := &batch{Items: items}
	wire, err := AppendObject(nil, src)
	if err != nil {
		b.Fatal(err)
	}

	// Pre-build 64 WireMapStrStr views for encode benchmark.
	wireMaps := make([]WireMapStrStr, 64)
	for i := range wireMaps {
		wireMaps[i] = NewWireMapStrStrFromMap(nil, items[i].Attrs)
	}

	b.Run("GoMap_DecodeObject_64", func(b *testing.B) {
		b.SetBytes(int64(len(wire)))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			var dst batch
			_, _ = DecodeObject(wire, &dst)
		}
	})

	b.Run("GoMap_DecodeReuse_64", func(b *testing.B) {
		dec := NewReusableDecoder()
		var dst batch
		_, _ = dec.DecodeObject(wire, &dst)
		b.SetBytes(int64(len(wire)))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_, _ = dec.DecodeObject(wire, &dst)
		}
	})

	b.Run("WireMap_Parse_64", func(b *testing.B) {
		var views [64]WireMapStrStr
		b.SetBytes(int64(len(wire)))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			// Skip outer field1(3B) + list header(5B) = 8B
			pos := 8
			for j := 0; j < 64; j++ {
				// Skip item field1(3B), parse map, skip STOP(1B)
				var err error
				views[j], pos, err = ParseWireMapStrStr(wire, pos+3)
				if err != nil {
					b.Fatal(err)
				}
				pos++ // STOP
			}
		}
		_ = views
	})

	b.Run("GoMap_AppendObject_64", func(b *testing.B) {
		out := make([]byte, 0, len(wire)+64)
		b.SetBytes(int64(len(wire)))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			out, _ = AppendObject(out[:0], src)
		}
	})

	b.Run("WireMap_Append_64", func(b *testing.B) {
		out := make([]byte, 0, len(wire)+64)
		b.SetBytes(int64(len(wire)))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			out = out[:0]
			out = append(out, byte(defs.T_list), 0, 1, byte(defs.T_struct), 0, 0, 0, 64)
			for j := 0; j < 64; j++ {
				out = append(out, byte(defs.T_map), 0, 1)
				out = wireMaps[j].AppendWire(out)
				out = append(out, 0)
			}
			out = append(out, 0)
			_ = binary.BigEndian
		}
	})
}
