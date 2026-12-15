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
	"bytes"
	"strings"
	"testing"
)

type wirePatchBase struct {
	LogID  string `frugal:"1,default,string"`
	Caller string `frugal:"2,default,string"`
}

type wirePatchMsg struct {
	ID        int64             `frugal:"1,required,i64"`
	RouteTag  string            `frugal:"2,default,string"`
	Timestamp int64             `frugal:"3,default,i64"`
	Payload   []byte            `frugal:"4,default,binary"`
	Attrs     map[string]string `frugal:"5,optional,map<string:string>"`
	Extra     *int32            `frugal:"6,optional,i32"`
	Base      *wirePatchBase    `frugal:"255,optional,wirePatchBase"`
}

func TestWirePatch_InPlaceAndSplice(t *testing.T) {
	orig := &wirePatchMsg{
		ID:        1001,
		RouteTag:  "canary-v1",
		Timestamp: 1700000000,
		Payload:   bytes.Repeat([]byte("payload-block-"), 1024),
		Attrs:     map[string]string{"env": "prod", "dc": "us-east"},
		Base:      &wirePatchBase{LogID: "log-0001", Caller: "gateway.v1"},
	}
	wire, err := AppendObject(nil, orig)
	if err != nil {
		t.Fatalf("AppendObject: %v", err)
	}

	// 1. In-place scalar & equal-length string patch (0 allocs).
	cp := append([]byte(nil), wire...)
	if err := PatchWireInPlace(cp,
		PatchI64(1800000000, 3),
		PatchString("canary-v2", 2),
		PatchString("log-9999", 255, 1),
	); err != nil {
		t.Fatalf("PatchWireInPlace: %v", err)
	}
	var got wirePatchMsg
	n, err := DecodeObject(cp, &got)
	if err != nil || n != len(cp) {
		t.Fatalf("DecodeObject after PatchWireInPlace: n=%d/%d err=%v", n, len(cp), err)
	}
	if got.Timestamp != 1800000000 || got.RouteTag != "canary-v2" || got.Base == nil || got.Base.LogID != "log-9999" {
		t.Fatalf("unexpected patched fields: %+v base=%+v", got, got.Base)
	}
	if !bytes.Equal(got.Payload, orig.Payload) || got.Attrs["env"] != "prod" {
		t.Fatalf("untouched fields corrupted")
	}

	// 2. Variable-length replace + insert missing field + delete field + nested replace.
	patched, err := PatchWire(nil, wire,
		PatchString("production-blue-green-cluster-01", 2),
		PatchI32(42, 6), // insert missing optional field
		PatchDelete(5),  // delete map field
		PatchString("gateway.v2.mesh", 255, 2),
	)
	if err != nil {
		t.Fatalf("PatchWire: %v", err)
	}
	var got2 wirePatchMsg
	n, err = DecodeObject(patched, &got2)
	if err != nil || n != len(patched) {
		t.Fatalf("DecodeObject after PatchWire: n=%d/%d err=%v", n, len(patched), err)
	}
	if got2.RouteTag != "production-blue-green-cluster-01" ||
		got2.Extra == nil || *got2.Extra != 42 ||
		got2.Attrs != nil ||
		got2.Base == nil || got2.Base.Caller != "gateway.v2.mesh" ||
		!bytes.Equal(got2.Payload, orig.Payload) {
		t.Fatalf("unexpected PatchWire result: %+v base=%+v", got2, got2.Base)
	}
}

func BenchmarkWirePatch_vs_DecodeReencode(b *testing.B) {
	for _, tc := range []struct {
		name        string
		payloadSize int
	}{
		{"16KB", 16 * 1024},
		{"416KB", 416 * 1024},
	} {
		orig := &wirePatchMsg{
			ID:        42,
			RouteTag:  "canary-v1",
			Timestamp: 1700000000,
			Payload:   []byte(strings.Repeat("x", tc.payloadSize)),
			Attrs:     map[string]string{"env": "prod", "dc": "us-east", "tier": "gold"},
			Base:      &wirePatchBase{LogID: "2026121512000001", Caller: "gateway.api.v1"},
		}
		wire, err := AppendObject(nil, orig)
		if err != nil {
			b.Fatal(err)
		}

		b.Run("FullDecodeMutateEncode_"+tc.name, func(b *testing.B) {
			out := make([]byte, 0, len(wire)+64)
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var msg wirePatchMsg
				_, _ = DecodeObject(wire, &msg)
				msg.Timestamp = int64(i)
				out, _ = AppendObject(out[:0], &msg)
			}
		})

		b.Run("PatchWireInPlace_EarlyI64_"+tc.name, func(b *testing.B) {
			buf := append([]byte(nil), wire...)
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = PatchWireInPlace(buf, PatchI64(int64(i), 3))
			}
		})

		b.Run("PatchWire_ResizeString_"+tc.name, func(b *testing.B) {
			out := make([]byte, 0, len(wire)+64)
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, _ = PatchWire(out[:0], wire, PatchString("prod-route-cluster-v2", 2))
			}
		})

		b.Run("PatchWireInPlace_NestedTail255_"+tc.name, func(b *testing.B) {
			buf := append([]byte(nil), wire...)
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = PatchWireInPlace(buf, PatchString("2026121512000099", 255, 1))
			}
		})
	}
}
