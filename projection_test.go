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
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/cloudwego/frugal/internal/assert"
	"github.com/cloudwego/frugal/internal/defs"
)

type projSub struct {
	Code int32  `frugal:"1,default,i32"`
	Msg  string `frugal:"2,default,string"`
}

type projBigStruct struct {
	UserID   int64             `frugal:"1,default,i64"`
	TraceID  string            `frugal:"2,default,string"`
	Active   bool              `frugal:"3,default,bool"`
	Payload  []byte            `frugal:"4,default,binary"`
	Scores   []int64           `frugal:"5,default,list<i64>"`
	Tags     map[string]string `frugal:"6,default,map<string:string>"`
	Sub      *projSub          `frugal:"7,optional,projSub"`
	OptName  *string           `frugal:"8,optional,string"`
	HighAttr int32             `frugal:"255,default,i32"`
}

func makeProjSample() *projBigStruct {
	opt := "alice"
	tags := make(map[string]string, 64)
	for i := 0; i < 64; i++ {
		tags[string(rune('a'+i%26))+string(rune('0'+i%10))] = "some-fairly-long-value-to-skip-over"
	}
	scores := make([]int64, 512)
	for i := range scores {
		scores[i] = int64(i * 17)
	}
	return &projBigStruct{
		UserID:   9876543210,
		TraceID:  "trace-0123456789abcdef",
		Active:   true,
		Payload:  make([]byte, 8192),
		Scores:   scores,
		Tags:     tags,
		Sub:      &projSub{Code: 200, Msg: "ok"},
		OptName:  &opt,
		HighAttr: 42,
	}
}

func TestDecodeProjected_BasicAndEarlyExit(t *testing.T) {
	in := makeProjSample()
	buf := make([]byte, EncodedSize(in))
	n, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)
	assert.Equal(t, len(buf), n)

	// Early-exit projection of fields 1 & 2 (skips 12KB+ of Payload/Scores/Tags/Sub).
	mask := NewFieldMask([]uint16{1, 2})
	var out projBigStruct
	consumed, err := DecodeProjected(buf, &out, mask)
	assert.Nil(t, err)
	assert.True(t, consumed < 64, "expected early exit well before end of 12KB buffer")
	assert.Equal(t, in.UserID, out.UserID)
	assert.Equal(t, in.TraceID, out.TraceID)
	assert.Equal(t, false, out.Active)
	assert.Nil(t, out.Payload)
	assert.Nil(t, out.Tags)
	assert.Nil(t, out.Sub)
}

func TestDecodeProjected_HighFieldIDAndNestedSub(t *testing.T) {
	in := makeProjSample()
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)

	// Project field 255 (past Payload/Scores/Tags) + nested *projSub (field 7) + optional *string (field 8).
	mask := NewFieldMask([]uint16{7, 8, 255}, WithFullFrameScan())
	var out projBigStruct
	consumed, err := DecodeProjected(buf, &out, mask)
	assert.Nil(t, err)
	assert.Equal(t, len(buf), consumed)
	assert.Equal(t, int64(0), out.UserID)
	assert.Equal(t, "", out.TraceID)
	assert.Equal(t, int32(42), out.HighAttr)
	assert.True(t, out.Sub != nil)
	assert.Equal(t, int32(200), out.Sub.Code)
	assert.Equal(t, "ok", out.Sub.Msg)
	assert.True(t, out.OptName != nil)
	assert.Equal(t, "alice", *out.OptName)
}

func TestDecodeProjected_CopyMode(t *testing.T) {
	in := makeProjSample()
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)

	mask := NewFieldMask([]uint16{2}, WithMaskCopy())
	var out projBigStruct
	_, err = DecodeProjected(buf, &out, mask)
	assert.Nil(t, err)
	// Mutating buf must not corrupt copied string.
	for i := range buf {
		buf[i] = 'X'
	}
	assert.Equal(t, "trace-0123456789abcdef", out.TraceID)
}

func TestDecodeProjected_Errors(t *testing.T) {
	mask := NewFieldMask([]uint16{1})
	var out projBigStruct
	_, err := DecodeProjected([]byte{1}, &out, nil)
	assert.True(t, err != nil)
	_, err = DecodeProjected([]byte{1}, (*projBigStruct)(nil), mask)
	assert.True(t, err != nil)
	_, err = DecodeProjected([]byte{1}, out, mask)
	assert.True(t, err != nil)
	// Truncated buffer.
	_, err = DecodeProjected([]byte{10, 0, 1, 0, 0}, &out, mask)
	assert.True(t, err != nil)
}

func BenchmarkDecodeProjected_vs_Full(b *testing.B) {
	in := makeProjSample()
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	if err != nil {
		b.Fatal(err)
	}
	// Large ~400KB sample (typical gateway/feature payload).
	inLarge := makeProjSample()
	inLarge.Payload = make([]byte, 400*1024)
	bufLarge := make([]byte, EncodedSize(inLarge))
	_, err = EncodeObject(bufLarge, nil, inLarge)
	if err != nil {
		b.Fatal(err)
	}

	maskEarly := NewFieldMask([]uint16{1, 2})
	maskTail := NewFieldMask([]uint16{255})

	b.Run("FullDecode_16KB", func(b *testing.B) {
		b.SetBytes(int64(len(buf)))
		b.ReportAllocs()
		var out projBigStruct
		for i := 0; i < b.N; i++ {
			out = projBigStruct{}
			if _, err := DecodeObject(buf, &out); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Projected_Early2Fields_16KB", func(b *testing.B) {
		b.SetBytes(int64(len(buf)))
		b.ReportAllocs()
		var out projBigStruct
		for i := 0; i < b.N; i++ {
			out = projBigStruct{}
			if _, err := DecodeProjected(buf, &out, maskEarly); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Projected_TailField255_16KB", func(b *testing.B) {
		b.SetBytes(int64(len(buf)))
		b.ReportAllocs()
		var out projBigStruct
		for i := 0; i < b.N; i++ {
			out = projBigStruct{}
			if _, err := DecodeProjected(buf, &out, maskTail); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("FullDecode_416KB", func(b *testing.B) {
		b.SetBytes(int64(len(bufLarge)))
		b.ReportAllocs()
		var out projBigStruct
		for i := 0; i < b.N; i++ {
			out = projBigStruct{}
			if _, err := DecodeObject(bufLarge, &out); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Projected_Early2Fields_416KB", func(b *testing.B) {
		b.SetBytes(int64(len(bufLarge)))
		b.ReportAllocs()
		var out projBigStruct
		for i := 0; i < b.N; i++ {
			out = projBigStruct{}
			if _, err := DecodeProjected(bufLarge, &out, maskEarly); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// --- Cycle 10: Nested Struct Projection (WithSubMask) & Selective Map Keys (WithMapKeys) ---

type projLeaf struct {
	Key     string `frugal:"1,default,string"`
	Score   int64  `frugal:"2,default,i64"`
	BigBlob []byte `frugal:"3,default,binary"`
}

type projBase struct {
	LogID  string            `frugal:"1,default,string"`
	Caller string            `frugal:"2,default,string"`
	Extra  map[string]string `frugal:"3,default,map<string:string>"`
	Leaf   *projLeaf         `frugal:"4,optional,projLeaf"`
	Junk   []byte            `frugal:"5,default,binary"`
}

type projEnvelope struct {
	Base      *projBase        `frugal:"1,optional,projBase"`
	InlineSub projSub          `frugal:"2,default,projSub"`
	IntMap    map[int32]string `frugal:"3,default,map<i32:string>"`
	Payload   []byte           `frugal:"4,default,binary"`
	TailID    int64            `frugal:"255,default,i64"`
}

func makeProjEnvelope(payloadSize int, extraCount int) *projEnvelope {
	extra := make(map[string]string, extraCount+2)
	for i := 0; i < extraCount; i++ {
		extra[fmt.Sprintf("k_%04d", i)] = fmt.Sprintf("val_padding_%04d_abcdef0123456789", i)
	}
	extra["trace_id"] = "trace-9988776655443322"
	extra["tenant"] = "cloudwego-prod"
	return &projEnvelope{
		Base: &projBase{
			LogID:  "log-2026-0001",
			Caller: "gateway.ingress",
			Extra:  extra,
			Leaf: &projLeaf{
				Key:     "leaf-hot-key",
				Score:   123456789,
				BigBlob: make([]byte, 32*1024),
			},
			Junk: make([]byte, 64*1024),
		},
		InlineSub: projSub{Code: 201, Msg: "created"},
		IntMap:    map[int32]string{1: "one", 2: "two"},
		Payload:   make([]byte, payloadSize),
		TailID:    777888999,
	}
}

func TestDecodeProjected_NestedSubMask_MultiLevel(t *testing.T) {
	in := makeProjEnvelope(400*1024, 64)
	buf := make([]byte, EncodedSize(in))
	n, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)
	assert.Equal(t, len(buf), n)

	// 1-level pointer sub-mask (nil ptr auto-allocated) + early exit skips 400KB+ payload.
	mask1 := NewFieldMask(nil, WithSubMask(1, NewFieldMask([]uint16{1, 2})))
	var out1 projEnvelope
	consumed, err := DecodeProjected(buf, &out1, mask1)
	assert.Nil(t, err)
	assert.True(t, consumed < 128, "expected early exit inside Base before Junk/Payload")
	assert.True(t, out1.Base != nil)
	assert.Equal(t, "log-2026-0001", out1.Base.LogID)
	assert.Equal(t, "gateway.ingress", out1.Base.Caller)
	assert.Nil(t, out1.Base.Extra)
	assert.Nil(t, out1.Base.Leaf)
	assert.Nil(t, out1.Payload)

	// 1-level value sub-mask (InlineSub is non-pointer projSub) + TailID forces scan through InlineSub.
	maskVal := NewFieldMask([]uint16{255}, WithSubMask(2, NewFieldMask([]uint16{1})))
	var outVal projEnvelope
	_, err = DecodeProjected(buf, &outVal, maskVal)
	assert.Nil(t, err)
	assert.Equal(t, int32(201), outVal.InlineSub.Code)
	assert.Equal(t, "", outVal.InlineSub.Msg)
	assert.Equal(t, int64(777888999), outVal.TailID)
	assert.Nil(t, outVal.Base)

	// 2-level / 3-level nested sub-mask: Envelope -> Base -> Leaf (extract only Leaf.Key & Leaf.Score).
	mask3 := NewFieldMask(nil,
		WithSubMask(1, NewFieldMask(nil,
			WithSubMask(4, NewFieldMask([]uint16{1, 2})),
		)),
	)
	var out3 projEnvelope
	consumed, err = DecodeProjected(buf, &out3, mask3)
	assert.Nil(t, err)
	assert.True(t, consumed < len(buf)/2, "expected early exit before Leaf.BigBlob, Base.Junk, and Payload")
	assert.True(t, out3.Base != nil && out3.Base.Leaf != nil)
	assert.Equal(t, "leaf-hot-key", out3.Base.Leaf.Key)
	assert.Equal(t, int64(123456789), out3.Base.Leaf.Score)
	assert.Nil(t, out3.Base.Leaf.BigBlob)

	// Zero-alloc verification when nested pointers are pre-allocated.
	// Under -gcflags=all=-d=checkptr=2, checkptr instrumentation forces &val in
	// DecodeProjected onto the heap (1 alloc). Measure a scalar baseline so normal
	// builds strictly assert 0 allocs and checkptr builds assert 0 extra allocs.
	baseMask := NewFieldMask([]uint16{255})
	var baseOut projEnvelope
	_, err = DecodeProjected(buf, &baseOut, baseMask)
	assert.Nil(t, err)
	baseAllocs := testing.AllocsPerRun(100, func() {
		if _, err := DecodeProjected(buf, &baseOut, baseMask); err != nil {
			t.Fatal(err)
		}
	})

	prealloc := projEnvelope{
		Base: &projBase{
			Leaf: &projLeaf{},
		},
	}
	// Warm up plan cache first.
	_, err = DecodeProjected(buf, &prealloc, mask3)
	assert.Nil(t, err)
	allocs := testing.AllocsPerRun(100, func() {
		prealloc.Base.Leaf.Key = ""
		prealloc.Base.Leaf.Score = 0
		if _, err := DecodeProjected(buf, &prealloc, mask3); err != nil {
			t.Fatal(err)
		}
	})
	assert.True(t, allocs <= baseAllocs, "expected <= %v allocs, got %v", baseAllocs, allocs)
	assert.Equal(t, "leaf-hot-key", prealloc.Base.Leaf.Key)
	assert.Equal(t, int64(123456789), prealloc.Base.Leaf.Score)

	// Value sub-mask is also 0 allocs/op.
	var valOnly projEnvelope
	maskValOnly := NewFieldMask(nil, WithSubMask(2, NewFieldMask([]uint16{1, 2})))
	_, err = DecodeProjected(buf, &valOnly, maskValOnly)
	assert.Nil(t, err)
	allocs = testing.AllocsPerRun(100, func() {
		valOnly.InlineSub = projSub{}
		if _, err := DecodeProjected(buf, &valOnly, maskValOnly); err != nil {
			t.Fatal(err)
		}
	})
	assert.True(t, allocs <= baseAllocs, "expected <= %v allocs, got %v", baseAllocs, allocs)
	assert.Equal(t, int32(201), valOnly.InlineSub.Code)
	assert.Equal(t, "created", valOnly.InlineSub.Msg)
}

func TestDecodeProjected_SubMaskAndMapKeys(t *testing.T) {
	in := makeProjEnvelope(256*1024, 100)
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)

	// Extract req.Base.Extra["trace_id"] and ["tenant"] (with duplicate key passed to WithMapKeys).
	mask := NewFieldMask(nil,
		WithSubMask(1, NewFieldMask([]uint16{1},
			WithMapKeys(3, "trace_id", "tenant", "trace_id"),
		)),
	)

	// Nil Base & nil Extra: auto-allocates Base and Extra with only matched keys.
	var out projEnvelope
	consumed, err := DecodeProjected(buf, &out, mask)
	assert.Nil(t, err)
	assert.True(t, consumed < len(buf)/2, "expected early exit before Base.Junk and Payload")
	assert.True(t, out.Base != nil && out.Base.Extra != nil)
	assert.Equal(t, "log-2026-0001", out.Base.LogID)
	assert.Equal(t, 2, len(out.Base.Extra))
	assert.Equal(t, "trace-9988776655443322", out.Base.Extra["trace_id"])
	assert.Equal(t, "cloudwego-prod", out.Base.Extra["tenant"])

	// Pre-allocated Base and Extra: 0 allocs/op (0 extra allocs under checkptr=2)!
	baseMask := NewFieldMask([]uint16{255})
	var baseOut projEnvelope
	_, err = DecodeProjected(buf, &baseOut, baseMask)
	assert.Nil(t, err)
	baseAllocs := testing.AllocsPerRun(100, func() {
		if _, err := DecodeProjected(buf, &baseOut, baseMask); err != nil {
			t.Fatal(err)
		}
	})
	prealloc := projEnvelope{
		Base: &projBase{
			Extra: make(map[string]string, 4),
		},
	}
	_, err = DecodeProjected(buf, &prealloc, mask)
	assert.Nil(t, err)
	allocs := testing.AllocsPerRun(100, func() {
		prealloc.Base.LogID = ""
		delete(prealloc.Base.Extra, "trace_id")
		delete(prealloc.Base.Extra, "tenant")
		if _, err := DecodeProjected(buf, &prealloc, mask); err != nil {
			t.Fatal(err)
		}
	})
	assert.True(t, allocs <= baseAllocs, "expected <= %v allocs, got %v", baseAllocs, allocs)
	assert.Equal(t, "trace-9988776655443322", prealloc.Base.Extra["trace_id"])
	assert.Equal(t, "cloudwego-prod", prealloc.Base.Extra["tenant"])

	// Missing key: Extra remains nil (no unnecessary map allocation).
	maskMissing := NewFieldMask(nil,
		WithSubMask(1, NewFieldMask(nil, WithMapKeys(3, "nonexistent_key"))),
	)
	var outMissing projEnvelope
	_, err = DecodeProjected(buf, &outMissing, maskMissing)
	assert.Nil(t, err)
	assert.True(t, outMissing.Base != nil)
	assert.Nil(t, outMissing.Base.Extra)

	// Empty key list: skips map without allocating.
	maskEmptyKeys := NewFieldMask([]uint16{255},
		WithSubMask(1, NewFieldMask(nil, WithMapKeys(3))),
	)
	var outEmpty projEnvelope
	_, err = DecodeProjected(buf, &outEmpty, maskEmptyKeys)
	assert.Nil(t, err)
	assert.True(t, outEmpty.Base != nil)
	assert.Nil(t, outEmpty.Base.Extra)
	assert.Equal(t, int64(777888999), outEmpty.TailID)

	// Non-map[string]string field (IntMap is map[int32]string): skipped safely.
	maskWrongMap := NewFieldMask([]uint16{255}, WithMapKeys(3, "1"))
	var outWrong projEnvelope
	_, err = DecodeProjected(buf, &outWrong, maskWrongMap)
	assert.Nil(t, err)
	assert.Nil(t, outWrong.IntMap)
	assert.Equal(t, int64(777888999), outWrong.TailID)
}

func TestDecodeProjected_FullFrameScan_DuplicateFieldsAndMapKeys(t *testing.T) {
	// Full frame scan wire length parity with DecodeObject.
	in := makeProjEnvelope(4096, 32)
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)

	var full projEnvelope
	fullConsumed, err := DecodeObject(buf, &full)
	assert.Nil(t, err)

	maskFull := NewFieldMask([]uint16{255},
		WithFullFrameScan(),
		WithSubMask(1, NewFieldMask([]uint16{1},
			WithMapKeys(3, "trace_id"),
		)),
	)
	var proj projEnvelope
	projConsumed, err := DecodeProjected(buf, &proj, maskFull)
	assert.Nil(t, err)
	assert.Equal(t, fullConsumed, projConsumed)
	assert.Equal(t, "log-2026-0001", proj.Base.LogID)
	assert.Equal(t, "trace-9988776655443322", proj.Base.Extra["trace_id"])
	assert.Equal(t, int64(777888999), proj.TailID)

	// Craft wire buffer with duplicate field IDs inside nested struct AND duplicate map keys.
	var wire []byte
	appendStr := func(s string) {
		var tmp [4]byte
		binary.BigEndian.PutUint32(tmp[:], uint32(len(s)))
		wire = append(wire, tmp[:]...)
		wire = append(wire, s...)
	}
	// Field 1: Base (T_struct)
	wire = append(wire, byte(defs.T_struct), 0, 1)
	// Base.LogID (field 1) = "first"
	wire = append(wire, byte(defs.T_string), 0, 1)
	appendStr("first")
	// Base.Extra (field 3): map<string:string> with 3 entries, duplicate "trace_id"
	wire = append(wire, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 3)
	appendStr("trace_id")
	appendStr("v1")
	appendStr("other")
	appendStr("ignored")
	appendStr("trace_id")
	appendStr("v2-last")
	// Base.LogID (field 1) again = "second-last"
	wire = append(wire, byte(defs.T_string), 0, 1)
	appendStr("second-last")
	// STOP Base
	wire = append(wire, 0)
	// Field 255: TailID = 100
	wire = append(wire, byte(defs.T_i64), 0, 255, 0, 0, 0, 0, 0, 0, 0, 100)
	// Field 255: TailID = 200
	wire = append(wire, byte(defs.T_i64), 0, 255, 0, 0, 0, 0, 0, 0, 0, 200)
	// STOP Envelope
	wire = append(wire, 0)

	var outDup projEnvelope
	n, err := DecodeProjected(wire, &outDup, maskFull)
	assert.Nil(t, err)
	assert.Equal(t, len(wire), n)
	assert.Equal(t, "second-last", outDup.Base.LogID)
	assert.Equal(t, "v2-last", outDup.Base.Extra["trace_id"])
	assert.Equal(t, 1, len(outDup.Base.Extra))
	assert.Equal(t, int64(200), outDup.TailID)
	// Duplicate map field in the same frame under WithFullFrameScan():
	// first occurrence has {"selected":"first"}, second has {"other":"last"}.
	// Last-write-wins requires the whole map field to be replaced so "selected" is absent.
	var dupMapFieldWire []byte
	// Field 1 (map<string,string>): {"selected":"first"}
	dupMapFieldWire = append(dupMapFieldWire, byte(defs.T_map), 0, 1, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1)
	dupMapFieldWire = append(dupMapFieldWire, 0, 0, 0, 8)
	dupMapFieldWire = append(dupMapFieldWire, "selected"...)
	dupMapFieldWire = append(dupMapFieldWire, 0, 0, 0, 5)
	dupMapFieldWire = append(dupMapFieldWire, "first"...)
	// Field 1 repeated (map<string,string>): {"other":"last"}
	dupMapFieldWire = append(dupMapFieldWire, byte(defs.T_map), 0, 1, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1)
	dupMapFieldWire = append(dupMapFieldWire, 0, 0, 0, 5)
	dupMapFieldWire = append(dupMapFieldWire, "other"...)
	dupMapFieldWire = append(dupMapFieldWire, 0, 0, 0, 4)
	dupMapFieldWire = append(dupMapFieldWire, "last"...)
	dupMapFieldWire = append(dupMapFieldWire, 0) // STOP

	type dupMapFieldStruct struct {
		Extra map[string]string `thrift:"extra,1" frugal:"1,default,map<string:string>"`
	}
	var fullDupMap dupMapFieldStruct
	fullMapConsumed, err := DecodeObject(dupMapFieldWire, &fullDupMap)
	assert.Nil(t, err)
	_, fullHasSelected := fullDupMap.Extra["selected"]
	assert.True(t, !fullHasSelected)
	assert.Equal(t, "last", fullDupMap.Extra["other"])

	dupMapMask := NewFieldMask(nil, WithMapKeys(1, "selected"), WithFullFrameScan())
	var projDupMap dupMapFieldStruct
	projMapConsumed, err := DecodeProjected(dupMapFieldWire, &projDupMap, dupMapMask)
	assert.Nil(t, err)
	assert.Equal(t, fullMapConsumed, projMapConsumed)
	_, projHasSelected := projDupMap.Extra["selected"]
	assert.True(t, !projHasSelected, "second map field occurrence must overwrite prior selected key")
	assert.Equal(t, 0, len(projDupMap.Extra))
}

func TestDecodeProjected_NestedAndMapCopyMode(t *testing.T) {
	in := makeProjEnvelope(1024, 16)
	buf := make([]byte, EncodedSize(in))
	_, err := EncodeObject(buf, nil, in)
	assert.Nil(t, err)

	// Parent WithMaskCopy() propagates into nested sub-mask and map keys.
	mask := NewFieldMask(nil,
		WithMaskCopy(),
		WithSubMask(1, NewFieldMask([]uint16{1},
			WithMapKeys(3, "trace_id", "tenant"),
			WithSubMask(4, NewFieldMask([]uint16{1})),
		)),
	)
	var out projEnvelope
	_, err = DecodeProjected(buf, &out, mask)
	assert.Nil(t, err)

	// Mutate entire input buffer.
	for i := range buf {
		buf[i] = 'Z'
	}
	assert.Equal(t, "log-2026-0001", out.Base.LogID)
	assert.Equal(t, "trace-9988776655443322", out.Base.Extra["trace_id"])
	assert.Equal(t, "cloudwego-prod", out.Base.Extra["tenant"])
	assert.Equal(t, "leaf-hot-key", out.Base.Leaf.Key)
}

func TestDecodeProjected_MalformedNestedAndMapWire(t *testing.T) {
	mask := NewFieldMask(nil,
		WithFullFrameScan(),
		WithSubMask(1, NewFieldMask([]uint16{1},
			WithMapKeys(3, "trace_id"),
		)),
	)

	cases := []struct {
		name string
		wire []byte
	}{
		{
			name: "truncated_nested_struct_no_stop",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_string), 0, 1, 0, 0, 0, 2, 'o', 'k'},
		},
		{
			name: "truncated_map_header",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0},
		},
		{
			name: "negative_map_count",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0xff, 0xff, 0xff, 0xff},
		},
		{
			name: "huge_forged_map_count_no_oom",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0x7f, 0xff, 0xff, 0xff, 0, 0},
		},
		{
			name: "negative_map_key_len",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1, 0xff, 0xff, 0xff, 0xfe},
		},
		{
			name: "truncated_map_key",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1, 0, 0, 0, 10, 'a', 'b'},
		},
		{
			name: "negative_map_val_len",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1, 0, 0, 0, 1, 'k', 0xff, 0xff, 0xff, 0xff},
		},
		{
			name: "truncated_map_val",
			wire: []byte{byte(defs.T_struct), 0, 1, byte(defs.T_map), 0, 3, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 1, 0, 0, 0, 8, 't', 'r', 'a', 'c', 'e', '_', 'i', 'd', 0, 0, 0, 10, 'v'},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out projEnvelope
			_, err := DecodeProjected(tc.wire, &out, mask)
			assert.True(t, err != nil, "expected error for %s", tc.name)
		})
	}

	// Wrong wire key/val types in map<i32:i32> when Go field is map[string]string: skipped safely.
	wrongWire := []byte{
		byte(defs.T_struct), 0, 1,
		byte(defs.T_map), 0, 3, byte(defs.T_i32), byte(defs.T_i32), 0, 0, 0, 1, 0, 0, 0, 7, 0, 0, 0, 9,
		0, // STOP Base
		0, // STOP Envelope
	}
	var outWrong projEnvelope
	n, err := DecodeProjected(wrongWire, &outWrong, mask)
	assert.Nil(t, err)
	assert.Equal(t, len(wrongWire), n)
	assert.Nil(t, outWrong.Base.Extra)

	// Depth limit enforcement on recursive struct.
	type projRecNode struct {
		Next *projRecNode `frugal:"1,optional,projRecNode"`
	}
	recMask := NewFieldMask(nil)
	recMask.addFieldID(1)
	recMask.subMasks = map[uint16]*FieldMask{1: recMask}
	recMask.hasNested = true

	deepWire := make([]byte, 0, (projMaxDepth+5)*4)
	for i := 0; i < projMaxDepth+2; i++ {
		deepWire = append(deepWire, byte(defs.T_struct), 0, 1)
	}
	for i := 0; i < projMaxDepth+2; i++ {
		deepWire = append(deepWire, 0)
	}
	var recOut projRecNode
	_, err = DecodeProjected(deepWire, &recOut, recMask)
	assert.Equal(t, errProjDepthLimit, err)
}

func BenchmarkDecodeProjected_NestedSubMask(b *testing.B) {
	in := makeProjEnvelope(400*1024, 64)
	buf := make([]byte, EncodedSize(in))
	if _, err := EncodeObject(buf, nil, in); err != nil {
		b.Fatal(err)
	}
	mask := NewFieldMask(nil,
		WithSubMask(1, NewFieldMask([]uint16{1, 2})),
	)
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	out := projEnvelope{Base: &projBase{}}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out.Base.LogID = ""
		out.Base.Caller = ""
		if _, err := DecodeProjected(buf, &out, mask); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeObject_NestedFull(b *testing.B) {
	in := makeProjEnvelope(400*1024, 64)
	buf := make([]byte, EncodedSize(in))
	if _, err := EncodeObject(buf, nil, in); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	var out projEnvelope
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out = projEnvelope{}
		if _, err := DecodeObject(buf, &out); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeProjected_MapKeys(b *testing.B) {
	in := makeProjEnvelope(400*1024, 128)
	buf := make([]byte, EncodedSize(in))
	if _, err := EncodeObject(buf, nil, in); err != nil {
		b.Fatal(err)
	}
	mask := NewFieldMask(nil,
		WithSubMask(1, NewFieldMask(nil,
			WithMapKeys(3, "trace_id", "tenant"),
		)),
	)
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	out := projEnvelope{
		Base: &projBase{
			Extra: make(map[string]string, 4),
		},
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := DecodeProjected(buf, &out, mask); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeObject_MapFull(b *testing.B) {
	in := makeProjEnvelope(400*1024, 128)
	buf := make([]byte, EncodedSize(in))
	if _, err := EncodeObject(buf, nil, in); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	var out projEnvelope
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out = projEnvelope{}
		if _, err := DecodeObject(buf, &out); err != nil {
			b.Fatal(err)
		}
	}
}
