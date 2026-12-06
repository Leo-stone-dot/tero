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
	"testing"

	"github.com/cloudwego/frugal/internal/assert"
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
