/*
 * Copyright 2022 CloudWeGo Authors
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
	"errors"
	"fmt"
	stdreflect "reflect"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/reflect"
	"github.com/cloudwego/gopkg/protocol/thrift"
)

// EncodedSize measures the encoded size of val.
func EncodedSize(val interface{}) int {
	if isNoJIT() {
		return reflect.EncodedSize(val)
	}
	return jitEncodedSize(val)
}

// EncodeObject serializes val into buf with Thrift Binary Protocol, with optional Zero-Copy thrift.NocopyWriter.
// buf must be large enough to contain the entire serialization result.
func EncodeObject(buf []byte, w thrift.NocopyWriter, val interface{}) (int, error) {
	if isNoJIT() {
		ret, err := reflect.Append(buf[:0], val)
		if len(ret) > len(buf) {
			return 0, fmt.Errorf("index out of range [%d] with length %d.\n"+ //nolint:staticcheck // ST1005: newlines
				"Please make sure the input will not be changed after calling EncodedSize or during EncodeObject(concurrency issues).",
				len(ret), len(buf))
		}
		return len(ret), err
	}
	return jitEncodeObject(buf, w, val)
}

// AppendObject appends the Thrift Binary Protocol serialization of val to dst
// and returns the extended slice, preserving dst[:len(dst)].
func AppendObject(dst []byte, val interface{}) ([]byte, error) {
	if isNoJIT() {
		if val == nil {
			return dst, errors.New("frugal: cannot encode nil interface")
		}
		if rv := stdreflect.ValueOf(val); rv.Kind() == stdreflect.Pointer && rv.IsNil() {
			return dst, nil
		}
		base := len(dst)
		ret, err := reflect.Append(dst, val)
		if err != nil {
			return dst[:base], err
		}
		return ret, nil
	}
	return jitAppendObject(dst, val)
}

// DecodeObject deserializes buf into val with Thrift Binary Protocol.
// Decoding a present optional *string field without "nocopy" sets the field
// and preserves the previous pointee's value.
// Strings and binary slices decoded from fields tagged with "nocopy" reference buf directly.
// Do not modify or reuse buf while those values are in use.
func DecodeObject(buf []byte, val interface{}) (int, error) {
	if isNoJIT() {
		return reflect.Decode(buf, val)
	}
	return jitDecodeObject(buf, val)
}

// ReusableDecoder is a stateful Thrift Binary Protocol decoder that reuses its
// internal byte arena (backing decoded strings and []byte slices), maps, slices,
// and nested pointer structs across DecodeObject calls while guaranteeing that
// every field absent from buf is reset to its exact zero/default value.
//
// Decoded strings and []byte slices remain valid until the next DecodeObject or
// Reset call on the same ReusableDecoder. Strings and binary slices decoded from
// fields tagged with "nocopy" reference buf directly. ReusableDecoder is not safe
// for concurrent use by multiple goroutines; use one per goroutine or a sync.Pool.
type ReusableDecoder struct {
	jit *jitReusableDecoder
}

// NewReusableDecoder returns a new ReusableDecoder.
func NewReusableDecoder() *ReusableDecoder {
	if isNoJIT() {
		return &ReusableDecoder{}
	}
	return &ReusableDecoder{jit: newJITReusableDecoder()}
}

// DecodeObject deserializes buf into val with Thrift Binary Protocol, reusing
// containers already owned by val and the decoder's internal byte arena while
// guaranteeing that every field absent from buf is reset to its exact zero/default value.
func (d *ReusableDecoder) DecodeObject(buf []byte, val interface{}) (int, error) {
	if isNoJIT() {
		if val != nil {
			if rv := stdreflect.ValueOf(val); rv.Kind() == stdreflect.Pointer && !rv.IsNil() {
				rv.Elem().SetZero()
				if initer, ok := val.(defs.DefaultInitializer); ok {
					initer.InitDefault()
				}
			}
		}
		return reflect.Decode(buf, val)
	}
	if d.jit == nil {
		d.jit = newJITReusableDecoder()
	}
	return d.jit.DecodeObject(buf, val)
}

// Reset releases the internal byte arena and stash buffers so GC can reclaim memory.
func (d *ReusableDecoder) Reset() {
	if d.jit != nil {
		d.jit.Reset()
	}
}
