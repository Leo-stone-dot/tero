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
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
)

// WireMapStrStr is a zero-allocation, wire-backed view of a standard Thrift Binary
// map<string, string>. Its backing bytes are 100% standard Thrift Binary wire format:
//   [T_string(11)][T_string(11)][count:4B BE][kLen:4B BE][kBytes][vLen:4B BE][vBytes]...
//
// Benefits over eager Go map[string]string:
//   - Decode: O(N) single-pass validation with 0 heap allocations, 0 hashes, 0 SwissMap groups.
//   - Encode: O(1) EncodedSize and single memcpy at memory bandwidth (0 chacha8rand / mapiter).
//   - Lookup: O(N) L1-cached linear scan (faster than hash table for small RPC maps <= 16 entries).
//   - Full compatibility: wire bytes are 100% standard Thrift Binary Protocol; ToMap() materializes
//     a standard Go map[string]string on demand.
type WireMapStrStr struct {
	raw []byte
}

// ParseWireMapStrStr validates a Thrift Binary map<string, string> starting at buf[pos:]
// and returns a zero-copy WireMapStrStr view along with the next byte offset.
func ParseWireMapStrStr(buf []byte, pos int) (WireMapStrStr, int, error) {
	start := pos
	bufLen := len(buf)
	if pos+6 > bufLen {
		return WireMapStrStr{}, pos, fmt.Errorf("frugal: unexpected EOF reading map header")
	}
	if defs.Tag(buf[pos]) != defs.T_string || defs.Tag(buf[pos+1]) != defs.T_string {
		return WireMapStrStr{}, pos, fmt.Errorf("frugal: map type mismatch, expected string:string")
	}
	cnt := int(int32(binary.BigEndian.Uint32(buf[pos+2:])))
	pos += 6
	if cnt < 0 || cnt > (bufLen-pos)/8 {
		return WireMapStrStr{}, pos, fmt.Errorf("frugal: invalid map count %d", cnt)
	}
	for i := 0; i < cnt; i++ {
		if pos+4 > bufLen {
			return WireMapStrStr{}, pos, fmt.Errorf("frugal: unexpected EOF reading map key len")
		}
		kl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if kl < 0 || pos+kl+4 > bufLen {
			return WireMapStrStr{}, pos, fmt.Errorf("frugal: invalid map key len %d", kl)
		}
		pos += kl
		vl := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if vl < 0 || pos+vl > bufLen {
			return WireMapStrStr{}, pos, fmt.Errorf("frugal: invalid map val len %d", vl)
		}
		pos += vl
	}
	return WireMapStrStr{raw: buf[start:pos:pos]}, pos, nil
}

// NewWireMapStrStrFromMap encodes a Go map[string]string into standard Thrift Binary
// wire format backed by a single contiguous slice (appending to dst).
func NewWireMapStrStrFromMap(dst []byte, m map[string]string) WireMapStrStr {
	base := len(dst)
	sz := 6
	for k, v := range m {
		sz += 8 + len(k) + len(v)
	}
	if cap(dst)-base < sz {
		next := make([]byte, base, base+sz)
		copy(next, dst)
		dst = next
	}
	dst = dst[:base+sz]
	dst[base] = byte(defs.T_string)
	dst[base+1] = byte(defs.T_string)
	binary.BigEndian.PutUint32(dst[base+2:], uint32(len(m)))
	p := base + 6
	for k, v := range m {
		binary.BigEndian.PutUint32(dst[p:], uint32(len(k)))
		p += 4
		p += copy(dst[p:], k)
		binary.BigEndian.PutUint32(dst[p:], uint32(len(v)))
		p += 4
		p += copy(dst[p:], v)
	}
	return WireMapStrStr{raw: dst[base : base+sz : base+sz]}
}

// Len returns the number of entries in O(1).
func (m WireMapStrStr) Len() int {
	if len(m.raw) < 6 {
		return 0
	}
	return int(int32(binary.BigEndian.Uint32(m.raw[2:6])))
}

// WireBytes returns the exact standard Thrift Binary wire bytes of this map.
func (m WireMapStrStr) WireBytes() []byte {
	return m.raw
}

// AppendWire appends this map's standard Thrift Binary wire bytes to dst in a single memcpy.
func (m WireMapStrStr) AppendWire(dst []byte) []byte {
	if len(m.raw) == 0 {
		return append(dst, byte(defs.T_string), byte(defs.T_string), 0, 0, 0, 0)
	}
	return append(dst, m.raw...)
}

// Get returns the value for key (honoring Thrift last-write-wins for duplicate keys)
// with zero allocations. Returned string references m's backing buffer.
func (m WireMapStrStr) Get(key string) (string, bool) {
	raw := m.raw
	if len(raw) < 6 {
		return "", false
	}
	cnt := int(int32(binary.BigEndian.Uint32(raw[2:6])))
	p := 6
	klen := len(key)
	var foundVal string
	found := false
	for i := 0; i < cnt; i++ {
		kl := int(int32(binary.BigEndian.Uint32(raw[p:])))
		p += 4
		kStart := p
		p += kl
		vl := int(int32(binary.BigEndian.Uint32(raw[p:])))
		p += 4
		if kl == klen {
			if kl == 0 || unsafe.String(&raw[kStart], kl) == key {
				if vl == 0 {
					foundVal = ""
				} else {
					foundVal = unsafe.String(&raw[p], vl)
				}
				found = true
			}
		}
		p += vl
	}
	return foundVal, found
}

// ForEach iterates all key-value pairs in wire order with zero allocations and zero chacha8rand.
func (m WireMapStrStr) ForEach(fn func(k, v string) bool) {
	raw := m.raw
	if len(raw) < 6 {
		return
	}
	cnt := int(int32(binary.BigEndian.Uint32(raw[2:6])))
	p := 6
	for i := 0; i < cnt; i++ {
		kl := int(int32(binary.BigEndian.Uint32(raw[p:])))
		p += 4
		var k string
		if kl > 0 {
			k = unsafe.String(&raw[p], kl)
		}
		p += kl
		vl := int(int32(binary.BigEndian.Uint32(raw[p:])))
		p += 4
		var v string
		if vl > 0 {
			v = unsafe.String(&raw[p], vl)
		}
		p += vl
		if !fn(k, v) {
			return
		}
	}
}

// ToMap materializes a standard mutable Go map[string]string (with independent string copies).
func (m WireMapStrStr) ToMap() map[string]string {
	cnt := m.Len()
	out := make(map[string]string, cnt)
	m.ForEach(func(k, v string) bool {
		out[string([]byte(k))] = string([]byte(v))
		return true
	})
	return out
}
