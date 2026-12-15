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

package tests

import (
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/apache/thrift/lib/go/thrift"
	"github.com/cloudwego/frugal"
	"github.com/stretchr/testify/require"
)

type contractStrings struct {
	Values []string          `frugal:"1,default,list<string>"`
	Attrs  map[string]string `frugal:"2,default,map<string:string>"`
	Tail   string            `frugal:"3,default,string"`
}

func apacheStringsFrame(t *testing.T, v contractStrings) []byte {
	t.Helper()
	mem := thrift.NewTMemoryBuffer()
	p := thrift.NewTBinaryProtocolTransport(mem)
	must := func(err error) { t.Helper(); require.NoError(t, err) }
	must(p.WriteStructBegin("contractStrings"))
	must(p.WriteFieldBegin("Values", thrift.LIST, 1))
	must(p.WriteListBegin(thrift.STRING, len(v.Values)))
	for _, value := range v.Values {
		must(p.WriteString(value))
	}
	must(p.WriteListEnd())
	must(p.WriteFieldEnd())
	must(p.WriteFieldBegin("Attrs", thrift.MAP, 2))
	must(p.WriteMapBegin(thrift.STRING, thrift.STRING, len(v.Attrs)))
	for k, value := range v.Attrs {
		must(p.WriteString(k))
		must(p.WriteString(value))
	}
	must(p.WriteMapEnd())
	must(p.WriteFieldEnd())
	must(p.WriteFieldBegin("Tail", thrift.STRING, 3))
	must(p.WriteString(v.Tail))
	must(p.WriteFieldEnd())
	must(p.WriteFieldStop())
	must(p.WriteStructEnd())
	return mem.Bytes()
}

func TestAPIContract_StringContainerOwnership(t *testing.T) {
	d := frugal.NewReusableDecoder()
	var reused contractStrings
	for _, n := range []int{0, 1, 32, 512, 513} {
		for _, width := range []int{0, 1, 21, 2049} {
			for _, change := range []int{-1, 0, n - 1} {
				v := contractStrings{Values: make([]string, n), Attrs: map[string]string{"a": "b", "c": "d"}, Tail: "end"}
				for i := range v.Values {
					size := width
					if i == change {
						size += 3
					}
					v.Values[i] = strings.Repeat(string(rune('a'+i%26)), size)
				}
				wire := apacheStringsFrame(t, v)
				var plain contractStrings
				k, err := frugal.DecodeObject(wire, &plain)
				require.NoError(t, err)
				require.Equal(t, len(wire), k)
				k, err = d.DecodeObject(wire, &reused)
				require.NoError(t, err)
				require.Equal(t, len(wire), k)
				for i := range wire {
					wire[i] = 0xff
				}
				require.Equal(t, v, plain)
				require.Equal(t, v, reused)
				reused.Values = append(reused.Values, "new")
				reused.Attrs["a"] = "changed"
				for i := 0; i < 10; i++ {
					reused.Attrs[fmt.Sprint(i)] = "extra"
				}
				require.Equal(t, v, plain)
			}
		}
	}
}

func TestAPIContract_StringContainerRecovery(t *testing.T) {
	v := contractStrings{Values: make([]string, 32), Attrs: map[string]string{"key": "value", "other": "\x00tail"}, Tail: "end"}
	for i := range v.Values {
		v.Values[i] = "abc"
	}
	frame := apacheStringsFrame(t, v)
	d := frugal.NewReusableDecoder()
	var got contractStrings
	bad := func(buf []byte) {
		_, err := frugal.DecodeObject(buf, new(contractStrings))
		require.Error(t, err)
		_, err = d.DecodeObject(buf, &got)
		require.Error(t, err)
		n, err := d.DecodeObject(frame, &got)
		require.NoError(t, err)
		require.Equal(t, len(frame), n)
		require.Equal(t, v, got)
	}
	for end := range frame {
		bad(frame[:end:end])
	}
	// After the field and list headers, each element is 4+3 bytes.
	// The map starts with a 3-byte field header and a 6-byte map header.
	for _, off := range []int{8, 8 + 7, 8 + 31*7, 8 + 32*7 + 9} {
		for _, size := range []uint32{0x7fffffff, 0x80000000, 0xffffffff} {
			broken := append([]byte(nil), frame...)
			binary.BigEndian.PutUint32(broken[off:], size)
			bad(broken)
		}
	}
}

// Duplicate keys on the wire keep the last value. Both entries must still
// be consumed, and the map must support ordinary updates and deletion.
func TestAPIContract_DuplicateStringMapKeys(t *testing.T) {
	type record struct {
		Attrs map[string]string `frugal:"1,default,map<string:string>"`
	}
	wire := []byte{13, 0, 1, 11, 11, 0, 0, 0, 2,
		0, 0, 0, 1, 'k', 0, 0, 0, 1, '1',
		0, 0, 0, 1, 'k', 0, 0, 0, 1, '2', 0}
	var dst record
	n, err := frugal.DecodeObject(wire, &dst)
	require.NoError(t, err)
	require.Equal(t, len(wire), n)
	require.Equal(t, map[string]string{"k": "2"}, dst.Attrs)
	dst.Attrs["x"] = "3"
	delete(dst.Attrs, "k")
	require.Equal(t, map[string]string{"x": "3"}, dst.Attrs)
}
