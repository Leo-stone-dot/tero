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
	"testing"

	"github.com/apache/thrift/lib/go/thrift"
	"github.com/cloudwego/frugal"
	"github.com/stretchr/testify/require"
)

type ContractItem struct {
	ID int64 `frugal:"1,required,i64"`
}
type contractLists struct {
	Data map[int32][]*ContractItem `frugal:"1,default,map<i32:list<ContractItem>>"`
}

func TestMapListContract(t *testing.T) {
	v := &contractLists{map[int32][]*ContractItem{9: {{ID: 10}, {ID: -11}}}}
	mem := thrift.NewTMemoryBuffer()
	p := thrift.NewTBinaryProtocolTransport(mem)
	must := func(e error) { t.Helper(); require.NoError(t, e) }
	must(p.WriteStructBegin("contractLists"))
	must(p.WriteFieldBegin("Data", thrift.MAP, 1))
	must(p.WriteMapBegin(thrift.I32, thrift.LIST, 1))
	must(p.WriteI32(9))
	must(p.WriteListBegin(thrift.STRUCT, 2))
	for _, item := range v.Data[9] {
		must(p.WriteStructBegin("ContractItem"))
		must(p.WriteFieldBegin("ID", thrift.I64, 1))
		must(p.WriteI64(item.ID))
		must(p.WriteFieldEnd())
		must(p.WriteFieldStop())
		must(p.WriteStructEnd())
	}
	must(p.WriteListEnd())
	must(p.WriteMapEnd())
	must(p.WriteFieldEnd())
	must(p.WriteFieldStop())
	must(p.WriteStructEnd())
	wire := mem.Bytes()
	written, err := frugal.AppendObject(nil, v)
	require.NoError(t, err)
	require.Equal(t, wire, written)
	out := new(contractLists)
	n, err := frugal.DecodeObject(wire, out)
	require.NoError(t, err)
	require.Equal(t, len(wire), n)
	require.Equal(t, v, out)
	for i := range wire {
		_, err = frugal.DecodeObject(wire[:i], new(contractLists))
		require.Error(t, err, "cut %d", i)
	}
}
