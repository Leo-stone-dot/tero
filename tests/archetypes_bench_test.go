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

	"github.com/cloudwego/frugal"
	"github.com/stretchr/testify/require"
)

func BenchmarkArchetypes_EncodeObject(b *testing.B) {
	for _, tc := range allArchetypeCases() {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			sz := frugal.EncodedSize(tc.val)
			buf := make([]byte, sz)
			n, err := frugal.EncodeObject(buf, nil, tc.val)
			require.NoError(b, err)
			require.Equal(b, sz, n)
			b.SetBytes(int64(sz))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = frugal.EncodedSize(tc.val)
				_, _ = frugal.EncodeObject(buf, nil, tc.val)
			}
		})
	}
}

func BenchmarkArchetypes_AppendObject(b *testing.B) {
	for _, tc := range allArchetypeCases() {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			out, err := frugal.AppendObject(nil, tc.val)
			require.NoError(b, err)
			dst := make([]byte, 0, len(out)+64)
			b.SetBytes(int64(len(out)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				dst, _ = frugal.AppendObject(dst[:0], tc.val)
			}
		})
	}
}

func BenchmarkArchetypes_DecodeObject(b *testing.B) {
	for _, tc := range allArchetypeCases() {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			wire, err := frugal.AppendObject(nil, tc.val)
			require.NoError(b, err)
			dst := tc.newV()
			n, err := frugal.DecodeObject(wire, dst)
			require.NoError(b, err)
			require.Equal(b, len(wire), n)
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				v := tc.newV()
				_, _ = frugal.DecodeObject(wire, v)
			}
		})
	}
}

func BenchmarkArchetypes_DecodeReuse(b *testing.B) {
	for _, tc := range allArchetypeCases() {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			wire, err := frugal.AppendObject(nil, tc.val)
			require.NoError(b, err)
			dec := frugal.NewReusableDecoder()
			v := tc.newV()
			for i := 0; i < 4; i++ {
				n, err := dec.DecodeObject(wire, v)
				require.NoError(b, err)
				require.Equal(b, len(wire), n)
			}
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, _ = dec.DecodeObject(wire, v)
			}
		})
	}
}
