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

func BenchmarkAllSize_Append_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			v := s.val
			buf := make([]byte, 0, len(s.bytes))
			var err error
			buf, err = frugal.AppendObject(buf[:0], v)
			require.NoError(b, err)
			require.Equal(b, len(s.bytes), len(buf))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				buf, _ = frugal.AppendObject(buf[:0], v)
			}
		})
	}
}

func BenchmarkAllSize_TwoPass_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			v := s.val
			buf := make([]byte, frugal.EncodedSize(v))
			n, err := frugal.EncodeObject(buf, nil, v)
			require.NoError(b, err)
			require.Equal(b, len(s.bytes), n)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				sz := frugal.EncodedSize(v)
				if cap(buf) < sz {
					buf = make([]byte, sz)
				}
				_, _ = frugal.EncodeObject(buf[:sz], nil, v)
			}
		})
	}
}

func BenchmarkAllSize_AppendFresh_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			v := s.val
			out, err := frugal.AppendObject(nil, v)
			require.NoError(b, err)
			require.Equal(b, len(s.bytes), len(out))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, _ = frugal.AppendObject(nil, v)
			}
		})
	}
}

func BenchmarkAllSize_TwoPassFresh_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			v := s.val
			sz := frugal.EncodedSize(v)
			buf := make([]byte, sz)
			n, err := frugal.EncodeObject(buf, nil, v)
			require.NoError(b, err)
			require.Equal(b, len(s.bytes), n)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				sz := frugal.EncodedSize(v)
				buf := make([]byte, sz)
				_, _ = frugal.EncodeObject(buf, nil, v)
			}
		})
	}
}
