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

func BenchmarkAllSize_UnmarshalReuse_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			buf := s.bytes
			dec := frugal.NewReusableDecoder()
			v := newByEFace(s.val)
			for i := 0; i < 4; i++ {
				n, err := dec.DecodeObject(buf, v)
				require.NoError(b, err)
				require.Equal(b, len(buf), n)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, _ = dec.DecodeObject(buf, v)
			}
		})
	}
}

func BenchmarkAllSize_Parallel_UnmarshalReuse_Frugal_JIT(b *testing.B) {
	for _, s := range getSamples() {
		b.Run(s.name, func(b *testing.B) {
			b.SetBytes(int64(len(s.bytes)))
			buf := s.bytes
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				dec := frugal.NewReusableDecoder()
				v := newByEFace(s.val)
				for pb.Next() {
					_, _ = dec.DecodeObject(buf, v)
				}
			})
		})
	}
}
