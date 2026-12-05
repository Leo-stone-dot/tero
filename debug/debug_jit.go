//go:build arm64 || amd64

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

package debug

import (
	"sync/atomic"

	"github.com/cloudwego/frugal/internal/jit/codec"
	"github.com/cloudwego/frugal/internal/jit/mem"
)

func getStats() Stats {
	return Stats{
		Memory: MemStats{
			Count: int(atomic.LoadUint32(&mem.FnCount)),
			Alloc: int(atomic.LoadUintptr(&mem.LoadSize)),
		},
		Encoder: CacheStats{
			Miss: int(atomic.LoadUint64(&codec.EncMissCount)),
			Size: int(atomic.LoadUint64(&codec.EncTypeCount)),
		},
		Decoder: CacheStats{
			Miss: int(atomic.LoadUint64(&codec.DecMissCount)),
			Size: int(atomic.LoadUint64(&codec.DecTypeCount)),
		},
	}
}
