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

package mem

import (
	"sync"
	"sync/atomic"
)

var (
	// FnCount records total number of loaded JIT functions.
	FnCount uint32
	// LoadSize records total bytes of executable pages mapped.
	LoadSize uintptr

	mu      sync.Mutex
	regions [][]byte // retain references for process lifetime
)

func alignUp(n, align uintptr) uintptr {
	return (n + align - 1) &^ (align - 1)
}

// Load copies machine code into executable memory and returns its entry PC.
// It uses zero Go runtime internals (no moduledata, no funcdata, no linkname).
func Load(code []byte) (uintptr, error) {
	if len(code) == 0 {
		return 0, nil
	}
	pc, region, mapped, err := allocExec(code)
	if err != nil {
		return 0, err
	}
	mu.Lock()
	regions = append(regions, region)
	mu.Unlock()

	atomic.AddUint32(&FnCount, 1)
	atomic.AddUintptr(&LoadSize, mapped)
	return pc, nil
}
