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

package codec

import (
	"hash/maphash"
	"unsafe"
)

const (
	uniqueKindBool int64 = iota
	uniqueKindI8
	uniqueKindI16
	uniqueKindI32
	uniqueKindI64
	uniqueKindString
	uniqueKindBinary
)

var hashSeed = maphash.MakeSeed()

// checkUnique returns true if the slice contains duplicate elements (zero go:linkname).
func checkUnique(kind int64, ptr uintptr, n int64) bool {
	if n <= 1 {
		return false
	}
	base := unsafe.Pointer(ptr)
	switch kind {
	case uniqueKindBool:
		if n > 2 {
			return true
		}
		s := unsafe.Slice((*bool)(base), n)
		return s[0] == s[1]
	case uniqueKindI8:
		if n > 256 {
			return true
		}
		var bm [4]uint64
		s := unsafe.Slice((*uint8)(base), n)
		for _, v := range s {
			w := v >> 6
			bit := uint64(1) << (v & 63)
			if bm[w]&bit != 0 {
				return true
			}
			bm[w] |= bit
		}
		return false
	case uniqueKindI16:
		if n > 65536 {
			return true
		}
		if n <= 8 {
			s := unsafe.Slice((*uint16)(base), n)
			for i := 0; i < len(s); i++ {
				for j := i + 1; j < len(s); j++ {
					if s[i] == s[j] {
						return true
					}
				}
			}
			return false
		}
		var bm [1024]uint64
		s := unsafe.Slice((*uint16)(base), n)
		for _, v := range s {
			w := v >> 6
			bit := uint64(1) << (v & 63)
			if bm[w]&bit != 0 {
				return true
			}
			bm[w] |= bit
		}
		return false
	case uniqueKindI32:
		s := unsafe.Slice((*uint32)(base), n)
		if n <= 8 {
			for i := 0; i < len(s); i++ {
				for j := i + 1; j < len(s); j++ {
					if s[i] == s[j] {
						return true
					}
				}
			}
			return false
		}
		seen := make(map[uint32]struct{}, n)
		for _, v := range s {
			if _, dup := seen[v]; dup {
				return true
			}
			seen[v] = struct{}{}
		}
		return false
	case uniqueKindI64:
		s := unsafe.Slice((*uint64)(base), n)
		if n <= 8 {
			for i := 0; i < len(s); i++ {
				for j := i + 1; j < len(s); j++ {
					if s[i] == s[j] {
						return true
					}
				}
			}
			return false
		}
		seen := make(map[uint64]struct{}, n)
		for _, v := range s {
			if _, dup := seen[v]; dup {
				return true
			}
			seen[v] = struct{}{}
		}
		return false
	case uniqueKindString:
		s := unsafe.Slice((*string)(base), n)
		if n <= 6 {
			for i := 0; i < len(s); i++ {
				for j := i + 1; j < len(s); j++ {
					if s[i] == s[j] {
						return true
					}
				}
			}
			return false
		}
		seen := make(map[uint64][]int, n)
		for i, v := range s {
			h := maphash.String(hashSeed, v)
			for _, prev := range seen[h] {
				if s[prev] == v {
					return true
				}
			}
			seen[h] = append(seen[h], i)
		}
		return false
	case uniqueKindBinary:
		s := unsafe.Slice((*[]byte)(base), n)
		if n <= 6 {
			for i := 0; i < len(s); i++ {
				for j := i + 1; j < len(s); j++ {
					if string(s[i]) == string(s[j]) {
						return true
					}
				}
			}
			return false
		}
		seen := make(map[uint64][]int, n)
		for i, v := range s {
			h := maphash.Bytes(hashSeed, v)
			for _, prev := range seen[h] {
				if string(s[prev]) == string(v) {
					return true
				}
			}
			seen[h] = append(seen[h], i)
		}
		return false
	default:
		return false
	}
}
