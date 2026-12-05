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
	"reflect"
	"sync"
	"sync/atomic"
	"unsafe"
)

// eface mirrors Go's 2-word empty interface header (type ptr, data ptr).
type eface struct {
	typ  uintptr
	data unsafe.Pointer
}

// typeKey returns the canonical immutable type descriptor pointer for any value's dynamic type.
func efaceParts(v interface{}) (typ uintptr, data unsafe.Pointer) {
	e := (*eface)(unsafe.Pointer(&v))
	return e.typ, e.data
}

// rtypeKey returns the canonical immutable type descriptor pointer for a reflect.Type.
func rtypeKey(t reflect.Type) uintptr {
	e := (*eface)(unsafe.Pointer(&t))
	return uintptr(e.data)
}

type cacheEntry[T any] struct {
	key atomic.Uintptr
	val atomic.Pointer[T]
}

type cacheTable[T any] struct {
	mask uint32
	n    uint32
	ents []cacheEntry[T]
}

func newCacheTable[T any](cap int) *cacheTable[T] {
	return &cacheTable[T]{
		mask: uint32(cap - 1),
		ents: make([]cacheEntry[T], cap),
	}
}

func hashPtr(p uintptr) uint32 {
	x := uint64(p)
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	return uint32(x)
}

func (t *cacheTable[T]) get(k uintptr) (*T, bool) {
	idx := hashPtr(k) & t.mask
	for i := uint32(0); i <= t.mask; i++ {
		ek := t.ents[idx].key.Load()
		if ek == k {
			return t.ents[idx].val.Load(), true
		}
		if ek == 0 {
			return nil, false
		}
		idx = (idx + 1) & t.mask
	}
	return nil, false
}

func (t *cacheTable[T]) insert(k uintptr, v *T) {
	idx := hashPtr(k) & t.mask
	for {
		ek := t.ents[idx].key.Load()
		if ek == 0 || ek == k {
			t.ents[idx].val.Store(v)
			if ek == 0 {
				t.n++
				t.ents[idx].key.Store(k)
			}
			return
		}
		idx = (idx + 1) & t.mask
	}
}

func (t *cacheTable[T]) growAndAdd(k uintptr, v *T) *cacheTable[T] {
	nt := newCacheTable[T](len(t.ents) << 1)
	for i := range t.ents {
		if ek := t.ents[i].key.Load(); ek != 0 {
			nt.insert(ek, t.ents[i].val.Load())
		}
	}
	nt.insert(k, v)
	return nt
}

// typeCache is a lock-free open-addressing cache keyed by canonical Go type pointer.
type typeCache[T any] struct {
	mu  sync.Mutex
	ptr atomic.Pointer[cacheTable[T]]
}

func newTypeCache[T any]() *typeCache[T] {
	c := &typeCache[T]{}
	c.ptr.Store(newCacheTable[T](1024))
	return c
}

func (c *typeCache[T]) get(k uintptr) (*T, bool) {
	return c.ptr.Load().get(k)
}

func (c *typeCache[T]) getOrCompute(k uintptr, fn func() (*T, error)) (*T, error) {
	if v, ok := c.get(k); ok {
		return v, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	t := c.ptr.Load()
	if v, ok := t.get(k); ok {
		return v, nil
	}
	v, err := fn()
	if err != nil {
		return nil, err
	}
	if int(t.n+1)*2 > len(t.ents) {
		c.ptr.Store(t.growAndAdd(k, v))
	} else {
		t.insert(k, v)
	}
	return v, nil
}
