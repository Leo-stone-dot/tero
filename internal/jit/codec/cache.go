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

// efaceParts returns the canonical immutable type descriptor pointer and data pointer.
func efaceParts(v interface{}) (typ uintptr, data unsafe.Pointer) {
	e := (*eface)(unsafe.Pointer(&v))
	return e.typ, e.data
}

// rtypeKey returns the canonical immutable type descriptor pointer for a reflect.Type.
func rtypeKey(t reflect.Type) uintptr {
	e := (*eface)(unsafe.Pointer(&t))
	return uintptr(e.data)
}

// --- Non-generic encProgCache (100% inlinable fast path, zero generic dict) ---

type encCacheEntry struct {
	key uintptr
	val unsafe.Pointer
}

type encCacheTable struct {
	mask uint32
	n    uint32
	ents []encCacheEntry
}

func newEncCacheTable(cap int) *encCacheTable {
	return &encCacheTable{
		mask: uint32(cap - 1),
		ents: make([]encCacheEntry, cap),
	}
}

//go:noinline
func (t *encCacheTable) getSlow(k uintptr, idx uint32) (*encProg, bool) {
	if atomic.LoadUintptr(&t.ents[idx].key) == 0 {
		return nil, false
	}
	for i := uint32(1); i <= t.mask; i++ {
		idx = (idx + 1) & t.mask
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			return (*encProg)(atomic.LoadPointer(&t.ents[idx].val)), true
		}
		if ek == 0 {
			return nil, false
		}
	}
	return nil, false
}

func (t *encCacheTable) insert(k uintptr, v *encProg) {
	idx := uint32((k>>4)^(k>>14)) & t.mask
	for {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			return
		}
		if ek == 0 {
			t.ents[idx].val = unsafe.Pointer(v)
			t.n++
			atomic.StoreUintptr(&t.ents[idx].key, k)
			return
		}
		idx = (idx + 1) & t.mask
	}
}

func (t *encCacheTable) growAndAdd(k uintptr, v *encProg) *encCacheTable {
	nt := newEncCacheTable(len(t.ents) << 1)
	for i := range t.ents {
		if ek := atomic.LoadUintptr(&t.ents[i].key); ek != 0 {
			nt.insert(ek, (*encProg)(atomic.LoadPointer(&t.ents[i].val)))
		}
	}
	nt.insert(k, v)
	return nt
}

type encProgCache struct {
	mu  sync.Mutex
	ptr unsafe.Pointer
}

func newEncProgCache() *encProgCache {
	c := &encProgCache{}
	atomic.StorePointer(&c.ptr, unsafe.Pointer(newEncCacheTable(1024)))
	return c
}

func (c *encProgCache) getFast(k uintptr) (*encProg, bool) {
	t := (*encCacheTable)(atomic.LoadPointer(&c.ptr))
	e := &t.ents[uint32((k>>4)^(k>>14))&t.mask]
	if atomic.LoadUintptr(&e.key) == k {
		return (*encProg)(e.val), true
	}
	return nil, false
}

func (c *encProgCache) get(k uintptr) (*encProg, bool) {
	t := (*encCacheTable)(atomic.LoadPointer(&c.ptr))
	idx := uint32((k>>4)^(k>>14)) & t.mask
	if e := &t.ents[idx]; atomic.LoadUintptr(&e.key) == k {
		return (*encProg)(e.val), true
	}
	return t.getSlow(k, idx)
}

func (c *encProgCache) getOrCompute(k uintptr, fn func() (*encProg, error)) (*encProg, error) {
	if v, ok := c.get(k); ok {
		return v, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	t := (*encCacheTable)(atomic.LoadPointer(&c.ptr))
	if v, ok := c.get(k); ok {
		return v, nil
	}
	v, err := fn()
	if err != nil {
		return nil, err
	}
	if int(t.n+1)*2 > len(t.ents) {
		atomic.StorePointer(&c.ptr, unsafe.Pointer(t.growAndAdd(k, v)))
	} else {
		t.insert(k, v)
	}
	return v, nil
}

// --- Non-generic decProgCache (100% inlinable fast path, zero generic dict) ---

type decCacheEntry struct {
	key uintptr
	val unsafe.Pointer
}

type decCacheTable struct {
	mask uint32
	n    uint32
	ents []decCacheEntry
}

func newDecCacheTable(cap int) *decCacheTable {
	return &decCacheTable{
		mask: uint32(cap - 1),
		ents: make([]decCacheEntry, cap),
	}
}

//go:noinline
func (t *decCacheTable) getSlow(k uintptr, idx uint32) (*decProg, bool) {
	if atomic.LoadUintptr(&t.ents[idx].key) == 0 {
		return nil, false
	}
	for i := uint32(1); i <= t.mask; i++ {
		idx = (idx + 1) & t.mask
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			return (*decProg)(atomic.LoadPointer(&t.ents[idx].val)), true
		}
		if ek == 0 {
			return nil, false
		}
	}
	return nil, false
}

func (t *decCacheTable) insert(k uintptr, v *decProg) {
	idx := uint32((k>>4)^(k>>14)) & t.mask
	for {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			return
		}
		if ek == 0 {
			t.ents[idx].val = unsafe.Pointer(v)
			t.n++
			atomic.StoreUintptr(&t.ents[idx].key, k)
			return
		}
		idx = (idx + 1) & t.mask
	}
}

func (t *decCacheTable) growAndAdd(k uintptr, v *decProg) *decCacheTable {
	nt := newDecCacheTable(len(t.ents) << 1)
	for i := range t.ents {
		if ek := atomic.LoadUintptr(&t.ents[i].key); ek != 0 {
			nt.insert(ek, (*decProg)(atomic.LoadPointer(&t.ents[i].val)))
		}
	}
	nt.insert(k, v)
	return nt
}

type decProgCache struct {
	mu  sync.Mutex
	ptr unsafe.Pointer
}

func newDecProgCache() *decProgCache {
	c := &decProgCache{}
	atomic.StorePointer(&c.ptr, unsafe.Pointer(newDecCacheTable(1024)))
	return c
}

func (c *decProgCache) getFast(k uintptr) (*decProg, bool) {
	t := (*decCacheTable)(atomic.LoadPointer(&c.ptr))
	e := &t.ents[uint32((k>>4)^(k>>14))&t.mask]
	if atomic.LoadUintptr(&e.key) == k {
		return (*decProg)(atomic.LoadPointer(&e.val)), true
	}
	return nil, false
}

func (c *decProgCache) get(k uintptr) (*decProg, bool) {
	t := (*decCacheTable)(atomic.LoadPointer(&c.ptr))
	idx := uint32((k>>4)^(k>>14)) & t.mask
	if e := &t.ents[idx]; atomic.LoadUintptr(&e.key) == k {
		return (*decProg)(atomic.LoadPointer(&e.val)), true
	}
	return t.getSlow(k, idx)
}

func (c *decProgCache) getOrCompute(k uintptr, fn func() (*decProg, error)) (*decProg, error) {
	if v, ok := c.get(k); ok {
		return v, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	t := (*decCacheTable)(atomic.LoadPointer(&c.ptr))
	if v, ok := c.get(k); ok {
		return v, nil
	}
	v, err := fn()
	if err != nil {
		return nil, err
	}
	if int(t.n+1)*2 > len(t.ents) {
		atomic.StorePointer(&c.ptr, unsafe.Pointer(t.growAndAdd(k, v)))
	} else {
		t.insert(k, v)
	}
	return v, nil
}

// replace atomically updates an existing cache entry (used for Tier-1 PGO promotion).
func (c *decProgCache) replace(k uintptr, v *decProg) {
	c.mu.Lock()
	defer c.mu.Unlock()
	t := (*decCacheTable)(atomic.LoadPointer(&c.ptr))
	idx := uint32((k>>4)^(k>>14)) & t.mask
	for i := uint32(0); i <= t.mask; i++ {
		ek := atomic.LoadUintptr(&t.ents[idx].key)
		if ek == k {
			atomic.StorePointer(&t.ents[idx].val, unsafe.Pointer(v))
			return
		}
		if ek == 0 {
			return
		}
		idx = (idx + 1) & t.mask
	}
}
