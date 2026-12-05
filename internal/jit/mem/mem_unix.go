//go:build unix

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
	"os"
	"syscall"
	"unsafe"
)

func allocExec(code []byte) (uintptr, []byte, uintptr, error) {
	pageSize := uintptr(os.Getpagesize())
	mapped := alignUp(uintptr(len(code)), pageSize)

	region, err := syscall.Mmap(
		-1,
		0,
		int(mapped),
		syscall.PROT_READ|syscall.PROT_WRITE,
		syscall.MAP_ANON|syscall.MAP_PRIVATE,
	)
	if err != nil {
		return 0, nil, 0, err
	}

	copy(region, code)

	if err := syscall.Mprotect(region, syscall.PROT_READ|syscall.PROT_EXEC); err != nil {
		_ = syscall.Munmap(region)
		return 0, nil, 0, err
	}

	pc := uintptr(unsafe.Pointer(&region[0]))
	syncICache(pc, uintptr(len(code)))
	return pc, region, mapped, nil
}
