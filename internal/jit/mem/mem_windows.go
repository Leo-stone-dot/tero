//go:build windows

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

const (
	memCommit          = 0x00001000
	memReserve         = 0x00002000
	pageReadWrite      = 0x04
	pageExecuteRead    = 0x20
)

var (
	kernel32              = syscall.NewLazyDLL("kernel32.dll")
	procVirtualAlloc      = kernel32.NewProc("VirtualAlloc")
	procVirtualProtect    = kernel32.NewProc("VirtualProtect")
	procFlushInstrCache   = kernel32.NewProc("FlushInstructionCache")
	procGetCurrentProcess = kernel32.NewProc("GetCurrentProcess")
)

func allocExec(code []byte) (uintptr, []byte, uintptr, error) {
	pageSize := uintptr(os.Getpagesize())
	mapped := alignUp(uintptr(len(code)), pageSize)

	addr, _, err := procVirtualAlloc.Call(0, mapped, memCommit|memReserve, pageReadWrite)
	if addr == 0 {
		return 0, nil, 0, err
	}

	region := unsafe.Slice((*byte)(unsafe.Pointer(addr)), int(mapped))
	copy(region, code)

	var oldProt uint32
	ok, _, err := procVirtualProtect.Call(addr, mapped, pageExecuteRead, uintptr(unsafe.Pointer(&oldProt)))
	if ok == 0 {
		return 0, nil, 0, err
	}

	hProc, _, _ := procGetCurrentProcess.Call()
	_, _, _ = procFlushInstrCache.Call(hProc, addr, uintptr(len(code)))
	return addr, region, mapped, nil
}
