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

package vm

import "unsafe"

// VM-Exit codes returned by Leaf-Frame JIT code to the Go host loop.
const (
	ExitDone      = 0
	ExitError     = 1
	ExitYield     = 2
	ExitGrowStack = 3

	// Encoder VM-Exits
	ExitMeasureMap  = 10
	ExitEncodeMap   = 11
	ExitEncodeDefer = 12
	ExitCheckUnique = 13
	ExitWriteNoCopy = 14

	// Decoder VM-Exits
	ExitFlushSlab     = 20
	ExitDerefAlloc    = 21
	ExitAllocSlice    = 22
	ExitDecodeMap     = 23
	ExitDecodeDefer   = 24
	ExitSkipField     = 25
	ExitSkipStruct    = 26
	ExitInitDefault   = 27
	ExitReqBitmapInit = 28
	ExitReqBitmapMark = 29
	ExitReqBitmapChk  = 30
	ExitFlushStrSlab  = 31
	ExitAllocLargeStr = 32
)

// Error codes passed via EncodeCtx.ErrCode / DecodeCtx.ErrCode on ExitError.
const (
	ErrNone            = 0
	ErrNoMem           = 1
	ErrStackOverflow   = 2
	ErrDuplicatedSet   = 3
	ErrEOF             = 4
	ErrTypeMismatch    = 5
	ErrSkip            = 6
	ErrMissingRequired = 7
	ErrOversizedAlloc  = 8
)

// DefaultLoopBudget bounds consecutive JIT loop iterations before yielding to Go
// for cooperative preemption / GC safe points.
const DefaultLoopBudget = 4096

// Enter invokes Leaf-Frame JIT machine code at entryPC with the given context pointer.
// The static Go assembly trampoline preserves SP, FP, g, and LR across the call.
//
//go:noescape
func Enter(entryPC uintptr, ctx unsafe.Pointer) int

// HasSSSE3 reports whether the host CPU supports SSSE3 (AMD64 PSHUFB).
// Always returns false on non-AMD64 architectures.
func HasSSSE3() bool
