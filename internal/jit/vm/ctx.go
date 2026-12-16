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

const (
	EncInlineStackCap = 12
	DecInlineStackCap = 16
	InlineWriteCap    = 64

	// ObjStrSlab is a sentinel ObjIdx in PtrWrite/DecodeCtx indicating that
	// FieldOff/ObjOff is a byte offset within slab.strBuf rather than objs[ObjIdx].
	ObjStrSlab uint32 = 0xffffffff
	// ObjArena is a sentinel ObjIdx indicating FieldOff/ObjOff is a byte offset within arenaBase.
	ObjArena uint32 = 0xfffffffe
	// ObjFreshBit is bit 31 of ObjIdx indicating a freshly-allocated or freshly-zeroed
	// sub-object whose pointer slots are nil, allowing direct JIT pointer stores.
	// Note: ObjStrSlab and ObjArena already have bit 31 set.
	ObjFreshBit uint32 = 0x80000000
)

// SrcFlag values for PtrWrite.
const (
	SrcSlab         uint32 = 0 // unsafe.Add(slabBase, SrcOff)
	SrcBuf          uint32 = 1 // unsafe.Add(bufBase, SrcOff) (nocopy)
	SrcNil          uint32 = 2 // nil pointer
	SrcZeroSlice    uint32 = 3 // zerobase pointer for non-nil empty []byte{}
	SrcStrSlot      uint32 = 4 // (slotIdx<<8)|SrcStrSlot: *string slot in slab.strBuf pointing to slabBase+SrcOff
	SrcStrSlotEmpty uint32 = 5 // (slotIdx<<8)|SrcStrSlotEmpty: *string slot in slab.strBuf pointing to nil ("")
	SrcStrSlice     uint32 = 6 // unsafe.Add(strBufBase, SrcOff): []string header data pointer in slab.strBuf
	SrcArena        uint32 = 7 // unsafe.Add(arenaBase, SrcOff): *SubStruct slot in prog.arenaType
)

// EncFrame is a non-recursive state stack slot for Encoder JIT.
type EncFrame struct {
	WP uintptr // 0
	Ln int64   // 8
}

// EncodeCtx is the stack-local data/control bridge for Encoder JIT.
// Contains zero Go-typed pointers written by JIT; Go keeps val/buf alive.
type EncodeCtx struct {
	BufPtr      uintptr
	BufLen      int64
	Pos         int64
	WP          uintptr
	ST          int64
	ResumeOff   int64
	Arg0        int64
	Arg1        int64
	Arg2        uintptr
	ErrCode     int64
	StackPtr    uintptr
	StackCap    int64
	LoopBudget  int64
	HasNoCopy   int64
	InlineStack [EncInlineStackCap]EncFrame
}

// PtrWrite records a pending heap pointer store as pure integers.
// Committed by Go code using unsafe.Add so the Go compiler emits exact GC write barriers.
type PtrWrite struct {
	ObjIdx   uint32 // 0
	FieldOff uint32 // 4
	SrcFlag  uint32 // 8
	SrcOff   uint32 // 12
}

// DecFrame is a non-recursive state stack slot for Decoder JIT.
type DecFrame struct {
	WP      uintptr // 0
	ObjIdx  uint32  // 8
	ObjOff  uint32  // 12
	Counter uint64  // 16: loop count OR inline 64-bit required bitmap
}

// DecodeCtx is the stack-local data/control bridge for Decoder JIT.
// Contains zero Go-typed pointers written by JIT; Go owns objs[] and slab.
type DecodeCtx struct {
	BufPtr       uintptr
	BufLen       int64
	IC           int64
	WP           uintptr
	ObjIdx       uint32
	ObjOff       uint32
	ST           int64
	ResumeOff    int64
	SlabPtr      uintptr
	SlabPos      int64
	SlabCap      int64
	WritePtr     uintptr
	WriteLen     int64
	WriteCap     int64
	Tag          uint64
	Arg0         int64
	Arg1         int64
	Arg2         int64
	ErrCode      int64
	StackPtr     uintptr
	StackCap     int64
	LoopBudget   int64
	StrSlabPtr   uintptr
	StrSlabPos   int64
	StrSlabCap   int64
	ArenaPtr     uintptr
	ArenaUsed    uint64
	MapSlabPtr   uintptr
	MapSlabPos   int64
	MapSlabEnd   int64
	PendMapPtr   uintptr
	PendMapPos   int64
	PendMapEnd   int64
	ReqBits      [4]uint64
	InlineStack  [DecInlineStackCap]DecFrame
	InlineWrites [InlineWriteCap]PtrWrite
}

// Fixed byte offsets used by ARM64 and AMD64 JIT codegen.
const (
	EncFrameSize = 16
	EncFrameWP   = 0
	EncFrameLn   = 8

	EncOffBufPtr     = 0
	EncOffBufLen     = 8
	EncOffPos        = 16
	EncOffWP         = 24
	EncOffST         = 32
	EncOffResumeOff  = 40
	EncOffArg0       = 48
	EncOffArg1       = 56
	EncOffArg2       = 64
	EncOffErrCode    = 72
	EncOffStackPtr   = 80
	EncOffStackCap   = 88
	EncOffLoopBudget  = 96
	EncOffHasNoCopy   = 104
	EncOffInlineStack = 112

	PtrWriteSize     = 16
	PtrWriteObjIdx   = 0
	PtrWriteFieldOff = 4
	PtrWriteSrcFlag  = 8
	PtrWriteSrcOff   = 12

	DecFrameSize    = 24
	DecFrameWP      = 0
	DecFrameObjIdx  = 8
	DecFrameObjOff  = 12
	DecFrameCounter = 16

	DecOffBufPtr     = 0
	DecOffBufLen     = 8
	DecOffIC         = 16
	DecOffWP         = 24
	DecOffObjIdx     = 32
	DecOffObjOff     = 36
	DecOffST         = 40
	DecOffResumeOff  = 48
	DecOffSlabPtr    = 56
	DecOffSlabPos    = 64
	DecOffSlabCap    = 72
	DecOffWritePtr   = 80
	DecOffWriteLen   = 88
	DecOffWriteCap   = 96
	DecOffTag        = 104
	DecOffArg0       = 112
	DecOffArg1       = 120
	DecOffArg2       = 128
	DecOffErrCode    = 136
	DecOffStackPtr     = 144
	DecOffStackCap     = 152
	DecOffLoopBudget   = 160
	DecOffStrSlabPtr   = 168
	DecOffStrSlabPos   = 176
	DecOffStrSlabCap   = 184
	DecOffArenaPtr     = 192
	DecOffArenaUsed    = 200
	DecOffMapSlabPtr   = 208
	DecOffMapSlabPos   = 216
	DecOffMapSlabEnd   = 224
	DecOffPendMapPtr   = 232
	DecOffPendMapPos   = 240
	DecOffPendMapEnd   = 248
	DecOffReqBits      = 256
	DecOffInlineStack  = 288
	DecOffInlineWrites = DecOffInlineStack + DecInlineStackCap*DecFrameSize
)

func init() {
	// Verify every ABI offset constant matches Go's actual struct layout.
	var ef EncFrame
	var ec EncodeCtx
	var pw PtrWrite
	var df DecFrame
	var dc DecodeCtx

	mustEq := func(name string, got, want uintptr) {
		if got != want {
			panic("vm: layout mismatch for " + name)
		}
	}

	mustEq("EncFrame.Size", unsafe.Sizeof(ef), EncFrameSize)
	mustEq("EncFrame.WP", unsafe.Offsetof(ef.WP), EncFrameWP)
	mustEq("EncFrame.Ln", unsafe.Offsetof(ef.Ln), EncFrameLn)

	mustEq("EncodeCtx.BufPtr", unsafe.Offsetof(ec.BufPtr), EncOffBufPtr)
	mustEq("EncodeCtx.BufLen", unsafe.Offsetof(ec.BufLen), EncOffBufLen)
	mustEq("EncodeCtx.Pos", unsafe.Offsetof(ec.Pos), EncOffPos)
	mustEq("EncodeCtx.WP", unsafe.Offsetof(ec.WP), EncOffWP)
	mustEq("EncodeCtx.ST", unsafe.Offsetof(ec.ST), EncOffST)
	mustEq("EncodeCtx.ResumeOff", unsafe.Offsetof(ec.ResumeOff), EncOffResumeOff)
	mustEq("EncodeCtx.Arg0", unsafe.Offsetof(ec.Arg0), EncOffArg0)
	mustEq("EncodeCtx.Arg1", unsafe.Offsetof(ec.Arg1), EncOffArg1)
	mustEq("EncodeCtx.Arg2", unsafe.Offsetof(ec.Arg2), EncOffArg2)
	mustEq("EncodeCtx.ErrCode", unsafe.Offsetof(ec.ErrCode), EncOffErrCode)
	mustEq("EncodeCtx.StackPtr", unsafe.Offsetof(ec.StackPtr), EncOffStackPtr)
	mustEq("EncodeCtx.StackCap", unsafe.Offsetof(ec.StackCap), EncOffStackCap)
	mustEq("EncodeCtx.LoopBudget", unsafe.Offsetof(ec.LoopBudget), EncOffLoopBudget)
	mustEq("EncodeCtx.HasNoCopy", unsafe.Offsetof(ec.HasNoCopy), EncOffHasNoCopy)
	mustEq("EncodeCtx.InlineStack", unsafe.Offsetof(ec.InlineStack), EncOffInlineStack)

	mustEq("PtrWrite.Size", unsafe.Sizeof(pw), PtrWriteSize)
	mustEq("PtrWrite.ObjIdx", unsafe.Offsetof(pw.ObjIdx), PtrWriteObjIdx)
	mustEq("PtrWrite.FieldOff", unsafe.Offsetof(pw.FieldOff), PtrWriteFieldOff)
	mustEq("PtrWrite.SrcFlag", unsafe.Offsetof(pw.SrcFlag), PtrWriteSrcFlag)
	mustEq("PtrWrite.SrcOff", unsafe.Offsetof(pw.SrcOff), PtrWriteSrcOff)

	mustEq("DecFrame.Size", unsafe.Sizeof(df), DecFrameSize)
	mustEq("DecFrame.WP", unsafe.Offsetof(df.WP), DecFrameWP)
	mustEq("DecFrame.ObjIdx", unsafe.Offsetof(df.ObjIdx), DecFrameObjIdx)
	mustEq("DecFrame.ObjOff", unsafe.Offsetof(df.ObjOff), DecFrameObjOff)
	mustEq("DecFrame.Counter", unsafe.Offsetof(df.Counter), DecFrameCounter)

	mustEq("DecodeCtx.BufPtr", unsafe.Offsetof(dc.BufPtr), DecOffBufPtr)
	mustEq("DecodeCtx.BufLen", unsafe.Offsetof(dc.BufLen), DecOffBufLen)
	mustEq("DecodeCtx.IC", unsafe.Offsetof(dc.IC), DecOffIC)
	mustEq("DecodeCtx.WP", unsafe.Offsetof(dc.WP), DecOffWP)
	mustEq("DecodeCtx.ObjIdx", unsafe.Offsetof(dc.ObjIdx), DecOffObjIdx)
	mustEq("DecodeCtx.ObjOff", unsafe.Offsetof(dc.ObjOff), DecOffObjOff)
	mustEq("DecodeCtx.ST", unsafe.Offsetof(dc.ST), DecOffST)
	mustEq("DecodeCtx.ResumeOff", unsafe.Offsetof(dc.ResumeOff), DecOffResumeOff)
	mustEq("DecodeCtx.SlabPtr", unsafe.Offsetof(dc.SlabPtr), DecOffSlabPtr)
	mustEq("DecodeCtx.SlabPos", unsafe.Offsetof(dc.SlabPos), DecOffSlabPos)
	mustEq("DecodeCtx.SlabCap", unsafe.Offsetof(dc.SlabCap), DecOffSlabCap)
	mustEq("DecodeCtx.WritePtr", unsafe.Offsetof(dc.WritePtr), DecOffWritePtr)
	mustEq("DecodeCtx.WriteLen", unsafe.Offsetof(dc.WriteLen), DecOffWriteLen)
	mustEq("DecodeCtx.WriteCap", unsafe.Offsetof(dc.WriteCap), DecOffWriteCap)
	mustEq("DecodeCtx.Tag", unsafe.Offsetof(dc.Tag), DecOffTag)
	mustEq("DecodeCtx.Arg0", unsafe.Offsetof(dc.Arg0), DecOffArg0)
	mustEq("DecodeCtx.Arg1", unsafe.Offsetof(dc.Arg1), DecOffArg1)
	mustEq("DecodeCtx.Arg2", unsafe.Offsetof(dc.Arg2), DecOffArg2)
	mustEq("DecodeCtx.ErrCode", unsafe.Offsetof(dc.ErrCode), DecOffErrCode)
	mustEq("DecodeCtx.StackPtr", unsafe.Offsetof(dc.StackPtr), DecOffStackPtr)
	mustEq("DecodeCtx.StackCap", unsafe.Offsetof(dc.StackCap), DecOffStackCap)
	mustEq("DecodeCtx.LoopBudget", unsafe.Offsetof(dc.LoopBudget), DecOffLoopBudget)
	mustEq("DecodeCtx.StrSlabPtr", unsafe.Offsetof(dc.StrSlabPtr), DecOffStrSlabPtr)
	mustEq("DecodeCtx.StrSlabPos", unsafe.Offsetof(dc.StrSlabPos), DecOffStrSlabPos)
	mustEq("DecodeCtx.ArenaPtr", unsafe.Offsetof(dc.ArenaPtr), DecOffArenaPtr)
	mustEq("DecodeCtx.ArenaUsed", unsafe.Offsetof(dc.ArenaUsed), DecOffArenaUsed)
	mustEq("DecodeCtx.MapSlabPtr", unsafe.Offsetof(dc.MapSlabPtr), DecOffMapSlabPtr)
	mustEq("DecodeCtx.MapSlabPos", unsafe.Offsetof(dc.MapSlabPos), DecOffMapSlabPos)
	mustEq("DecodeCtx.MapSlabEnd", unsafe.Offsetof(dc.MapSlabEnd), DecOffMapSlabEnd)
	mustEq("DecodeCtx.PendMapPtr", unsafe.Offsetof(dc.PendMapPtr), DecOffPendMapPtr)
	mustEq("DecodeCtx.PendMapPos", unsafe.Offsetof(dc.PendMapPos), DecOffPendMapPos)
	mustEq("DecodeCtx.PendMapEnd", unsafe.Offsetof(dc.PendMapEnd), DecOffPendMapEnd)
	mustEq("DecodeCtx.StrSlabCap", unsafe.Offsetof(dc.StrSlabCap), DecOffStrSlabCap)
	mustEq("DecodeCtx.ReqBits", unsafe.Offsetof(dc.ReqBits), DecOffReqBits)
	mustEq("DecodeCtx.InlineStack", unsafe.Offsetof(dc.InlineStack), DecOffInlineStack)
	mustEq("DecodeCtx.InlineWrites", unsafe.Offsetof(dc.InlineWrites), DecOffInlineWrites)
}
