//go:build arm64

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
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/jit/vm"
)

// --- ARM64 Leaf-Frame Encoder Codegen ---

const (
	e64CTX  = aX19
	e64BUF  = aX20
	e64BLEN = aX21
	e64POS  = aX22
	e64WP   = aX23
	e64ST   = aX24
	e64STK  = aX25
	e64SCAP = aX26
	e64BUDG = aX27
)

type encGenA64 struct {
	a       a64Asm
	ir      *encIR
	lbl     []int // label per IR PC (allocated only for branch targets)
	lNoMem  int
	lDone   int
	lErrOut int
}

func emitEncoderARM64(ir *encIR) ([]byte, error) {
	n := len(ir.ins)
	g := &encGenA64{
		a: a64Asm{
			words:  make([]uint32, 0, n*4+64),
			labels: make([]int, 0, n/2+16),
			fixups: make([]a64Fixup, 0, n+16),
		},
		ir:  ir,
		lbl: make([]int, n+1),
	}
	for i := range g.lbl {
		g.lbl[i] = -1
	}
	// Branch-target-only labels (preserving commit 08ac7fa).
	for _, in := range ir.ins {
		if in.isBranch() && in.to >= 0 && in.to <= len(ir.ins) && g.lbl[in.to] < 0 {
			g.lbl[in.to] = g.a.newLabel()
		}
	}
	g.lNoMem = g.a.newLabel()
	g.lDone = g.a.newLabel()
	g.lErrOut = g.a.newLabel()

	// Entry prologue: X0 = *EncodeCtx.
	g.emitLoadCtx()

	for pc, in := range ir.ins {
		if g.lbl[pc] >= 0 {
			g.a.bind(g.lbl[pc])
		}
		g.emitInstr(in)
	}
	if g.lbl[len(ir.ins)] >= 0 {
		g.a.bind(g.lbl[len(ir.ins)])
	}

	// Done epilogue.
	g.a.bind(g.lDone)
	g.emitSaveCtx()
	g.a.movImm(aX0, vm.ExitDone)
	g.a.ret()

	// Buffer too small error epilogue.
	g.a.bind(g.lNoMem)
	g.a.movImm(aX1, vm.ErrNoMem)
	g.a.str(aX1, e64CTX, vm.EncOffErrCode)
	g.a.bind(g.lErrOut)
	g.emitSaveCtx()
	g.a.movImm(aX0, vm.ExitError)
	g.a.ret()

	return g.a.finalize()
}

func (g *encGenA64) emitLoadCtx() {
	g.a.mov(e64CTX, aX0)
	g.a.ldr(e64BUF, e64CTX, vm.EncOffBufPtr)
	g.a.ldr(e64BLEN, e64CTX, vm.EncOffBufLen)
	g.a.ldr(e64POS, e64CTX, vm.EncOffPos)
	g.a.ldr(e64WP, e64CTX, vm.EncOffWP)
	g.a.ldr(e64ST, e64CTX, vm.EncOffST)
	// If StackPtr == 0 (inline stack), derive directly from CTX so stack moves never stale it.
	lHaveStk := g.a.newLabel()
	g.a.ldr(e64STK, e64CTX, vm.EncOffStackPtr)
	g.a.cbnz(e64STK, lHaveStk)
	g.a.addImm(e64STK, e64CTX, vm.EncOffInlineStack, aX1)
	g.a.bind(lHaveStk)
	g.a.ldr(e64SCAP, e64CTX, vm.EncOffStackCap)
	g.a.ldr(e64BUDG, e64CTX, vm.EncOffLoopBudget)
}

func (g *encGenA64) emitSaveCtx() {
	g.a.str(e64POS, e64CTX, vm.EncOffPos)
	g.a.str(e64WP, e64CTX, vm.EncOffWP)
	g.a.str(e64ST, e64CTX, vm.EncOffST)
	g.a.str(e64BUDG, e64CTX, vm.EncOffLoopBudget)
}

// emitVMExit emits a VM-Exit saving context, setting ResumeOff to resumeLbl, and returning exitCode.
func (g *encGenA64) emitVMExit(exitCode uint64, resumeLbl int) {
	g.a.movLabelOffset(aX1, resumeLbl)
	g.a.str(aX1, e64CTX, vm.EncOffResumeOff)
	g.emitSaveCtx()
	g.a.movImm(aX0, exitCode)
	g.a.ret()
}

// emitSIMDBswapA64 byte-swaps cnt elements of elemSize (2, 4, or 8 bytes)
// from src to dst using ARM64 NEON 32B/iter + 16B tail (V0, V1) + scalar tail.
// Mutates dst, src, cnt; clobbers aX4, aX7, V0, V1.
func emitSIMDBswapA64(a *a64Asm, dst, src, cnt a64Reg, elemSize int64) {
	elemsPer32 := uint64(32 / elemSize)
	elemsPer16 := uint64(16 / elemSize)
	lVec := a.newLabel()
	lTail16 := a.newLabel()
	lTail := a.newLabel()
	lDone := a.newLabel()

	a.cmpImm(cnt, elemsPer32, aX7)
	a.bCond(aLO, lTail16)
	a.bind(lVec)
	a.ldrq(0, src, 0)
	a.ldrq(1, src, 16)
	switch elemSize {
	case 8:
		a.rev64v16b(0, 0)
		a.rev64v16b(1, 1)
	case 4:
		a.rev32v16b(0, 0)
		a.rev32v16b(1, 1)
	case 2:
		a.rev16v16b(0, 0)
		a.rev16v16b(1, 1)
	}
	a.strq(0, dst, 0)
	a.strq(1, dst, 16)
	a.addImm(src, src, 32, aX7)
	a.addImm(dst, dst, 32, aX7)
	a.subImm(cnt, cnt, int64(elemsPer32), aX7)
	a.cmpImm(cnt, elemsPer32, aX7)
	a.bCond(aHS, lVec)

	a.bind(lTail16)
	a.cmpImm(cnt, elemsPer16, aX7)
	a.bCond(aLO, lTail)
	a.ldrq(0, src, 0)
	switch elemSize {
	case 8:
		a.rev64v16b(0, 0)
	case 4:
		a.rev32v16b(0, 0)
	case 2:
		a.rev16v16b(0, 0)
	}
	a.strq(0, dst, 0)
	a.addImm(src, src, 16, aX7)
	a.addImm(dst, dst, 16, aX7)
	a.subImm(cnt, cnt, int64(elemsPer16), aX7)

	a.bind(lTail)
	a.cbz(cnt, lDone)
	lScal := a.newLabel()
	a.bind(lScal)
	switch elemSize {
	case 8:
		a.ldr(aX4, src, 0)
		a.rev64(aX4, aX4)
		a.str(aX4, dst, 0)
		a.addImm(src, src, 8, aX7)
		a.addImm(dst, dst, 8, aX7)
	case 4:
		a.ldrw(aX4, src, 0)
		a.rev32(aX4, aX4)
		a.strw(aX4, dst, 0)
		a.addImm(src, src, 4, aX7)
		a.addImm(dst, dst, 4, aX7)
	case 2:
		a.ldrh(aX4, src, 0)
		a.rev16(aX4, aX4)
		a.strh(aX4, dst, 0)
		a.addImm(src, src, 2, aX7)
		a.addImm(dst, dst, 2, aX7)
	}
	a.subImm(cnt, cnt, 1, aX7)
	a.cbnz(cnt, lScal)
	a.bind(lDone)
}

// emitInlineCopyA64 copies lenReg bytes from srcReg to dstReg using ARM64 NEON
// 32B/iter + 16B/8B/4B/1B tails. Clobbers aX4, aX7, V0, V1; mutates dst/src/len.
func emitInlineCopyA64(a *a64Asm, dstReg, srcReg, lenReg a64Reg) {
	lLoop32 := a.newLabel()
	lTail16 := a.newLabel()
	lTail8 := a.newLabel()
	lTail4 := a.newLabel()
	lByte := a.newLabel()
	lDone := a.newLabel()

	a.cbz(lenReg, lDone)
	a.cmpImm(lenReg, 32, aX7)
	a.bCond(aLO, lTail16)
	a.bind(lLoop32)
	a.ldrq(0, srcReg, 0)
	a.ldrq(1, srcReg, 16)
	a.strq(0, dstReg, 0)
	a.strq(1, dstReg, 16)
	a.addImm(srcReg, srcReg, 32, aX7)
	a.addImm(dstReg, dstReg, 32, aX7)
	a.subImm(lenReg, lenReg, 32, aX7)
	a.cmpImm(lenReg, 32, aX7)
	a.bCond(aHS, lLoop32)

	a.bind(lTail16)
	a.cmpImm(lenReg, 16, aX7)
	a.bCond(aLO, lTail8)
	a.ldrq(0, srcReg, 0)
	a.strq(0, dstReg, 0)
	a.addImm(srcReg, srcReg, 16, aX7)
	a.addImm(dstReg, dstReg, 16, aX7)
	a.subImm(lenReg, lenReg, 16, aX7)

	a.bind(lTail8)
	a.cmpImm(lenReg, 8, aX7)
	a.bCond(aLO, lTail4)
	a.ldr(aX4, srcReg, 0)
	a.str(aX4, dstReg, 0)
	a.addImm(srcReg, srcReg, 8, aX7)
	a.addImm(dstReg, dstReg, 8, aX7)
	a.subImm(lenReg, lenReg, 8, aX7)

	a.bind(lTail4)
	a.cbz(lenReg, lDone)
	a.cmpImm(lenReg, 4, aX7)
	a.bCond(aLO, lByte)
	a.ldrw(aX4, srcReg, 0)
	a.strw(aX4, dstReg, 0)
	a.addImm(srcReg, srcReg, 4, aX7)
	a.addImm(dstReg, dstReg, 4, aX7)
	a.subImm(lenReg, lenReg, 4, aX7)

	a.bind(lByte)
	a.cbz(lenReg, lDone)
	a.ldrb(aX4, srcReg, 0)
	a.strb(aX4, dstReg, 0)
	a.addImm(srcReg, srcReg, 1, aX7)
	a.addImm(dstReg, dstReg, 1, aX7)
	a.subImm(lenReg, lenReg, 1, aX7)
	a.b(lByte)

	a.bind(lDone)
}

func (g *encGenA64) emitInlineCopy(dstReg, srcReg, lenReg a64Reg) {
	emitInlineCopyA64(&g.a, dstReg, srcReg, lenReg)
}

// emitLoadScalarAt loads size (1,2,4,8) bytes from [e64WP + off] into dstReg.
// Clobbers aX5, aX7 if off cannot be encoded as a scaled unsigned immediate.
func (g *encGenA64) emitLoadScalarAt(dstReg a64Reg, size, off int64) {
	base := e64WP
	immOff := uint32(0)
	maxOff := int64(4095) * size
	if off >= 0 && off <= maxOff && off&(size-1) == 0 {
		immOff = uint32(off)
	} else if off != 0 {
		g.a.addImm(aX5, e64WP, off, aX7)
		base = aX5
	}
	switch size {
	case 1:
		g.a.ldrb(dstReg, base, immOff)
	case 2:
		g.a.ldrh(dstReg, base, immOff)
	case 4:
		g.a.ldrw(dstReg, base, immOff)
	case 8:
		g.a.ldr(dstReg, base, immOff)
	}
}

func (g *encGenA64) emitInstr(in encInstr) {
	switch in.op {
	case eNop:
		return
	case eHalt:
		g.a.b(g.lDone)
	case eGoto:
		g.a.b(g.lbl[in.to])
	case eIfHasBuf:
		g.a.cbnz(e64BUF, g.lbl[in.to])
	case eSizeConst:
		g.a.addImm(e64POS, e64POS, in.iv, aX1)
	case eSizeDyn:
		// Pos += (*int64)(WP + 8) * iv
		g.a.ldr(aX1, e64WP, 8)
		switch in.iv {
		case 1:
		case 2:
			g.a.lslImm(aX1, aX1, 1)
		case 4:
			g.a.lslImm(aX1, aX1, 2)
		case 8:
			g.a.lslImm(aX1, aX1, 3)
		default:
			g.a.movImm(aX2, uint64(in.iv))
			g.a.mulReg(aX1, aX1, aX2)
		}
		g.a.addReg(e64POS, e64POS, aX1)
	case eSizeCheck:
		g.a.addImm(aX1, e64POS, in.iv, aX2)
		g.a.cmpReg(aX1, e64BLEN)
		g.a.bCond(aHI, g.lNoMem)
	case eWriteByte:
		g.a.movImm(aX1, uint64(in.iv)&0xff)
		g.a.strbReg(aX1, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 1, aX2)
	case eWriteHdr:
		// Write 3 bytes: tag (byte), fieldID big-endian (uint16).
		g.a.addReg(aX2, e64BUF, e64POS)
		g.a.movImm(aX1, uint64(in.uv)&0xff)
		g.a.strb(aX1, aX2, 0)
		idBE := ((uint64(in.iv) & 0xff) << 8) | ((uint64(in.iv) >> 8) & 0xff)
		g.a.movImm(aX1, idBE)
		g.a.sturh(aX1, aX2, 1)
		g.a.addImm(e64POS, e64POS, 3, aX3)
	case eWriteZero32:
		g.a.strwReg(aXZR, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 4, aX2)
	case eWriteScalar:
		switch in.iv {
		case 1:
			g.a.ldrb(aX1, e64WP, 0)
			g.a.strbReg(aX1, e64BUF, e64POS)
			g.a.addImm(e64POS, e64POS, 1, aX2)
		case 2:
			g.a.ldrh(aX1, e64WP, 0)
			g.a.rev16(aX1, aX1)
			g.a.strhReg(aX1, e64BUF, e64POS)
			g.a.addImm(e64POS, e64POS, 2, aX2)
		case 4:
			g.a.ldrw(aX1, e64WP, 0)
			g.a.rev32(aX1, aX1)
			g.a.strwReg(aX1, e64BUF, e64POS)
			g.a.addImm(e64POS, e64POS, 4, aX2)
		case 8:
			g.a.ldr(aX1, e64WP, 0)
			g.a.rev64(aX1, aX1)
			g.a.strReg(aX1, e64BUF, e64POS)
			g.a.addImm(e64POS, e64POS, 8, aX2)
		}
	case eWriteEnum:
		g.a.ldrw(aX1, e64WP, 0)
		g.a.rev32(aX1, aX1)
		g.a.strwReg(aX1, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 4, aX2)
	case eWriteFieldScalarAt:
		wireSize := int64(in.aux)
		if wireSize == 5 { // enum: 4B wire from low 32 bits of Go int64
			wireSize = 4
		}
		tag := uint64(uint32(in.uv) & 0xff)
		id := uint64((uint32(in.uv) >> 8) & 0xffff)
		hdr24 := tag | (((id >> 8) & 0xff) << 8) | ((id & 0xff) << 16)
		g.emitLoadScalarAt(aX1, wireSize, in.iv)
		g.a.addReg(aX2, e64BUF, e64POS)
		g.a.movImm(aX3, hdr24)
		switch wireSize {
		case 1:
			g.a.lslImm(aX1, aX1, 24)
			g.a.orrReg(aX3, aX3, aX1)
			g.a.strw(aX3, aX2, 0)
		case 2:
			g.a.rev16(aX1, aX1)
			g.a.strw(aX3, aX2, 0)
			g.a.sturh(aX1, aX2, 3)
		case 4:
			g.a.rev32(aX1, aX1)
			g.a.strw(aX3, aX2, 0)
			g.a.sturw(aX1, aX2, 3)
		case 8:
			g.a.rev64(aX1, aX1)
			g.a.strw(aX3, aX2, 0)
			g.a.stur(aX1, aX2, 3)
		}
		g.a.addImm(e64POS, e64POS, 3+wireSize, aX3)
	case eWriteStr:
		// Load src = [WP+0], len = [WP+8].
		lDoCopy := g.a.newLabel()
		lAfter := g.a.newLabel()
		lResume := g.a.newLabel()
		g.a.ldr(aX1, e64WP, 0) // src
		g.a.ldr(aX2, e64WP, 8) // len
		// Check Pos + 4 + len <= BLEN.
		g.a.addImm(aX3, e64POS, 4, aX7)
		g.a.addReg(aX3, aX3, aX2)
		g.a.cmpReg(aX3, e64BLEN)
		g.a.bCond(aHI, g.lNoMem)
		// Write 4B BE length.
		g.a.rev32(aX4, aX2)
		g.a.strwReg(aX4, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 4, aX7)
		g.a.cbz(aX2, lAfter)
		// NocopyWriter fast check (only if len >= 4096 && HasNoCopy != 0).
		g.a.cmpImm(aX2, 4096, aX7)
		g.a.bCond(aLO, lDoCopy)
		g.a.ldr(aX4, e64CTX, vm.EncOffHasNoCopy)
		g.a.cbz(aX4, lDoCopy)
		g.a.str(aX2, e64CTX, vm.EncOffArg1)
		g.a.str(aX1, e64CTX, vm.EncOffArg2)
		g.emitVMExit(vm.ExitWriteNoCopy, lResume)
		g.a.bind(lResume)
		g.emitLoadCtx()
		g.a.b(lAfter)
		// Inline copy.
		g.a.bind(lDoCopy)
		g.a.addReg(aX3, e64BUF, e64POS) // dst
		g.a.addReg(e64POS, e64POS, aX2) // advance Pos before copy consumes len
		g.emitInlineCopy(aX3, aX1, aX2)
		g.a.bind(lAfter)
	case eWritePrimSlice:
		// 5B header (tag + BE len) + tight native copy/bswap loop.
		lNil := g.a.newLabel()
		lDone := g.a.newLabel()
		lLoop := g.a.newLabel()
		g.a.addImm(aX1, e64POS, 5, aX7)
		g.a.cmpReg(aX1, e64BLEN)
		g.a.bCond(aHI, g.lNoMem)
		g.a.movImm(aX1, uint64(in.uv)&0xff)
		g.a.strbReg(aX1, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 1, aX7)
		g.a.ldr(aX1, e64WP, 0) // slice data ptr
		g.a.cbz(aX1, lNil)
		g.a.ldr(aX2, e64WP, 8) // slice len (cnt)
		g.a.rev32(aX3, aX2)
		g.a.strwReg(aX3, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 4, aX7)
		g.a.cbz(aX2, lDone)
		// Compute total wire bytes = cnt * elemSize.
		switch in.iv {
		case 1:
			g.a.mov(aX3, aX2)
		case 2:
			g.a.lslImm(aX3, aX2, 1)
		case 4:
			g.a.lslImm(aX3, aX2, 2)
		case 8:
			g.a.lslImm(aX3, aX2, 3)
		}
		g.a.addReg(aX4, e64POS, aX3)
		g.a.cmpReg(aX4, e64BLEN)
		g.a.bCond(aHI, g.lNoMem)
		g.a.addReg(aX8, e64BUF, e64POS) // dst
		g.a.addReg(e64POS, e64POS, aX3) // advance Pos
		if in.iv == 1 {
			g.emitInlineCopy(aX8, aX1, aX2)
		} else if in.iv == 8 || (in.iv == 4 && in.aux == 0) || in.iv == 2 {
			emitSIMDBswapA64(&g.a, aX8, aX1, aX2, in.iv)
		} else {
			g.a.bind(lLoop)
			// enum (8B Go int64 -> 4B wire i32)
			g.a.ldrw(aX4, aX1, 0)
			g.a.rev32(aX4, aX4)
			g.a.strw(aX4, aX8, 0)
			g.a.addImm(aX1, aX1, 8, aX7)
			g.a.addImm(aX8, aX8, 4, aX7)
			g.a.subImm(aX2, aX2, 1, aX7)
			g.a.cbnz(aX2, lLoop)
		}
		g.a.b(lDone)
		g.a.bind(lNil)
		g.a.strwReg(aXZR, e64BUF, e64POS)
		g.a.addImm(e64POS, e64POS, 4, aX7)
		g.a.bind(lDone)
	case eSeek:
		g.a.addImm(e64WP, e64WP, in.iv, aX1)
	case ePush:
		lRetry := g.a.newLabel()
		lOk := g.a.newLabel()
		g.a.bind(lRetry)
		g.a.cmpReg(e64ST, e64SCAP)
		g.a.bCond(aLO, lOk)
		// Grow stack via VM-Exit; resume reloads ctx and retries ePush.
		lReload := g.a.newLabel()
		g.emitVMExit(vm.ExitGrowStack, lReload)
		g.a.bind(lReload)
		g.emitLoadCtx()
		g.a.b(lRetry)
		g.a.bind(lOk)
		g.a.lslImm(aX1, e64ST, 4) // ST * 16
		g.a.addReg(aX1, e64STK, aX1)
		g.a.str(e64WP, aX1, vm.EncFrameWP)
		g.a.addImm(e64ST, e64ST, 1, aX2)
	case ePop:
		g.a.subImm(e64ST, e64ST, 1, aX2)
		g.a.lslImm(aX1, e64ST, 4)
		g.a.addReg(aX1, e64STK, aX1)
		g.a.ldr(e64WP, aX1, vm.EncFrameWP)
	case eDeref:
		g.a.ldr(e64WP, e64WP, 0)
	case eIfNil:
		g.a.ldr(aX1, e64WP, 0)
		g.a.cbz(aX1, g.lbl[in.to])
	case eIfEqImm:
		switch in.uv {
		case 1:
			g.a.ldrb(aX1, e64WP, 0)
		case 2:
			g.a.ldrh(aX1, e64WP, 0)
		case 4:
			g.a.ldrw(aX1, e64WP, 0)
		case 8:
			g.a.ldr(aX1, e64WP, 0)
		}
		g.a.cmpImm(aX1, uint64(in.iv), aX2)
		g.a.bCond(aEQ, g.lbl[in.to])
	case eIfEqStr:
		// Compare string/[]byte at WP against pinned constant literal.
		lit := []byte(in.str)
		g.ir.strLit = append(g.ir.strLit, lit)
		lNotEq := g.a.newLabel()
		g.a.ldr(aX1, e64WP, 8) // len
		g.a.cmpImm(aX1, uint64(len(lit)), aX2)
		g.a.bCond(aNE, lNotEq)
		if len(lit) == 0 {
			g.a.b(g.lbl[in.to])
		} else {
			g.a.ldr(aX2, e64WP, 0) // data ptr
			g.a.movImm(aX3, uint64(uintptr(unsafe.Pointer(&lit[0]))))
			lCmp := g.a.newLabel()
			g.a.bind(lCmp)
			g.a.ldrb(aX4, aX2, 0)
			g.a.ldrb(aX5, aX3, 0)
			g.a.cmpReg(aX4, aX5)
			g.a.bCond(aNE, lNotEq)
			g.a.addImm(aX2, aX2, 1, aX7)
			g.a.addImm(aX3, aX3, 1, aX7)
			g.a.subImm(aX1, aX1, 1, aX7)
			g.a.cbnz(aX1, lCmp)
			g.a.b(g.lbl[in.to])
		}
		g.a.bind(lNotEq)
	case eListIfEmpty:
		g.a.ldr(aX1, e64WP, 8)
		g.a.cbz(aX1, g.lbl[in.to])
	case eListBegin:
		lRetry := g.a.newLabel()
		lOk := g.a.newLabel()
		g.a.bind(lRetry)
		g.a.cmpReg(e64ST, e64SCAP)
		g.a.bCond(aLO, lOk)
		lReload := g.a.newLabel()
		g.emitVMExit(vm.ExitGrowStack, lReload)
		g.a.bind(lReload)
		g.emitLoadCtx()
		g.a.b(lRetry)
		g.a.bind(lOk)
		g.a.lslImm(aX1, e64ST, 4)
		g.a.addReg(aX1, e64STK, aX1)
		g.a.str(e64WP, aX1, vm.EncFrameWP)
		g.a.ldr(aX2, e64WP, 8) // len
		g.a.str(aX2, aX1, vm.EncFrameLn)
		g.a.addImm(e64ST, e64ST, 1, aX3)
		g.a.ldr(e64WP, e64WP, 0) // WP = slice.Data
	case eListNext:
		lDone := g.a.newLabel()
		g.a.subImm(aX1, e64ST, 1, aX7)
		g.a.lslImm(aX1, aX1, 4)
		g.a.addReg(aX1, e64STK, aX1)
		g.a.ldr(aX2, aX1, vm.EncFrameLn)
		g.a.subImm(aX2, aX2, 1, aX7)
		g.a.cbz(aX2, lDone)
		g.a.str(aX2, aX1, vm.EncFrameLn)
		g.a.addImm(e64WP, e64WP, in.iv, aX7)
		// Cooperative preemption budget check.
		g.a.subImm(e64BUDG, e64BUDG, 1, aX7)
		g.a.cbnz(e64BUDG, g.lbl[in.to])
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitYield, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
		g.a.b(g.lbl[in.to])
		g.a.bind(lDone)
	case eMeasureMap:
		md := g.ir.maps[in.iv]
		if spec, ok := swissJITSpecFor(md); ok {
			g.emitMeasureSwissMap(spec, in.iv)
		} else {
			lNonNil := g.a.newLabel()
			lDone := g.a.newLabel()
			g.a.ldr(aX1, e64WP, 0)
			g.a.cbnz(aX1, lNonNil)
			g.a.addImm(e64POS, e64POS, 6, aX7)
			g.a.b(lDone)
			g.a.bind(lNonNil)
			g.a.movImm(aX1, uint64(in.iv))
			g.a.str(aX1, e64CTX, vm.EncOffArg0)
			lRes := g.a.newLabel()
			g.emitVMExit(vm.ExitMeasureMap, lRes)
			g.a.bind(lRes)
			g.emitLoadCtx()
			g.a.bind(lDone)
		}
	case eEncodeMap:
		md := g.ir.maps[in.iv]
		if spec, ok := swissJITSpecFor(md); ok {
			g.emitEncodeSwissMap(md, spec, in.iv)
		} else {
			lNonNil := g.a.newLabel()
			lDone := g.a.newLabel()
			g.a.ldr(aX1, e64WP, 0)
			g.a.cbnz(aX1, lNonNil)
			g.a.subReg(aX2, e64BLEN, e64POS)
			g.a.cmpImm(aX2, 6, aX7)
			g.a.bCond(aLO, g.lNoMem)
			g.a.addReg(aX2, e64BUF, e64POS)
			g.a.movImm(aX1, uint64(md.kTag)|(uint64(md.vTag)<<8))
			g.a.strh(aX1, aX2, 0)
			g.a.sturw(aXZR, aX2, 2)
			g.a.addImm(e64POS, e64POS, 6, aX7)
			g.a.b(lDone)
			g.a.bind(lNonNil)
			g.a.movImm(aX1, uint64(in.iv))
			g.a.str(aX1, e64CTX, vm.EncOffArg0)
			lRes := g.a.newLabel()
			g.emitVMExit(vm.ExitEncodeMap, lRes)
			g.a.bind(lRes)
			g.emitLoadCtx()
			g.a.bind(lDone)
		}
	case eEncodeDefer:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, e64CTX, vm.EncOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitEncodeDefer, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case eCheckUnique:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, e64CTX, vm.EncOffArg0)
		g.a.ldr(aX2, e64WP, 8) // len
		g.a.str(aX2, e64CTX, vm.EncOffArg1)
		g.a.ldr(aX3, e64WP, 0) // ptr
		g.a.str(aX3, e64CTX, vm.EncOffArg2)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitCheckUnique, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	}
}

// emitMulConst computes dst = src * mult for mult in {8, 12, 16}. dst must not alias src.
func (g *encGenA64) emitMulConst(dst, src a64Reg, mult int64) {
	switch mult {
	case 8:
		g.a.lslImm(dst, src, 3)
	case 12:
		g.a.lslImm(dst, src, 1)
		g.a.addReg(dst, dst, src)
		g.a.lslImm(dst, dst, 2)
	case 16:
		g.a.lslImm(dst, src, 4)
	default:
		g.a.movImm(dst, uint64(mult))
		g.a.mulReg(dst, src, dst)
	}
}

// emitSwissSlotAddr computes slotReg = baseReg + idxReg * stride for stride in {8, 16, 24, 32}.
// Clobbers idxReg and aX2.
func (g *encGenA64) emitSwissSlotAddr(slotReg, baseReg, idxReg a64Reg, stride int64) {
	switch stride {
	case 8:
		g.a.lslImm(idxReg, idxReg, 3)
	case 16:
		g.a.lslImm(idxReg, idxReg, 4)
	case 24:
		g.a.lslImm(aX2, idxReg, 1)
		g.a.addReg(idxReg, idxReg, aX2)
		g.a.lslImm(idxReg, idxReg, 3)
	case 32:
		g.a.lslImm(idxReg, idxReg, 5)
	}
	g.a.addReg(slotReg, baseReg, idxReg)
}

func (g *encGenA64) emitMeasureSwissMap(spec swissJITSpec, mapIdx int64) {
	lEmpty := g.a.newLabel()
	lSlow := g.a.newLabel()
	lDone := g.a.newLabel()

	g.a.ldr(aX1, e64WP, 0) // hdr
	g.a.cbz(aX1, lEmpty)
	g.a.ldr(aX2, aX1, 24) // dirLen
	g.a.cbnz(aX2, lSlow)
	g.a.ldr(aX2, aX1, 0) // used
	g.a.cbz(aX2, lEmpty)

	if spec.keyWire > 0 && spec.valWire > 0 {
		// Fixed-size K & V: size += 6 + used * (keyWire + valWire). Zero loop.
		g.emitMulConst(aX3, aX2, spec.keyWire+spec.valWire)
		g.a.addImm(aX3, aX3, 6, aX7)
		g.a.addReg(e64POS, e64POS, aX3)
		g.a.b(lDone)
	} else {
		g.a.ldr(aX9, aX1, 16) // dirPtr
		g.a.cbz(aX9, lSlow)
		kFixed := spec.keyWire
		if kFixed == 0 {
			kFixed = 4
		}
		vFixed := spec.valWire
		if vFixed == 0 {
			vFixed = 4
		}
		g.emitMulConst(aX3, aX2, kFixed+vFixed)
		g.a.addImm(aX3, aX3, 6, aX7)
		g.a.addReg(e64POS, e64POS, aX3)

		g.a.ldr(aX3, aX9, 0) // ctrl
		g.a.movImm(aX8, 0x8080808080808080)
		g.a.bicReg(aX8, aX8, aX3) // mask = (^ctrl) & 0x8080808080808080
		g.a.cbz(aX8, lDone)
		g.a.addImm(aX9, aX9, 8, aX7) // slotsBase = dirPtr + 8

		lLoop := g.a.newLabel()
		g.a.bind(lLoop)
		g.a.rbit(aX1, aX8)
		g.a.clz(aX1, aX1)
		g.a.lsrImm(aX1, aX1, 3) // idx = ctz(mask) >> 3
		g.a.subImm(aX2, aX8, 1, aX7)
		g.a.andReg(aX8, aX8, aX2) // mask &= mask - 1
		g.emitSwissSlotAddr(aX10, aX9, aX1, spec.slotStride)
		if spec.keyWire == 0 {
			g.a.ldr(aX3, aX10, 8) // len(key)
			g.a.addReg(e64POS, e64POS, aX3)
		}
		if spec.valWire == 0 {
			g.a.ldr(aX3, aX10, uint32(spec.valOff+8)) // len(val)
			g.a.addReg(e64POS, e64POS, aX3)
		}
		g.a.cbnz(aX8, lLoop)
		g.a.b(lDone)
	}

	g.a.bind(lEmpty)
	g.a.addImm(e64POS, e64POS, 6, aX7)
	g.a.b(lDone)

	g.a.bind(lSlow)
	g.a.movImm(aX1, uint64(mapIdx))
	g.a.str(aX1, e64CTX, vm.EncOffArg0)
	lRes := g.a.newLabel()
	g.emitVMExit(vm.ExitMeasureMap, lRes)
	g.a.bind(lRes)
	g.emitLoadCtx()

	g.a.bind(lDone)
}

func (g *encGenA64) emitEncodeSwissElem(slotReg a64Reg, slotOff, wire int64) {
	switch wire {
	case 0: // string
		g.a.ldr(aX2, slotReg, uint32(slotOff))   // src ptr
		g.a.ldr(aX3, slotReg, uint32(slotOff+8)) // len
		g.a.addImm(aX5, aX3, 4, aX7)             // need = len + 4
		g.a.subReg(aX6, e64BLEN, e64POS)         // rem
		g.a.cmpReg(aX6, aX5)
		g.a.bCond(aLO, g.lNoMem)
		g.a.addReg(aX1, e64BUF, e64POS) // dst
		g.a.rev32(aX5, aX3)
		g.a.sturw(aX5, aX1, 0)
		g.a.addImm(aX1, aX1, 4, aX7)
		g.a.addImm(e64POS, e64POS, 4, aX7)
		g.a.addReg(e64POS, e64POS, aX3)
		g.emitInlineCopy(aX1, aX2, aX3)
	case 4: // i32 / enum
		g.a.subReg(aX6, e64BLEN, e64POS)
		g.a.cmpImm(aX6, 4, aX7)
		g.a.bCond(aLO, g.lNoMem)
		g.a.addReg(aX1, e64BUF, e64POS)
		g.a.ldrw(aX3, slotReg, uint32(slotOff))
		g.a.rev32(aX3, aX3)
		g.a.sturw(aX3, aX1, 0)
		g.a.addImm(e64POS, e64POS, 4, aX7)
	case 8: // i64 / float64
		g.a.subReg(aX6, e64BLEN, e64POS)
		g.a.cmpImm(aX6, 8, aX7)
		g.a.bCond(aLO, g.lNoMem)
		g.a.addReg(aX1, e64BUF, e64POS)
		g.a.ldr(aX3, slotReg, uint32(slotOff))
		g.a.rev64(aX3, aX3)
		g.a.stur(aX3, aX1, 0)
		g.a.addImm(e64POS, e64POS, 8, aX7)
	}
}

func (g *encGenA64) emitEncodeSwissMap(md *mapDesc, spec swissJITSpec, mapIdx int64) {
	lEmpty := g.a.newLabel()
	lSlow := g.a.newLabel()
	lDone := g.a.newLabel()

	g.a.ldr(aX1, e64WP, 0) // hdr
	g.a.cbz(aX1, lEmpty)
	g.a.ldr(aX2, aX1, 24) // dirLen
	g.a.cbnz(aX2, lSlow)
	g.a.ldr(aX2, aX1, 0) // used
	g.a.cbz(aX2, lEmpty)
	g.a.ldr(aX9, aX1, 16) // dirPtr
	g.a.cbz(aX9, lSlow)

	hdrTags := uint64(md.kTag) | (uint64(md.vTag) << 8)
	if spec.keyWire > 0 && spec.valWire > 0 {
		// Fixed-size K & V: single bounds check for 6 + used*(keyWire+valWire).
		entryWire := spec.keyWire + spec.valWire
		g.emitMulConst(aX3, aX2, entryWire)
		g.a.addImm(aX3, aX3, 6, aX7)
		g.a.subReg(aX4, e64BLEN, e64POS)
		g.a.cmpReg(aX4, aX3)
		g.a.bCond(aLO, g.lNoMem)

		g.a.addReg(aX4, e64BUF, e64POS)
		g.a.movImm(aX3, hdrTags)
		g.a.strh(aX3, aX4, 0)
		g.a.rev32(aX3, aX2)
		g.a.sturw(aX3, aX4, 2)
		g.a.addImm(e64POS, e64POS, 6, aX7)

		g.a.ldr(aX3, aX9, 0) // ctrl
		g.a.movImm(aX8, 0x8080808080808080)
		g.a.bicReg(aX8, aX8, aX3)
		g.a.cbz(aX8, lDone)
		g.a.addImm(aX9, aX9, 8, aX7) // slotsBase

		lLoop := g.a.newLabel()
		g.a.bind(lLoop)
		g.a.rbit(aX1, aX8)
		g.a.clz(aX1, aX1)
		g.a.lsrImm(aX1, aX1, 3)
		g.a.subImm(aX2, aX8, 1, aX7)
		g.a.andReg(aX8, aX8, aX2)
		g.emitSwissSlotAddr(aX10, aX9, aX1, spec.slotStride)
		g.a.addReg(aX4, e64BUF, e64POS)
		if spec.keyWire == 4 {
			g.a.ldrw(aX3, aX10, 0)
			g.a.rev32(aX3, aX3)
			g.a.sturw(aX3, aX4, 0)
		} else {
			g.a.ldr(aX3, aX10, 0)
			g.a.rev64(aX3, aX3)
			g.a.stur(aX3, aX4, 0)
		}
		if spec.valWire == 4 {
			g.a.ldrw(aX3, aX10, uint32(spec.valOff))
			g.a.rev32(aX3, aX3)
			g.a.sturw(aX3, aX4, int32(spec.keyWire))
		} else {
			g.a.ldr(aX3, aX10, uint32(spec.valOff))
			g.a.rev64(aX3, aX3)
			g.a.stur(aX3, aX4, int32(spec.keyWire))
		}
		g.a.addImm(e64POS, e64POS, entryWire, aX7)
		g.a.cbnz(aX8, lLoop)
		g.a.b(lDone)
	} else {
		g.a.subReg(aX4, e64BLEN, e64POS)
		g.a.cmpImm(aX4, 6, aX7)
		g.a.bCond(aLO, g.lNoMem)

		g.a.addReg(aX4, e64BUF, e64POS)
		g.a.movImm(aX3, hdrTags)
		g.a.strh(aX3, aX4, 0)
		g.a.rev32(aX3, aX2)
		g.a.sturw(aX3, aX4, 2)
		g.a.addImm(e64POS, e64POS, 6, aX7)

		g.a.ldr(aX3, aX9, 0) // ctrl
		g.a.movImm(aX8, 0x8080808080808080)
		g.a.bicReg(aX8, aX8, aX3)
		g.a.cbz(aX8, lDone)
		g.a.addImm(aX9, aX9, 8, aX7) // slotsBase

		lLoop := g.a.newLabel()
		g.a.bind(lLoop)
		g.a.rbit(aX1, aX8)
		g.a.clz(aX1, aX1)
		g.a.lsrImm(aX1, aX1, 3)
		g.a.subImm(aX2, aX8, 1, aX7)
		g.a.andReg(aX8, aX8, aX2)
		g.emitSwissSlotAddr(aX10, aX9, aX1, spec.slotStride)
		g.emitEncodeSwissElem(aX10, 0, spec.keyWire)
		g.emitEncodeSwissElem(aX10, spec.valOff, spec.valWire)
		g.a.cbnz(aX8, lLoop)
		g.a.b(lDone)
	}

	g.a.bind(lEmpty)
	g.a.subReg(aX2, e64BLEN, e64POS)
	g.a.cmpImm(aX2, 6, aX7)
	g.a.bCond(aLO, g.lNoMem)
	g.a.addReg(aX2, e64BUF, e64POS)
	g.a.movImm(aX1, hdrTags)
	g.a.strh(aX1, aX2, 0)
	g.a.sturw(aXZR, aX2, 2)
	g.a.addImm(e64POS, e64POS, 6, aX7)
	g.a.b(lDone)

	g.a.bind(lSlow)
	g.a.movImm(aX1, uint64(mapIdx))
	g.a.str(aX1, e64CTX, vm.EncOffArg0)
	lRes := g.a.newLabel()
	g.emitVMExit(vm.ExitEncodeMap, lRes)
	g.a.bind(lRes)
	g.emitLoadCtx()

	g.a.bind(lDone)
}

// --- ARM64 Leaf-Frame Decoder Codegen ---

const (
	d64CTX  = aX19
	d64BUF  = aX20
	d64BLEN = aX21
	d64IC   = aX22
	d64WP   = aX23
	d64SLAB = aX24
	d64SPOS = aX25
	d64SCAP = aX26
	d64ST   = aX27
	d64OBJ  = aX16 // packed: low32=ObjIdx, high32=ObjOff
	d64TAG  = aX17 // current field wire tag
	d64FID  = aX15 // current field ID
)

type decGenA64 struct {
	a        a64Asm
	ir       *decIR
	lbl      []int
	lDone    int
	lEOF     int
	lTypeErr int
	lOverErr int
	lErrOut  int
}

func emitDecoderARM64(ir *decIR) ([]byte, error) {
	n := len(ir.ins)
	g := &decGenA64{
		a: a64Asm{
			words:  make([]uint32, 0, n*6+64),
			labels: make([]int, 0, n/2+16),
			fixups: make([]a64Fixup, 0, n+16),
		},
		ir:  ir,
		lbl: make([]int, n+1),
	}
	for i := range g.lbl {
		g.lbl[i] = -1
	}
	ensureLbl := func(pc int) {
		if pc >= 0 && pc <= len(ir.ins) && g.lbl[pc] < 0 {
			g.lbl[pc] = g.a.newLabel()
		}
	}
	for _, in := range ir.ins {
		switch in.op {
		case dDenseSwitch:
			for _, t := range in.sw {
				if t >= 0 {
					ensureLbl(t)
				}
			}
		case dSparseSwitch:
			half := len(in.sw) / 2
			for _, t := range in.sw[half:] {
				if t >= 0 {
					ensureLbl(t)
				}
			}
		default:
			if in.isBranch() {
				ensureLbl(in.to)
			}
		}
	}
	g.lDone = g.a.newLabel()
	g.lEOF = g.a.newLabel()
	g.lTypeErr = g.a.newLabel()
	g.lOverErr = g.a.newLabel()
	g.lErrOut = g.a.newLabel()

	// Entry prologue.
	g.emitLoadCtx()

	for pc, in := range ir.ins {
		if g.lbl[pc] >= 0 {
			g.a.bind(g.lbl[pc])
		}
		g.emitInstr(in)
	}
	if g.lbl[len(ir.ins)] >= 0 {
		g.a.bind(g.lbl[len(ir.ins)])
	}

	// Normal exit.
	g.a.bind(g.lDone)
	g.emitSaveCtx()
	g.a.movImm(aX0, vm.ExitDone)
	g.a.ret()

	// EOF error (Arg0 already set to missing bytes if desired).
	g.a.bind(g.lEOF)
	g.a.movImm(aX1, vm.ErrEOF)
	g.a.str(aX1, d64CTX, vm.DecOffErrCode)
	g.a.b(g.lErrOut)

	// Type mismatch error (Arg0=expected, Arg1=got).
	g.a.bind(g.lTypeErr)
	g.a.movImm(aX1, vm.ErrTypeMismatch)
	g.a.str(aX1, d64CTX, vm.DecOffErrCode)
	g.a.b(g.lErrOut)

	// Oversized/negative length error.
	g.a.bind(g.lOverErr)
	g.a.movImm(aX1, vm.ErrOversizedAlloc)
	g.a.str(aX1, d64CTX, vm.DecOffErrCode)

	g.a.bind(g.lErrOut)
	g.emitSaveCtx()
	g.a.movImm(aX0, vm.ExitError)
	g.a.ret()

	return g.a.finalize()
}

func (g *decGenA64) emitLoadCtx() {
	g.a.mov(d64CTX, aX0)
	g.a.ldr(d64BUF, d64CTX, vm.DecOffBufPtr)
	g.a.ldr(d64BLEN, d64CTX, vm.DecOffBufLen)
	g.a.ldr(d64IC, d64CTX, vm.DecOffIC)
	g.a.ldr(d64WP, d64CTX, vm.DecOffWP)
	g.a.ldr(d64OBJ, d64CTX, vm.DecOffObjIdx) // loads ObjIdx(lo32) + ObjOff(hi32)
	g.a.ldr(d64SLAB, d64CTX, vm.DecOffSlabPtr)
	g.a.ldr(d64SPOS, d64CTX, vm.DecOffSlabPos)
	g.a.ldr(d64SCAP, d64CTX, vm.DecOffSlabCap)
	g.a.ldr(d64ST, d64CTX, vm.DecOffST)
	g.a.ldr(d64TAG, d64CTX, vm.DecOffTag)
}

func (g *decGenA64) emitSaveCtx() {
	g.a.str(d64IC, d64CTX, vm.DecOffIC)
	g.a.str(d64WP, d64CTX, vm.DecOffWP)
	g.a.str(d64OBJ, d64CTX, vm.DecOffObjIdx)
	g.a.str(d64SPOS, d64CTX, vm.DecOffSlabPos)
	g.a.str(d64ST, d64CTX, vm.DecOffST)
	g.a.str(d64TAG, d64CTX, vm.DecOffTag)
}

func (g *decGenA64) emitVMExit(exitCode uint64, resumeLbl int) {
	g.a.movLabelOffset(aX1, resumeLbl)
	g.a.str(aX1, d64CTX, vm.DecOffResumeOff)
	g.emitSaveCtx()
	g.a.movImm(aX0, exitCode)
	g.a.ret()
}

// emitCheckAvail checks IC + n <= BLEN, else jumps to lEOF.
func (g *decGenA64) emitCheckAvail(n int64) {
	g.a.addImm(aX1, d64IC, n, aX2)
	g.a.cmpReg(aX1, d64BLEN)
	g.a.bCond(aHI, g.lEOF)
}

// emitCheckWriteCap ensures WriteLen < WriteCap, else flushes slab & retries retryLbl.
func (g *decGenA64) emitCheckWriteCap(retryLbl int) {
	lOk := g.a.newLabel()
	g.a.ldr(aX10, d64CTX, vm.DecOffWriteLen)
	g.a.ldr(aX11, d64CTX, vm.DecOffWriteCap)
	g.a.cmpReg(aX10, aX11)
	g.a.bCond(aLO, lOk)
	g.a.str(aXZR, d64CTX, vm.DecOffArg0)
	g.a.movImm(aX10, 1)
	g.a.str(aX10, d64CTX, vm.DecOffArg1)
	lReload := g.a.newLabel()
	g.emitVMExit(vm.ExitFlushSlab, lReload)
	g.a.bind(lReload)
	g.emitLoadCtx()
	g.a.b(retryLbl)
	g.a.bind(lOk)
}

// emitCheckWriteCapIfNotFresh skips WriteCap check when d64OBJ has ObjFreshBit set
// or when the target pointer slot [d64WP+0] is nil (direct store needs 0 WriteCap).
func (g *decGenA64) emitCheckWriteCapIfNotFresh(retryLbl int) {
	lFresh := g.a.newLabel()
	g.a.tbnz(d64OBJ, 31, lFresh)
	g.a.ldr(aX10, d64WP, 0)
	g.a.cbz(aX10, lFresh)
	g.emitCheckWriteCap(retryLbl)
	g.a.bind(lFresh)
}

// emitStoreOrAppendPtr writes ptrReg directly to [d64WP+0] if d64OBJ has ObjFreshBit set
// or if [d64WP+0] is nil (safe under Go's hybrid write barrier since deletion of nil is a
// no-op and all JIT target bases are rooted on runDecode's stack). Otherwise appends
// PtrWrite(srcFlag, srcOffReg). Clobbers aX10..aX12.
func (g *decGenA64) emitStoreOrAppendPtr(ptrReg a64Reg, srcFlag uint32, srcOffReg a64Reg) {
	lDirect := g.a.newLabel()
	lSlow := g.a.newLabel()
	lDone := g.a.newLabel()
	g.a.tbnz(d64OBJ, 31, lDirect)
	g.a.ldr(aX10, d64WP, 0)
	g.a.cbnz(aX10, lSlow)
	g.a.bind(lDirect)
	g.a.str(ptrReg, d64WP, 0)
	g.a.b(lDone)
	g.a.bind(lSlow)
	g.emitAppendPtrWrite(srcFlag, srcOffReg)
	g.a.bind(lDone)
}

// emitAppendPtrWrite appends PtrWrite{d64OBJ(ObjIdx,ObjOff), srcFlag, srcOffReg} to ctx.InlineWrites.
// Caller MUST have verified WriteLen < WriteCap beforehand. Clobbers aX10..aX12.
func (g *decGenA64) emitAppendPtrWrite(srcFlag uint32, srcOffReg a64Reg) {
	g.a.ldr(aX10, d64CTX, vm.DecOffWriteLen)
	g.a.addImm(aX11, d64CTX, vm.DecOffInlineWrites, aX12)
	g.a.lslImm(aX12, aX10, 4) // wlen * 16
	g.a.addReg(aX11, aX11, aX12)
	g.a.str(d64OBJ, aX11, vm.PtrWriteObjIdx) // writes ObjIdx + FieldOff together!
	g.a.movImm(aX12, uint64(srcFlag))
	g.a.strw(aX12, aX11, vm.PtrWriteSrcFlag)
	g.a.strw(srcOffReg, aX11, vm.PtrWriteSrcOff)
	g.a.addImm(aX10, aX10, 1, aX12)
	g.a.str(aX10, d64CTX, vm.DecOffWriteLen)
}

// emitAppendPtrWriteReg is like emitAppendPtrWrite but takes srcFlag in a register.
// Clobbers aX10..aX12 (must not alias srcFlagReg or srcOffReg).
func (g *decGenA64) emitAppendPtrWriteReg(srcFlagReg, srcOffReg a64Reg) {
	g.a.ldr(aX10, d64CTX, vm.DecOffWriteLen)
	g.a.addImm(aX11, d64CTX, vm.DecOffInlineWrites, aX12)
	g.a.lslImm(aX12, aX10, 4) // wlen * 16
	g.a.addReg(aX11, aX11, aX12)
	g.a.str(d64OBJ, aX11, vm.PtrWriteObjIdx)
	g.a.strw(srcFlagReg, aX11, vm.PtrWriteSrcFlag)
	g.a.strw(srcOffReg, aX11, vm.PtrWriteSrcOff)
	g.a.addImm(aX10, aX10, 1, aX12)
	g.a.str(aX10, d64CTX, vm.DecOffWriteLen)
}

// emitStoreScalarAt stores valReg (goSize=1,2,4,8) at [d64WP + off]. Clobbers aX5, aX7 if off is out of range.
func (g *decGenA64) emitStoreScalarAt(valReg a64Reg, goSize, off int64) {
	base := d64WP
	immOff := uint32(0)
	if off >= 0 && off%goSize == 0 && off/goSize < 4096 {
		immOff = uint32(off)
	} else {
		g.a.addImm(aX5, d64WP, off, aX7)
		base = aX5
	}
	switch goSize {
	case 1:
		g.a.strb(valReg, base, immOff)
	case 2:
		g.a.strh(valReg, base, immOff)
	case 4:
		g.a.strw(valReg, base, immOff)
	case 8:
		g.a.str(valReg, base, immOff)
	}
}

// emitInlineCopy copies lenReg bytes from srcReg to dstReg (clobbers aX4, aX7, V0, V1).
func (g *decGenA64) emitInlineCopy(dstReg, srcReg, lenReg a64Reg) {
	emitInlineCopyA64(&g.a, dstReg, srcReg, lenReg)
}

// emitLoadDecStackBase loads active DecFrame stack base into dst (deriving inline stack from d64CTX if StackPtr==0).
func (g *decGenA64) emitLoadDecStackBase(dst, scratch a64Reg) {
	lHave := g.a.newLabel()
	g.a.ldr(dst, d64CTX, vm.DecOffStackPtr)
	g.a.cbnz(dst, lHave)
	g.a.addImm(dst, d64CTX, vm.DecOffInlineStack, scratch)
	g.a.bind(lHave)
}

// emitTopFrameAddr computes aX9 = StackBase + (ST - 1) * 24. Clobbers aX8, aX9.
func (g *decGenA64) emitTopFrameAddr() {
	g.a.subImm(aX8, d64ST, 1, aX9)
	g.a.lslImm(aX9, aX8, 1)   // 2*(ST-1)
	g.a.addReg(aX8, aX8, aX9) // 3*(ST-1)
	g.a.lslImm(aX8, aX8, 3)   // 24*(ST-1)
	g.emitLoadDecStackBase(aX9, aX7)
	g.a.addReg(aX9, aX9, aX8)
}

func (g *decGenA64) emitInstr(in decInstr) {
	switch in.op {
	case dNop:
		return
	case dHalt:
		g.a.b(g.lDone)
	case dGoto:
		g.a.b(g.lbl[in.to])
	case dScalar:
		g.emitCheckAvail(in.iv)
		switch in.iv {
		case 1:
			g.a.ldrbReg(aX1, d64BUF, d64IC)
			g.a.strb(aX1, d64WP, 0)
		case 2:
			g.a.ldrhReg(aX1, d64BUF, d64IC)
			g.a.rev16(aX1, aX1)
			g.a.strh(aX1, d64WP, 0)
		case 4:
			g.a.ldrwReg(aX1, d64BUF, d64IC)
			g.a.rev32(aX1, aX1)
			g.a.strw(aX1, d64WP, 0)
		case 8:
			g.a.ldrReg(aX1, d64BUF, d64IC)
			g.a.rev64(aX1, aX1)
			g.a.str(aX1, d64WP, 0)
		}
		g.a.addImm(d64IC, d64IC, in.iv, aX2)
	case dEnum:
		g.emitCheckAvail(4)
		g.a.ldrwReg(aX1, d64BUF, d64IC)
		g.a.rev32(aX1, aX1)
		g.a.sxtw(aX1, aX1)
		g.a.str(aX1, d64WP, 0)
		g.a.addImm(d64IC, d64IC, 4, aX2)
	case dScalarAt:
		wireSize := int64(in.uv)
		goSize := wireSize
		if in.aux == 1 {
			goSize = 8
		}
		g.emitCheckAvail(wireSize)
		switch {
		case wireSize == 1:
			g.a.ldrbReg(aX1, d64BUF, d64IC)
		case wireSize == 2:
			g.a.ldrhReg(aX1, d64BUF, d64IC)
			g.a.rev16(aX1, aX1)
		case wireSize == 4 && in.aux == 0:
			g.a.ldrwReg(aX1, d64BUF, d64IC)
			g.a.rev32(aX1, aX1)
		case wireSize == 4 && in.aux == 1:
			g.a.ldrwReg(aX1, d64BUF, d64IC)
			g.a.rev32(aX1, aX1)
			g.a.sxtw(aX1, aX1)
		case wireSize == 8:
			g.a.ldrReg(aX1, d64BUF, d64IC)
			g.a.rev64(aX1, aX1)
		}
		g.emitStoreScalarAt(aX1, goSize, in.iv)
		g.a.addImm(d64IC, d64IC, wireSize, aX2)
	case dScalarPtr:
		// Allocate aligned scalar from noscan slab + decode + PtrWrite. Zero VM-Exit on fast path!
		goSize := in.iv
		if in.aux == 1 { // enum -> int64
			goSize = 8
		}
		align := goSize
		lRetry := g.a.newLabel()
		lHasSlab := g.a.newLabel()
		g.a.bind(lRetry)
		g.emitCheckAvail(in.iv)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		// Align SlabPos up to align: aligned = (SPOS + align - 1) &^ (align - 1)
		if align > 1 {
			g.a.addImm(aX1, d64SPOS, align-1, aX7)
			g.a.movImm(aX2, uint64(align-1))
			g.a.bicReg(aX1, aX1, aX2)
		} else {
			g.a.mov(aX1, d64SPOS)
		}
		g.a.addImm(aX2, aX1, goSize, aX7) // newEnd
		g.a.cmpReg(aX2, d64SCAP)
		g.a.bCond(aLS, lHasSlab)
		// Refill slab and retry.
		g.a.movImm(aX3, uint64(goSize))
		g.a.str(aX3, d64CTX, vm.DecOffArg0)
		g.a.movImm(aX3, uint64(align))
		g.a.str(aX3, d64CTX, vm.DecOffArg1)
		lReload := g.a.newLabel()
		g.emitVMExit(vm.ExitFlushSlab, lReload)
		g.a.bind(lReload)
		g.emitLoadCtx()
		g.a.b(lRetry)

		g.a.bind(lHasSlab)
		g.a.mov(d64SPOS, aX2)         // advance SlabPos
		g.a.addReg(aX3, d64SLAB, aX1) // dst = SlabPtr + alignedOff
		// Decode wire scalar into [aX3].
		switch {
		case in.iv == 1:
			g.a.ldrbReg(aX4, d64BUF, d64IC)
			g.a.strb(aX4, aX3, 0)
		case in.iv == 2:
			g.a.ldrhReg(aX4, d64BUF, d64IC)
			g.a.rev16(aX4, aX4)
			g.a.strh(aX4, aX3, 0)
		case in.iv == 4 && in.aux == 0:
			g.a.ldrwReg(aX4, d64BUF, d64IC)
			g.a.rev32(aX4, aX4)
			g.a.strw(aX4, aX3, 0)
		case in.iv == 4 && in.aux == 1:
			g.a.ldrwReg(aX4, d64BUF, d64IC)
			g.a.rev32(aX4, aX4)
			g.a.sxtw(aX4, aX4)
			g.a.str(aX4, aX3, 0)
		case in.iv == 8:
			g.a.ldrReg(aX4, d64BUF, d64IC)
			g.a.rev64(aX4, aX4)
			g.a.str(aX4, aX3, 0)
		}
		g.a.addImm(d64IC, d64IC, in.iv, aX7)
		g.emitStoreOrAppendPtr(aX3, vm.SrcSlab, aX1)
	case dStr:
		// Aux: 0=str, 1=bin, 2=str_nocopy, 3=bin_nocopy
		isBin := in.aux&1 != 0
		isNoCopy := in.aux&2 != 0
		lRetry := g.a.newLabel()
		lZero := g.a.newLabel()
		lDone := g.a.newLabel()
		g.a.bind(lRetry)
		g.emitCheckAvail(4)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		// Peek 4B BE length into aX1 (signed int32 -> int64).
		g.a.ldrwReg(aX1, d64BUF, d64IC)
		g.a.rev32(aX1, aX1)
		g.a.sxtw(aX1, aX1)
		g.a.cmpImm(aX1, 0, aX7)
		g.a.bCond(aLT, g.lOverErr)
		// Check IC + 4 + len <= BLEN.
		g.a.addImm(aX2, d64IC, 4, aX7)
		g.a.addReg(aX3, aX2, aX1)
		g.a.cmpReg(aX3, d64BLEN)
		g.a.bCond(aHI, g.lEOF)
		g.a.cbz(aX1, lZero)

		if isNoCopy {
			// Zero-copy: point directly into input buffer at aX2 = IC + 4!
			g.a.str(aX1, d64WP, 8)
			if isBin {
				g.a.str(aX1, d64WP, 16)
			}
			g.a.mov(d64IC, aX3)
			lDirectNC := g.a.newLabel()
			lSlowNC := g.a.newLabel()
			g.a.tbnz(d64OBJ, 31, lDirectNC)
			g.a.ldr(aX10, d64WP, 0)
			g.a.cbnz(aX10, lSlowNC)
			g.a.bind(lDirectNC)
			g.a.addReg(aX4, d64BUF, aX2)
			g.a.str(aX4, d64WP, 0)
			g.a.b(lDone)
			g.a.bind(lSlowNC)
			g.emitAppendPtrWrite(vm.SrcBuf, aX2)
			g.a.b(lDone)
		} else {
			lCheckSlab := g.a.newLabel()
			lHasSlab := g.a.newLabel()
			g.a.cmpImm(aX1, defaultSlabSize/2, aX7)
			g.a.bCond(aLS, lCheckSlab)
			// Large string/binary (> 2 KiB): exact-size direct alloc without disturbing slab.buf.
			g.a.str(aX1, d64CTX, vm.DecOffArg0)
			if isBin {
				g.a.movImm(aX5, 1)
			} else {
				g.a.movImm(aX5, 0)
			}
			g.a.str(aX5, d64CTX, vm.DecOffArg1)
			lLargeResume := g.a.newLabel()
			g.emitVMExit(vm.ExitAllocLargeStr, lLargeResume)
			g.a.bind(lLargeResume)
			g.emitLoadCtx()
			g.a.b(lDone)

			g.a.bind(lCheckSlab)
			g.a.addReg(aX4, d64SPOS, aX1)
			g.a.cmpReg(aX4, d64SCAP)
			g.a.bCond(aLS, lHasSlab)
			// Refill slab with at least aX1 bytes and retry.
			g.a.str(aX1, d64CTX, vm.DecOffArg0)
			g.a.movImm(aX5, 1)
			g.a.str(aX5, d64CTX, vm.DecOffArg1)
			lReload := g.a.newLabel()
			g.emitVMExit(vm.ExitFlushSlab, lReload)
			g.a.bind(lReload)
			g.emitLoadCtx()
			g.a.b(lRetry)

			g.a.bind(lHasSlab)
			g.a.mov(aX8, d64SPOS)         // saved slabOff
			g.a.mov(d64SPOS, aX4)         // advance SlabPos
			g.a.str(aX1, d64WP, 8)        // len
			if isBin {
				g.a.str(aX1, d64WP, 16)   // cap
			}
			g.a.addReg(aX9, d64BUF, aX2)  // src = BufPtr + IC + 4
			g.a.addReg(aX10, d64SLAB, aX8) // dst = SlabPtr + slabOff
			g.a.mov(d64IC, aX3)           // advance IC past string body
			g.emitInlineCopy(aX10, aX9, aX1)
			lDirectStr := g.a.newLabel()
			lSlowStr := g.a.newLabel()
			g.a.tbnz(d64OBJ, 31, lDirectStr)
			g.a.ldr(aX10, d64WP, 0)
			g.a.cbnz(aX10, lSlowStr)
			g.a.bind(lDirectStr)
			g.a.addReg(aX4, d64SLAB, aX8)
			g.a.str(aX4, d64WP, 0)
			g.a.b(lDone)
			g.a.bind(lSlowStr)
			g.emitAppendPtrWrite(vm.SrcSlab, aX8)
			g.a.b(lDone)
		}

		// Zero-length string ("") or binary ([]byte{}).
		g.a.bind(lZero)
		if isBin {
			g.emitCheckWriteCap(lRetry)
			g.a.addImm(d64IC, d64IC, 4, aX7)
			g.a.str(aXZR, d64WP, 8)
			g.a.str(aXZR, d64WP, 16)
			g.emitAppendPtrWrite(vm.SrcZeroSlice, aXZR)
		} else {
			g.a.addImm(d64IC, d64IC, 4, aX7)
			g.a.str(aXZR, d64WP, 8)
			g.emitStoreOrAppendPtr(aXZR, vm.SrcNil, aXZR)
		}
		g.a.bind(lDone)
	case dStrPtr:
		// Inline zero-VM-exit *string decode: allocates bytes in noscanSlab and string header slot in StrSlab.
		lRetry := g.a.newLabel()
		lHasStrSlot := g.a.newLabel()
		lZero := g.a.newLabel()
		lHasSlab := g.a.newLabel()
		lDone := g.a.newLabel()
		g.a.bind(lRetry)
		g.emitCheckAvail(4)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		// Ensure StrSlab has 16 bytes for the string header slot.
		g.a.ldr(aX5, d64CTX, vm.DecOffStrSlabPos)
		g.a.ldr(aX6, d64CTX, vm.DecOffStrSlabCap)
		g.a.addImm(aX4, aX5, 16, aX7)
		g.a.cmpReg(aX4, aX6)
		g.a.bCond(aLS, lHasStrSlot)
		lReloadStr := g.a.newLabel()
		g.emitVMExit(vm.ExitFlushStrSlab, lReloadStr)
		g.a.bind(lReloadStr)
		g.emitLoadCtx()
		g.a.b(lRetry)

		g.a.bind(lHasStrSlot)
		// Peek 4B BE length into aX1 (signed int32 -> int64).
		g.a.ldrwReg(aX1, d64BUF, d64IC)
		g.a.rev32(aX1, aX1)
		g.a.sxtw(aX1, aX1)
		g.a.cmpImm(aX1, 0, aX7)
		g.a.bCond(aLT, g.lOverErr)
		// Check IC + 4 + len <= BLEN.
		g.a.addImm(aX2, d64IC, 4, aX7)
		g.a.addReg(aX3, aX2, aX1)
		g.a.cmpReg(aX3, d64BLEN)
		g.a.bCond(aHI, g.lEOF)
		g.a.cbz(aX1, lZero)

		// Large *string (> 2 KiB): exact-size direct alloc without disturbing slab.buf.
		lCheckSlabPtr := g.a.newLabel()
		g.a.cmpImm(aX1, defaultSlabSize/2, aX7)
		g.a.bCond(aLS, lCheckSlabPtr)
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		g.a.movImm(aX7, 2)
		g.a.str(aX7, d64CTX, vm.DecOffArg1)
		lLargePtrResume := g.a.newLabel()
		g.emitVMExit(vm.ExitAllocLargeStr, lLargePtrResume)
		g.a.bind(lLargePtrResume)
		g.emitLoadCtx()
		g.a.b(lDone)

		g.a.bind(lCheckSlabPtr)
		// Check noscan slab capacity for len bytes.
		g.a.addReg(aX6, d64SPOS, aX1)
		g.a.cmpReg(aX6, d64SCAP)
		g.a.bCond(aLS, lHasSlab)
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		g.a.movImm(aX7, 1)
		g.a.str(aX7, d64CTX, vm.DecOffArg1)
		lReloadSlab := g.a.newLabel()
		g.emitVMExit(vm.ExitFlushSlab, lReloadSlab)
		g.a.bind(lReloadSlab)
		g.emitLoadCtx()
		g.a.b(lRetry)

		g.a.bind(lHasSlab)
		// Commit StrSlabPos += 16 and store string len at [StrSlabPtr + slotOff + 8].
		g.a.str(aX4, d64CTX, vm.DecOffStrSlabPos)
		g.a.ldr(aX7, d64CTX, vm.DecOffStrSlabPtr)
		g.a.addReg(aX7, aX7, aX5) // slot = StrSlabPtr + slotOff
		g.a.str(aX1, aX7, 8)
		g.a.mov(aX8, d64SPOS) // saved slabOff
		g.a.mov(d64SPOS, aX6) // advance SlabPos
		lDirectSP := g.a.newLabel()
		lSlowSP := g.a.newLabel()
		lCopySP := g.a.newLabel()
		g.a.tbnz(d64OBJ, 31, lDirectSP)
		g.a.ldr(aX10, d64WP, 0)
		g.a.cbnz(aX10, lSlowSP)
		g.a.bind(lDirectSP)
		g.a.addReg(aX10, d64SLAB, aX8) // dst = SlabPtr + slabOff
		g.a.str(aX10, aX7, 0)          // slot.data = dst
		g.a.str(aX7, d64WP, 0)         // *WP = slot
		g.a.b(lCopySP)
		g.a.bind(lSlowSP)
		// Encode SrcFlag = ((slotOff >> 4) << 8) | SrcStrSlot = (slotOff << 4) | SrcStrSlot.
		g.a.lslImm(aX5, aX5, 4)
		g.a.addImm(aX5, aX5, int64(vm.SrcStrSlot), aX7)
		g.emitAppendPtrWriteReg(aX5, aX8)
		g.a.addReg(aX10, d64SLAB, aX8) // dst = SlabPtr + slabOff
		g.a.bind(lCopySP)
		g.a.addReg(aX9, d64BUF, aX2) // src = BufPtr + IC + 4
		g.a.mov(d64IC, aX3)          // advance IC past string body
		g.emitInlineCopy(aX10, aX9, aX1)
		g.a.b(lDone)

		// Zero-length *string ("").
		g.a.bind(lZero)
		g.a.str(aX4, d64CTX, vm.DecOffStrSlabPos)
		g.a.ldr(aX7, d64CTX, vm.DecOffStrSlabPtr)
		g.a.addReg(aX7, aX7, aX5)
		g.a.str(aXZR, aX7, 8)
		g.a.addImm(d64IC, d64IC, 4, aX8)
		lDirectSPZ := g.a.newLabel()
		lSlowSPZ := g.a.newLabel()
		g.a.tbnz(d64OBJ, 31, lDirectSPZ)
		g.a.ldr(aX10, d64WP, 0)
		g.a.cbnz(aX10, lSlowSPZ)
		g.a.bind(lDirectSPZ)
		g.a.str(aXZR, aX7, 0)
		g.a.str(aX7, d64WP, 0)
		g.a.b(lDone)
		g.a.bind(lSlowSPZ)
		g.a.lslImm(aX5, aX5, 4)
		g.a.addImm(aX5, aX5, int64(vm.SrcStrSlotEmpty), aX7)
		g.emitAppendPtrWriteReg(aX5, aXZR)
		g.a.bind(lDone)
	case dPrimList:
		// 5B header (tag + BE cnt) + inline noscan slab alloc + tight native decode loop!
		wireSize := in.iv
		goSize := wireSize
		if in.aux == 1 { // enum -> int64
			goSize = 8
		}
		align := goSize
		lRetry := g.a.newLabel()
		lZero := g.a.newLabel()
		lHasSlab := g.a.newLabel()
		lLoop := g.a.newLabel()
		lDone := g.a.newLabel()

		g.a.bind(lRetry)
		g.emitCheckAvail(5)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		// Check element wire tag.
		g.a.ldrbReg(aX1, d64BUF, d64IC)
		g.a.cmpImm(aX1, uint64(in.uv)&0xff, aX7)
		lTagOk := g.a.newLabel()
		g.a.bCond(aEQ, lTagOk)
		g.a.movImm(aX2, uint64(in.uv)&0xff)
		g.a.str(aX2, d64CTX, vm.DecOffArg0)
		g.a.str(aX1, d64CTX, vm.DecOffArg1)
		g.a.b(g.lTypeErr)
		g.a.bind(lTagOk)

		// Read 4B BE count.
		g.a.addImm(aX2, d64IC, 1, aX7)
		g.a.ldrwReg(aX1, d64BUF, aX2)
		g.a.rev32(aX1, aX1)
		g.a.sxtw(aX1, aX1) // cnt
		g.a.cmpImm(aX1, 0, aX7)
		g.a.bCond(aLT, g.lOverErr)
		g.a.cbz(aX1, lZero)

		// Compute wireBytes = cnt * wireSize and check IC + 5 + wireBytes <= BLEN.
		switch wireSize {
		case 1:
			g.a.mov(aX2, aX1)
		case 2:
			g.a.lslImm(aX2, aX1, 1)
		case 4:
			g.a.lslImm(aX2, aX1, 2)
		case 8:
			g.a.lslImm(aX2, aX1, 3)
		}
		g.a.addImm(aX3, d64IC, 5, aX7)
		g.a.addReg(aX4, aX3, aX2) // endIC
		g.a.cmpReg(aX4, d64BLEN)
		g.a.bCond(aHI, g.lEOF)

		// Compute goBytes = cnt * goSize and check slab capacity.
		switch goSize {
		case 1:
			g.a.mov(aX5, aX1)
		case 2:
			g.a.lslImm(aX5, aX1, 1)
		case 4:
			g.a.lslImm(aX5, aX1, 2)
		case 8:
			g.a.lslImm(aX5, aX1, 3)
		}
		if align > 1 {
			g.a.addImm(aX8, d64SPOS, align-1, aX7)
			g.a.movImm(aX6, uint64(align-1))
			g.a.bicReg(aX8, aX8, aX6)
		} else {
			g.a.mov(aX8, d64SPOS)
		}
		g.a.addReg(aX6, aX8, aX5) // newSlabPos
		g.a.cmpReg(aX6, d64SCAP)
		g.a.bCond(aLS, lHasSlab)
		g.a.str(aX5, d64CTX, vm.DecOffArg0)
		g.a.movImm(aX9, uint64(align))
		g.a.str(aX9, d64CTX, vm.DecOffArg1)
		lReload := g.a.newLabel()
		g.emitVMExit(vm.ExitFlushSlab, lReload)
		g.a.bind(lReload)
		g.emitLoadCtx()
		g.a.b(lRetry)

		g.a.bind(lHasSlab)
		g.a.mov(d64SPOS, aX6)
		g.a.str(aX1, d64WP, 8)        // slice len
		g.a.str(aX1, d64WP, 16)       // slice cap
		g.a.addReg(aX9, d64BUF, aX3)  // src = BufPtr + IC + 5
		g.a.addReg(aX10, d64SLAB, aX8) // dst = SlabPtr + alignedOff
		g.a.mov(d64IC, aX4)           // advance IC
		if wireSize == 1 {
			g.emitInlineCopy(aX10, aX9, aX1)
		} else if wireSize == 8 || (wireSize == 4 && in.aux == 0) || wireSize == 2 {
			emitSIMDBswapA64(&g.a, aX10, aX9, aX1, wireSize)
		} else {
			g.a.bind(lLoop)
			g.a.ldrw(aX4, aX9, 0)
			g.a.rev32(aX4, aX4)
			g.a.sxtw(aX4, aX4)
			g.a.str(aX4, aX10, 0)
			g.a.addImm(aX9, aX9, 4, aX7)
			g.a.addImm(aX10, aX10, 8, aX7)
			g.a.subImm(aX1, aX1, 1, aX7)
			g.a.cbnz(aX1, lLoop)
		}
		lDirectPL := g.a.newLabel()
		lSlowPL := g.a.newLabel()
		g.a.tbnz(d64OBJ, 31, lDirectPL)
		g.a.ldr(aX10, d64WP, 0)
		g.a.cbnz(aX10, lSlowPL)
		g.a.bind(lDirectPL)
		g.a.addReg(aX4, d64SLAB, aX8)
		g.a.str(aX4, d64WP, 0)
		g.a.b(lDone)
		g.a.bind(lSlowPL)
		g.emitAppendPtrWrite(vm.SrcSlab, aX8)
		g.a.b(lDone)

		g.a.bind(lZero)
		g.emitCheckWriteCap(lRetry)
		g.a.addImm(d64IC, d64IC, 5, aX7)
		g.a.str(aXZR, d64WP, 8)
		g.a.str(aXZR, d64WP, 16)
		g.emitAppendPtrWrite(vm.SrcZeroSlice, aXZR)
		g.a.bind(lDone)
	case dSeek:
		g.a.addImm(d64WP, d64WP, in.iv, aX1)
		// Update high 32 bits (ObjOff) of d64OBJ without touching low 32 bits (ObjIdx).
		g.a.movImm(aX1, uint64(in.iv)<<32)
		g.a.addReg(d64OBJ, d64OBJ, aX1)
	case dPush:
		lRetry := g.a.newLabel()
		lOk := g.a.newLabel()
		g.a.bind(lRetry)
		g.a.ldr(aX1, d64CTX, vm.DecOffStackCap)
		g.a.cmpReg(d64ST, aX1)
		g.a.bCond(aLO, lOk)
		lReload := g.a.newLabel()
		g.emitVMExit(vm.ExitGrowStack, lReload)
		g.a.bind(lReload)
		g.emitLoadCtx()
		g.a.b(lRetry)
		g.a.bind(lOk)
		g.a.lslImm(aX1, d64ST, 1)
		g.a.addReg(aX1, aX1, d64ST) // 3*ST
		g.a.lslImm(aX1, aX1, 3)     // 24*ST
		g.emitLoadDecStackBase(aX2, aX3)
		g.a.addReg(aX2, aX2, aX1)
		g.a.str(d64WP, aX2, vm.DecFrameWP)
		g.a.str(d64OBJ, aX2, vm.DecFrameObjIdx)
		g.a.str(aXZR, aX2, vm.DecFrameCounter)
		g.a.addImm(d64ST, d64ST, 1, aX3)
	case dPop:
		g.a.subImm(d64ST, d64ST, 1, aX3)
		g.a.lslImm(aX1, d64ST, 1)
		g.a.addReg(aX1, aX1, d64ST)
		g.a.lslImm(aX1, aX1, 3)
		g.emitLoadDecStackBase(aX2, aX3)
		g.a.addReg(aX2, aX2, aX1)
		g.a.ldr(d64WP, aX2, vm.DecFrameWP)
		g.a.ldr(d64OBJ, aX2, vm.DecFrameObjIdx)
	case dDerefAlloc:
		if dd := g.ir.derefTypes[in.iv]; dd.inArena {
			lSlow := g.a.newLabel()
			lDone := g.a.newLabel()
			// Fast path: *dst == nil && ArenaPtr != 0 && slot unused
			g.a.ldr(aX1, d64WP, 0)
			g.a.cbnz(aX1, lSlow)
			g.a.ldr(aX2, d64CTX, vm.DecOffArenaPtr)
			g.a.cbz(aX2, lSlow)
			g.a.ldr(aX3, d64CTX, vm.DecOffArenaUsed)
			g.a.movImm(aX4, uint64(1)<<dd.arenaSlot)
			g.a.andReg(aX5, aX3, aX4)
			g.a.cbnz(aX5, lSlow)
			g.a.orrReg(aX3, aX3, aX4)
			g.a.str(aX3, d64CTX, vm.DecOffArenaUsed)
			g.a.movImm(aX5, uint64(dd.arenaOff))
			g.a.addReg(aX6, aX2, aX5)
			g.a.str(aX6, d64WP, 0) // *dst == nil verified above; arenaBase rooted on runDecode stack.
			g.a.mov(d64WP, aX6)
			g.a.lslImm(aX5, aX5, 32)
			g.a.movImm(aX6, uint64(vm.ObjArena))
			g.a.addReg(d64OBJ, aX5, aX6)
			g.a.b(lDone)

			g.a.bind(lSlow)
			g.a.movImm(aX1, uint64(in.iv))
			g.a.str(aX1, d64CTX, vm.DecOffArg0)
			lRes := g.a.newLabel()
			g.emitVMExit(vm.ExitDerefAlloc, lRes)
			g.a.bind(lRes)
			g.emitLoadCtx()
			g.a.bind(lDone)
		} else {
			g.a.movImm(aX1, uint64(in.iv))
			g.a.str(aX1, d64CTX, vm.DecOffArg0)
			lRes := g.a.newLabel()
			g.emitVMExit(vm.ExitDerefAlloc, lRes)
			g.a.bind(lRes)
			g.emitLoadCtx()
		}
	case dAllocSlice:
		g.emitCheckAvail(5)
		g.a.ldrbReg(aX1, d64BUF, d64IC)
		g.a.cmpImm(aX1, uint64(in.uv)&0xff, aX7)
		lTagOk := g.a.newLabel()
		g.a.bCond(aEQ, lTagOk)
		g.a.movImm(aX2, uint64(in.uv)&0xff)
		g.a.str(aX2, d64CTX, vm.DecOffArg0)
		g.a.str(aX1, d64CTX, vm.DecOffArg1)
		g.a.b(g.lTypeErr)
		g.a.bind(lTagOk)
		g.a.addImm(aX2, d64IC, 1, aX7)
		g.a.ldrwReg(aX1, d64BUF, aX2)
		g.a.rev32(aX1, aX1)
		g.a.sxtw(aX1, aX1)
		g.a.cmpImm(aX1, 0, aX7)
		g.a.bCond(aLT, g.lOverErr)
		g.a.addImm(d64IC, d64IC, 5, aX7)

		lSlow := g.a.newLabel()
		lDone := g.a.newLabel()
		lNonZero := g.a.newLabel()
		g.a.cbnz(aX1, lNonZero)
		// cnt == 0 fast path: non-nil empty slice without VM-Exit.
		g.a.ldr(aX2, d64CTX, vm.DecOffWriteLen)
		g.a.ldr(aX3, d64CTX, vm.DecOffWriteCap)
		g.a.cmpReg(aX2, aX3)
		g.a.bCond(aHS, lSlow)
		g.a.str(aXZR, d64WP, 8)
		g.a.str(aXZR, d64WP, 16)
		g.emitAppendPtrWrite(vm.SrcZeroSlice, aXZR)
		g.emitTopFrameAddr()
		g.a.str(aXZR, aX9, vm.DecFrameCounter)
		g.a.b(lDone)

		g.a.bind(lNonZero)
		if in.aux == 1 {
			// []string fast path: allocate directly from StrSlab without VM-Exit!
			g.a.subReg(aX2, d64BLEN, d64IC)
			g.a.cmpReg(aX1, aX2)
			g.a.bCond(aHI, lSlow)
			lWCapOk := g.a.newLabel()
			g.a.tbnz(d64OBJ, 31, lWCapOk)
			g.a.ldr(aX2, d64WP, 0)
			g.a.cbz(aX2, lWCapOk)
			g.a.ldr(aX2, d64CTX, vm.DecOffWriteLen)
			g.a.ldr(aX3, d64CTX, vm.DecOffWriteCap)
			g.a.cmpReg(aX2, aX3)
			g.a.bCond(aHS, lSlow)
			g.a.bind(lWCapOk)
			g.a.lslImm(aX2, aX1, 4) // cnt * 16
			g.a.ldr(aX3, d64CTX, vm.DecOffStrSlabPos)
			g.a.ldr(aX4, d64CTX, vm.DecOffStrSlabCap)
			g.a.addReg(aX6, aX3, aX2)
			g.a.cmpReg(aX6, aX4)
			g.a.bCond(aHI, lSlow)
			g.a.ldr(aX5, d64CTX, vm.DecOffStrSlabPtr)
			g.a.str(aX6, d64CTX, vm.DecOffStrSlabPos)
			g.a.str(aX1, d64WP, 8)
			g.a.str(aX1, d64WP, 16)
			g.a.addReg(aX4, aX5, aX3)
			g.emitStoreOrAppendPtr(aX4, vm.SrcStrSlice, aX3)
			g.a.mov(d64WP, aX4)
			g.a.lslImm(aX3, aX3, 32)
			g.a.movImm(aX2, uint64(vm.ObjStrSlab))
			g.a.addReg(d64OBJ, aX3, aX2)
			g.emitTopFrameAddr()
			g.a.str(aX1, aX9, vm.DecFrameCounter)
			g.a.b(lDone)
		}

		g.a.bind(lSlow)
		g.a.movImm(aX3, uint64(in.iv))
		g.a.str(aX3, d64CTX, vm.DecOffArg0)
		g.a.str(aX1, d64CTX, vm.DecOffArg1)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitAllocSlice, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
		g.a.bind(lDone)
	case dListIfZero:
		g.emitTopFrameAddr()
		g.a.ldr(aX1, aX9, vm.DecFrameCounter)
		g.a.cbz(aX1, g.lbl[in.to])
	case dListNext:
		lDone := g.a.newLabel()
		g.emitTopFrameAddr()
		g.a.ldr(aX1, aX9, vm.DecFrameCounter)
		g.a.subImm(aX1, aX1, 1, aX7)
		g.a.cbz(aX1, lDone)
		g.a.str(aX1, aX9, vm.DecFrameCounter)
		g.a.addImm(d64WP, d64WP, in.iv, aX7)
		g.a.movImm(aX2, uint64(in.iv)<<32)
		g.a.addReg(d64OBJ, d64OBJ, aX2)
		// Cooperative yield check.
		g.a.ldr(aX3, d64CTX, vm.DecOffLoopBudget)
		g.a.subImm(aX3, aX3, 1, aX7)
		g.a.str(aX3, d64CTX, vm.DecOffLoopBudget)
		g.a.cbnz(aX3, g.lbl[in.to])
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitYield, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
		g.a.b(g.lbl[in.to])
		g.a.bind(lDone)
	case dStructReadHdr:
		// Read 1B tag; if 0 -> stop; else read 2B BE field ID into d64FID.
		g.emitCheckAvail(1)
		g.a.ldrbReg(d64TAG, d64BUF, d64IC)
		g.a.addImm(d64IC, d64IC, 1, aX7)
		g.a.cbz(d64TAG, g.lbl[in.to])
		g.emitCheckAvail(2)
		g.a.ldrhReg(d64FID, d64BUF, d64IC)
		g.a.rev16(d64FID, d64FID)
		g.a.addImm(d64IC, d64IC, 2, aX7)
	case dBatchCheck:
		g.a.addImm(aX1, d64IC, in.iv, aX7)
		g.a.cmpReg(aX1, d64BLEN)
		g.a.bCond(aHI, g.lbl[in.to])
	case dExpectHdr:
		// Speculative 3B header check (page-boundary safe: check IC+3 <= BLEN before loading).
		g.a.addImm(aX1, d64IC, 3, aX7)
		g.a.cmpReg(aX1, d64BLEN)
		g.a.bCond(aHI, g.lbl[in.to])
		g.a.addReg(aX2, d64BUF, d64IC)
		g.a.ldrb(aX3, aX2, 0)
		g.a.cmpImm(aX3, uint64(in.uv)&0xff, aX7)
		g.a.bCond(aNE, g.lbl[in.to])
		g.a.ldurh(aX3, aX2, 1)
		idBE := ((uint64(in.iv) & 0xff) << 8) | ((uint64(in.iv) >> 8) & 0xff)
		g.a.cmpImm(aX3, idBE, aX7)
		g.a.bCond(aNE, g.lbl[in.to])
		g.a.mov(d64IC, aX1)
	case dExpectScalarAt:
		// Batch-checked 3B header check + scalar decode directly to [d64WP + in.iv].
		tag := uint64(in.uv) & 0xff
		fid := uint64(uint32(in.uv) >> 8)
		idBE := ((fid & 0xff) << 8) | ((fid >> 8) & 0xff)
		wireSize := int64(in.aux)
		isEnum := false
		if in.aux == 5 {
			wireSize = 4
			isEnum = true
		}
		goSize := wireSize
		if isEnum {
			goSize = 8
		}
		g.a.addReg(aX2, d64BUF, d64IC)
		g.a.ldrb(aX3, aX2, 0)
		g.a.cmpImm(aX3, tag, aX7)
		g.a.bCond(aNE, g.lbl[in.to])
		g.a.ldurh(aX3, aX2, 1)
		g.a.cmpImm(aX3, idBE, aX7)
		g.a.bCond(aNE, g.lbl[in.to])
		switch {
		case wireSize == 1:
			g.a.ldrb(aX1, aX2, 3)
		case wireSize == 2:
			g.a.ldurh(aX1, aX2, 3)
			g.a.rev16(aX1, aX1)
		case wireSize == 4 && !isEnum:
			g.a.ldurw(aX1, aX2, 3)
			g.a.rev32(aX1, aX1)
		case wireSize == 4 && isEnum:
			g.a.ldurw(aX1, aX2, 3)
			g.a.rev32(aX1, aX1)
			g.a.sxtw(aX1, aX1)
		case wireSize == 8:
			g.a.ldur(aX1, aX2, 3)
			g.a.rev64(aX1, aX1)
		}
		g.emitStoreScalarAt(aX1, goSize, in.iv)
		g.a.addImm(d64IC, d64IC, 3+wireSize, aX7)
	case dExpectStop:
		// Speculative 1B tSTOP (0x00) check.
		g.a.addImm(aX1, d64IC, 1, aX7)
		g.a.cmpReg(aX1, d64BLEN)
		g.a.bCond(aHI, g.lEOF)
		g.a.ldrbReg(aX3, d64BUF, d64IC)
		g.a.cbnz(aX3, g.lbl[in.to])
		g.a.mov(d64IC, aX1)
	case dDenseSwitch:
		lDefault := g.a.newLabel()
		g.a.subImm(aX1, d64FID, int64(in.uv), aX7)
		g.a.cmpImm(aX1, uint64(len(in.sw)), aX7)
		g.a.bCond(aHS, lDefault)
		tblLbl := g.a.newLabel()
		targets := make([]int, len(in.sw))
		for i, t := range in.sw {
			if t < 0 {
				targets[i] = lDefault
			} else {
				targets[i] = g.lbl[t]
			}
		}
		g.a.addJumpTable(tblLbl, targets)
		g.a.adr(aX2, tblLbl)
		g.a.ldrswScaled(aX3, aX2, aX1)
		g.a.addReg(aX2, aX2, aX3)
		g.a.br(aX2)
		g.a.bind(lDefault)
	case dSparseSwitch:
		n := len(in.sw) / 2
		ids := in.sw[:n]
		tgts := in.sw[n:]
		lDefault := g.a.newLabel()
		g.emitBinarySearch(ids, tgts, lDefault)
		g.a.bind(lDefault)
	case dCheckTag:
		g.a.cmpImm(d64TAG, uint64(in.uv)&0xff, aX7)
		g.a.bCond(aNE, g.lbl[in.to])
	case dSkipField:
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitSkipField, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dSkipStruct:
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitSkipStruct, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dInitDefault:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitInitDefault, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dReqInlineInit:
		g.emitTopFrameAddr()
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, aX9, vm.DecFrameCounter)
	case dReqInlineMark:
		g.emitTopFrameAddr()
		g.a.ldr(aX1, aX9, vm.DecFrameCounter)
		g.a.movImm(aX2, uint64(1)<<uint(in.iv))
		g.a.bicReg(aX1, aX1, aX2)
		g.a.str(aX1, aX9, vm.DecFrameCounter)
	case dReqInlineCheck:
		lOk := g.a.newLabel()
		g.emitTopFrameAddr()
		g.a.ldr(aX1, aX9, vm.DecFrameCounter)
		g.a.cbz(aX1, lOk)
		g.a.movImm(aX2, uint64(in.uv))
		g.a.str(aX2, d64CTX, vm.DecOffArg0)
		g.a.str(aX1, d64CTX, vm.DecOffArg1) // remaining bitmask
		g.a.str(aXZR, d64CTX, vm.DecOffArg2)
		g.a.movImm(aX3, vm.ErrMissingRequired)
		g.a.str(aX3, d64CTX, vm.DecOffErrCode)
		g.a.b(g.lErrOut)
		g.a.bind(lOk)
	case dReqWideInit:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffReqBits+uint32(in.uv)*8)
	case dReqWideMark:
		off := vm.DecOffReqBits + uint32(in.uv)*8
		g.a.ldr(aX1, d64CTX, off)
		g.a.movImm(aX2, uint64(1)<<uint(in.iv))
		g.a.bicReg(aX1, aX1, aX2)
		g.a.str(aX1, d64CTX, off)
	case dReqWideCheck:
		numWords := int(in.aux)
		lOk := g.a.newLabel()
		g.a.ldr(aX1, d64CTX, vm.DecOffReqBits)
		for w := 1; w < numWords; w++ {
			g.a.ldr(aX2, d64CTX, vm.DecOffReqBits+uint32(w)*8)
			g.a.orrReg(aX1, aX1, aX2)
		}
		g.a.cbz(aX1, lOk)
		lFound := g.a.newLabel()
		for w := 0; w < numWords; w++ {
			g.a.ldr(aX1, d64CTX, vm.DecOffReqBits+uint32(w)*8)
			g.a.movImm(aX4, uint64(w))
			if w < numWords-1 {
				g.a.cbnz(aX1, lFound)
			}
		}
		g.a.bind(lFound)
		g.a.movImm(aX2, uint64(in.uv))
		g.a.str(aX2, d64CTX, vm.DecOffArg0)
		g.a.str(aX1, d64CTX, vm.DecOffArg1)
		g.a.str(aX4, d64CTX, vm.DecOffArg2)
		g.a.movImm(aX3, vm.ErrMissingRequired)
		g.a.str(aX3, d64CTX, vm.DecOffErrCode)
		g.a.b(g.lErrOut)
		g.a.bind(lOk)
	case dReqMultiInit:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitReqBitmapInit, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dReqMultiMark:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitReqBitmapMark, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dReqMultiCheck:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitReqBitmapChk, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	case dDecodeMap:
		md := g.ir.maps[in.iv]
		if swissMapDecFastReady && md.fast == mapFastStrStr && md.swissOK {
			g.emitDecodeMapStrStrFast(in.iv)
		} else {
			g.a.movImm(aX1, uint64(in.iv))
			g.a.str(aX1, d64CTX, vm.DecOffArg0)
			lRes := g.a.newLabel()
			g.emitVMExit(vm.ExitDecodeMap, lRes)
			g.a.bind(lRes)
			g.emitLoadCtx()
		}
	case dDecodeDefer:
		g.a.movImm(aX1, uint64(in.iv))
		g.a.str(aX1, d64CTX, vm.DecOffArg0)
		lRes := g.a.newLabel()
		g.emitVMExit(vm.ExitDecodeDefer, lRes)
		g.a.bind(lRes)
		g.emitLoadCtx()
	}
}

func (g *decGenA64) emitBinarySearch(ids, tgts []int, lDefault int) {
	if len(ids) <= 4 {
		for i, id := range ids {
			g.a.cmpImm(d64FID, uint64(id), aX7)
			g.a.bCond(aEQ, g.lbl[tgts[i]])
		}
		g.a.b(lDefault)
		return
	}
	mid := len(ids) / 2
	lRight := g.a.newLabel()
	g.a.cmpImm(d64FID, uint64(ids[mid]), aX7)
	g.a.bCond(aEQ, g.lbl[tgts[mid]])
	g.a.bCond(aHI, lRight)
	g.emitBinarySearch(ids[:mid], tgts[:mid], lDefault)
	g.a.bind(lRight)
	g.emitBinarySearch(ids[mid+1:], tgts[mid+1:], lDefault)
}

// emitDecodeMapStrStrFast emits a zero-VM-exit inline decoder for small (1..8 entries)
// map[string]string fields into a pre-allocated SwissMap bundle slab, recording the
// bundle in PendMap for deferred batch hashing & write-barrier commit in Go.
func (g *decGenA64) emitDecodeMapStrStrFast(mapIdx int64) {
	const (
		rScanIC  = aX5
		rTotal   = aX6
		rCnt     = aX8
		rRem     = aX9
		rBundle  = aX10
		rHdrPtr  = aX11
		rMapPos  = aX12
		rPendPos = aX13
	)
	lSlow := g.a.newLabel()
	lRes := g.a.newLabel()
	lDone := g.a.newLabel()
	lScanLoop := g.a.newLabel()
	lCopyLoop := g.a.newLabel()
	lEmptyStr := g.a.newLabel()
	lNextStr := g.a.newLabel()

	// 1. Capacity & wire header checks (any failure falls back cleanly with zero side effects).
	g.a.ldr(rPendPos, d64CTX, vm.DecOffPendMapPos)
	g.a.ldr(aX0, d64CTX, vm.DecOffPendMapEnd)
	g.a.cmpReg(rPendPos, aX0)
	g.a.bCond(aHS, lSlow)

	g.a.ldr(rMapPos, d64CTX, vm.DecOffMapSlabPos)
	g.a.ldr(aX0, d64CTX, vm.DecOffMapSlabEnd)
	g.a.addImm(aX1, rMapPos, swissStrStrBundleSize, aX7)
	g.a.cmpReg(aX1, aX0)
	g.a.bCond(aHI, lSlow)

	g.a.addImm(rScanIC, d64IC, 6, aX7)
	g.a.cmpReg(rScanIC, d64BLEN)
	g.a.bCond(aHI, lSlow)

	g.a.addReg(aX0, d64BUF, d64IC)
	g.a.ldrh(aX1, aX0, 0)
	g.a.cmpImm(aX1, uint64(defs.T_string)|(uint64(defs.T_string)<<8), aX7)
	g.a.bCond(aNE, lSlow)

	g.a.ldurw(rCnt, aX0, 2)
	g.a.rev32(rCnt, rCnt)
	g.a.subImm(aX1, rCnt, 1, aX7)
	g.a.cmpImm(aX1, 8, aX7)
	g.a.bCond(aHS, lSlow)

	// 2. Pre-scan all 2*cnt string lengths to validate buffer bounds and total slab space.
	g.a.lslImm(rRem, rCnt, 1)
	g.a.movImm(rTotal, 0)
	g.a.bind(lScanLoop)
	g.a.addImm(aX1, rScanIC, 4, aX7)
	g.a.cmpReg(aX1, d64BLEN)
	g.a.bCond(aHI, lSlow)
	g.a.ldrwReg(aX0, d64BUF, rScanIC)
	g.a.rev32(aX0, aX0)
	g.a.tbnz(aX0, 31, lSlow)
	g.a.addReg(rScanIC, aX1, aX0)
	g.a.cmpReg(rScanIC, d64BLEN)
	g.a.bCond(aHI, lSlow)
	g.a.addReg(rTotal, rTotal, aX0)
	g.a.subImm(rRem, rRem, 1, aX7)
	g.a.cbnz(rRem, lScanLoop)

	g.a.addReg(aX0, d64SPOS, rTotal)
	g.a.cmpReg(aX0, d64SCAP)
	g.a.bCond(aHI, lSlow)

	// 3. Copy all 2*cnt strings into noscanSlab and write string headers into bundle.grp.slots.
	g.a.addImm(d64IC, d64IC, 6, aX7)
	g.a.ldr(rBundle, d64CTX, vm.DecOffMapSlabPtr)
	g.a.addReg(rBundle, rBundle, rMapPos)
	g.a.addImm(rHdrPtr, rBundle, swissStrStrSlotsOff, aX7)
	g.a.lslImm(rRem, rCnt, 1)

	g.a.bind(lCopyLoop)
	g.a.ldrwReg(aX2, d64BUF, d64IC)
	g.a.rev32(aX2, aX2)
	g.a.addImm(d64IC, d64IC, 4, aX7)
	g.a.cbz(aX2, lEmptyStr)

	g.a.addReg(aX0, d64SLAB, d64SPOS)
	g.a.str(aX0, rHdrPtr, 0)
	g.a.str(aX2, rHdrPtr, 8)
	g.a.addReg(aX1, d64BUF, d64IC)
	g.a.addReg(d64IC, d64IC, aX2)
	g.a.addReg(d64SPOS, d64SPOS, aX2)
	emitInlineCopyA64(&g.a, aX0, aX1, aX2)
	g.a.b(lNextStr)

	g.a.bind(lEmptyStr)
	g.a.str(aXZR, rHdrPtr, 0)
	g.a.str(aXZR, rHdrPtr, 8)

	g.a.bind(lNextStr)
	g.a.addImm(rHdrPtr, rHdrPtr, 16, aX7)
	g.a.subImm(rRem, rRem, 1, aX7)
	g.a.cbnz(rRem, lCopyLoop)

	// 4. Commit bundle count, advance MapSlabPos, and append pending entry {ObjIdx|ObjOff, mapPos}.
	g.a.str(rCnt, rBundle, 0)
	g.a.addImm(aX0, rMapPos, swissStrStrBundleSize, aX7)
	g.a.str(aX0, d64CTX, vm.DecOffMapSlabPos)
	g.a.ldr(aX0, d64CTX, vm.DecOffPendMapPtr)
	g.a.addReg(aX0, aX0, rPendPos)
	g.a.str(d64OBJ, aX0, 0)
	g.a.strw(rMapPos, aX0, 8)
	g.a.addImm(rPendPos, rPendPos, pendingSwissStrStrSz, aX7)
	g.a.str(rPendPos, d64CTX, vm.DecOffPendMapPos)
	g.a.b(lDone)

	// 5. Slow fallback: ExitDecodeMap.
	g.a.bind(lSlow)
	g.a.movImm(aX1, uint64(mapIdx))
	g.a.str(aX1, d64CTX, vm.DecOffArg0)
	g.emitVMExit(vm.ExitDecodeMap, lRes)
	g.a.bind(lRes)
	g.emitLoadCtx()

	g.a.bind(lDone)
}
