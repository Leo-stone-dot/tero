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
	"fmt"
	"math"
	"unsafe"

	"github.com/cloudwego/frugal/internal/defs"
	"github.com/cloudwego/frugal/internal/jit/vm"
	"github.com/cloudwego/iasm/expr"
	"github.com/cloudwego/iasm/x86_64"
)

func xPtr(r x86_64.Register64, off int32) *x86_64.MemoryOperand {
	return x86_64.Ptr(r, off)
}

func xSib(base, idx x86_64.Register64, scale uint8, disp int32) *x86_64.MemoryOperand {
	return x86_64.Sib(base, idx, scale, disp)
}

var (
	x64HasSSSE3    = vm.HasSSSE3()
	x64BswapMask64 = [16]byte{7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8}
	x64BswapMask32 = [16]byte{3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12}
	x64BswapMask16 = [16]byte{1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}
)

// emitSIMDBswapX64 byte-swaps RCX elements of elemSize (2, 4, or 8 bytes)
// from RSI to RDI using SSSE3 PSHUFB (32B/iter + 16B tail) when available + scalar tail.
// Clobbers RAX, RDX, RSI, RDI, RCX, XMM0, XMM1, XMM2.
func emitSIMDBswapX64(p *x86_64.Program, newLabel func(string) *x86_64.Label, elemSize int64) {
	lTail := newLabel("bs_tail")
	lDone := newLabel("bs_done")

	if x64HasSSSE3 {
		elemsPer32 := int64(32 / elemSize)
		elemsPer16 := int64(16 / elemSize)
		var maskPtr uintptr
		switch elemSize {
		case 8:
			maskPtr = uintptr(unsafe.Pointer(&x64BswapMask64[0]))
		case 4:
			maskPtr = uintptr(unsafe.Pointer(&x64BswapMask32[0]))
		case 2:
			maskPtr = uintptr(unsafe.Pointer(&x64BswapMask16[0]))
		}
		lVec := newLabel("bs_vec")
		lTail16 := newLabel("bs_tail16")
		p.CMPQ(elemsPer16, x86_64.RCX)
		p.JB(lTail)
		p.MOVQ(maskPtr, x86_64.RAX)
		p.MOVDQU(xPtr(x86_64.RAX, 0), x86_64.XMM2)
		p.CMPQ(elemsPer32, x86_64.RCX)
		p.JB(lTail16)
		p.Link(lVec)
		p.MOVDQU(xPtr(x86_64.RSI, 0), x86_64.XMM0)
		p.MOVDQU(xPtr(x86_64.RSI, 16), x86_64.XMM1)
		p.PSHUFB(x86_64.XMM2, x86_64.XMM0)
		p.PSHUFB(x86_64.XMM2, x86_64.XMM1)
		p.MOVDQU(x86_64.XMM0, xPtr(x86_64.RDI, 0))
		p.MOVDQU(x86_64.XMM1, xPtr(x86_64.RDI, 16))
		p.ADDQ(int64(32), x86_64.RSI)
		p.ADDQ(int64(32), x86_64.RDI)
		p.SUBQ(elemsPer32, x86_64.RCX)
		p.CMPQ(elemsPer32, x86_64.RCX)
		p.JAE(lVec)

		p.Link(lTail16)
		p.CMPQ(elemsPer16, x86_64.RCX)
		p.JB(lTail)
		p.MOVDQU(xPtr(x86_64.RSI, 0), x86_64.XMM0)
		p.PSHUFB(x86_64.XMM2, x86_64.XMM0)
		p.MOVDQU(x86_64.XMM0, xPtr(x86_64.RDI, 0))
		p.ADDQ(int64(16), x86_64.RSI)
		p.ADDQ(int64(16), x86_64.RDI)
		p.SUBQ(elemsPer16, x86_64.RCX)
	}

	p.Link(lTail)
	p.TESTQ(x86_64.RCX, x86_64.RCX)
	p.JZ(lDone)
	lScal := newLabel("bs_scal")
	p.Link(lScal)
	switch elemSize {
	case 8:
		p.MOVQ(xPtr(x86_64.RSI, 0), x86_64.RAX)
		p.BSWAPQ(x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.RDI, 0))
		p.ADDQ(int64(8), x86_64.RSI)
		p.ADDQ(int64(8), x86_64.RDI)
	case 4:
		p.MOVL(xPtr(x86_64.RSI, 0), x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xPtr(x86_64.RDI, 0))
		p.ADDQ(int64(4), x86_64.RSI)
		p.ADDQ(int64(4), x86_64.RDI)
	case 2:
		p.MOVW(xPtr(x86_64.RSI, 0), x86_64.AX)
		p.ROLW(8, x86_64.AX)
		p.MOVW(x86_64.AX, xPtr(x86_64.RDI, 0))
		p.ADDQ(int64(2), x86_64.RSI)
		p.ADDQ(int64(2), x86_64.RDI)
	}
	p.SUBQ(int64(1), x86_64.RCX)
	p.JNZ(lScal)
	p.Link(lDone)
}

func fitsInt32(v int64) bool {
	return v >= math.MinInt32 && v <= math.MaxInt32
}

// --- AMD64 Leaf-Frame Encoder Codegen ---
// Reserved (NEVER touched): RSP, RBP (FP), R14 (g), XMM15.
// Dedicated: R15=CTX, R12=BUF, R13=BLEN, RBX=POS, R8=WP, R9=ST.

type encGenX64 struct {
	p       *x86_64.Program
	ir      *encIR
	lStart  *x86_64.Label
	lbl     []*x86_64.Label
	lNoMem  *x86_64.Label
	lDone   *x86_64.Label
	lErrOut *x86_64.Label
	seq     int
	wpOff   int64
	bufOff  int64
}

func (g *encGenX64) flushWP() {
	if g.wpOff != 0 {
		if fitsInt32(g.wpOff) {
			g.p.ADDQ(g.wpOff, x86_64.R8)
		} else {
			g.p.MOVQ(g.wpOff, x86_64.RAX)
			g.p.ADDQ(x86_64.RAX, x86_64.R8)
		}
		g.wpOff = 0
	}
}

func (g *encGenX64) flushBuf() {
	if g.bufOff != 0 {
		if fitsInt32(g.bufOff) {
			g.p.ADDQ(g.bufOff, x86_64.RBX)
		} else {
			g.p.MOVQ(g.bufOff, x86_64.RAX)
			g.p.ADDQ(x86_64.RAX, x86_64.RBX)
		}
		g.bufOff = 0
	}
}

func (g *encGenX64) flushAll() {
	g.flushWP()
	g.flushBuf()
}

func (g *encGenX64) newLabel(prefix string) *x86_64.Label {
	g.seq++
	return x86_64.CreateLabel(fmt.Sprintf("%s_%d", prefix, g.seq))
}

func emitEncoderAMD64(ir *encIR) ([]byte, error) {
	p := x86_64.DefaultArch.CreateProgram()
	defer p.Free()

	g := &encGenX64{
		p:       p,
		ir:      ir,
		lStart:  x86_64.CreateLabel("_start"),
		lbl:     make([]*x86_64.Label, len(ir.ins)+1),
		lNoMem:  x86_64.CreateLabel("_nomem"),
		lDone:   x86_64.CreateLabel("_done"),
		lErrOut: x86_64.CreateLabel("_errout"),
	}
	for _, in := range ir.ins {
		if in.isBranch() && in.to >= 0 && in.to <= len(ir.ins) && g.lbl[in.to] == nil {
			g.lbl[in.to] = x86_64.CreateLabel(fmt.Sprintf("_ir_%d", in.to))
		}
	}

	p.Link(g.lStart)
	g.emitLoadCtx()

	for pc := 0; pc < len(ir.ins); pc++ {
		if g.lbl[pc] != nil {
			g.flushAll()
			p.Link(g.lbl[pc])
		}
		in := ir.ins[pc]
		// Peephole: fuse eWriteHdr(tag, id) + eWriteScalar(1) into a single 32-bit MOVL store.
		if in.op == eWriteHdr && pc+1 < len(ir.ins) && g.lbl[pc+1] == nil &&
			ir.ins[pc+1].op == eWriteScalar && ir.ins[pc+1].iv == 1 {
			if !fitsInt32(g.wpOff) {
				g.flushWP()
			}
			if !fitsInt32(g.bufOff + 4) {
				g.flushBuf()
			}
			idBE := ((in.iv & 0xff) << 8) | ((in.iv >> 8) & 0xff)
			hdr24 := (int64(in.uv) & 0xff) | (idBE << 8)
			p.MOVZBL(xPtr(x86_64.R8, int32(g.wpOff)), x86_64.EAX)
			p.SHLL(24, x86_64.EAX)
			p.ORL(hdr24, x86_64.EAX)
			p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff)))
			g.bufOff += 4
			pc++
			continue
		}
		g.emitInstr(in)
	}
	g.flushAll()
	if g.lbl[len(ir.ins)] != nil {
		p.Link(g.lbl[len(ir.ins)])
	}

	p.Link(g.lDone)
	g.emitSaveCtx()
	p.XORL(x86_64.EAX, x86_64.EAX) // ExitDone = 0
	p.RET()

	p.Link(g.lNoMem)
	p.MOVQ(int64(vm.ErrNoMem), xPtr(x86_64.R15, vm.EncOffErrCode))
	p.Link(g.lErrOut)
	g.emitSaveCtx()
	p.MOVL(int64(vm.ExitError), x86_64.EAX)
	p.RET()

	return p.Assemble(0), nil
}

func (g *encGenX64) emitLoadCtx() {
	p := g.p
	p.MOVQ(x86_64.RDI, x86_64.R15)
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffBufPtr), x86_64.R12)
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffBufLen), x86_64.R13)
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffPos), x86_64.RBX)
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffWP), x86_64.R8)
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffST), x86_64.R9)
}

func (g *encGenX64) emitSaveCtx() {
	p := g.p
	p.MOVQ(x86_64.RBX, xPtr(x86_64.R15, vm.EncOffPos))
	p.MOVQ(x86_64.R8, xPtr(x86_64.R15, vm.EncOffWP))
	p.MOVQ(x86_64.R9, xPtr(x86_64.R15, vm.EncOffST))
}

func (g *encGenX64) emitVMExit(exitCode int64, resumeLbl *x86_64.Label) {
	p := g.p
	p.LEAQ(x86_64.Ref(resumeLbl), x86_64.RAX)
	p.LEAQ(x86_64.Ref(g.lStart), x86_64.RDX)
	p.SUBQ(x86_64.RDX, x86_64.RAX)
	p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.EncOffResumeOff))
	g.emitSaveCtx()
	p.MOVL(exitCode, x86_64.EAX)
	p.RET()
}

// emitFastCopyX64 copies length bytes from src (RSI) to dst (RDI), where
// dst=RDI, src=RSI, length=RCX. Uses SSE2 MOVDQU (16B/32B) with overlapping
// tails for small/medium copies and ERMS REP MOVSB for >=256B.
// Clobbers RAX, RDX, RDI, RSI, RCX, XMM0, XMM1, XMM2, XMM3.
func emitFastCopyX64(p *x86_64.Program, newLabel func(string) *x86_64.Label) {
	lLt16 := newLabel("cp_lt16")
	lLt8 := newLabel("cp_lt8")
	lLt4 := newLabel("cp_lt4")
	l1 := newLabel("cp_1")
	lGt32 := newLabel("cp_gt32")
	lLoop32 := newLabel("cp_loop32")
	lRep := newLabel("cp_rep")
	lDone := newLabel("cp_done")

	p.CMPQ(int64(16), x86_64.RCX)
	p.JB(lLt16)
	p.CMPQ(int64(32), x86_64.RCX)
	p.JA(lGt32)
	// 16..32 bytes: 2 overlapping SSE2 16-byte moves (zero loops).
	p.MOVDQU(xPtr(x86_64.RSI, 0), x86_64.XMM0)
	p.MOVDQU(xSib(x86_64.RSI, x86_64.RCX, 1, -16), x86_64.XMM1)
	p.MOVDQU(x86_64.XMM0, xPtr(x86_64.RDI, 0))
	p.MOVDQU(x86_64.XMM1, xSib(x86_64.RDI, x86_64.RCX, 1, -16))
	p.JMP(lDone)

	p.Link(lGt32)
	p.CMPQ(int64(256), x86_64.RCX)
	p.JAE(lRep)
	// Snapshot the tail before writing any chunks. On a leftward move,
	// earlier stores can overwrite bytes that the overlapping tail reads.
	p.MOVDQU(xSib(x86_64.RSI, x86_64.RCX, 1, -32), x86_64.XMM2)
	p.MOVDQU(xSib(x86_64.RSI, x86_64.RCX, 1, -16), x86_64.XMM3)
	p.Link(lLoop32)
	p.MOVDQU(xPtr(x86_64.RSI, 0), x86_64.XMM0)
	p.MOVDQU(xPtr(x86_64.RSI, 16), x86_64.XMM1)
	p.MOVDQU(x86_64.XMM0, xPtr(x86_64.RDI, 0))
	p.MOVDQU(x86_64.XMM1, xPtr(x86_64.RDI, 16))
	p.ADDQ(int64(32), x86_64.RSI)
	p.ADDQ(int64(32), x86_64.RDI)
	p.SUBQ(int64(32), x86_64.RCX)
	p.CMPQ(int64(32), x86_64.RCX)
	p.JA(lLoop32)
	// The advanced RDI plus the remaining RCX still points to the end.
	p.MOVDQU(x86_64.XMM2, xSib(x86_64.RDI, x86_64.RCX, 1, -32))
	p.MOVDQU(x86_64.XMM3, xSib(x86_64.RDI, x86_64.RCX, 1, -16))
	p.JMP(lDone)

	// >=256 bytes: hardware ERMS REP MOVSB (DF=0 guaranteed by Go ABI).
	p.Link(lRep)
	p.Data([]byte{0xf3, 0xa4})
	p.JMP(lDone)

	// 0..15 bytes: overlapping power-of-2 moves (zero loops).
	p.Link(lLt16)
	p.CMPQ(int64(8), x86_64.RCX)
	p.JB(lLt8)
	p.MOVQ(xPtr(x86_64.RSI, 0), x86_64.RAX)
	p.MOVQ(xSib(x86_64.RSI, x86_64.RCX, 1, -8), x86_64.RDX)
	p.MOVQ(x86_64.RAX, xPtr(x86_64.RDI, 0))
	p.MOVQ(x86_64.RDX, xSib(x86_64.RDI, x86_64.RCX, 1, -8))
	p.JMP(lDone)

	p.Link(lLt8)
	p.CMPQ(int64(4), x86_64.RCX)
	p.JB(lLt4)
	p.MOVL(xPtr(x86_64.RSI, 0), x86_64.EAX)
	p.MOVL(xSib(x86_64.RSI, x86_64.RCX, 1, -4), x86_64.EDX)
	p.MOVL(x86_64.EAX, xPtr(x86_64.RDI, 0))
	p.MOVL(x86_64.EDX, xSib(x86_64.RDI, x86_64.RCX, 1, -4))
	p.JMP(lDone)

	p.Link(lLt4)
	p.TESTQ(x86_64.RCX, x86_64.RCX)
	p.JZ(lDone)
	p.CMPQ(int64(2), x86_64.RCX)
	p.JB(l1)
	p.MOVW(xPtr(x86_64.RSI, 0), x86_64.AX)
	p.MOVW(xSib(x86_64.RSI, x86_64.RCX, 1, -2), x86_64.DX)
	p.MOVW(x86_64.AX, xPtr(x86_64.RDI, 0))
	p.MOVW(x86_64.DX, xSib(x86_64.RDI, x86_64.RCX, 1, -2))
	p.JMP(lDone)

	p.Link(l1)
	p.MOVB(xPtr(x86_64.RSI, 0), x86_64.AL)
	p.MOVB(x86_64.AL, xPtr(x86_64.RDI, 0))
	p.Link(lDone)
}

func (g *encGenX64) emitInlineCopy(dst, src, length x86_64.Register64) {
	if dst != x86_64.RDI {
		g.p.MOVQ(dst, x86_64.RDI)
	}
	if src != x86_64.RSI {
		g.p.MOVQ(src, x86_64.RSI)
	}
	if length != x86_64.RCX {
		g.p.MOVQ(length, x86_64.RCX)
	}
	emitFastCopyX64(g.p, g.newLabel)
}

func (g *encGenX64) emitLoadEncStackBase(dst x86_64.Register64) {
	p := g.p
	lHave := g.newLabel("ehstk")
	p.MOVQ(xPtr(x86_64.R15, vm.EncOffStackPtr), dst)
	p.TESTQ(dst, dst)
	p.JNZ(lHave)
	p.LEAQ(xPtr(x86_64.R15, vm.EncOffInlineStack), dst)
	p.Link(lHave)
}

func (g *encGenX64) emitInstr(in encInstr) {
	p := g.p
	switch in.op {
	case eNop:
		return
	case eHalt:
		g.flushAll()
		p.JMP(g.lDone)
	case eGoto:
		g.flushAll()
		p.JMP(g.lbl[in.to])
	case eIfHasBuf:
		g.flushAll()
		p.TESTQ(x86_64.R12, x86_64.R12)
		p.JNZ(g.lbl[in.to])
	case eSizeConst:
		if fitsInt32(g.bufOff + in.iv) {
			g.bufOff += in.iv
		} else {
			g.flushBuf()
			if fitsInt32(in.iv) {
				p.ADDQ(in.iv, x86_64.RBX)
			} else {
				p.MOVQ(in.iv, x86_64.RAX)
				p.ADDQ(x86_64.RAX, x86_64.RBX)
			}
		}
	case eSizeDyn:
		if !fitsInt32(g.wpOff + 8) {
			g.flushWP()
		}
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff+8)), x86_64.RAX)
		switch in.iv {
		case 1:
		case 2:
			p.SHLQ(1, x86_64.RAX)
		case 4:
			p.SHLQ(2, x86_64.RAX)
		case 8:
			p.SHLQ(3, x86_64.RAX)
		default:
			p.IMULQ(in.iv, x86_64.RAX, x86_64.RAX)
		}
		p.ADDQ(x86_64.RAX, x86_64.RBX)
	case eSizeCheck:
		need := g.bufOff + in.iv
		if !fitsInt32(need) {
			g.flushBuf()
			need = in.iv
		}
		p.LEAQ(xPtr(x86_64.RBX, int32(need)), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lNoMem)
	case eWriteByte:
		if !fitsInt32(g.bufOff + 1) {
			g.flushBuf()
		}
		p.MOVB(in.iv&0xff, xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff)))
		g.bufOff += 1
	case eWriteHdr:
		if !fitsInt32(g.bufOff + 3) {
			g.flushBuf()
		}
		p.MOVB(int64(in.uv)&0xff, xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff)))
		idBE := ((in.iv & 0xff) << 8) | ((in.iv >> 8) & 0xff)
		p.MOVW(idBE, xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff+1)))
		g.bufOff += 3
	case eWriteZero32:
		if !fitsInt32(g.bufOff + 4) {
			g.flushBuf()
		}
		p.MOVL(int64(0), xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff)))
		g.bufOff += 4
	case eWriteScalar:
		if !fitsInt32(g.wpOff) {
			g.flushWP()
		}
		if !fitsInt32(g.bufOff + in.iv) {
			g.flushBuf()
		}
		wo := int32(g.wpOff)
		bo := int32(g.bufOff)
		switch in.iv {
		case 1:
			p.MOVB(xPtr(x86_64.R8, wo), x86_64.AL)
			p.MOVB(x86_64.AL, xSib(x86_64.R12, x86_64.RBX, 1, bo))
			g.bufOff += 1
		case 2:
			p.MOVW(xPtr(x86_64.R8, wo), x86_64.AX)
			p.ROLW(8, x86_64.AX)
			p.MOVW(x86_64.AX, xSib(x86_64.R12, x86_64.RBX, 1, bo))
			g.bufOff += 2
		case 4:
			p.MOVL(xPtr(x86_64.R8, wo), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, bo))
			g.bufOff += 4
		case 8:
			p.MOVQ(xPtr(x86_64.R8, wo), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xSib(x86_64.R12, x86_64.RBX, 1, bo))
			g.bufOff += 8
		}
	case eWriteEnum:
		if !fitsInt32(g.wpOff) {
			g.flushWP()
		}
		if !fitsInt32(g.bufOff + 4) {
			g.flushBuf()
		}
		p.MOVL(xPtr(x86_64.R8, int32(g.wpOff)), x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, int32(g.bufOff)))
		g.bufOff += 4
	case eWriteFieldScalarAt:
		wireSize := int64(in.aux)
		if wireSize == 5 { // enum: 4B wire from low 32 bits of Go int64
			wireSize = 4
		}
		fieldOff := g.wpOff + in.iv
		if !fitsInt32(fieldOff) {
			g.flushWP()
			fieldOff = in.iv
		}
		if !fitsInt32(g.bufOff + 3 + wireSize) {
			g.flushBuf()
		}
		tag := int64(uint32(in.uv) & 0xff)
		id := int64((uint32(in.uv) >> 8) & 0xffff)
		hdr24 := tag | (((id >> 8) & 0xff) << 8) | ((id & 0xff) << 16)
		bo := int32(g.bufOff)
		var srcReg x86_64.Register64
		var srcDisp int32
		if fitsInt32(fieldOff) {
			srcReg = x86_64.R8
			srcDisp = int32(fieldOff)
		} else {
			p.MOVQ(fieldOff, x86_64.RDX)
			p.ADDQ(x86_64.R8, x86_64.RDX)
			srcReg = x86_64.RDX
			srcDisp = 0
		}
		p.MOVL(hdr24, xSib(x86_64.R12, x86_64.RBX, 1, bo))
		switch wireSize {
		case 1:
			p.MOVB(xPtr(srcReg, srcDisp), x86_64.AL)
			p.MOVB(x86_64.AL, xSib(x86_64.R12, x86_64.RBX, 1, bo+3))
		case 2:
			p.MOVW(xPtr(srcReg, srcDisp), x86_64.AX)
			p.ROLW(8, x86_64.AX)
			p.MOVW(x86_64.AX, xSib(x86_64.R12, x86_64.RBX, 1, bo+3))
		case 4:
			p.MOVL(xPtr(srcReg, srcDisp), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, bo+3))
		case 8:
			p.MOVQ(xPtr(srcReg, srcDisp), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xSib(x86_64.R12, x86_64.RBX, 1, bo+3))
		}
		g.bufOff += 3 + wireSize
	case eWriteStr:
		g.flushBuf()
		if !fitsInt32(g.wpOff + 8) {
			g.flushWP()
		}
		lNoCopy := g.newLabel("wsnc")
		lCopy := g.newLabel("wscopy")
		lAfter := g.newLabel("wsafter")
		lRes := g.newLabel("wsres")
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff)), x86_64.RSI)   // src
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff+8)), x86_64.RCX) // len
		p.LEAQ(xSib(x86_64.RBX, x86_64.RCX, 1, 4), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lNoMem)
		p.MOVL(x86_64.ECX, x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(4), x86_64.RBX)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JZ(lAfter)
		p.CMPQ(int64(4096), x86_64.RCX)
		p.JAE(lNoCopy)
		p.Link(lCopy)
		p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RDI)
		p.ADDQ(x86_64.RCX, x86_64.RBX)
		g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
		p.JMP(lAfter)
		p.Link(lNoCopy)
		p.CMPQ(int64(0), xPtr(x86_64.R15, vm.EncOffHasNoCopy))
		p.JE(lCopy)
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.EncOffArg1))
		p.MOVQ(x86_64.RSI, xPtr(x86_64.R15, vm.EncOffArg2))
		g.emitVMExit(vm.ExitWriteNoCopy, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
		p.Link(lAfter)
	case eWritePrimSlice:
		g.flushBuf()
		if !fitsInt32(g.wpOff + 8) {
			g.flushWP()
		}
		lNil := g.newLabel("psnil")
		lDone := g.newLabel("psdone")
		lLoop := g.newLabel("psloop")
		p.LEAQ(xPtr(x86_64.RBX, 5), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lNoMem)
		p.MOVB(int64(in.uv)&0xff, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(1), x86_64.RBX)
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff)), x86_64.RSI)
		p.TESTQ(x86_64.RSI, x86_64.RSI)
		p.JZ(lNil)
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff+8)), x86_64.RCX) // cnt
		p.MOVL(x86_64.ECX, x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(4), x86_64.RBX)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JZ(lDone)
		p.MOVQ(x86_64.RCX, x86_64.RDX)
		switch in.iv {
		case 2:
			p.SHLQ(1, x86_64.RDX)
		case 4:
			p.SHLQ(2, x86_64.RDX)
		case 8:
			p.SHLQ(3, x86_64.RDX)
		}
		p.LEAQ(xSib(x86_64.RBX, x86_64.RDX, 1, 0), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lNoMem)
		p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RDI)
		p.ADDQ(x86_64.RDX, x86_64.RBX)
		if in.iv == 1 {
			g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
		} else if in.iv == 8 || (in.iv == 4 && in.aux == 0) || in.iv == 2 {
			emitSIMDBswapX64(p, g.newLabel, in.iv)
		} else {
			p.Link(lLoop)
			p.MOVL(xPtr(x86_64.RSI, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xPtr(x86_64.RDI, 0))
			p.ADDQ(int64(8), x86_64.RSI)
			p.ADDQ(int64(4), x86_64.RDI)
			p.SUBQ(int64(1), x86_64.RCX)
			p.JNZ(lLoop)
		}
		p.JMP(lDone)
		p.Link(lNil)
		p.MOVL(int64(0), xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(4), x86_64.RBX)
		p.Link(lDone)
	case eSeek:
		if fitsInt32(g.wpOff + in.iv) {
			g.wpOff += in.iv
		} else {
			g.flushWP()
			if fitsInt32(in.iv) {
				g.wpOff = in.iv
			} else {
				p.MOVQ(in.iv, x86_64.RAX)
				p.ADDQ(x86_64.RAX, x86_64.R8)
			}
		}
	case ePush:
		g.flushAll()
		lRetry := g.newLabel("epretry")
		lOk := g.newLabel("epok")
		lRel := g.newLabel("eprel")
		p.Link(lRetry)
		p.CMPQ(xPtr(x86_64.R15, vm.EncOffStackCap), x86_64.R9)
		p.JB(lOk)
		g.emitVMExit(vm.ExitGrowStack, lRel)
		p.Link(lRel)
		g.emitLoadCtx()
		p.JMP(lRetry)
		p.Link(lOk)
		g.emitLoadEncStackBase(x86_64.RAX)
		p.MOVQ(x86_64.R9, x86_64.RDX)
		p.SHLQ(4, x86_64.RDX)
		p.MOVQ(x86_64.R8, xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameWP))
		p.ADDQ(int64(1), x86_64.R9)
	case ePop:
		g.flushAll()
		p.SUBQ(int64(1), x86_64.R9)
		g.emitLoadEncStackBase(x86_64.RAX)
		p.MOVQ(x86_64.R9, x86_64.RDX)
		p.SHLQ(4, x86_64.RDX)
		p.MOVQ(xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameWP), x86_64.R8)
	case eDeref:
		if !fitsInt32(g.wpOff) {
			g.flushWP()
		}
		p.MOVQ(xPtr(x86_64.R8, int32(g.wpOff)), x86_64.R8)
		g.wpOff = 0
	case eIfNil:
		g.flushAll()
		p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
		p.JE(g.lbl[in.to])
	case eIfEqImm:
		g.flushAll()
		switch in.uv {
		case 1:
			p.MOVZBQ(xPtr(x86_64.R8, 0), x86_64.RAX)
		case 2:
			p.MOVZWQ(xPtr(x86_64.R8, 0), x86_64.RAX)
		case 4:
			p.MOVL(xPtr(x86_64.R8, 0), x86_64.EAX)
		case 8:
			p.MOVQ(xPtr(x86_64.R8, 0), x86_64.RAX)
		}
		if fitsInt32(in.iv) {
			p.CMPQ(in.iv, x86_64.RAX)
		} else {
			p.MOVQ(in.iv, x86_64.RDX)
			p.CMPQ(x86_64.RDX, x86_64.RAX)
		}
		p.JE(g.lbl[in.to])
	case eIfEqStr:
		g.flushAll()
		lit := []byte(in.str)
		g.ir.strLit = append(g.ir.strLit, lit)
		lNot := g.newLabel("strneq")
		p.MOVQ(xPtr(x86_64.R8, 8), x86_64.RCX)
		p.CMPQ(int64(len(lit)), x86_64.RCX)
		p.JNE(lNot)
		if len(lit) == 0 {
			p.JMP(g.lbl[in.to])
		} else {
			lCmp := g.newLabel("strcmp")
			p.MOVQ(xPtr(x86_64.R8, 0), x86_64.RSI)
			p.MOVQ(uintptr(unsafe.Pointer(&lit[0])), x86_64.RDI)
			p.Link(lCmp)
			p.MOVB(xPtr(x86_64.RSI, 0), x86_64.AL)
			p.CMPB(xPtr(x86_64.RDI, 0), x86_64.AL)
			p.JNE(lNot)
			p.ADDQ(int64(1), x86_64.RSI)
			p.ADDQ(int64(1), x86_64.RDI)
			p.SUBQ(int64(1), x86_64.RCX)
			p.JNZ(lCmp)
			p.JMP(g.lbl[in.to])
		}
		p.Link(lNot)
	case eListIfEmpty:
		g.flushAll()
		p.CMPQ(int64(0), xPtr(x86_64.R8, 8))
		p.JE(g.lbl[in.to])
	case eListBegin:
		g.flushAll()
		lRetry := g.newLabel("lbretry")
		lOk := g.newLabel("lbok")
		lRel := g.newLabel("lbrel")
		p.Link(lRetry)
		p.CMPQ(xPtr(x86_64.R15, vm.EncOffStackCap), x86_64.R9)
		p.JB(lOk)
		g.emitVMExit(vm.ExitGrowStack, lRel)
		p.Link(lRel)
		g.emitLoadCtx()
		p.JMP(lRetry)
		p.Link(lOk)
		g.emitLoadEncStackBase(x86_64.RAX)
		p.MOVQ(x86_64.R9, x86_64.RDX)
		p.SHLQ(4, x86_64.RDX)
		p.MOVQ(x86_64.R8, xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameWP))
		p.MOVQ(xPtr(x86_64.R8, 8), x86_64.RCX)
		p.MOVQ(x86_64.RCX, xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameLn))
		p.ADDQ(int64(1), x86_64.R9)
		p.MOVQ(xPtr(x86_64.R8, 0), x86_64.R8)
	case eListNext:
		g.flushAll()
		lDone := g.newLabel("lndone")
		lRes := g.newLabel("lnres")
		p.LEAQ(xPtr(x86_64.R9, -1), x86_64.RDX)
		p.SHLQ(4, x86_64.RDX)
		g.emitLoadEncStackBase(x86_64.RAX)
		p.MOVQ(xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameLn), x86_64.RCX)
		p.SUBQ(int64(1), x86_64.RCX)
		p.JZ(lDone)
		p.MOVQ(x86_64.RCX, xSib(x86_64.RAX, x86_64.RDX, 1, vm.EncFrameLn))
		p.ADDQ(in.iv, x86_64.R8)
		p.SUBQ(int64(1), xPtr(x86_64.R15, vm.EncOffLoopBudget))
		p.JNZ(g.lbl[in.to])
		g.emitVMExit(vm.ExitYield, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
		p.JMP(g.lbl[in.to])
		p.Link(lDone)
	case eMeasureMap:
		g.flushAll()
		md := g.ir.maps[in.iv]
		if spec, ok := swissJITSpecFor(md); ok {
			g.emitMeasureSwissMap(spec, in.iv)
		} else {
			lNonNil := g.newLabel("mmnn")
			lDone := g.newLabel("mmdone")
			lRes := g.newLabel("mmres")
			p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
			p.JNE(lNonNil)
			p.ADDQ(int64(6), x86_64.RBX)
			p.JMP(lDone)
			p.Link(lNonNil)
			p.MOVQ(in.iv, xPtr(x86_64.R15, vm.EncOffArg0))
			g.emitVMExit(vm.ExitMeasureMap, lRes)
			p.Link(lRes)
			g.emitLoadCtx()
			p.Link(lDone)
		}
	case eEncodeMap:
		g.flushAll()
		md := g.ir.maps[in.iv]
		if spec, ok := swissJITSpecFor(md); ok {
			g.emitEncodeSwissMap(md, spec, in.iv)
		} else {
			lNonNil := g.newLabel("emnn")
			lDone := g.newLabel("emdone")
			lRes := g.newLabel("emres")
			p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
			p.JNE(lNonNil)
			p.MOVQ(x86_64.R13, x86_64.RAX)
			p.SUBQ(x86_64.RBX, x86_64.RAX)
			p.CMPQ(int64(6), x86_64.RAX)
			p.JB(g.lNoMem)
			p.MOVW(int64(uint16(md.kTag)|(uint16(md.vTag)<<8)), xSib(x86_64.R12, x86_64.RBX, 1, 0))
			p.MOVL(int64(0), xSib(x86_64.R12, x86_64.RBX, 1, 2))
			p.ADDQ(int64(6), x86_64.RBX)
			p.JMP(lDone)
			p.Link(lNonNil)
			p.MOVQ(in.iv, xPtr(x86_64.R15, vm.EncOffArg0))
			g.emitVMExit(vm.ExitEncodeMap, lRes)
			p.Link(lRes)
			g.emitLoadCtx()
			p.Link(lDone)
		}
	case eEncodeDefer:
		g.flushAll()
		lRes := g.newLabel("edres")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.EncOffArg0))
		g.emitVMExit(vm.ExitEncodeDefer, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case eCheckUnique:
		g.flushAll()
		lRes := g.newLabel("cures")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.EncOffArg0))
		p.MOVQ(xPtr(x86_64.R8, 8), x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.EncOffArg1))
		p.MOVQ(xPtr(x86_64.R8, 0), x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.EncOffArg2))
		g.emitVMExit(vm.ExitCheckUnique, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	}
}

func (g *encGenX64) emitMulConst(dst, src x86_64.Register64, mult int64) {
	p := g.p
	switch mult {
	case 8:
		if dst != src {
			p.MOVQ(src, dst)
		}
		p.SHLQ(3, dst)
	case 12:
		p.LEAQ(xSib(src, src, 2, 0), dst)
		p.SHLQ(2, dst)
	case 16:
		if dst != src {
			p.MOVQ(src, dst)
		}
		p.SHLQ(4, dst)
	}
}

func (g *encGenX64) emitSwissSlotAddr(slotReg, baseReg, idxReg x86_64.Register64, stride int64) {
	p := g.p
	switch stride {
	case 8:
		p.LEAQ(xSib(baseReg, idxReg, 8, 0), slotReg)
	case 16:
		p.SHLQ(4, idxReg)
		p.LEAQ(xSib(baseReg, idxReg, 1, 0), slotReg)
	case 24:
		p.LEAQ(xSib(idxReg, idxReg, 2, 0), idxReg)
		p.LEAQ(xSib(baseReg, idxReg, 8, 0), slotReg)
	case 32:
		p.SHLQ(5, idxReg)
		p.LEAQ(xSib(baseReg, idxReg, 1, 0), slotReg)
	}
}

func (g *encGenX64) emitMeasureSwissMap(spec swissJITSpec, mapIdx int64) {
	p := g.p
	lEmpty := g.newLabel("smm_empty")
	lSlow := g.newLabel("smm_slow")
	lDone := g.newLabel("smm_done")
	lRes := g.newLabel("smm_res")

	p.MOVQ(xPtr(x86_64.R8, 0), x86_64.RAX) // hdr
	p.TESTQ(x86_64.RAX, x86_64.RAX)
	p.JZ(lEmpty)
	p.CMPQ(int64(0), xPtr(x86_64.RAX, 24)) // dirLen
	p.JNE(lSlow)
	p.MOVQ(xPtr(x86_64.RAX, 0), x86_64.RCX) // used
	p.TESTQ(x86_64.RCX, x86_64.RCX)
	p.JZ(lEmpty)

	if spec.keyWire > 0 && spec.valWire > 0 {
		g.emitMulConst(x86_64.RDX, x86_64.RCX, spec.keyWire+spec.valWire)
		p.LEAQ(xSib(x86_64.RBX, x86_64.RDX, 1, 6), x86_64.RBX)
		p.JMP(lDone)
	} else {
		p.MOVQ(xPtr(x86_64.RAX, 16), x86_64.R11) // dirPtr
		p.TESTQ(x86_64.R11, x86_64.R11)
		p.JZ(lSlow)
		kFixed := spec.keyWire
		if kFixed == 0 {
			kFixed = 4
		}
		vFixed := spec.valWire
		if vFixed == 0 {
			vFixed = 4
		}
		g.emitMulConst(x86_64.RDX, x86_64.RCX, kFixed+vFixed)
		p.LEAQ(xSib(x86_64.RBX, x86_64.RDX, 1, 6), x86_64.RBX)

		p.MOVQ(xPtr(x86_64.R11, 0), x86_64.R10) // ctrl
		p.NOTQ(x86_64.R10)
		p.MOVQ(uint64(0x8080808080808080), x86_64.RAX)
		p.ANDQ(x86_64.RAX, x86_64.R10) // mask
		p.JZ(lDone)
		p.ADDQ(int64(8), x86_64.R11) // slotsBase

		lLoop := g.newLabel("smm_loop")
		p.Link(lLoop)
		p.BSFQ(x86_64.R10, x86_64.RAX)
		p.SHRQ(3, x86_64.RAX)
		p.LEAQ(xPtr(x86_64.R10, -1), x86_64.RDX)
		p.ANDQ(x86_64.RDX, x86_64.R10)
		g.emitSwissSlotAddr(x86_64.RDX, x86_64.R11, x86_64.RAX, spec.slotStride)
		if spec.keyWire == 0 {
			p.ADDQ(xPtr(x86_64.RDX, 8), x86_64.RBX)
		}
		if spec.valWire == 0 {
			p.ADDQ(xPtr(x86_64.RDX, int32(spec.valOff+8)), x86_64.RBX)
		}
		p.TESTQ(x86_64.R10, x86_64.R10)
		p.JNZ(lLoop)
		p.JMP(lDone)
	}

	p.Link(lEmpty)
	p.ADDQ(int64(6), x86_64.RBX)
	p.JMP(lDone)

	p.Link(lSlow)
	p.MOVQ(mapIdx, xPtr(x86_64.R15, vm.EncOffArg0))
	g.emitVMExit(vm.ExitMeasureMap, lRes)
	p.Link(lRes)
	g.emitLoadCtx()

	p.Link(lDone)
}

func (g *encGenX64) emitEncodeSwissElem(slotReg x86_64.Register64, slotOff, wire int64) {
	p := g.p
	switch wire {
	case 0: // string (clobbers RAX, RCX, RDX, RSI, RDI)
		p.MOVQ(xPtr(slotReg, int32(slotOff)), x86_64.RSI)   // src
		p.MOVQ(xPtr(slotReg, int32(slotOff+8)), x86_64.RCX) // len
		p.LEAQ(xPtr(x86_64.RCX, 4), x86_64.RDI)             // need = len + 4
		p.MOVQ(x86_64.R13, x86_64.RAX)
		p.SUBQ(x86_64.RBX, x86_64.RAX) // rem
		p.CMPQ(x86_64.RDI, x86_64.RAX)
		p.JB(g.lNoMem)
		p.MOVL(x86_64.ECX, x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(4), x86_64.RBX)
		p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RDI)
		p.ADDQ(x86_64.RCX, x86_64.RBX)
		g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
	case 4: // i32 / enum (preserves slotReg)
		p.MOVQ(x86_64.R13, x86_64.RAX)
		p.SUBQ(x86_64.RBX, x86_64.RAX)
		p.CMPQ(int64(4), x86_64.RAX)
		p.JB(g.lNoMem)
		p.MOVL(xPtr(slotReg, int32(slotOff)), x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(4), x86_64.RBX)
	case 8: // i64 / float64 (preserves slotReg)
		p.MOVQ(x86_64.R13, x86_64.RAX)
		p.SUBQ(x86_64.RBX, x86_64.RAX)
		p.CMPQ(int64(8), x86_64.RAX)
		p.JB(g.lNoMem)
		p.MOVQ(xPtr(slotReg, int32(slotOff)), x86_64.RAX)
		p.BSWAPQ(x86_64.RAX)
		p.MOVQ(x86_64.RAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.ADDQ(int64(8), x86_64.RBX)
	}
}

func (g *encGenX64) emitEncodeSwissMap(md *mapDesc, spec swissJITSpec, mapIdx int64) {
	p := g.p
	lEmpty := g.newLabel("sem_empty")
	lSlow := g.newLabel("sem_slow")
	lDone := g.newLabel("sem_done")
	lRes := g.newLabel("sem_res")

	p.MOVQ(xPtr(x86_64.R8, 0), x86_64.RAX) // hdr
	p.TESTQ(x86_64.RAX, x86_64.RAX)
	p.JZ(lEmpty)
	p.CMPQ(int64(0), xPtr(x86_64.RAX, 24)) // dirLen
	p.JNE(lSlow)
	p.MOVQ(xPtr(x86_64.RAX, 0), x86_64.RCX) // used
	p.TESTQ(x86_64.RCX, x86_64.RCX)
	p.JZ(lEmpty)
	p.MOVQ(xPtr(x86_64.RAX, 16), x86_64.R11) // dirPtr
	p.TESTQ(x86_64.R11, x86_64.R11)
	p.JZ(lSlow)

	hdrTags := int64(uint16(md.kTag) | (uint16(md.vTag) << 8))
	if spec.keyWire > 0 && spec.valWire > 0 {
		entryWire := spec.keyWire + spec.valWire
		g.emitMulConst(x86_64.RDX, x86_64.RCX, entryWire)
		p.ADDQ(int64(6), x86_64.RDX)
		p.MOVQ(x86_64.R13, x86_64.RAX)
		p.SUBQ(x86_64.RBX, x86_64.RAX)
		p.CMPQ(x86_64.RDX, x86_64.RAX)
		p.JB(g.lNoMem)

		p.MOVW(hdrTags, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.MOVL(x86_64.ECX, x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 2))
		p.ADDQ(int64(6), x86_64.RBX)

		p.MOVQ(xPtr(x86_64.R11, 0), x86_64.R10) // ctrl
		p.NOTQ(x86_64.R10)
		p.MOVQ(uint64(0x8080808080808080), x86_64.RAX)
		p.ANDQ(x86_64.RAX, x86_64.R10)
		p.JZ(lDone)
		p.ADDQ(int64(8), x86_64.R11) // slotsBase

		lLoop := g.newLabel("sem_loop")
		p.Link(lLoop)
		p.BSFQ(x86_64.R10, x86_64.RAX)
		p.SHRQ(3, x86_64.RAX)
		p.LEAQ(xPtr(x86_64.R10, -1), x86_64.RDX)
		p.ANDQ(x86_64.RDX, x86_64.R10)
		g.emitSwissSlotAddr(x86_64.RDX, x86_64.R11, x86_64.RAX, spec.slotStride)
		if spec.keyWire == 4 {
			p.MOVL(xPtr(x86_64.RDX, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		} else {
			p.MOVQ(xPtr(x86_64.RDX, 0), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		}
		if spec.valWire == 4 {
			p.MOVL(xPtr(x86_64.RDX, int32(spec.valOff)), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, int32(spec.keyWire)))
		} else {
			p.MOVQ(xPtr(x86_64.RDX, int32(spec.valOff)), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xSib(x86_64.R12, x86_64.RBX, 1, int32(spec.keyWire)))
		}
		p.ADDQ(entryWire, x86_64.RBX)
		p.TESTQ(x86_64.R10, x86_64.R10)
		p.JNZ(lLoop)
		p.JMP(lDone)
	} else {
		p.MOVQ(x86_64.R13, x86_64.RAX)
		p.SUBQ(x86_64.RBX, x86_64.RAX)
		p.CMPQ(int64(6), x86_64.RAX)
		p.JB(g.lNoMem)

		p.MOVW(hdrTags, xSib(x86_64.R12, x86_64.RBX, 1, 0))
		p.MOVL(x86_64.ECX, x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVL(x86_64.EAX, xSib(x86_64.R12, x86_64.RBX, 1, 2))
		p.ADDQ(int64(6), x86_64.RBX)

		p.MOVQ(xPtr(x86_64.R11, 0), x86_64.R10) // ctrl
		p.NOTQ(x86_64.R10)
		p.MOVQ(uint64(0x8080808080808080), x86_64.RAX)
		p.ANDQ(x86_64.RAX, x86_64.R10)
		p.JZ(lDone)
		p.ADDQ(int64(8), x86_64.R11) // slotsBase

		lLoop := g.newLabel("sem_loop")
		p.Link(lLoop)
		p.BSFQ(x86_64.R10, x86_64.RAX)
		p.SHRQ(3, x86_64.RAX)
		p.LEAQ(xPtr(x86_64.R10, -1), x86_64.RDX)
		p.ANDQ(x86_64.RDX, x86_64.R10)
		g.emitSwissSlotAddr(x86_64.RDX, x86_64.R11, x86_64.RAX, spec.slotStride)
		if spec.keyWire == 0 {
			// Save slotPtr across emitInlineCopy which clobbers RDX.
			p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.EncOffArg1))
			g.emitEncodeSwissElem(x86_64.RDX, 0, 0)
			p.MOVQ(xPtr(x86_64.R15, vm.EncOffArg1), x86_64.RDX)
		} else {
			g.emitEncodeSwissElem(x86_64.RDX, 0, spec.keyWire)
		}
		g.emitEncodeSwissElem(x86_64.RDX, spec.valOff, spec.valWire)
		p.TESTQ(x86_64.R10, x86_64.R10)
		p.JNZ(lLoop)
		p.JMP(lDone)
	}

	p.Link(lEmpty)
	p.MOVQ(x86_64.R13, x86_64.RAX)
	p.SUBQ(x86_64.RBX, x86_64.RAX)
	p.CMPQ(int64(6), x86_64.RAX)
	p.JB(g.lNoMem)
	p.MOVW(hdrTags, xSib(x86_64.R12, x86_64.RBX, 1, 0))
	p.MOVL(int64(0), xSib(x86_64.R12, x86_64.RBX, 1, 2))
	p.ADDQ(int64(6), x86_64.RBX)
	p.JMP(lDone)

	p.Link(lSlow)
	p.MOVQ(mapIdx, xPtr(x86_64.R15, vm.EncOffArg0))
	g.emitVMExit(vm.ExitEncodeMap, lRes)
	p.Link(lRes)
	g.emitLoadCtx()

	p.Link(lDone)
}

// --- AMD64 Leaf-Frame Decoder Codegen ---
// Reserved (NEVER touched): RSP, RBP (FP), R14 (g), XMM15.
// Dedicated: R15=CTX, R12=BUF, R13=BLEN, RBX=IC, R8=WP, R9=OBJ(ObjOff<<32|ObjIdx), R10=TAG, R11=FID.

type x64SwitchTab struct {
	ref  *x86_64.Label
	tgts []*x86_64.Label
}

type decGenX64 struct {
	p        *x86_64.Program
	ir       *decIR
	lStart   *x86_64.Label
	lbl      []*x86_64.Label
	lDone    *x86_64.Label
	lEOF     *x86_64.Label
	lTypeErr *x86_64.Label
	lOverErr *x86_64.Label
	lErrOut  *x86_64.Label
	tabs     []x64SwitchTab
	seq      int
}

func (g *decGenX64) newLabel(prefix string) *x86_64.Label {
	g.seq++
	return x86_64.CreateLabel(fmt.Sprintf("%s_%d", prefix, g.seq))
}

func emitDecoderAMD64(ir *decIR) ([]byte, error) {
	p := x86_64.DefaultArch.CreateProgram()
	defer p.Free()

	g := &decGenX64{
		p:        p,
		ir:       ir,
		lStart:   x86_64.CreateLabel("_dstart"),
		lbl:      make([]*x86_64.Label, len(ir.ins)+1),
		lDone:    x86_64.CreateLabel("_ddone"),
		lEOF:     x86_64.CreateLabel("_deof"),
		lTypeErr: x86_64.CreateLabel("_dtypeerr"),
		lOverErr: x86_64.CreateLabel("_dovererr"),
		lErrOut:  x86_64.CreateLabel("_derrout"),
	}
	ensure := func(pc int) {
		if pc >= 0 && pc <= len(ir.ins) && g.lbl[pc] == nil {
			g.lbl[pc] = x86_64.CreateLabel(fmt.Sprintf("_dir_%d", pc))
		}
	}
	for _, in := range ir.ins {
		switch in.op {
		case dDenseSwitch:
			for _, t := range in.sw {
				if t >= 0 {
					ensure(t)
				}
			}
		case dSparseSwitch:
			half := len(in.sw) / 2
			for _, t := range in.sw[half:] {
				if t >= 0 {
					ensure(t)
				}
			}
		default:
			if in.isBranch() {
				ensure(in.to)
			}
		}
	}

	p.Link(g.lStart)
	g.emitLoadCtx()

	for pc, in := range ir.ins {
		if g.lbl[pc] != nil {
			p.Link(g.lbl[pc])
		}
		g.emitInstr(in)
	}
	if g.lbl[len(ir.ins)] != nil {
		p.Link(g.lbl[len(ir.ins)])
	}

	p.Link(g.lDone)
	g.emitSaveCtx()
	p.XORL(x86_64.EAX, x86_64.EAX)
	p.RET()

	p.Link(g.lEOF)
	p.MOVQ(int64(vm.ErrEOF), xPtr(x86_64.R15, vm.DecOffErrCode))
	p.JMP(g.lErrOut)

	p.Link(g.lTypeErr)
	p.MOVQ(int64(vm.ErrTypeMismatch), xPtr(x86_64.R15, vm.DecOffErrCode))
	p.JMP(g.lErrOut)

	p.Link(g.lOverErr)
	p.MOVQ(int64(vm.ErrOversizedAlloc), xPtr(x86_64.R15, vm.DecOffErrCode))

	p.Link(g.lErrOut)
	g.emitSaveCtx()
	p.MOVL(int64(vm.ExitError), x86_64.EAX)
	p.RET()

	// Link relative jump tables.
	for _, tab := range g.tabs {
		p.Link(tab.ref)
		for _, t := range tab.tgts {
			p.Long(expr.Ref(t).Sub(expr.Ref(tab.ref)))
		}
	}

	return p.Assemble(0), nil
}

func (g *decGenX64) emitLoadCtx() {
	p := g.p
	p.MOVQ(x86_64.RDI, x86_64.R15)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffBufPtr), x86_64.R12)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffBufLen), x86_64.R13)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffIC), x86_64.RBX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffWP), x86_64.R8)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffObjIdx), x86_64.R9)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffTag), x86_64.R10)
}

func (g *decGenX64) emitSaveCtx() {
	p := g.p
	p.MOVQ(x86_64.RBX, xPtr(x86_64.R15, vm.DecOffIC))
	p.MOVQ(x86_64.R8, xPtr(x86_64.R15, vm.DecOffWP))
	p.MOVQ(x86_64.R9, xPtr(x86_64.R15, vm.DecOffObjIdx))
	p.MOVQ(x86_64.R10, xPtr(x86_64.R15, vm.DecOffTag))
}

func (g *decGenX64) emitVMExit(exitCode int64, resumeLbl *x86_64.Label) {
	p := g.p
	p.LEAQ(x86_64.Ref(resumeLbl), x86_64.RAX)
	p.LEAQ(x86_64.Ref(g.lStart), x86_64.RDX)
	p.SUBQ(x86_64.RDX, x86_64.RAX)
	p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffResumeOff))
	g.emitSaveCtx()
	p.MOVL(exitCode, x86_64.EAX)
	p.RET()
}

func (g *decGenX64) emitCheckAvail(n int32) {
	p := g.p
	p.LEAQ(xPtr(x86_64.RBX, n), x86_64.RAX)
	p.CMPQ(x86_64.R13, x86_64.RAX)
	p.JA(g.lEOF)
}

func (g *decGenX64) emitCheckWriteCap(retryLbl *x86_64.Label) {
	p := g.p
	lOk := g.newLabel("wcok")
	lRel := g.newLabel("wcrel")
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffWriteLen), x86_64.RAX)
	p.CMPQ(xPtr(x86_64.R15, vm.DecOffWriteCap), x86_64.RAX)
	p.JB(lOk)
	p.MOVQ(int64(0), xPtr(x86_64.R15, vm.DecOffArg0))
	p.MOVQ(int64(1), xPtr(x86_64.R15, vm.DecOffArg1))
	g.emitVMExit(vm.ExitFlushSlab, lRel)
	p.Link(lRel)
	g.emitLoadCtx()
	p.JMP(retryLbl)
	p.Link(lOk)
}

// emitCheckWriteCapIfNotFresh skips WriteCap check when R9 has ObjFreshBit set
// or when the target pointer slot [R8+0] is nil (direct store needs 0 WriteCap).
func (g *decGenX64) emitCheckWriteCapIfNotFresh(retryLbl *x86_64.Label) {
	p := g.p
	lFresh := g.newLabel("wcfresh")
	p.TESTL(x86_64.R9d, x86_64.R9d)
	p.JS(lFresh)
	p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
	p.JE(lFresh)
	g.emitCheckWriteCap(retryLbl)
	p.Link(lFresh)
}

// emitStoreOrAppendPtr writes ptrReg directly to [R8+0] if R9 has ObjFreshBit set
// or if [R8+0] is nil (safe under Go's hybrid write barrier since deletion of nil is a
// no-op and all JIT target bases are rooted on runDecode's stack). Otherwise appends
// PtrWrite(srcFlag, srcOffReg). Clobbers RAX, RDX.
func (g *decGenX64) emitStoreOrAppendPtr(ptrReg x86_64.Register64, srcFlag uint32, srcOffReg x86_64.Register32) {
	p := g.p
	lDirect := g.newLabel("pwdir")
	lSlow := g.newLabel("pwslow")
	lDone := g.newLabel("pwdone")
	p.TESTL(x86_64.R9d, x86_64.R9d)
	p.JS(lDirect)
	p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
	p.JNE(lSlow)
	p.Link(lDirect)
	p.MOVQ(ptrReg, xPtr(x86_64.R8, 0))
	p.JMP(lDone)
	p.Link(lSlow)
	g.emitAppendPtrWrite(srcFlag, srcOffReg)
	p.Link(lDone)
}

// emitAppendPtrWrite appends PtrWrite{R9(ObjIdx,ObjOff), srcFlag, srcOff32}. Clobbers RAX, RDX.
func (g *decGenX64) emitAppendPtrWrite(srcFlag uint32, srcOffReg x86_64.Register32) {
	p := g.p
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffWriteLen), x86_64.RAX)
	p.LEAQ(xPtr(x86_64.R15, vm.DecOffInlineWrites), x86_64.RDX)
	p.SHLQ(4, x86_64.RAX)
	p.ADDQ(x86_64.RAX, x86_64.RDX)
	p.MOVQ(x86_64.R9, xPtr(x86_64.RDX, vm.PtrWriteObjIdx))
	p.MOVL(int64(srcFlag), xPtr(x86_64.RDX, vm.PtrWriteSrcFlag))
	p.MOVL(srcOffReg, xPtr(x86_64.RDX, vm.PtrWriteSrcOff))
	p.ADDQ(int64(1), xPtr(x86_64.R15, vm.DecOffWriteLen))
}

// emitAppendPtrWriteReg appends PtrWrite{R9(ObjIdx,ObjOff), srcFlagReg, srcOffReg}. Clobbers RAX, RDX.
func (g *decGenX64) emitAppendPtrWriteReg(srcFlagReg, srcOffReg x86_64.Register32) {
	p := g.p
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffWriteLen), x86_64.RAX)
	p.LEAQ(xPtr(x86_64.R15, vm.DecOffInlineWrites), x86_64.RDX)
	p.SHLQ(4, x86_64.RAX)
	p.ADDQ(x86_64.RAX, x86_64.RDX)
	p.MOVQ(x86_64.R9, xPtr(x86_64.RDX, vm.PtrWriteObjIdx))
	p.MOVL(srcFlagReg, xPtr(x86_64.RDX, vm.PtrWriteSrcFlag))
	p.MOVL(srcOffReg, xPtr(x86_64.RDX, vm.PtrWriteSrcOff))
	p.ADDQ(int64(1), xPtr(x86_64.R15, vm.DecOffWriteLen))
}

// emitStoreScalarAt stores AL/AX/EAX/RAX (goSize=1,2,4,8) to [R8 + off]. Clobbers RDX if off doesn't fit int32.
func (g *decGenX64) emitStoreScalarAt(goSize, off int64) {
	p := g.p
	base := x86_64.R8
	disp := int32(0)
	if fitsInt32(off) {
		disp = int32(off)
	} else {
		p.MOVQ(off, x86_64.RDX)
		p.ADDQ(x86_64.R8, x86_64.RDX)
		base = x86_64.RDX
	}
	switch goSize {
	case 1:
		p.MOVB(x86_64.AL, xPtr(base, disp))
	case 2:
		p.MOVW(x86_64.AX, xPtr(base, disp))
	case 4:
		p.MOVL(x86_64.EAX, xPtr(base, disp))
	case 8:
		p.MOVQ(x86_64.RAX, xPtr(base, disp))
	}
}

func (g *decGenX64) emitInlineCopy(dst, src, length x86_64.Register64) {
	if dst != x86_64.RDI {
		g.p.MOVQ(dst, x86_64.RDI)
	}
	if src != x86_64.RSI {
		g.p.MOVQ(src, x86_64.RSI)
	}
	if length != x86_64.RCX {
		g.p.MOVQ(length, x86_64.RCX)
	}
	emitFastCopyX64(g.p, g.newLabel)
}

func (g *decGenX64) emitLoadDecStackBase(dst x86_64.Register64) {
	p := g.p
	lHave := g.newLabel("dhstk")
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffStackPtr), dst)
	p.TESTQ(dst, dst)
	p.JNZ(lHave)
	p.LEAQ(xPtr(x86_64.R15, vm.DecOffInlineStack), dst)
	p.Link(lHave)
}

// emitTopFrameAddr puts top DecFrame address into RDX. Clobbers RAX, RDX.
func (g *decGenX64) emitTopFrameAddr() {
	p := g.p
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffST), x86_64.RAX)
	p.SUBQ(int64(1), x86_64.RAX)
	p.LEAQ(xSib(x86_64.RAX, x86_64.RAX, 2, 0), x86_64.RAX) // 3*(ST-1)
	p.SHLQ(3, x86_64.RAX)                                  // 24*(ST-1)
	g.emitLoadDecStackBase(x86_64.RDX)
	p.ADDQ(x86_64.RAX, x86_64.RDX)
}

func (g *decGenX64) emitInstr(in decInstr) {
	p := g.p
	switch in.op {
	case dNop:
		return
	case dHalt:
		p.JMP(g.lDone)
	case dGoto:
		p.JMP(g.lbl[in.to])
	case dScalar:
		g.emitCheckAvail(int32(in.iv))
		switch in.iv {
		case 1:
			p.MOVB(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AL)
			p.MOVB(x86_64.AL, xPtr(x86_64.R8, 0))
		case 2:
			p.MOVW(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AX)
			p.ROLW(8, x86_64.AX)
			p.MOVW(x86_64.AX, xPtr(x86_64.R8, 0))
		case 4:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xPtr(x86_64.R8, 0))
		case 8:
			p.MOVQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xPtr(x86_64.R8, 0))
		}
		p.ADDQ(in.iv, x86_64.RBX)
	case dEnum:
		g.emitCheckAvail(4)
		p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
		p.BSWAPL(x86_64.EAX)
		p.MOVSLQ(x86_64.EAX, x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R8, 0))
		p.ADDQ(int64(4), x86_64.RBX)
	case dScalarAt:
		wireSize := int64(in.uv)
		goSize := wireSize
		if in.aux == 1 {
			goSize = 8
		}
		g.emitCheckAvail(int32(wireSize))
		switch {
		case wireSize == 1:
			p.MOVB(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AL)
		case wireSize == 2:
			p.MOVW(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AX)
			p.ROLW(8, x86_64.AX)
		case wireSize == 4 && in.aux == 0:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
		case wireSize == 4 && in.aux == 1:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVSLQ(x86_64.EAX, x86_64.RAX)
		case wireSize == 8:
			p.MOVQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
		}
		g.emitStoreScalarAt(goSize, in.iv)
		p.ADDQ(wireSize, x86_64.RBX)
	case dScalarPtr:
		goSize := in.iv
		if in.aux == 1 {
			goSize = 8
		}
		align := goSize
		lRetry := g.newLabel("spretry")
		lHas := g.newLabel("sphas")
		lRel := g.newLabel("sprel")
		p.Link(lRetry)
		g.emitCheckAvail(int32(in.iv))
		g.emitCheckWriteCapIfNotFresh(lRetry)
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RCX)
		if align > 1 {
			p.ADDQ(align-1, x86_64.RCX)
			p.ANDQ(^(align - 1), x86_64.RCX)
		}
		p.LEAQ(xPtr(x86_64.RCX, int32(goSize)), x86_64.RDX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffSlabCap), x86_64.RDX)
		p.JBE(lHas)
		p.MOVQ(goSize, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(align, xPtr(x86_64.R15, vm.DecOffArg1))
		g.emitVMExit(vm.ExitFlushSlab, lRel)
		p.Link(lRel)
		g.emitLoadCtx()
		p.JMP(lRetry)
		p.Link(lHas)
		p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffSlabPos))
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPtr), x86_64.RDI)
		p.ADDQ(x86_64.RCX, x86_64.RDI)
		switch {
		case in.iv == 1:
			p.MOVB(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AL)
			p.MOVB(x86_64.AL, xPtr(x86_64.RDI, 0))
		case in.iv == 2:
			p.MOVW(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.AX)
			p.ROLW(8, x86_64.AX)
			p.MOVW(x86_64.AX, xPtr(x86_64.RDI, 0))
		case in.iv == 4 && in.aux == 0:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVL(x86_64.EAX, xPtr(x86_64.RDI, 0))
		case in.iv == 4 && in.aux == 1:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVSLQ(x86_64.EAX, x86_64.RAX)
			p.MOVQ(x86_64.RAX, xPtr(x86_64.RDI, 0))
		case in.iv == 8:
			p.MOVQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
			p.MOVQ(x86_64.RAX, xPtr(x86_64.RDI, 0))
		}
		p.ADDQ(in.iv, x86_64.RBX)
		g.emitStoreOrAppendPtr(x86_64.RDI, vm.SrcSlab, x86_64.ECX)
	case dStr:
		isBin := in.aux&1 != 0
		isNoCopy := in.aux&2 != 0
		lRetry := g.newLabel("dsretry")
		lZero := g.newLabel("dszero")
		lDone := g.newLabel("dsdone")
		p.Link(lRetry)
		g.emitCheckAvail(4)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.ECX)
		p.BSWAPL(x86_64.ECX)
		p.MOVSLQ(x86_64.ECX, x86_64.RCX) // len
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JS(g.lOverErr)
		p.LEAQ(xSib(x86_64.RBX, x86_64.RCX, 1, 4), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lEOF)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JZ(lZero)

		if isNoCopy {
			p.LEAQ(xPtr(x86_64.RBX, 4), x86_64.RSI) // bufOff
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 8))
			if isBin {
				p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 16))
			}
			p.MOVQ(x86_64.RAX, x86_64.RBX)
			p.LEAQ(xSib(x86_64.R12, x86_64.RSI, 1, 0), x86_64.RDI)
			g.emitStoreOrAppendPtr(x86_64.RDI, vm.SrcBuf, x86_64.ESI)
			p.JMP(lDone)
		} else {
			lCheckSlab := g.newLabel("dschk")
			lLargeRes := g.newLabel("dslres")
			lHas := g.newLabel("dshas")
			lRel := g.newLabel("dsrel")
			p.CMPQ(int64(defaultSlabSize/2), x86_64.RCX)
			p.JBE(lCheckSlab)
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg0))
			if isBin {
				p.MOVQ(int64(1), xPtr(x86_64.R15, vm.DecOffArg1))
			} else {
				p.MOVQ(int64(0), xPtr(x86_64.R15, vm.DecOffArg1))
			}
			g.emitVMExit(vm.ExitAllocLargeStr, lLargeRes)
			p.Link(lLargeRes)
			g.emitLoadCtx()
			p.JMP(lDone)

			p.Link(lCheckSlab)
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RSI)
			p.LEAQ(xSib(x86_64.RSI, x86_64.RCX, 1, 0), x86_64.RDX)
			p.CMPQ(xPtr(x86_64.R15, vm.DecOffSlabCap), x86_64.RDX)
			p.JBE(lHas)
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg0))
			p.MOVQ(int64(1), xPtr(x86_64.R15, vm.DecOffArg1))
			g.emitVMExit(vm.ExitFlushSlab, lRel)
			p.Link(lRel)
			g.emitLoadCtx()
			p.JMP(lRetry)

			p.Link(lHas)
			p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffSlabPos))
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 8))
			if isBin {
				p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 16))
			}
			// Store/append ptr write before emitInlineCopy clobbers RSI/RDI/RCX!
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPtr), x86_64.RDI)
			p.ADDQ(x86_64.RSI, x86_64.RDI) // dst = SlabPtr + slabOff
			g.emitStoreOrAppendPtr(x86_64.RDI, vm.SrcSlab, x86_64.ESI)
			p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 4), x86_64.RSI) // src = BufPtr + IC + 4
			p.LEAQ(xSib(x86_64.RBX, x86_64.RCX, 1, 4), x86_64.RBX) // advance IC
			g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
			p.JMP(lDone)
		}

		p.Link(lZero)
		if isBin {
			g.emitCheckWriteCap(lRetry)
			p.ADDQ(int64(4), x86_64.RBX)
			p.MOVQ(int64(0), xPtr(x86_64.R8, 8))
			p.XORL(x86_64.ECX, x86_64.ECX)
			p.MOVQ(int64(0), xPtr(x86_64.R8, 16))
			g.emitAppendPtrWrite(vm.SrcZeroSlice, x86_64.ECX)
		} else {
			p.ADDQ(int64(4), x86_64.RBX)
			p.MOVQ(int64(0), xPtr(x86_64.R8, 8))
			p.XORL(x86_64.ECX, x86_64.ECX)
			g.emitStoreOrAppendPtr(x86_64.RCX, vm.SrcNil, x86_64.ECX)
		}
		p.Link(lDone)
	case dStrPtr:
		lRetry := g.newLabel("dsprtry")
		lHasStr := g.newLabel("dsphstr")
		lRelStr := g.newLabel("dsprstr")
		lZero := g.newLabel("dspzero")
		lHasSlab := g.newLabel("dsphslb")
		lRelSlab := g.newLabel("dsprslb")
		lDone := g.newLabel("dspdone")

		p.Link(lRetry)
		g.emitCheckAvail(4)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffStrSlabPos), x86_64.R11)
		p.LEAQ(xPtr(x86_64.R11, 16), x86_64.RDX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffStrSlabCap), x86_64.RDX)
		p.JBE(lHasStr)
		g.emitVMExit(vm.ExitFlushStrSlab, lRelStr)
		p.Link(lRelStr)
		g.emitLoadCtx()
		p.JMP(lRetry)

		p.Link(lHasStr)
		p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.ECX)
		p.BSWAPL(x86_64.ECX)
		p.MOVSLQ(x86_64.ECX, x86_64.RCX) // len
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JS(g.lOverErr)
		p.LEAQ(xSib(x86_64.RBX, x86_64.RCX, 1, 4), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lEOF)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JZ(lZero)

		lCheckSlabPtr := g.newLabel("dspchk")
		lLargePtrRes := g.newLabel("dsplres")
		p.CMPQ(int64(defaultSlabSize/2), x86_64.RCX)
		p.JBE(lCheckSlabPtr)
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(int64(2), xPtr(x86_64.R15, vm.DecOffArg1))
		g.emitVMExit(vm.ExitAllocLargeStr, lLargePtrRes)
		p.Link(lLargePtrRes)
		g.emitLoadCtx()
		p.JMP(lDone)

		p.Link(lCheckSlabPtr)
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RSI)
		p.LEAQ(xSib(x86_64.RSI, x86_64.RCX, 1, 0), x86_64.RDX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffSlabCap), x86_64.RDX)
		p.JBE(lHasSlab)
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(int64(1), xPtr(x86_64.R15, vm.DecOffArg1))
		g.emitVMExit(vm.ExitFlushSlab, lRelSlab)
		p.Link(lRelSlab)
		g.emitLoadCtx()
		p.JMP(lRetry)

		p.Link(lHasSlab)
		p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffSlabPos))
		p.LEAQ(xPtr(x86_64.R11, 16), x86_64.RDX)
		p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffStrSlabPos))
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffStrSlabPtr), x86_64.RAX)
		p.ADDQ(x86_64.R11, x86_64.RAX) // RAX = slot
		p.MOVQ(x86_64.RCX, xPtr(x86_64.RAX, 8))
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPtr), x86_64.RDI)
		p.ADDQ(x86_64.RSI, x86_64.RDI) // RDI = dst = SlabPtr + slabOff
		lDirectSP := g.newLabel("dspdir")
		lSlowSP := g.newLabel("dspslow")
		lCopySP := g.newLabel("dspcpy")
		p.TESTL(x86_64.R9d, x86_64.R9d)
		p.JS(lDirectSP)
		p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
		p.JNE(lSlowSP)
		p.Link(lDirectSP)
		p.MOVQ(x86_64.RDI, xPtr(x86_64.RAX, 0))
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R8, 0))
		p.JMP(lCopySP)
		p.Link(lSlowSP)
		p.SHLQ(4, x86_64.R11)
		p.ORQ(int64(vm.SrcStrSlot), x86_64.R11)
		g.emitAppendPtrWriteReg(x86_64.R11d, x86_64.ESI)
		p.Link(lCopySP)
		p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 4), x86_64.RSI)
		p.LEAQ(xSib(x86_64.RBX, x86_64.RCX, 1, 4), x86_64.RBX)
		g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
		p.JMP(lDone)

		p.Link(lZero)
		p.LEAQ(xPtr(x86_64.R11, 16), x86_64.RDX)
		p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffStrSlabPos))
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffStrSlabPtr), x86_64.RDI)
		p.ADDQ(x86_64.R11, x86_64.RDI)
		p.MOVQ(int64(0), xPtr(x86_64.RDI, 8))
		p.ADDQ(int64(4), x86_64.RBX)
		lDirectSPZ := g.newLabel("dspzdir")
		lSlowSPZ := g.newLabel("dspzslow")
		p.TESTL(x86_64.R9d, x86_64.R9d)
		p.JS(lDirectSPZ)
		p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
		p.JNE(lSlowSPZ)
		p.Link(lDirectSPZ)
		p.MOVQ(int64(0), xPtr(x86_64.RDI, 0))
		p.MOVQ(x86_64.RDI, xPtr(x86_64.R8, 0))
		p.JMP(lDone)
		p.Link(lSlowSPZ)
		p.SHLQ(4, x86_64.R11)
		p.ORQ(int64(vm.SrcStrSlotEmpty), x86_64.R11)
		p.XORL(x86_64.ECX, x86_64.ECX)
		g.emitAppendPtrWriteReg(x86_64.R11d, x86_64.ECX)
		p.Link(lDone)
	case dPrimList:
		wireSize := in.iv
		goSize := wireSize
		if in.aux == 1 {
			goSize = 8
		}
		align := goSize
		lRetry := g.newLabel("plretry")
		lTagOk := g.newLabel("pltagok")
		lZero := g.newLabel("plzero")
		lHas := g.newLabel("plhas")
		lRel := g.newLabel("plrel")
		lLoop := g.newLabel("plloop")
		lDone := g.newLabel("pldone")

		p.Link(lRetry)
		g.emitCheckAvail(5)
		g.emitCheckWriteCapIfNotFresh(lRetry)
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RAX)
		p.CMPQ(int64(in.uv)&0xff, x86_64.RAX)
		p.JE(lTagOk)
		p.MOVQ(int64(in.uv)&0xff, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffArg1))
		p.JMP(g.lTypeErr)
		p.Link(lTagOk)

		p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 1), x86_64.ECX)
		p.BSWAPL(x86_64.ECX)
		p.MOVSLQ(x86_64.ECX, x86_64.RCX) // cnt
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JS(g.lOverErr)
		p.JZ(lZero)

		// Wire bytes = cnt * wireSize -> check IC + 5 + wireBytes <= BLEN.
		p.MOVQ(x86_64.RCX, x86_64.RAX)
		switch wireSize {
		case 2:
			p.SHLQ(1, x86_64.RAX)
		case 4:
			p.SHLQ(2, x86_64.RAX)
		case 8:
			p.SHLQ(3, x86_64.RAX)
		}
		p.LEAQ(xSib(x86_64.RBX, x86_64.RAX, 1, 5), x86_64.RDX)
		p.CMPQ(x86_64.R13, x86_64.RDX)
		p.JA(g.lEOF)

		// Go bytes = cnt * goSize -> check slab capacity.
		p.MOVQ(x86_64.RCX, x86_64.RAX)
		switch goSize {
		case 2:
			p.SHLQ(1, x86_64.RAX)
		case 4:
			p.SHLQ(2, x86_64.RAX)
		case 8:
			p.SHLQ(3, x86_64.RAX)
		}
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RSI)
		if align > 1 {
			p.ADDQ(align-1, x86_64.RSI)
			p.ANDQ(^(align - 1), x86_64.RSI)
		}
		p.LEAQ(xSib(x86_64.RSI, x86_64.RAX, 1, 0), x86_64.RDX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffSlabCap), x86_64.RDX)
		p.JBE(lHas)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(align, xPtr(x86_64.R15, vm.DecOffArg1))
		g.emitVMExit(vm.ExitFlushSlab, lRel)
		p.Link(lRel)
		g.emitLoadCtx()
		p.JMP(lRetry)

		p.Link(lHas)
		p.MOVQ(x86_64.RDX, xPtr(x86_64.R15, vm.DecOffSlabPos))
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 8))
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 16))
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPtr), x86_64.RDI)
		p.ADDQ(x86_64.RSI, x86_64.RDI) // dst
		g.emitStoreOrAppendPtr(x86_64.RDI, vm.SrcSlab, x86_64.ESI)
		p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 5), x86_64.RSI) // src
		p.MOVQ(x86_64.RCX, x86_64.RAX)
		switch wireSize {
		case 2:
			p.SHLQ(1, x86_64.RAX)
		case 4:
			p.SHLQ(2, x86_64.RAX)
		case 8:
			p.SHLQ(3, x86_64.RAX)
		}
		p.LEAQ(xSib(x86_64.RBX, x86_64.RAX, 1, 5), x86_64.RBX) // advance IC
		if wireSize == 1 {
			g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
		} else if wireSize == 8 || (wireSize == 4 && in.aux == 0) || wireSize == 2 {
			emitSIMDBswapX64(p, g.newLabel, wireSize)
		} else {
			p.Link(lLoop)
			p.MOVL(xPtr(x86_64.RSI, 0), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVSLQ(x86_64.EAX, x86_64.RAX)
			p.MOVQ(x86_64.RAX, xPtr(x86_64.RDI, 0))
			p.ADDQ(int64(4), x86_64.RSI)
			p.ADDQ(int64(8), x86_64.RDI)
			p.SUBQ(int64(1), x86_64.RCX)
			p.JNZ(lLoop)
		}
		p.JMP(lDone)

		p.Link(lZero)
		g.emitCheckWriteCap(lRetry)
		p.ADDQ(int64(5), x86_64.RBX)
		p.MOVQ(int64(0), xPtr(x86_64.R8, 8))
		p.MOVQ(int64(0), xPtr(x86_64.R8, 16))
		p.XORL(x86_64.ECX, x86_64.ECX)
		g.emitAppendPtrWrite(vm.SrcZeroSlice, x86_64.ECX)
		p.Link(lDone)
	case dSeek:
		if fitsInt32(in.iv) {
			p.ADDQ(in.iv, x86_64.R8)
		} else {
			p.MOVQ(in.iv, x86_64.RAX)
			p.ADDQ(x86_64.RAX, x86_64.R8)
		}
		p.MOVQ(uint64(in.iv)<<32, x86_64.RAX)
		p.ADDQ(x86_64.RAX, x86_64.R9)
	case dPush:
		lRetry := g.newLabel("dpretry")
		lOk := g.newLabel("dpok")
		lRel := g.newLabel("dprel")
		p.Link(lRetry)
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffST), x86_64.RAX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffStackCap), x86_64.RAX)
		p.JB(lOk)
		g.emitVMExit(vm.ExitGrowStack, lRel)
		p.Link(lRel)
		g.emitLoadCtx()
		p.JMP(lRetry)
		p.Link(lOk)
		p.LEAQ(xSib(x86_64.RAX, x86_64.RAX, 2, 0), x86_64.RDX)
		p.SHLQ(3, x86_64.RDX)
		g.emitLoadDecStackBase(x86_64.RCX)
		p.ADDQ(x86_64.RDX, x86_64.RCX)
		p.MOVQ(x86_64.R8, xPtr(x86_64.RCX, vm.DecFrameWP))
		p.MOVQ(x86_64.R9, xPtr(x86_64.RCX, vm.DecFrameObjIdx))
		p.MOVQ(int64(0), xPtr(x86_64.RCX, vm.DecFrameCounter))
		p.ADDQ(int64(1), x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffST))
	case dPop:
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffST), x86_64.RAX)
		p.SUBQ(int64(1), x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffST))
		p.LEAQ(xSib(x86_64.RAX, x86_64.RAX, 2, 0), x86_64.RDX)
		p.SHLQ(3, x86_64.RDX)
		g.emitLoadDecStackBase(x86_64.RCX)
		p.ADDQ(x86_64.RDX, x86_64.RCX)
		p.MOVQ(xPtr(x86_64.RCX, vm.DecFrameWP), x86_64.R8)
		p.MOVQ(xPtr(x86_64.RCX, vm.DecFrameObjIdx), x86_64.R9)
	case dDerefAlloc:
		if dd := g.ir.derefTypes[in.iv]; dd.inArena {
			lSlow := g.newLabel("daslow")
			lDone := g.newLabel("dadone")
			lRes := g.newLabel("dares")
			p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
			p.JNE(lSlow)
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffArenaPtr), x86_64.RSI)
			p.TESTQ(x86_64.RSI, x86_64.RSI)
			p.JZ(lSlow)
			p.MOVQ(uint64(1)<<dd.arenaSlot, x86_64.RCX)
			p.TESTQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArenaUsed))
			p.JNZ(lSlow)
			p.ORQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArenaUsed))
			p.MOVL(int64(dd.arenaOff), x86_64.EDI)
			p.LEAQ(xSib(x86_64.RSI, x86_64.RDI, 1, 0), x86_64.RSI)
			p.MOVQ(x86_64.RSI, xPtr(x86_64.R8, 0)) // *dst == nil verified above; arenaBase rooted on runDecode stack.
			p.MOVQ(x86_64.RSI, x86_64.R8)
			p.MOVQ(x86_64.RDI, x86_64.R9)
			p.SHLQ(32, x86_64.R9)
			p.MOVL(int64(vm.ObjArena), x86_64.EAX)
			p.ADDQ(x86_64.RAX, x86_64.R9)
			p.JMP(lDone)

			p.Link(lSlow)
			p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
			g.emitVMExit(vm.ExitDerefAlloc, lRes)
			p.Link(lRes)
			g.emitLoadCtx()
			p.Link(lDone)
		} else {
			lRes := g.newLabel("dares")
			p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
			g.emitVMExit(vm.ExitDerefAlloc, lRes)
			p.Link(lRes)
			g.emitLoadCtx()
		}
	case dAllocSlice:
		lTagOk := g.newLabel("astagok")
		lSlow := g.newLabel("asslow")
		lDone := g.newLabel("asdone")
		lNonZero := g.newLabel("asnz")
		lRes := g.newLabel("asres")
		g.emitCheckAvail(5)
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RAX)
		p.CMPQ(int64(in.uv)&0xff, x86_64.RAX)
		p.JE(lTagOk)
		p.MOVQ(int64(in.uv)&0xff, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffArg1))
		p.JMP(g.lTypeErr)
		p.Link(lTagOk)
		p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 1), x86_64.ECX)
		p.BSWAPL(x86_64.ECX)
		p.MOVSLQ(x86_64.ECX, x86_64.RCX)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JS(g.lOverErr)
		p.ADDQ(int64(5), x86_64.RBX)

		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JNZ(lNonZero)
		// cnt == 0 fast path: non-nil empty slice without VM-Exit.
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffWriteLen), x86_64.RAX)
		p.CMPQ(xPtr(x86_64.R15, vm.DecOffWriteCap), x86_64.RAX)
		p.JAE(lSlow)
		p.MOVQ(int64(0), xPtr(x86_64.R8, 8))
		p.MOVQ(int64(0), xPtr(x86_64.R8, 16))
		p.XORL(x86_64.ESI, x86_64.ESI)
		g.emitAppendPtrWrite(vm.SrcZeroSlice, x86_64.ESI)
		g.emitTopFrameAddr()
		p.MOVQ(int64(0), xPtr(x86_64.RDX, vm.DecFrameCounter))
		p.JMP(lDone)

		p.Link(lNonZero)
		if in.aux == 1 {
			// []string fast path: allocate directly from StrSlab without VM-Exit!
			p.MOVQ(x86_64.R13, x86_64.RAX)
			p.SUBQ(x86_64.RBX, x86_64.RAX)
			p.CMPQ(x86_64.RAX, x86_64.RCX)
			p.JA(lSlow)
			lWCapOk := g.newLabel("aswcok")
			p.TESTL(x86_64.R9d, x86_64.R9d)
			p.JS(lWCapOk)
			p.CMPQ(int64(0), xPtr(x86_64.R8, 0))
			p.JE(lWCapOk)
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffWriteLen), x86_64.RAX)
			p.CMPQ(xPtr(x86_64.R15, vm.DecOffWriteCap), x86_64.RAX)
			p.JAE(lSlow)
			p.Link(lWCapOk)
			p.MOVQ(x86_64.RCX, x86_64.RDI)
			p.SHLQ(4, x86_64.RDI)
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffStrSlabPos), x86_64.RSI)
			p.MOVQ(x86_64.RSI, x86_64.RAX)
			p.ADDQ(x86_64.RDI, x86_64.RAX)
			p.CMPQ(xPtr(x86_64.R15, vm.DecOffStrSlabCap), x86_64.RAX)
			p.JA(lSlow)
			p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffStrSlabPos))
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 8))
			p.MOVQ(x86_64.RCX, xPtr(x86_64.R8, 16))
			p.MOVQ(xPtr(x86_64.R15, vm.DecOffStrSlabPtr), x86_64.RDI)
			p.ADDQ(x86_64.RSI, x86_64.RDI)
			g.emitStoreOrAppendPtr(x86_64.RDI, vm.SrcStrSlice, x86_64.ESI)
			p.MOVQ(x86_64.RDI, x86_64.R8)
			p.MOVQ(x86_64.RSI, x86_64.R9)
			p.SHLQ(32, x86_64.R9)
			p.MOVL(int64(vm.ObjStrSlab), x86_64.EAX)
			p.ADDQ(x86_64.RAX, x86_64.R9)
			g.emitTopFrameAddr()
			p.MOVQ(x86_64.RCX, xPtr(x86_64.RDX, vm.DecFrameCounter))
			p.JMP(lDone)
		}

		p.Link(lSlow)
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg1))
		g.emitVMExit(vm.ExitAllocSlice, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
		p.Link(lDone)
	case dListIfZero:
		g.emitTopFrameAddr()
		p.CMPQ(int64(0), xPtr(x86_64.RDX, vm.DecFrameCounter))
		p.JE(g.lbl[in.to])
	case dListNext:
		lDone := g.newLabel("dlndone")
		lRes := g.newLabel("dlnres")
		g.emitTopFrameAddr()
		p.MOVQ(xPtr(x86_64.RDX, vm.DecFrameCounter), x86_64.RCX)
		p.SUBQ(int64(1), x86_64.RCX)
		p.JZ(lDone)
		p.MOVQ(x86_64.RCX, xPtr(x86_64.RDX, vm.DecFrameCounter))
		p.ADDQ(in.iv, x86_64.R8)
		p.MOVQ(uint64(in.iv)<<32, x86_64.RAX)
		p.ADDQ(x86_64.RAX, x86_64.R9)
		p.SUBQ(int64(1), xPtr(x86_64.R15, vm.DecOffLoopBudget))
		p.JNZ(g.lbl[in.to])
		g.emitVMExit(vm.ExitYield, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
		p.JMP(g.lbl[in.to])
		p.Link(lDone)
	case dStructReadHdr:
		g.emitCheckAvail(1)
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.R10)
		p.ADDQ(int64(1), x86_64.RBX)
		p.TESTQ(x86_64.R10, x86_64.R10)
		p.JZ(g.lbl[in.to])
		g.emitCheckAvail(2)
		p.MOVZWQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.R11)
		p.ROLW(8, x86_64.R11w)
		p.ADDQ(int64(2), x86_64.RBX)
	case dBatchCheck:
		if fitsInt32(in.iv) {
			p.LEAQ(xPtr(x86_64.RBX, int32(in.iv)), x86_64.RAX)
		} else {
			p.MOVQ(in.iv, x86_64.RAX)
			p.ADDQ(x86_64.RBX, x86_64.RAX)
		}
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lbl[in.to])
	case dExpectHdr:
		// Speculative 3B header check (page-boundary safe: check IC+3 <= BLEN before loading).
		p.LEAQ(xPtr(x86_64.RBX, 3), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lbl[in.to])
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RCX)
		p.CMPQ(int64(in.uv)&0xff, x86_64.RCX)
		p.JNE(g.lbl[in.to])
		p.MOVZWQ(xSib(x86_64.R12, x86_64.RBX, 1, 1), x86_64.RCX)
		idBE := int64(((uint64(in.iv) & 0xff) << 8) | ((uint64(in.iv) >> 8) & 0xff))
		p.CMPQ(idBE, x86_64.RCX)
		p.JNE(g.lbl[in.to])
		p.MOVQ(x86_64.RAX, x86_64.RBX)
	case dExpectScalarAt:
		tag := int64(in.uv) & 0xff
		fid := uint64(uint32(in.uv) >> 8)
		idBE := int64(((fid & 0xff) << 8) | ((fid >> 8) & 0xff))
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
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RCX)
		p.CMPQ(tag, x86_64.RCX)
		p.JNE(g.lbl[in.to])
		p.MOVZWQ(xSib(x86_64.R12, x86_64.RBX, 1, 1), x86_64.RCX)
		p.CMPQ(idBE, x86_64.RCX)
		p.JNE(g.lbl[in.to])
		switch {
		case wireSize == 1:
			p.MOVB(xSib(x86_64.R12, x86_64.RBX, 1, 3), x86_64.AL)
		case wireSize == 2:
			p.MOVW(xSib(x86_64.R12, x86_64.RBX, 1, 3), x86_64.AX)
			p.ROLW(8, x86_64.AX)
		case wireSize == 4 && !isEnum:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 3), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
		case wireSize == 4 && isEnum:
			p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 3), x86_64.EAX)
			p.BSWAPL(x86_64.EAX)
			p.MOVSLQ(x86_64.EAX, x86_64.RAX)
		case wireSize == 8:
			p.MOVQ(xSib(x86_64.R12, x86_64.RBX, 1, 3), x86_64.RAX)
			p.BSWAPQ(x86_64.RAX)
		}
		g.emitStoreScalarAt(goSize, in.iv)
		p.ADDQ(3+wireSize, x86_64.RBX)
	case dExpectStop:
		// Speculative 1B tSTOP (0x00) check.
		p.LEAQ(xPtr(x86_64.RBX, 1), x86_64.RAX)
		p.CMPQ(x86_64.R13, x86_64.RAX)
		p.JA(g.lEOF)
		p.MOVZBQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RCX)
		p.TESTQ(x86_64.RCX, x86_64.RCX)
		p.JNZ(g.lbl[in.to])
		p.MOVQ(x86_64.RAX, x86_64.RBX)
	case dDenseSwitch:
		lDef := g.newLabel("dswdef")
		tabRef := g.newLabel("dswtab")
		tgts := make([]*x86_64.Label, len(in.sw))
		for i, t := range in.sw {
			if t < 0 {
				tgts[i] = lDef
			} else {
				tgts[i] = g.lbl[t]
			}
		}
		g.tabs = append(g.tabs, x64SwitchTab{ref: tabRef, tgts: tgts})
		p.MOVQ(x86_64.R11, x86_64.RAX)
		if in.uv != 0 {
			p.SUBQ(int64(in.uv), x86_64.RAX)
		}
		p.CMPQ(int64(len(in.sw)), x86_64.RAX)
		p.JAE(lDef)
		p.LEAQ(x86_64.Ref(tabRef), x86_64.RDX)
		p.MOVSLQ(xSib(x86_64.RDX, x86_64.RAX, 4, 0), x86_64.RCX)
		p.ADDQ(x86_64.RCX, x86_64.RDX)
		p.JMPQ(x86_64.RDX)
		p.Link(lDef)
	case dSparseSwitch:
		n := len(in.sw) / 2
		ids := in.sw[:n]
		tgts := in.sw[n:]
		lDef := g.newLabel("spdef")
		g.emitBinarySearch(ids, tgts, lDef)
		p.Link(lDef)
	case dCheckTag:
		p.CMPQ(int64(in.uv)&0xff, x86_64.R10)
		p.JNE(g.lbl[in.to])
	case dSkipField:
		lRes := g.newLabel("skfres")
		g.emitVMExit(vm.ExitSkipField, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dSkipStruct:
		lRes := g.newLabel("sksres")
		g.emitVMExit(vm.ExitSkipStruct, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dInitDefault:
		lRes := g.newLabel("idres")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		g.emitVMExit(vm.ExitInitDefault, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dReqInlineInit:
		g.emitTopFrameAddr()
		p.MOVQ(in.iv, x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.RDX, vm.DecFrameCounter))
	case dReqInlineMark:
		g.emitTopFrameAddr()
		p.MOVQ(^(uint64(1) << uint(in.iv)), x86_64.RAX)
		p.ANDQ(x86_64.RAX, xPtr(x86_64.RDX, vm.DecFrameCounter))
	case dReqInlineCheck:
		lOk := g.newLabel("rqok")
		g.emitTopFrameAddr()
		p.MOVQ(xPtr(x86_64.RDX, vm.DecFrameCounter), x86_64.RAX)
		p.TESTQ(x86_64.RAX, x86_64.RAX)
		p.JZ(lOk)
		p.MOVQ(int64(in.uv), xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffArg1))
		p.MOVQ(int64(0), xPtr(x86_64.R15, vm.DecOffArg2))
		p.MOVQ(int64(vm.ErrMissingRequired), xPtr(x86_64.R15, vm.DecOffErrCode))
		p.JMP(g.lErrOut)
		p.Link(lOk)
	case dReqWideInit:
		p.MOVQ(in.iv, x86_64.RAX)
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, int32(vm.DecOffReqBits+int(in.uv)*8)))
	case dReqWideMark:
		p.MOVQ(^(uint64(1) << uint(in.iv)), x86_64.RAX)
		p.ANDQ(x86_64.RAX, xPtr(x86_64.R15, int32(vm.DecOffReqBits+int(in.uv)*8)))
	case dReqWideCheck:
		numWords := int(in.aux)
		lOk := g.newLabel("rwok")
		lFound := g.newLabel("rwfnd")
		p.MOVQ(xPtr(x86_64.R15, vm.DecOffReqBits), x86_64.RAX)
		for w := 1; w < numWords; w++ {
			p.ORQ(xPtr(x86_64.R15, int32(vm.DecOffReqBits+w*8)), x86_64.RAX)
		}
		p.TESTQ(x86_64.RAX, x86_64.RAX)
		p.JZ(lOk)
		for w := 0; w < numWords; w++ {
			p.MOVQ(xPtr(x86_64.R15, int32(vm.DecOffReqBits+w*8)), x86_64.RAX)
			p.MOVQ(int64(w), x86_64.RCX)
			if w < numWords-1 {
				p.TESTQ(x86_64.RAX, x86_64.RAX)
				p.JNZ(lFound)
			}
		}
		p.Link(lFound)
		p.MOVQ(int64(in.uv), xPtr(x86_64.R15, vm.DecOffArg0))
		p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffArg1))
		p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg2))
		p.MOVQ(int64(vm.ErrMissingRequired), xPtr(x86_64.R15, vm.DecOffErrCode))
		p.JMP(g.lErrOut)
		p.Link(lOk)
	case dReqMultiInit:
		lRes := g.newLabel("rmires")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		g.emitVMExit(vm.ExitReqBitmapInit, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dReqMultiMark:
		lRes := g.newLabel("rmmres")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		g.emitVMExit(vm.ExitReqBitmapMark, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dReqMultiCheck:
		lRes := g.newLabel("rmcres")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		g.emitVMExit(vm.ExitReqBitmapChk, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	case dDecodeMap:
		md := g.ir.maps[in.iv]
		if swissMapDecFastReady && md.fast == mapFastStrStr && md.swissOK {
			g.emitDecodeMapStrStrFast(in.iv)
		} else {
			lRes := g.newLabel("dmres")
			p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
			g.emitVMExit(vm.ExitDecodeMap, lRes)
			p.Link(lRes)
			g.emitLoadCtx()
		}
	case dDecodeDefer:
		lRes := g.newLabel("ddres")
		p.MOVQ(in.iv, xPtr(x86_64.R15, vm.DecOffArg0))
		g.emitVMExit(vm.ExitDecodeDefer, lRes)
		p.Link(lRes)
		g.emitLoadCtx()
	}
}

func (g *decGenX64) emitBinarySearch(ids, tgts []int, lDef *x86_64.Label) {
	p := g.p
	if len(ids) <= 4 {
		for i, id := range ids {
			p.CMPQ(int64(id), x86_64.R11)
			p.JE(g.lbl[tgts[i]])
		}
		p.JMP(lDef)
		return
	}
	mid := len(ids) / 2
	lRight := g.newLabel("spright")
	p.CMPQ(int64(ids[mid]), x86_64.R11)
	p.JE(g.lbl[tgts[mid]])
	p.JA(lRight)
	g.emitBinarySearch(ids[:mid], tgts[:mid], lDef)
	p.Link(lRight)
	g.emitBinarySearch(ids[mid+1:], tgts[mid+1:], lDef)
}

// emitDecodeMapStrStrFast emits a zero-VM-exit inline decoder for small (1..8 entries)
// map[string]string fields into a pre-allocated SwissMap bundle slab, recording the
// bundle in PendMap for deferred batch hashing & write-barrier commit in Go.
func (g *decGenX64) emitDecodeMapStrStrFast(mapIdx int64) {
	p := g.p
	lSlow := g.newLabel("dmslow")
	lRes := g.newLabel("dmres")
	lDone := g.newLabel("dmdone")
	lScanLoop := g.newLabel("dmscan")
	lCopyLoop := g.newLabel("dmcopy")
	lEmptyStr := g.newLabel("dmempty")
	lNextStr := g.newLabel("dmnext")

	// 1. Capacity & wire header checks (any failure falls back cleanly with zero side effects).
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffPendMapPos), x86_64.RAX)
	p.CMPQ(xPtr(x86_64.R15, vm.DecOffPendMapEnd), x86_64.RAX)
	p.JAE(lSlow)

	p.MOVQ(xPtr(x86_64.R15, vm.DecOffMapSlabPos), x86_64.RAX)
	p.LEAQ(xPtr(x86_64.RAX, swissStrStrBundleSize), x86_64.RDX)
	p.CMPQ(xPtr(x86_64.R15, vm.DecOffMapSlabEnd), x86_64.RDX)
	p.JA(lSlow)

	p.LEAQ(xPtr(x86_64.RBX, 6), x86_64.RSI)
	p.CMPQ(x86_64.R13, x86_64.RSI)
	p.JA(lSlow)

	p.MOVZWL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.EAX)
	p.CMPL(int64(defs.T_string)|(int64(defs.T_string)<<8), x86_64.EAX)
	p.JNE(lSlow)

	p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 2), x86_64.ECX)
	p.BSWAPL(x86_64.ECX)
	p.LEAQ(xPtr(x86_64.RCX, -1), x86_64.RAX)
	p.CMPQ(int64(8), x86_64.RAX)
	p.JAE(lSlow)
	p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg0))

	// 2. Pre-scan all 2*cnt string lengths to validate buffer bounds and total slab space.
	p.SHLQ(1, x86_64.RCX)
	p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffArg1))
	p.XORL(x86_64.EDI, x86_64.EDI)
	p.Link(lScanLoop)
	p.LEAQ(xPtr(x86_64.RSI, 4), x86_64.RDX)
	p.CMPQ(x86_64.R13, x86_64.RDX)
	p.JA(lSlow)
	p.MOVL(xSib(x86_64.R12, x86_64.RSI, 1, 0), x86_64.EAX)
	p.BSWAPL(x86_64.EAX)
	p.TESTL(x86_64.EAX, x86_64.EAX)
	p.JS(lSlow)
	p.LEAQ(xSib(x86_64.RDX, x86_64.RAX, 1, 0), x86_64.RSI)
	p.CMPQ(x86_64.R13, x86_64.RSI)
	p.JA(lSlow)
	p.ADDQ(x86_64.RAX, x86_64.RDI)
	p.SUBQ(int64(1), x86_64.RCX)
	p.JNZ(lScanLoop)

	p.ADDQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RDI)
	p.CMPQ(xPtr(x86_64.R15, vm.DecOffSlabCap), x86_64.RDI)
	p.JA(lSlow)

	// 3. Copy all 2*cnt strings into noscanSlab and write string headers into bundle.grp.slots.
	p.ADDQ(int64(6), x86_64.RBX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffMapSlabPtr), x86_64.R11)
	p.ADDQ(xPtr(x86_64.R15, vm.DecOffMapSlabPos), x86_64.R11)
	p.ADDQ(int64(swissStrStrSlotsOff), x86_64.R11)

	p.Link(lCopyLoop)
	p.MOVL(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.ECX)
	p.BSWAPL(x86_64.ECX)
	p.ADDQ(int64(4), x86_64.RBX)
	p.TESTL(x86_64.ECX, x86_64.ECX)
	p.JZ(lEmptyStr)

	p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPos), x86_64.RAX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffSlabPtr), x86_64.RDI)
	p.ADDQ(x86_64.RAX, x86_64.RDI)
	p.MOVQ(x86_64.RDI, xPtr(x86_64.R11, 0))
	p.MOVQ(x86_64.RCX, xPtr(x86_64.R11, 8))
	p.ADDQ(x86_64.RCX, x86_64.RAX)
	p.MOVQ(x86_64.RAX, xPtr(x86_64.R15, vm.DecOffSlabPos))
	p.LEAQ(xSib(x86_64.R12, x86_64.RBX, 1, 0), x86_64.RSI)
	p.ADDQ(x86_64.RCX, x86_64.RBX)
	g.emitInlineCopy(x86_64.RDI, x86_64.RSI, x86_64.RCX)
	p.JMP(lNextStr)

	p.Link(lEmptyStr)
	p.MOVQ(int64(0), xPtr(x86_64.R11, 0))
	p.MOVQ(int64(0), xPtr(x86_64.R11, 8))

	p.Link(lNextStr)
	p.ADDQ(int64(16), x86_64.R11)
	p.SUBQ(int64(1), xPtr(x86_64.R15, vm.DecOffArg1))
	p.JNZ(lCopyLoop)

	// 4. Commit bundle count, advance MapSlabPos, and append pending entry {ObjIdx|ObjOff, mapPos}.
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffMapSlabPos), x86_64.RDX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffMapSlabPtr), x86_64.RAX)
	p.ADDQ(x86_64.RDX, x86_64.RAX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffArg0), x86_64.RCX)
	p.MOVQ(x86_64.RCX, xPtr(x86_64.RAX, 0))
	p.LEAQ(xPtr(x86_64.RDX, swissStrStrBundleSize), x86_64.RCX)
	p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffMapSlabPos))
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffPendMapPtr), x86_64.RAX)
	p.MOVQ(xPtr(x86_64.R15, vm.DecOffPendMapPos), x86_64.RCX)
	p.ADDQ(x86_64.RCX, x86_64.RAX)
	p.MOVQ(x86_64.R9, xPtr(x86_64.RAX, 0))
	p.MOVL(x86_64.EDX, xPtr(x86_64.RAX, 8))
	p.ADDQ(int64(pendingSwissStrStrSz), x86_64.RCX)
	p.MOVQ(x86_64.RCX, xPtr(x86_64.R15, vm.DecOffPendMapPos))
	p.JMP(lDone)

	// 5. Slow fallback: ExitDecodeMap.
	p.Link(lSlow)
	p.MOVQ(mapIdx, xPtr(x86_64.R15, vm.DecOffArg0))
	g.emitVMExit(vm.ExitDecodeMap, lRes)
	p.Link(lRes)
	g.emitLoadCtx()

	p.Link(lDone)
}
