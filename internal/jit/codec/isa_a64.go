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
	"encoding/binary"
	"fmt"
)

// ARM64 register numbers (0..30, 31=XZR).
// Leaf-Frame invariant: NEVER touch SP(31 in sp-forms), X18, X28(g), X29(FP), X30(LR).
type a64Reg uint32

const (
	aX0 a64Reg = iota
	aX1
	aX2
	aX3
	aX4
	aX5
	aX6
	aX7
	aX8
	aX9
	aX10
	aX11
	aX12
	aX13
	aX14
	aX15
	aX16
	aX17
	_ // X18 reserved on darwin/windows
	aX19
	aX20
	aX21
	aX22
	aX23
	aX24
	aX25
	aX26
	aX27
	_ // X28 = g
	_ // X29 = FP
	_ // X30 = LR
	aXZR a64Reg = 31
)

type a64Cond uint32

const (
	aEQ a64Cond = 0
	aNE a64Cond = 1
	aHS a64Cond = 2 // unsigned >=
	aLO a64Cond = 3 // unsigned <
	aHI a64Cond = 8 // unsigned >
	aLS a64Cond = 9 // unsigned <=
	aGE a64Cond = 10
	aLT a64Cond = 11
	aGT a64Cond = 12
	aLE a64Cond = 13
)

type a64FixKind uint8

const (
	aFixB a64FixKind = iota
	aFixBCond
	aFixCBZ
	aFixCBNZ
	aFixTBZ
	aFixADR
	aFixOffset32 // patches MOVZ+MOVK pair with target label byte offset from code base 0
)

type a64Fixup struct {
	wordIdx int
	label   int
	kind    a64FixKind
	rd      a64Reg
	cond    a64Cond
}

type a64JumpTable struct {
	baseLabel int
	targets   []int // label IDs
}

type a64Asm struct {
	words  []uint32
	labels []int // word index per label (-1 = unbound)
	fixups []a64Fixup
	tables []a64JumpTable
}

func (a *a64Asm) newLabel() int {
	id := len(a.labels)
	a.labels = append(a.labels, -1)
	return id
}

func (a *a64Asm) bind(label int) {
	if a.labels[label] != -1 {
		panic("asm_arm64: label already bound")
	}
	a.labels[label] = len(a.words)
}

func (a *a64Asm) emit(w uint32) {
	a.words = append(a.words, w)
}

func (a *a64Asm) ret() {
	a.emit(0xd65f03c0)
}

func (a *a64Asm) br(rn a64Reg) {
	a.emit(0xd61f0000 | (uint32(rn) << 5))
}

func (a *a64Asm) mov(rd, rm a64Reg) {
	if rd == rm {
		return
	}
	// ORR Xd, XZR, Xm
	a.emit(0xaa000000 | (uint32(rm) << 16) | (uint32(aXZR) << 5) | uint32(rd))
}

func (a *a64Asm) movImm(rd a64Reg, val uint64) {
	if val == 0 {
		a.emit(0xd2800000 | uint32(rd)) // MOVZ Xd, #0
		return
	}
	// Check if ~val fits in a single MOVN (negative small numbers).
	inv := ^val
	if inv <= 0xffff {
		a.emit(0x92800000 | (uint32(inv) << 5) | uint32(rd)) // MOVN Xd, #inv
		return
	}
	first := true
	for hw := uint32(0); hw < 4; hw++ {
		chunk := uint32((val >> (hw * 16)) & 0xffff)
		if chunk == 0 {
			continue
		}
		if first {
			a.emit(0xd2800000 | (hw << 21) | (chunk << 5) | uint32(rd))
			first = false
		} else {
			a.emit(0xf2800000 | (hw << 21) | (chunk << 5) | uint32(rd))
		}
	}
}

// movLabelOffset emits a fixed 2-instruction MOVZ+MOVK sequence patched with label's byte offset.
func (a *a64Asm) movLabelOffset(rd a64Reg, label int) {
	idx := len(a.words)
	a.emit(0xd2800000 | uint32(rd))             // MOVZ rd, #lo16
	a.emit(0xf2800000 | (1 << 21) | uint32(rd)) // MOVK rd, #hi16, LSL #16
	a.fixups = append(a.fixups, a64Fixup{wordIdx: idx, label: label, kind: aFixOffset32, rd: rd})
}

func (a *a64Asm) addReg(rd, rn, rm a64Reg) {
	a.emit(0x8b000000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) subReg(rd, rn, rm a64Reg) {
	a.emit(0xcb000000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) mulReg(rd, rn, rm a64Reg) {
	a.emit(0x9b007c00 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) cmpReg(rn, rm a64Reg) {
	a.emit(0xeb000000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(aXZR))
}

func (a *a64Asm) addImm(rd, rn a64Reg, imm int64, scratch a64Reg) {
	if imm == 0 {
		a.mov(rd, rn)
		return
	}
	if imm > 0 && imm < 4096 {
		a.emit(0x91000000 | (uint32(imm) << 10) | (uint32(rn) << 5) | uint32(rd))
		return
	}
	if imm < 0 && -imm < 4096 {
		a.emit(0xd1000000 | (uint32(-imm) << 10) | (uint32(rn) << 5) | uint32(rd))
		return
	}
	if imm > 0 {
		a.movImm(scratch, uint64(imm))
		a.addReg(rd, rn, scratch)
	} else {
		a.movImm(scratch, uint64(-imm))
		a.subReg(rd, rn, scratch)
	}
}

func (a *a64Asm) subImm(rd, rn a64Reg, imm int64, scratch a64Reg) {
	a.addImm(rd, rn, -imm, scratch)
}

func (a *a64Asm) cmpImm(rn a64Reg, imm uint64, scratch a64Reg) {
	if imm < 4096 {
		a.emit(0xf1000000 | (uint32(imm) << 10) | (uint32(rn) << 5) | uint32(aXZR))
		return
	}
	a.movImm(scratch, imm)
	a.cmpReg(rn, scratch)
}

func (a *a64Asm) andReg(rd, rn, rm a64Reg) {
	a.emit(0x8a000000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) bicReg(rd, rn, rm a64Reg) {
	a.emit(0x8a200000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) orrReg(rd, rn, rm a64Reg) {
	a.emit(0xaa000000 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) lslImm(rd, rn a64Reg, shift uint32) {
	if shift == 0 {
		a.mov(rd, rn)
		return
	}
	immr := (64 - shift) & 63
	imms := 63 - shift
	a.emit(0xd3400000 | (immr << 16) | (imms << 10) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) lsrImm(rd, rn a64Reg, shift uint32) {
	if shift == 0 {
		a.mov(rd, rn)
		return
	}
	a.emit(0xd340fc00 | (shift << 16) | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) sxtw(rd, rn a64Reg) {
	a.emit(0x93407c00 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) rev16(rd, rn a64Reg) {
	a.emit(0x5ac00400 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) rev32(rd, rn a64Reg) {
	a.emit(0x5ac00800 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) rev64(rd, rn a64Reg) {
	a.emit(0xdac00c00 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) rbit(rd, rn a64Reg) {
	a.emit(0xdac00000 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) clz(rd, rn a64Reg) {
	a.emit(0xdac01000 | (uint32(rn) << 5) | uint32(rd))
}

func (a *a64Asm) ldrq(vt uint32, rn a64Reg, off uint32) {
	a.emit(0x3dc00000 | ((off >> 4) << 10) | (uint32(rn) << 5) | (vt & 31))
}

func (a *a64Asm) strq(vt uint32, rn a64Reg, off uint32) {
	a.emit(0x3d800000 | ((off >> 4) << 10) | (uint32(rn) << 5) | (vt & 31))
}

func (a *a64Asm) rev64v16b(vd, vn uint32) {
	a.emit(0x4e200800 | ((vn & 31) << 5) | (vd & 31))
}

func (a *a64Asm) rev32v16b(vd, vn uint32) {
	a.emit(0x6e200800 | ((vn & 31) << 5) | (vd & 31))
}

func (a *a64Asm) rev16v16b(vd, vn uint32) {
	a.emit(0x4e201800 | ((vn & 31) << 5) | (vd & 31))
}

// Unsigned scaled-offset loads and stores.
func (a *a64Asm) ldrb(rt, rn a64Reg, off uint32) {
	a.emit(0x39400000 | (off << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldrh(rt, rn a64Reg, off uint32) {
	if off&1 != 0 {
		panic("asm_arm64: unaligned ldrh immediate offset")
	}
	a.emit(0x79400000 | ((off >> 1) << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldrw(rt, rn a64Reg, off uint32) {
	if off&3 != 0 {
		panic("asm_arm64: unaligned ldrw immediate offset")
	}
	a.emit(0xb9400000 | ((off >> 2) << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldr(rt, rn a64Reg, off uint32) {
	if off&7 != 0 {
		panic("asm_arm64: unaligned ldr immediate offset")
	}
	a.emit(0xf9400000 | ((off >> 3) << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strb(rt, rn a64Reg, off uint32) {
	a.emit(0x39000000 | (off << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strh(rt, rn a64Reg, off uint32) {
	if off&1 != 0 {
		panic("asm_arm64: unaligned strh immediate offset")
	}
	a.emit(0x79000000 | ((off >> 1) << 10) | (uint32(rn) << 5) | uint32(rt))
}

// sturh emits STURH Wt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) sturh(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: sturh offset out of range")
	}
	a.emit(0x78000000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

// sturw emits STUR Wt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) sturw(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: sturw offset out of range")
	}
	a.emit(0xb8000000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

// stur emits STUR Xt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) stur(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: stur offset out of range")
	}
	a.emit(0xf8000000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

// ldurh emits LDURH Wt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) ldurh(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: ldurh offset out of range")
	}
	a.emit(0x78400000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

// ldurw emits LDUR Wt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) ldurw(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: ldurw offset out of range")
	}
	a.emit(0xb8400000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

// ldur emits LDUR Xt, [Xn, #simm9] (unscaled signed 9-bit byte offset).
func (a *a64Asm) ldur(rt, rn a64Reg, off int32) {
	if off < -256 || off > 255 {
		panic("asm_arm64: ldur offset out of range")
	}
	a.emit(0xf8400000 | ((uint32(off) & 0x1ff) << 12) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strw(rt, rn a64Reg, off uint32) {
	if off&3 != 0 {
		panic("asm_arm64: unaligned strw immediate offset")
	}
	a.emit(0xb9000000 | ((off >> 2) << 10) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) str(rt, rn a64Reg, off uint32) {
	if off&7 != 0 {
		panic("asm_arm64: unaligned str immediate offset")
	}
	a.emit(0xf9000000 | ((off >> 3) << 10) | (uint32(rn) << 5) | uint32(rt))
}

// Register-offset loads and stores: [Xn, Xm]
func (a *a64Asm) ldrbReg(rt, rn, rm a64Reg) {
	a.emit(0x38606800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldrhReg(rt, rn, rm a64Reg) {
	a.emit(0x78606800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldrwReg(rt, rn, rm a64Reg) {
	a.emit(0xb8606800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) ldrReg(rt, rn, rm a64Reg) {
	a.emit(0xf8606800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

// LDRSW Xt, [Xn, Xm, LSL #2]
func (a *a64Asm) ldrswScaled(rt, rn, rm a64Reg) {
	a.emit(0xb8a07800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strbReg(rt, rn, rm a64Reg) {
	a.emit(0x38206800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strhReg(rt, rn, rm a64Reg) {
	a.emit(0x78206800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strwReg(rt, rn, rm a64Reg) {
	a.emit(0xb8206800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

func (a *a64Asm) strReg(rt, rn, rm a64Reg) {
	a.emit(0xf8206800 | (uint32(rm) << 16) | (uint32(rn) << 5) | uint32(rt))
}

// Branches & ADR.
func (a *a64Asm) b(label int) {
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixB})
	a.emit(0x14000000)
}

func (a *a64Asm) bCond(cond a64Cond, label int) {
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixBCond, cond: cond})
	a.emit(0x54000000 | uint32(cond))
}

func (a *a64Asm) cbz(rt a64Reg, label int) {
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixCBZ, rd: rt})
	a.emit(0xb4000000 | uint32(rt))
}

func (a *a64Asm) cbnz(rt a64Reg, label int) {
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixCBNZ, rd: rt})
	a.emit(0xb5000000 | uint32(rt))
}

func (a *a64Asm) tbz(rt a64Reg, bit uint32, label int) {
	b5 := (bit >> 5) & 1
	b40 := bit & 31
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixTBZ, rd: rt})
	a.emit((b5 << 31) | 0x36000000 | (b40 << 19) | uint32(rt))
}

func (a *a64Asm) tbnz(rt a64Reg, bit uint32, label int) {
	b5 := (bit >> 5) & 1
	b40 := bit & 31
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixTBZ, rd: rt})
	a.emit((b5 << 31) | 0x37000000 | (b40 << 19) | uint32(rt))
}

func (a *a64Asm) adr(rd a64Reg, label int) {
	a.fixups = append(a.fixups, a64Fixup{wordIdx: len(a.words), label: label, kind: aFixADR, rd: rd})
	a.emit(0x10000000 | uint32(rd))
}

func (a *a64Asm) addJumpTable(baseLabel int, targets []int) {
	a.tables = append(a.tables, a64JumpTable{baseLabel: baseLabel, targets: targets})
}

func (a *a64Asm) finalize() ([]byte, error) {
	// Emit deferred jump tables at the end of the code buffer.
	for _, tbl := range a.tables {
		a.bind(tbl.baseLabel)
		baseWord := a.labels[tbl.baseLabel]
		for _, tgt := range tbl.targets {
			if a.labels[tgt] < 0 {
				return nil, fmt.Errorf("asm_arm64: unbound jump table target label %d", tgt)
			}
			relBytes := int32((a.labels[tgt] - baseWord) * 4)
			a.emit(uint32(relBytes))
		}
	}

	// Resolve all branch and offset fixups.
	for _, f := range a.fixups {
		tgtWord := a.labels[f.label]
		if tgtWord < 0 {
			return nil, fmt.Errorf("asm_arm64: unbound label %d", f.label)
		}
		diffWords := tgtWord - f.wordIdx
		switch f.kind {
		case aFixB:
			if diffWords < -(1<<25) || diffWords >= (1<<25) {
				return nil, fmt.Errorf("asm_arm64: B offset out of range: %d", diffWords)
			}
			a.words[f.wordIdx] = 0x14000000 | (uint32(diffWords) & 0x03ffffff)
		case aFixBCond:
			if diffWords < -(1<<18) || diffWords >= (1<<18) {
				return nil, fmt.Errorf("asm_arm64: B.cond offset out of range: %d", diffWords)
			}
			a.words[f.wordIdx] = 0x54000000 | ((uint32(diffWords) & 0x7ffff) << 5) | uint32(f.cond)
		case aFixCBZ:
			if diffWords < -(1<<18) || diffWords >= (1<<18) {
				return nil, fmt.Errorf("asm_arm64: CBZ offset out of range: %d", diffWords)
			}
			a.words[f.wordIdx] = 0xb4000000 | ((uint32(diffWords) & 0x7ffff) << 5) | uint32(f.rd)
		case aFixCBNZ:
			if diffWords < -(1<<18) || diffWords >= (1<<18) {
				return nil, fmt.Errorf("asm_arm64: CBNZ offset out of range: %d", diffWords)
			}
			a.words[f.wordIdx] = 0xb5000000 | ((uint32(diffWords) & 0x7ffff) << 5) | uint32(f.rd)
		case aFixTBZ:
			if diffWords < -(1<<13) || diffWords >= (1<<13) {
				return nil, fmt.Errorf("asm_arm64: TBZ/TBNZ offset out of range: %d", diffWords)
			}
			a.words[f.wordIdx] |= (uint32(diffWords) & 0x3fff) << 5
		case aFixADR:
			diffBytes := diffWords * 4
			if diffBytes < -(1<<20) || diffBytes >= (1<<20) {
				return nil, fmt.Errorf("asm_arm64: ADR offset out of range: %d", diffBytes)
			}
			u := uint32(diffBytes)
			immlo := u & 3
			immhi := (u >> 2) & 0x7ffff
			a.words[f.wordIdx] = 0x10000000 | (immlo << 29) | (immhi << 5) | uint32(f.rd)
		case aFixOffset32:
			offBytes := uint32(tgtWord * 4)
			lo := offBytes & 0xffff
			hi := (offBytes >> 16) & 0xffff
			a.words[f.wordIdx] = 0xd2800000 | (lo << 5) | uint32(f.rd)
			a.words[f.wordIdx+1] = 0xf2800000 | (1 << 21) | (hi << 5) | uint32(f.rd)
		}
	}

	out := make([]byte, len(a.words)*4)
	for i, w := range a.words {
		binary.LittleEndian.PutUint32(out[i*4:], w)
	}
	return out, nil
}
