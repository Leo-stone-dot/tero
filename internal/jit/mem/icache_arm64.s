//go:build !darwin && arm64

#include "textflag.h"

// func syncICache(addr, size uintptr)
// CTR_EL0-aware instruction/data cache coherency for ARM64 (Linux & Darwin).
TEXT ·syncICache(SB), NOSPLIT, $0-16
	MOVD addr+0(FP), R0
	MOVD size+8(FP), R1
	ADD  R0, R1, R2          // R2 = end

	// MRS CTR_EL0, R3
	WORD $0xd53b0023

	// Check IDC (bit 28): if 1, data cache clean to PoU is not required.
	TBNZ $28, R3, check_ic

	// DminLine = 4 << ((CTR_EL0 >> 16) & 0xf)
	UBFX $16, R3, $4, R4
	MOVD $4, R5
	LSL  R4, R5, R5          // R5 = dline
	SUB  $1, R5, R6
	BIC  R6, R0, R7          // R7 = aligned start
dc_loop:
	CMP  R2, R7
	BHS  dc_done
	// DC CVAU, R7 (SYS #3, C7, C11, #1, X7)
	WORD $0xd50b7b27
	ADD  R5, R7, R7
	B    dc_loop
dc_done:
	// DSB ISH
	WORD $0xd5033b9f

check_ic:
	// Check DIC (bit 29): if 1, instruction cache invalidation to PoU is not required.
	TBNZ $29, R3, ic_done

	// IminLine = 4 << (CTR_EL0 & 0xf)
	AND  $0xf, R3, R4
	MOVD $4, R5
	LSL  R4, R5, R5          // R5 = iline
	SUB  $1, R5, R6
	BIC  R6, R0, R7          // R7 = aligned start
ic_loop:
	CMP  R2, R7
	BHS  ic_barrier
	// IC IVAU, R7 (SYS #3, C7, C5, #1, X7)
	WORD $0xd50b7527
	ADD  R5, R7, R7
	B    ic_loop
ic_barrier:
	// DSB ISH
	WORD $0xd5033b9f
ic_done:
	// DSB ISH + ISB
	WORD $0xd5033b9f
	WORD $0xd5033fdf
	RET
