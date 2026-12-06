//go:build arm64

#include "funcdata.h"
#include "textflag.h"

// func Enter(entryPC uintptr, ctx unsafe.Pointer) int
// Intentionally NOT NOSPLIT: Go's assembler inserts the version-exact stack split
// check and preserves R29 (FP) and R30 (LR) in our Go frame.
// Leaf-Frame JIT code MUST NOT modify SP, R18, R28 (g), R29 (FP), or R30 (LR),
// and MUST NOT issue nested CALL/BL instructions.
TEXT ·Enter(SB), $32-24
	NO_LOCAL_POINTERS
	MOVD entryPC+0(FP), R9
	MOVD ctx+8(FP), R0
	CALL (R9)
	MOVD R0, ret+16(FP)
	RET

// func HasSSSE3() bool
TEXT ·HasSSSE3(SB), NOSPLIT, $0-1
	MOVB ZR, ret+0(FP)
	RET
