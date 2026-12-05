//go:build darwin && arm64

#include "textflag.h"

// func syncICache(addr, size uintptr)
// On Apple Silicon (darwin/arm64), XNU traps MRS CTR_EL0 in EL0, while
// hardware I/D caches are coherent (IDC=1, DIC=1) and mprotect(RW->RX)
// synchronizes executable mappings. Emit DSB ISH + ISB.
TEXT ·syncICache(SB), NOSPLIT, $0-16
	// DSB ISH
	WORD $0xd5033b9f
	// ISB
	WORD $0xd5033fdf
	RET
