# Technical Specification: Leaf-Frame JIT Engine

This document specifies the binary interfaces, memory/GC invariants, execution protocols, instruction set, and verification criteria for the Go-version-independent Leaf-Frame JIT engine in `tero`.

---

## 1. Package Layout

```text
internal/jit/
  mem/                   # Executable memory allocator (mmap/mprotect, MAP_JIT, I-cache sync)
    mem.go               # Stats (FnCount, LoadSize), Alloc/Load API
    mem_unix.go          # Linux/macOS/BSD mmap(RW) -> copy -> mprotect(RX) + icache
    mem_windows.go       # Windows VirtualAlloc + VirtualProtect
    icache_arm64.go        # ARM64 icache flush entry
    icache_darwin_arm64.s  # Apple Silicon DSB ISH + ISB (no EL0 CTR_EL0 trap)
    icache_arm64.s         # Linux/BSD ARM64 CTR_EL0-aware DSB/ISB/cache flush
    icache_other.go        # No-op icache flush for amd64
  vm/                      # Leaf-Frame trampoline & Go<->JIT bridge
    trampoline.go          # Enter declaration, exit codes, error codes
    trampoline_arm64.s     # ARM64 static Plan 9 assembly entry (non-NOSPLIT)
    trampoline_amd64.s     # AMD64 static Plan 9 assembly entry (non-NOSPLIT)
    ctx.go                 # EncodeCtx, DecodeCtx, PtrWrite, EncFrame, DecFrame, layout checks
  codec/                   # Thrift IR compiler, Leaf-Frame backends, and Go control plane
    ir.go                  # Encoder & Decoder IR + compiler + density/dense-inline-req opts
    enc_runtime.go         # Go control-plane loop for EncodedSize / EncodeObject + SwissMap-native maps
    dec_runtime.go         # Go control-plane loop for DecodeObject + slab/write-log commit + batch alloc
    skip.go                # Zero-alloc iterative Thrift Binary skipper
    unique.go              # Set uniqueness checks using hash/maphash (zero linkname)
    cache.go               # Lock-free RCU type->compiled program cache keyed by reflect.Type / abiType
    arch_arm64.go          # Native ARM64 backend selection
    arch_amd64.go          # Native AMD64 backend selection
    emit_a64.go            # Self-contained ARM64 Leaf-Frame machine code generator
    emit_x64.go            # AMD64 Leaf-Frame machine code generator (using iasm/x86_64)
    isa_a64.go             # Compact 32-bit ARM64 instruction encoder + branch relocation
```

Public wiring:
- `frugal_jit.go` (`//go:build (arm64 || amd64) && !race && !appengine`): routes to `internal/jit/codec` unless `FRUGAL_NO_JIT=1`.
- `frugal_nojit.go` (`//go:build (!arm64 && !amd64) || race || appengine`): sets `const nojit = true`, routes to `internal/reflect`.
- `debug/debug.go`, `debug_jit.go`, `debug_nojit.go`: reads `mem.FnCount`, `mem.LoadSize`, `codec.EncMissCount`, `codec.EncTypeCount`, `codec.DecMissCount`, `codec.DecTypeCount`.

---

## 2. Runtime, GC, and Signal Safety Invariants

Every generated JIT function MUST uphold all six invariants:

| # | Invariant | Enforcement Mechanism |
|---|---|---|
| **I1** | **No Go calls from JIT** | JIT code never invokes any Go function, runtime symbol, or `morestack`. All host operations use VM-Exit. |
| **I2** | **Preserved Go Frame & Thread State** | JIT never modifies `SP`, `FP` (`RBP`/`R29`), `g` (`R14`/`R28`), `LR` (`R30`), Darwin `R18`, or AMD64 `X15` (zeroed on return). JIT issues zero nested `CALL`/`BL` instructions. |
| **I3** | **Stack-Checked Entry & Zero Self-Pointers** | `vm.Enter` is a regular Go assembly function **without `NOSPLIT`** and with a declared local frame (`$32-24`). Go's own assembler generates the version-specific stack-split prologue. Stack-allocated `EncodeCtx`/`DecodeCtx` contain **zero self-pointers**: `StackPtr == 0` instructs JIT to derive `InlineStack` directly from `CTX + offset`, and `InlineWrites` is always derived from `CTX + DecOffInlineWrites`, guaranteeing safety if `morestack` copies/moves the goroutine stack. |
| **I4** | **Zero Heap Pointer Writes in JIT** | JIT never writes a Go pointer into Go heap memory. All pointer updates are either executed directly by Go on VM-Exit or appended as integer `PtrWrite` entries and committed by Go using `unsafe.Add`. |
| **I5** | **Write-Log Commit Barrier** | Immediately upon returning from `enterJIT` for *any* exit code, Go commits all pending `PtrWrite` entries against the active `slabBase`/`bufBase` and resets `WriteLen = 0` before allocating or replacing `slab`. |
| **I6** | **Bounded Preemption Latency** | JIT loops decrement `ctx.LoopBudget` (default `4096`); upon reaching `0`, JIT returns `ExitYield` so Go reaches a cooperative preemption / GC safe point, resets `LoopBudget`, and resumes. |

### Signal Behavior Matrix
- **`SIGURG` (Go Async Preemption)**: `runtime.isAsyncSafePoint` calls `findfunc(pc)` → returns `!f.valid()` → preemption is deferred cleanly until the next VM-Exit (≤ tens of microseconds due to I6).
- **`SIGPROF` (CPU Profiling / `pprof`)**: `SP` lies within `[g.stack.lo, g.stack.hi]`, `g` is intact, `FP` (`RBP`/`R29`) points to `enterJIT`'s frame, and `LR`/`0(SP)` holds the return PC inside `enterJIT`. Frame-pointer unwinding (`fpTracebackPCs`) succeeds without fault and attributes CPU time to `enterJIT → EncodeObject/DecodeObject`.

---

## 3. Leaf-Frame Private ABI

### 3.1 Entry Signature (ABI0 via Plan 9 `.s`)

```go
//go:noescape
func Enter(entryPC uintptr, ctx unsafe.Pointer) int
```

- **ARM64 (`trampoline_arm64.s`)**:
  - Input: `X0 = ctx`, target PC in `X9`, called via `BL (X9)`.
  - Output: `X0 = exitCode`, returned via `RET` (`BR X30`).
  - Reserved (NEVER touched by JIT): `SP`, `X18` (platform), `X28` (`g`), `X29` (`FP`), `X30` (`LR`).
  - Dedicated JIT Registers:
    - `X19`: `CTX` (`*EncodeCtx` / `*DecodeCtx`)
    - `X20`: `BUF` (`BufPtr`)
    - `X21`: `BLEN` (`BufLen`)
    - `X22`: `POS` (`Pos` / `IC`)
    - `X23`: `WP` (current working pointer)
    - `X24`: `SLAB` (`SlabPtr` in decoder; `ST` byte offset in encoder)
    - `X25`: `SPOS` (`SlabPos` in decoder; `STK` `StackPtr` in encoder)
    - `X26`: `SCAP` (`SlabCap` in decoder; `BUDGET` in encoder)
    - `X27`: `OBJ` (packed `ObjOff<<32 | ObjIdx` in decoder; scratch in encoder)
    - `X0..X17`: scratch / temporaries / loop counters / tag (`X10` = `TAG` in decoder).
- **AMD64 (`trampoline_amd64.s`)**:
  - Input: `RDI = ctx`, target PC in `RAX`, called via `CALL AX`.
  - Output: `RAX = exitCode`, returned via `RET` (`PXOR X15, X15` executed in trampoline before returning to Go).
  - Reserved (NEVER touched by JIT): `RSP`, `RBP` (`FP`), `R14` (`g`), `X15` (zero reg).
  - Dedicated JIT Registers:
    - `R15`: `CTX` (`*EncodeCtx` / `*DecodeCtx`)
    - `R12`: `BUF` (`BufPtr`)
    - `R13`: `BLEN` (`BufLen`)
    - `RBX`: `POS` (`Pos` / `IC`)
    - `R8`: `WP` (current working pointer)
    - `R9`: `ST` / `SLAB` (encoder: stack offset; decoder: `SlabPtr`)
    - `R10`: `TAG` / temp
    - `R11`: temp / counter
    - `RAX, RCX, RDX, RSI, RDI`: scratch / copy / shift / swap.

---

## 4. Context Binary Layouts (`internal/jit/vm/ctx.go`)

All struct field offsets are verified at `init()` time via `unsafe.Offsetof` assertions against codegen constants.

### 4.1 `EncodeCtx`

```go
type EncFrame struct {
    WP uintptr // 0: saved working pointer
    Ln int64   // 8: remaining slice element count
}

type EncodeCtx struct {
    BufPtr      uintptr      // 0:   0 in measure mode, slice data ptr in encode mode
    BufLen      int64        // 8:   len(buf)
    Pos         int64        // 16:  current byte offset / accumulated size
    WP          uintptr      // 24:  current object working pointer
    ST          int64        // 32:  current frame index (0..StackCap-1)
    ResumeOff   int64        // 40:  resume byte offset from code base
    Arg0        int64        // 48:  exit arg 0 (descriptor index / elem count)
    Arg1        int64        // 56:  exit arg 1 (length / flags)
    Arg2        uintptr      // 64:  exit arg 2 (pointer arg e.g. slice data)
    ErrCode     int64        // 72:  error code
    StackPtr    uintptr      // 80:  0 => derive &InlineStack[0] from CTX (stack-move safe), else heap []EncFrame ptr
    StackCap    int64        // 88:  frame capacity
    LoopBudget  int64        // 96:  cooperative preemption budget
    HasNoCopy   int64        // 104: 1 if NocopyWriter != nil
    InlineStack [8]EncFrame  // 112: 128 bytes inline stack (EncInlineStackCap=8; grows via ExitGrowStack)
}
```

### 4.2 `DecodeCtx`

```go
type PtrWrite struct {
    ObjIdx   uint32 // 0:  index into Go-owned objs []unsafe.Pointer
    FieldOff uint32 // 4:  offset within objs[ObjIdx]
    SrcFlag  uint32 // 8:  0=slabBase, 1=bufBase, 2=nil, 3=zeroSliceBase
    SrcOff   uint32 // 12: byte offset in slab or buf
}

type DecFrame struct {
    WP      uintptr // 0:  saved working pointer
    ObjIdx  uint32  // 8:  saved base object index
    ObjOff  uint32  // 12: saved offset from base object
    Counter uint64  // 16: list/map remaining count OR inline 64-bit required bitmap
} // 24 bytes

type DecodeCtx struct {
    BufPtr       uintptr       // 0:   input buffer data pointer
    BufLen       int64         // 8:   len(buf)
    IC           int64         // 16:  current input cursor
    WP           uintptr       // 24:  current working pointer
    ObjIdx       uint32        // 32:  current base object index
    ObjOff       uint32        // 36:  current byte offset from objs[ObjIdx]
    ST           int64         // 40:  frame stack index
    ResumeOff    int64         // 48:  resume byte offset from code base
    SlabPtr      uintptr       // 56:  current noscan slab base
    SlabPos      int64         // 64:  current bump offset in slab
    SlabCap      int64         // 72:  len(slab)
    WritePtr     uintptr       // 80:  reserved (JIT derives &InlineWrites[0] directly from CTX for stack-move safety)
    WriteLen     int64         // 88:  pending PtrWrite count
    WriteCap     int64         // 96:  32 (InlineWriteCap)
    Tag          uint64        // 104: current Thrift wire type tag
    Arg0         int64         // 112: exit arg 0 (descIdx / byte count / field ID)
    Arg1         int64         // 120: exit arg 1 (expected tag / count / align)
    Arg2         int64         // 128: exit arg 2 (word index / flags)
    ErrCode      int64         // 136: error code
    StackPtr     uintptr       // 144: 0 => derive &InlineStack[0] from CTX (stack-move safe), else heap []DecFrame ptr
    StackCap     int64         // 152: frame capacity
    LoopBudget   int64         // 160: cooperative preemption budget
    InlineStack  [8]DecFrame   // 168: 192 bytes (DecInlineStackCap=8; grows via ExitGrowStack)
    InlineWrites [32]PtrWrite  // 360: 512 bytes (InlineWriteCap=32; flushed via ExitFlushSlab)
}
```

---

## 5. VM-Exit Protocol

### 5.1 Exit Codes

```go
const (
    ExitDone          = 0  // Completed normally
    ExitError         = 1  // Error reported via ErrCode + Arg0..Arg2
    ExitYield         = 2  // Cooperative yield (LoopBudget exhausted)
    ExitGrowStack     = 3  // Need larger EncFrame / DecFrame stack

    // Encoder exits
    ExitMeasureMap    = 10 // Measure map at WP using MapDesc[Arg0]
    ExitEncodeMap     = 11 // Encode map at WP using MapDesc[Arg0]
    ExitEncodeDefer   = 12 // Measure or encode deferred struct type Desc[Arg0]
    ExitCheckUnique   = 13 // Validate Thrift set uniqueness (elem kind in Arg0, ptr in Arg2, len in Arg1)
    ExitWriteNoCopy   = 14 // Write large binary/string via NocopyWriter

    // Decoder exits
    ExitFlushSlab     = 20 // Commit PtrWrites and refill noscan slab (need Arg0 bytes, align Arg1)
    ExitDerefAlloc    = 21 // Ensure *T at WP is non-nil (alloc Type[Arg0] if nil), push to objs, set WP/ObjIdx/ObjOff
    ExitAllocSlice    = 22 // Allocate slice []T at WP (count=Arg1, Type=Desc[Arg0]); for []*Struct also batch-alloc backing []Struct
    ExitDecodeMap     = 23 // Decode entire map at WP using MapDesc[Arg0]
    ExitDecodeDefer   = 24 // Decode deferred struct type Desc[Arg0] at WP
    ExitSkipField     = 25 // Skip unknown field of wire type Tag at Buf[IC:]
    ExitSkipStruct    = 26 // Skip empty struct fields until tSTOP at Buf[IC:]
    ExitInitDefault   = 27 // Invoke InitDefault() on struct at WP using Desc[Arg0]
    ExitReqBitmapInit = 28 // Initialize multi-word (>64) required field bitmap for Desc[Arg0]
    ExitReqBitmapMark = 29 // Mark field ID Arg0 in multi-word required bitmap
    ExitReqBitmapChk  = 30 // Verify all required fields in multi-word bitmap for Desc[Arg0]
)
```

### 5.2 Error Codes

```go
const (
    ErrNone            = 0
    ErrNoMem           = 1 // Output buffer too small
    ErrStackOverflow   = 2 // Nesting depth > defs.StackSize (1024)
    ErrDuplicatedSet   = 3 // Duplicate element in Thrift set
    ErrEOF             = 4 // Input buffer truncated (missing Arg0 bytes)
    ErrTypeMismatch    = 5 // Wire tag Arg1 != expected Arg0
    ErrSkip            = 6 // Invalid wire tag or truncated skip
    ErrMissingRequired = 7 // Missing required field in struct Desc[Arg0]
    ErrOversizedAlloc  = 8 // Declared string/list/map length exceeds remaining buffer
)
```

### 5.3 Resumption Semantics
1. Before returning an exit code `!= ExitDone && != ExitError`, JIT saves its hot registers (`Pos`/`IC`, `WP`, `ST`, `SlabPos`, `ObjIdx`/`ObjOff`, `Tag`, `LoopBudget`) and `ResumeOff` into `ctx`.
2. Go handles the exit (committing `PtrWrite`s first in Decoder), updates `ctx` fields (e.g., new `SlabPtr`/`SlabCap`, new `WP`/`ObjIdx`/`ObjOff`, updated `Pos`/`IC`), and re-enters `enterJIT(codeBase + uintptr(ctx.ResumeOff), &ctx)`.
3. At `ResumeOff`, JIT reloads its hot registers from `ctx` and continues seamlessly.

---

## 6. Map Specialization & Fallback

Every `map[K]V` encountered at compile time produces a `*MapDesc` recording `K`, `V`, `reflect.Type`, and a `FastKind` enum:

- **Monomorphic Go Fast Paths** (zero reflection, native Go 1.24+ SwissMap):
  - `map[string]string`, `map[string]int64`, `map[string]int32`, `map[string]bool`, `map[string]float64`, `map[string][]byte`
  - `map[int64]string`, `map[int64]int64`, `map[int64]int32`
  - `map[int32]string`, `map[int32]int32`, `map[int32]int64`
  - `map[int16]string`, `map[int8]string`
- **General Fallback**:
  - **Encode / Measure**: Pooled `reflect.MapIter` (`iter.Reset(mv)` — zero allocs on Go 1.19+), dispatching key & value encoding via compiled child JIT programs (or direct scalar encoders).
  - **Decode**: `reflect.MakeMapWithSize(mapType, hint)` (bounded against remaining input bytes to prevent OOM!), decoding keys and values into pooled addressable slots (invoking JIT for struct/container values), and inserting via `mv.SetMapIndex(kv, vv)`.

---

## 7. Executable Memory & W^X Specification (`internal/jit/mem`)

- **Linux (`amd64`, `arm64`)**: `mmap(0, pageAlignedLen, PROT_READ|PROT_WRITE, MAP_ANON|MAP_PRIVATE, -1, 0)` → `copy` → `mprotect(addr, len, PROT_READ|PROT_EXEC)` → on `arm64`, run CTR_EL0-aware cache clean/invalidation (`DSB ISH` + `ISB`, plus `DC CVAU`/`IC IVAU` if `IDC==0`/`DIC==0`).
- **macOS (`darwin/arm64`, `darwin/amd64`)**: `mmap(RW)` → `copy` → `mprotect(RX)` → `DSB ISH; ISB` on `arm64` (Apple Silicon has hardware-coherent I/D caches `IDC=1, DIC=1` and kernel `mprotect` syncs page permissions cleanly).
- **Windows (`amd64`, `arm64`)**: `VirtualAlloc(PAGE_READWRITE)` → `copy` → `VirtualProtect(PAGE_EXECUTE_READ)` + `FlushInstructionCache`.
- All allocated regions are retained in a process-lifetime list so memory is never unmapped while cached programs reference it.

---

## 8. Optimization Passes Retained & Added

1. **Inline Single-Word Required Field Bitmap** (carried over from `e24dfe9`): structs whose required field IDs fit in a single 64-bit word track presence in `DecFrame.Counter` with zero heap/pool allocation.
2. **Density-Aware Field Dispatch** (carried over from `e9ed3d9`): compact schemas emit relative jump tables; sparse schemas (`span > 64 && span > 4*len(fields)`) emit inline binary search.
3. **Branch-Target-Only Labels** (carried over from `08ac7fa`): assembler labels emitted only for actual jump targets.
4. **Fused Constant Field-Header & Bounds Checks**: Encoder combines `type (1B) + fieldID (2B)` into a single 24-bit/32-bit immediate write where safe, and coalesces adjacent fixed-size checks.
5. **Inline `noscan` Slab Bump Allocation**: `string`, `[]byte`, `*scalar`, and primitive slices `[]bool`/`[]int8`/`[]int16`/`[]int32`/`[]int64`/`[]float64`/`[]enum` allocate directly from `SlabPtr` in JIT without exiting to Go.
6. **Contiguous Backing Allocation for `[]*SubStruct`**: 1 backing slice allocation + 1 pointer slice allocation, decoded in one uninterrupted JIT burst.
7. **Stack-Local `EncodeCtx` / `DecodeCtx`**: Zero `sync.Pool` overhead on normal nesting depths (≤ 32).

---

## 9. Verification & Acceptance Plan

1. **Correctness & Protocol Parity**:
   - All existing `internal/defs`, `internal/reflect`, `internal/jit/...`, and `tests/` suites pass on `go1.27.2 darwin/arm64` with **JIT enabled by default** AND with `FRUGAL_NO_JIT=1`.
   - Byte-for-byte / semantic equivalence between **Leaf-Frame JIT**, **Frugal Reflect**, and **Apache Thrift `TBinaryProtocol`**.
   - Cross-compile verification for `GOOS=linux GOARCH=amd64`, `GOOS=linux GOARCH=arm64`, `GOOS=windows GOARCH=amd64`, plus AMD64 machine-code disassembly verification via `golang.org/x/arch/x86/x86asm`.
2. **Runtime, GC, and Signal Safety**:
   - Continuous concurrent `runtime.GC()` background stress during fuzz encode/decode (existing `tests/frugal_test.go` + dedicated stress tests).
   - Continuous **`pprof.StartCPUProfile` (`SIGPROF`) + `SIGURG` tight-loop preemption** stress test running concurrently with JIT encode/decode to prove zero crashes and intact stack traces.
   - `go test -race ./...` passes cleanly via pure-Go fallback.
   - `-gcflags="all=-N -l"` test run passes cleanly (proving zero stack-vs-heap write-barrier hazard even when `ctx` escapes).
   - Malformed / truncated / oversized-length wire input fuzz tests return errors cleanly without OOM or panic.
3. **Production Corpus Verification (`~/Code/service_rpc_idl`)**:
   - Generate real Go structs (`thriftgo -r -g go:frugal_tag,...`) from diverse multi-file production Thrift IDLs in `~/Code/service_rpc_idl` covering:
     - Deep nested structs, optional/required/default fields, default initializers (`InitDefault`), sparse field IDs (`> 100`), enums, sets, lists, maps (string/int/enum/struct keys & values), binary, double, bool, i8/i16/i32/i64, empty structs, unknown field skipping, `nocopy` strings, and large payloads.
   - Run automated fuzz round-trip equivalence tests (**JIT ↔ Apache Thrift ↔ Reflect**) + benchmarks comparing **Leaf-Frame JIT vs Frugal Reflect vs Apache Thrift**.
