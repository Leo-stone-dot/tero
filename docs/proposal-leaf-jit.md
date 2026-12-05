# Proposal: Go-Version-Independent Leaf-Frame JIT for Frugal / Tero

- **Status**: Accepted / Implementing
- **Target Go Versions**: Go 1.18 – Go 1.27+ (forward-compatible across future Go releases)
- **Target Architectures**: `arm64` (macOS Apple Silicon, Linux), `amd64` (Linux, macOS, Windows)
- **Fallback**: Pure-Go `internal/reflect` (zero `go:linkname`, SwissMap-native) when `!arm64 && !amd64`, `-race`, or `FRUGAL_NO_JIT=1`

---

## 1. Background & Problem Statement

In `tero` (forked from `cloudwego/frugal`), the legacy JIT engine is disabled on Go >= 1.24 via build tags (`//go:build !go1.24 && amd64 && !windows`). Even if those tags are removed, the legacy JIT fails to compile and crashes at runtime on Go 1.24–1.27 because it is coupled to **five unstable Go runtime internals** (~4,000+ lines of runtime-forging code):

1. **Fake `runtime.moduledata` / `_func` / `pclntab` / `StackMap` registration** (`internal/jit/loader`, 1,237 lines):
   - Mirrors unexported `runtime.moduledata` and `_func` structs that change layout in nearly every Go release (Go 1.18, 1.20, 1.21, 1.23, 1.24, 1.25, 1.26, 1.27).
   - Uses `//go:linkname` to `runtime.lastmoduledatap` and `runtime.moduledataverify1`, rejected by Go 1.23+ `-checklinkname=1`.
2. **Inline GC Write-Barrier Machine Code** (`internal/jit/atm/pgen/pgen_gcwb_*`, `internal/jit/atm/rtx/gcwb_*`, ~400 lines):
   - Hardcodes `runtime.writeBarrier` and private assembly ABI of `runtime.gcWriteBarrier` / `runtime.gcWriteBarrier2`.
   - Vulnerable to GC evolutions (e.g., Go 1.21 buffered write barriers, Go 1.25/1.26+ Green Tea GC, future generational/moving collectors).
3. **Hardcoded Map Internals** (`internal/jit/rt/runtime.go`, `mapassign.go`, `mapiter.go`, ~500 lines):
   - Hardcodes pre-1.24 `hmap`, `hiter`, `maptype` layouts and linknames 8 `runtime.map*` functions.
   - Completely broken by Go 1.24 Swiss Tables (`internal/runtime/maps`).
   - Note: the legacy `internal/reflect/hack.go` in this repository also breaks on Go 1.24–1.27 maps because `hackMapIter` invokes `runtime.mapiternext` on a SwissMap `reflect.MapIter`.
4. **Private Runtime Allocator / Helper Linknames** (`mallocgc`, `slicebytetostring`, `morestack_noctxt`, `strhash`, `resolveNameOff`/`TypeOff`/`TextOff`, ~900 lines):
   - Blocked by `-checklinkname=1` and unnecessary given modern Go stdlib (`unsafe.Add`, `unsafe.String`, `hash/maphash`, standard `reflect.Type`).
5. **Impersonating Native Go Functions (`ABIInternal`)** (`internal/jit/atm/abi`, `internal/jit/atm/pgen`, ~1,900 lines):
   - Casts `mmap` memory directly to Go function values and emits direct `GCALL`/`ICALL` instructions targeting Go functions, forcing the JIT to hardcode Go's internal register ABI, `g.stackguard0` offset, and stack-growth prologues, and locking the engine to `amd64` Unix.

---

## 2. Prior Art & Cross-Domain Comparison

| Approach | Reference Systems | Strengths | Weaknesses |
|---|---|---|---|
| **Runtime Forging** | Legacy `frugal` (≤ v0.2), `bytedance/sonic` | Direct Go↔JIT calls | Permanent maintenance treadmill (`funcdata_go125/126/127.go`), `-checklinkname=1` breakage, SwissMap breakage |
| **Pure-Go Descriptor + Arena** | Latest `cloudwego/frugal` (v0.3.x) | Zero `moduledata`, zero `linkname`, portable across OS/arch; `noscan` `span` allocator cut allocs in half | Metadata-loop pointer chasing, per-field switch/dispatch overhead, cannot fuse constant headers or vectorize loops |
| **Trampoline + VM-Exit** | `tetratelabs/wazero` (`wazevo`) | Zero `moduledata`, zero `linkname`, private JIT ABI, works on `amd64` & `arm64` | Wasm requires arbitrary recursion → switches `SP` to heap slice and clobbers `RBP`/`R29`, causing `SIGPROF`/`fpTracebackPCs` crashes under CPU profiling |
| **Data/Control Plane Split + Deferred Barriers** | V8 Fast API, JVM Panama, DuckDB/Velox | Keeps native code strictly in no-GC fast path; delegates managed allocs/containers to host; arena allocation amortizes alloc cost | Requires careful boundary design to keep transition cost minimal |
| **Official `runtime/jit`** | Go Proposal `#78189` (Mar 2026) | First-class runtime support if accepted | Not yet shipped (`GOEXPERIMENT=jit` proposal only) |

### Why Legacy Frugal JIT Lost to Frugal v0.3 Reflect
Legacy JIT did not lose because machine code is slower than reflection—it lost because:
1. Reflect introduced a **`noscan` bump-allocator `span`** (`Unmarshal/large`: 1,467 allocs vs JIT's 2,283 allocs), while legacy JIT called `GCALL(runtime.mallocgc)` per string/binary/scalar-pointer.
2. Legacy JIT rented a large `RuntimeState` from `sync.Pool` on every call and spilled all registers on every `GCALL`.

---

## 3. Proposed Solution: Leaf-Frame Trampoline + VM-Exit + Go-Owned Arena & Write-Log

Thrift serialization has a decisive structural property that general-purpose Wasm does not: **it is a bounded, non-recursive state machine**. Exploiting this property yields an architecture that is **zero-coupling like `wazero`, signal/pprof-safe unlike `wazero`, and higher-ceiling than `frugal v0.3`**.

### Core Design Principles

1. **Single Static Go-Assembly Trampoline (`enterJIT`) — Leaf-Frame Invariant**:
   - A ~20-line standard Plan 9 assembly function `enterJIT(code uintptr, ctx uintptr) int` (deliberately **not** `NOSPLIT`, with a small Go-managed frame so the Go assembler itself inserts version-exact `morestack` checks and ABI0↔ABIInternal wrappers).
   - JIT code executes as a **pure leaf routine**: it **never** modifies `SP`, `FP` (`RBP`/`R29`), `g` (`R14`/`R28`), or `LR` (`R30`), **never** switches stacks, and **never** calls any Go function directly.
   - **Zero `moduledata` / `funcdata` / `StackMap` / `go:linkname`**.
   - **Signal & GC Safety**:
     - `SIGURG` (async preemption): `findfunc(pc)` returns invalid → `isAsyncSafePoint` returns `false` → safely ignored until JIT exits (~microseconds; huge loops check a cooperative `LoopBudget` and yield).
     - `SIGPROF` / `pprof`: `SP`, `g`, `FP` (`RBP`/`R29`), and `LR` (`R30`) all remain valid pointing to `enterJIT`'s genuine Go frame → Go's `fpTracebackPCs` unwinds cleanly without crashing and produces full call stacks through `EncodeObject`/`DecodeObject → enterJIT`.

2. **Zero Write-Barrier JIT via Data/Control Plane Split + `noscan` Slab + Integer Write-Log**:
   - **Encoder (`EncodedSize` / `EncodeObject`)** is strictly read-only on Go structs: **zero pointer writes, zero allocations, zero write barriers**, stack-allocated `EncodeCtx` (zero `sync.Pool`), and **zero VM-Exits** for structs without maps/sets.
   - **Decoder (`DecodeObject`)** separates memory mutations into two planes:
     - **Data Plane (Leaf JIT)**: directly writes all scalar fields (`bool`, `i8..i64`, `double`, `enum`), bump-allocates `noscan` payloads (`string` bytes, `[]byte` data, `*scalar`, primitive slices `[]int16`/`[]int32`/`[]int64`/`[]float64`/`[]bool`/`[]int8`/`[]enum`) from a Go-owned `[]byte` slab, writes `len`/`cap` scalars, and appends **pure integer records** `PtrWrite{ObjIdx, FieldOff, SrcFlag, SrcOff}` to a stack-local log.
     - **Control Plane (Go Host Loop)**: on any VM-Exit (`ExitDone`, `ExitFlushSlab`, `ExitAlloc*`, `ExitMap*`), Go immediately commits all pending `PtrWrite`s via `*(*unsafe.Pointer)(unsafe.Add(objs[w.ObjIdx], w.FieldOff)) = unsafe.Add(base, w.SrcOff)`. **Every heap pointer write is compiled by the user's own Go compiler**, automatically emitting the exact write barrier for Go 1.24–1.27, Green Tea GC, and any future GC, while remaining 100% `checkptr`-safe and `-gcflags="-N -l"`-safe.
   - **Batch Struct Allocation**: for `[]*SubStruct`, the Go control plane allocates one contiguous backing `[]SubStruct` slice plus the `[]*SubStruct` pointer slice, assigns `&backing[k]` in Go, and hands JIT a single `ObjIdx`—allowing all elements to decode in one uninterrupted JIT burst with O(1) allocations instead of O(N).

3. **SwissMap-Native Map Handling via Go Generics + `reflect.MapIter`**:
   - Map encode/decode exits to the Go control plane.
   - Common Thrift map shapes (`map[string]string`, `map[string]int64`, `map[int64]string`, `map[int64]int64`, `map[int32]string`, `map[string]int32`, `map[int32]int32`, `map[string]bool`, `map[string]float64`, `map[string][]byte`, `map[int64]int32`, `map[int32]int64`) execute in monomorphic compiled Go fast paths (`for k, v := range m`, `make(map[K]V, n)`, `m[k] = v`)—natively compiled for SwissMap with zero reflection and zero `go:linkname`.
   - Arbitrary map shapes (e.g. `map[K]*SubStruct`, `map[Enum]List`) use pooled `reflect.MapIter` and `reflect.MakeMapWithSize`, delegating element encode/decode back to JIT.

4. **Multi-Architecture by Construction (`arm64` + `amd64`)**:
   - Eliminating Go ABI, `moduledata`, and `gcWriteBarrier` slashes backend complexity by ~70%.
   - `arm64`: self-contained 32-bit fixed-width instruction emitter (zero external assembler dependencies, runs natively on Apple Silicon & Linux ARM64).
   - `amd64`: clean Leaf-Frame emitter using existing `github.com/cloudwego/iasm/x86_64` (verifiable via cross-compilation and `golang.org/x/arch/x86/x86asm` disassembly tests).

5. **Fix `internal/reflect` Compatibility**:
   - Remove `//go:linkname runtime.mallocgc`, `//go:linkname runtime.mapiternext`, and `hackMapIter` from `internal/reflect`, replacing them with standard Go allocations (`make([]byte, sz)` for `span`, `reflect.New` for typed heap objects) and standard `reflect.MapIter` (`iter.Reset`), ensuring the fallback engine is also 100% compatible with Go 1.24–1.27.

---

## 4. Expected Impact & Trade-offs

### Benefits
- **Permanent Go Version Compatibility**: 0 `go:linkname`, 0 `moduledata`, 0 `gcWriteBarrier` asm, 0 SwissMap layout assumptions.
- **Native ARM64 + AMD64 Support**: Runs JIT natively on macOS `darwin/arm64`, Linux `arm64`, Linux `amd64`, macOS `amd64`, Windows `amd64`/`arm64`.
- **~4,000+ Lines of Fragile Runtime Hacks Deleted**: `internal/jit/loader`, `internal/jit/atm/abi`, `internal/jit/atm/rtx`, `internal/jit/rt/stackmap.go`, `pgen_gcwb_*`, etc.
- **Preserves & Extends Recent Tero Optimizations**: Inline single-word required field bitmaps, density-aware dense/sparse field dispatch, branch-target-only labels, PLUS `noscan` slab bump allocation, stack-local `ExecCtx`, fused constant field-header stores, and tight native primitive-slice loops.
- **Production Observability Safe**: `SIGURG`, `SIGPROF` / `pprof`, `runtime.GC()` stress, and `checkptr` safe.

### Trade-offs & Mitigations
- **VM-Exit cost (~5–10 ns) on maps / nested pointer allocations**: Amortized by batching `[]*SubStruct` into a single exit, keeping all `noscan` allocations (`string`, `[]byte`, `*scalar`, `[]scalar`) completely inside JIT, and handling common maps in monomorphic Go generics in a single exit.
- **Raw `SIGSEGV` inside JIT has no Go function symbol**: Mitigated by strict bounds checking and nil checks in generated JIT code, plus `RBP`/`R29` frame preservation so stack traces still identify `enterJIT → EncodeObject/DecodeObject`.
- **`-race` builds**: Automatically fall back to pure-Go `internal/reflect` via build tag `!race`.
