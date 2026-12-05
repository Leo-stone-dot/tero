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

package vm_test

import (
	"bytes"
	"encoding/binary"
	"runtime"
	"runtime/pprof"
	"sync"
	"testing"
	"unsafe"

	"github.com/cloudwego/frugal/internal/jit/mem"
	"github.com/cloudwego/frugal/internal/jit/vm"
)

func buildSmokeCode() []byte {
	if runtime.GOARCH == "arm64" {
		// ARM64 leaf routine:
		//   LDR  X1, [X0, #16]   // X1 = ctx.Pos
		//   ADD  X1, X1, #42
		//   STR  X1, [X0, #16]   // ctx.Pos = X1
		//   MOVZ X0, #0          // return ExitDone (0)
		//   RET
		insns := []uint32{
			0xf9400801, // ldr x1, [x0, #16]
			0x9100a821, // add x1, x1, #42
			0xf9000801, // str x1, [x0, #16]
			0xd2800000, // mov x0, #0
			0xd65f03c0, // ret
		}
		buf := make([]byte, len(insns)*4)
		for i, w := range insns {
			binary.LittleEndian.PutUint32(buf[i*4:], w)
		}
		return buf
	}
	// AMD64 leaf routine:
	//   addq $42, 16(%rdi)
	//   xorl %eax, %eax
	//   ret
	return []byte{
		0x48, 0x83, 0x47, 0x10, 0x2a,
		0x31, 0xc0,
		0xc3,
	}
}

func TestTrampolineSmokeAndPprofGC(t *testing.T) {
	pc, err := mem.Load(buildSmokeCode())
	if err != nil {
		t.Fatalf("mem.Load failed: %v", err)
	}

	// Single execution check.
	var ctx vm.EncodeCtx
	ctx.Pos = 100
	rc := vm.Enter(pc, unsafe.Pointer(&ctx))
	if rc != vm.ExitDone || ctx.Pos != 142 {
		t.Fatalf("unexpected result: rc=%d pos=%d", rc, ctx.Pos)
	}

	// Stress with active CPU profiling (SIGPROF) + concurrent GC (SIGURG) across goroutines.
	var prof bytes.Buffer
	if err := pprof.StartCPUProfile(&prof); err != nil {
		t.Fatalf("StartCPUProfile failed: %v", err)
	}

	stopGC := make(chan struct{})
	go func() {
		for {
			select {
			case <-stopGC:
				return
			default:
				runtime.GC()
			}
		}
	}()

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var c vm.EncodeCtx
			for i := 0; i < 200000; i++ {
				c.Pos = int64(i)
				if r := vm.Enter(pc, unsafe.Pointer(&c)); r != vm.ExitDone || c.Pos != int64(i+42) {
					t.Errorf("bad result at %d: rc=%d pos=%d", i, r, c.Pos)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(stopGC)
	pprof.StopCPUProfile()

	if prof.Len() == 0 {
		t.Log("warning: pprof buffer empty (test finished very fast)")
	}
}
