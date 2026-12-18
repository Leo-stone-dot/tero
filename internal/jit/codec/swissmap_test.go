//go:build (arm64 || amd64) && go1.24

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
	"errors"
	"math"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/cloudwego/frugal/internal/opts"
)

func TestSwissMapFastReady(t *testing.T) {
	if !swissMapFastReady {
		t.Fatalf("expected swissMapFastReady == true on arm64/amd64 Go 1.24+")
	}
	if !swissMapJITReady {
		t.Fatalf("expected swissMapJITReady == true on arm64/amd64 Go 1.24+")
	}

	// Verify multi-directory map with table splits + deletions (dirLen > 1).
	m := make(map[string]string, 4096)
	for i := 0; i < 4096; i++ {
		m["k_"+strconv.Itoa(i)] = "v_" + strconv.Itoa(i)
	}
	for i := 0; i < 4096; i += 3 {
		delete(m, "k_"+strconv.Itoa(i))
	}
	if !swissVerifyMap(m) {
		t.Fatalf("swissVerifyMap failed on 4096-entry multi-directory map with deletions")
	}

	// Verify raw dirLen > 1 so we know directory deduplication was exercised.
	raw := *(*unsafe.Pointer)(unsafe.Pointer(&m))
	hdr := (*swissMap)(raw)
	if hdr.dirLen <= 1 {
		t.Fatalf("expected dirLen > 1 for 4096-entry map, got %d", hdr.dirLen)
	}
}

type swissJITTestEnum int64

type swissJITAllMaps struct {
	SS      map[string]string           `frugal:"1,default,map<string:string>"`
	II      map[int64]int64             `frugal:"2,default,map<i64:i64>"`
	SI64    map[string]int64            `frugal:"3,default,map<string:i64>"`
	I64S    map[int64]string            `frugal:"4,default,map<i64:string>"`
	I32I32  map[int32]int32             `frugal:"5,default,map<i32:i32>"`
	I64F64  map[int64]float64           `frugal:"6,default,map<i64:double>"`
	SF64    map[string]float64          `frugal:"7,default,map<string:double>"`
	SI32    map[string]int32            `frugal:"8,default,map<string:i32>"`
	I64I32  map[int64]int32             `frugal:"9,default,map<i64:i32>"`
	SEnum   map[string]swissJITTestEnum `frugal:"10,default,map<string:swissJITTestEnum>"`
	EnumS   map[swissJITTestEnum]string `frugal:"11,default,map<swissJITTestEnum:string>"`
	EnumI64 map[swissJITTestEnum]int64  `frugal:"12,default,map<swissJITTestEnum:i64>"`
	EnumI32 map[swissJITTestEnum]int32  `frugal:"13,default,map<swissJITTestEnum:i32>"`
	EnumF64 map[swissJITTestEnum]float64 `frugal:"14,default,map<swissJITTestEnum:double>"`
}

func makeSwissJITAllMaps(n int, withTombstones bool) *swissJITAllMaps {
	if n < 0 {
		return &swissJITAllMaps{} // all nil maps
	}
	s := &swissJITAllMaps{
		SS:      make(map[string]string),
		II:      make(map[int64]int64),
		SI64:    make(map[string]int64),
		I64S:    make(map[int64]string),
		I32I32:  make(map[int32]int32),
		I64F64:  make(map[int64]float64),
		SF64:    make(map[string]float64),
		SI32:    make(map[string]int32),
		I64I32:  make(map[int64]int32),
		SEnum:   make(map[string]swissJITTestEnum),
		EnumS:   make(map[swissJITTestEnum]string),
		EnumI64: make(map[swissJITTestEnum]int64),
		EnumI32: make(map[swissJITTestEnum]int32),
		EnumF64: make(map[swissJITTestEnum]float64),
	}
	total := n
	if withTombstones {
		total = n + 3
	}
	for i := 0; i < total; i++ {
		ks := "k_" + strconv.Itoa(i)
		vs := "v_" + strconv.Itoa(i)
		if i == 0 {
			ks = ""
			vs = ""
		} else if i == 1 {
			vs = strings.Repeat("x", 300) // exercise >256B copy path
		}
		k64 := int64(i*1000 - 500)
		k32 := int32(i*10 - 5)
		ke := swissJITTestEnum(i + 100)
		fv := float64(i)*1.25 - 0.5
		if i == 2 {
			fv = math.Copysign(0, -1)
		}
		s.SS[ks] = vs
		s.II[k64] = k64 * 3
		s.SI64[ks] = k64
		s.I64S[k64] = vs
		s.I32I32[k32] = k32 * 7
		s.I64F64[k64] = fv
		s.SF64[ks] = fv
		s.SI32[ks] = k32
		s.I64I32[k64] = k32
		s.SEnum[ks] = ke
		s.EnumS[ke] = vs
		s.EnumI64[ke] = k64
		s.EnumI32[ke] = k32
		s.EnumF64[ke] = fv
	}
	if withTombstones {
		for _, i := range []int{1, 3, total - 1} {
			if i >= total {
				continue
			}
			ks := "k_" + strconv.Itoa(i)
			if i == 0 {
				ks = ""
			}
			k64 := int64(i*1000 - 500)
			k32 := int32(i*10 - 5)
			ke := swissJITTestEnum(i + 100)
			delete(s.SS, ks)
			delete(s.II, k64)
			delete(s.SI64, ks)
			delete(s.I64S, k64)
			delete(s.I32I32, k32)
			delete(s.I64F64, k64)
			delete(s.SF64, ks)
			delete(s.SI32, ks)
			delete(s.I64I32, k64)
			delete(s.SEnum, ks)
			delete(s.EnumS, ke)
			delete(s.EnumI64, ke)
			delete(s.EnumI32, ke)
			delete(s.EnumF64, ke)
		}
	}
	return s
}

func TestSwissMapJITInlineEncodeAndMeasure(t *testing.T) {
	cases := []struct {
		name       string
		n          int
		tombstones bool
	}{
		{"nil", -1, false},
		{"empty", 0, false},
		{"n1", 1, false},
		{"n2", 2, false},
		{"n4_tombstones", 4, true}, // single-group with deleted tombstones
		{"n7", 7, false},
		{"n8", 8, false},
		{"n9_multigroup", 9, false},
		{"n20_multitable", 20, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := makeSwissJITAllMaps(tc.n, tc.tombstones)

			// 1. Measure
			sz := EncodedSize(in)
			if sz <= 0 {
				t.Fatalf("EncodedSize returned %d", sz)
			}

			// 2. EncodeObject exact buffer
			buf := make([]byte, sz)
			n, err := EncodeObject(buf, nil, in)
			if err != nil {
				t.Fatalf("EncodeObject failed: %v", err)
			}
			if n != sz {
				t.Fatalf("EncodeObject wrote %d bytes, want %d", n, sz)
			}

			// 3. Roundtrip DecodeObject
			var got swissJITAllMaps
			dn, err := DecodeObject(buf, &got)
			if err != nil {
				t.Fatalf("DecodeObject failed: %v", err)
			}
			if dn != sz {
				t.Fatalf("DecodeObject consumed %d bytes, want %d", dn, sz)
			}
			want := in
			if tc.n < 0 {
				// Thrift default-field nil map encodes identically to 0-entry map,
				// which decodes to a non-nil empty map.
				want = makeSwissJITAllMaps(0, false)
			}
			if !reflect.DeepEqual(want, &got) {
				t.Fatalf("roundtrip mismatch:\ngot  %+v\nwant %+v", &got, want)
			}

			// 4. Short buffer checks -> ErrNoMem
			shortSizes := []int{0, 1, 5, 6, sz / 2, sz - 1}
			for _, ss := range shortSizes {
				if ss < 0 || ss >= sz {
					continue
				}
				shortBuf := make([]byte, ss)
				_, err := EncodeObject(shortBuf, nil, in)
				if !errors.Is(err, errNoMem) {
					t.Fatalf("EncodeObject(cap=%d, want=%d) err = %v, want errNoMem", ss, sz, err)
				}
			}

			// 5. AppendObject from nil, cap=4, and prefixed slice
			for _, initBuf := range [][]byte{nil, make([]byte, 0, 4), []byte("prefix:")} {
				prefixLen := len(initBuf)
				prefixCopy := append([]byte(nil), initBuf...)
				out, err := AppendObject(initBuf, in)
				if err != nil {
					t.Fatalf("AppendObject(initLen=%d, initCap=%d) failed: %v", prefixLen, cap(initBuf), err)
				}
				if len(out)-prefixLen != sz {
					t.Fatalf("AppendObject appended %d bytes, want %d", len(out)-prefixLen, sz)
				}
				if string(out[:prefixLen]) != string(prefixCopy) {
					t.Fatalf("AppendObject corrupted prefix")
				}
				var gotApp swissJITAllMaps
				dn, err := DecodeObject(out[prefixLen:], &gotApp)
				if err != nil || dn != sz {
					t.Fatalf("DecodeObject(AppendObject) failed: dn=%d err=%v", dn, err)
				}
				if !reflect.DeepEqual(want, &gotApp) {
					t.Fatalf("AppendObject roundtrip mismatch")
				}
			}
		})
	}
}

func TestSwissMapJITAMD64Codegen(t *testing.T) {
	ir, _, err := compileEncoderIR(reflect.TypeOf(swissJITAllMaps{}), opts.GetDefaultOptions())
	if err != nil {
		t.Fatalf("compileEncoderIR failed: %v", err)
	}
	code, err := emitEncoderAMD64(ir)
	if err != nil {
		t.Fatalf("emitEncoderAMD64 failed: %v", err)
	}
	if len(code) == 0 {
		t.Fatalf("emitEncoderAMD64 returned empty code")
	}
}
