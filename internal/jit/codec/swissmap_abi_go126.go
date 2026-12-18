//go:build (arm64 || amd64) && go1.27 && !race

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

import "unsafe"

// Mirror of internal/abi.MapType (64-bit, Go 1.27+ interleaved layout).
type swissMapType struct {
	swissABIType
	Key        *swissABIType
	Elem       *swissABIType
	Group      *swissABIType
	Hasher     func(unsafe.Pointer, uintptr) uintptr
	GroupSize  uintptr
	KeysOff    uintptr
	KeyStride  uintptr
	ElemsOff   uintptr
	ElemStride uintptr
	ElemOff    uintptr
	Flags      uint32
}

func (mt *swissMapType) keysOff() uintptr    { return mt.KeysOff }
func (mt *swissMapType) keyStride() uintptr  { return mt.KeyStride }
func (mt *swissMapType) elemsOff() uintptr   { return mt.ElemsOff }
func (mt *swissMapType) elemStride() uintptr { return mt.ElemStride }
