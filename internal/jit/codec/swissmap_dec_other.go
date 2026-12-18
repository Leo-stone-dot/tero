//go:build (arm64 || amd64) && (!go1.24 || race)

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
	"reflect"
	"unsafe"

	"github.com/cloudwego/frugal/internal/jit/vm"
)

const swissMapDecFastReady = false

type swissBundleSlab struct{}

func (b *swissBundleSlab) reset() {}

func syncMapSlabCtx(_ *vm.DecodeCtx, _ *noscanSlab) {}

func syncMapSlabPosFromCtx(_ *vm.DecodeCtx, _ *noscanSlab) {}

func finalizePendingSwissStrStr(_ []pendingSwissStrStr, _ []unsafe.Pointer, _ *noscanSlab, _ unsafe.Pointer) {}

func swissVerifyMapDesc(_ reflect.Type, _ mapFastKind) bool {
	return false
}

func swissDecodeStrStrSmall(_ []byte, pos, _ int, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeStrI64Small(_ []byte, pos, _ int, _ bool, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeI64I64Small(_ []byte, pos, _ int, _, _ bool, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool) {
	return nil, pos, false
}

func swissDecodeI64StrSmall(_ []byte, pos, _ int, _ bool, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeStrI32Small(_ []byte, pos, _ int, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeI32I32Small(_ []byte, pos, _ int, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool) {
	return nil, pos, false
}

func swissDecodeI64I32Small(_ []byte, pos, _ int, _ bool, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool) {
	return nil, pos, false
}

func swissDecodeStrF64Small(_ []byte, pos, _ int, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeI64F64Small(_ []byte, pos, _ int, _ bool, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool) {
	return nil, pos, false
}

func swissDecodeStrPtrSmall(_ *mapDesc, _ []byte, pos, _ int, _ *noscanSlab, _ *decCtxBuf, _ int, _ *reuseStash) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeI64PtrSmall(_ *mapDesc, _ []byte, pos, _ int, _ *noscanSlab, _ *decCtxBuf, _ int, _ *reuseStash) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeStrListStrSmall(_ []byte, pos, _ int, _ *noscanSlab, _ *reuseStash, _ uintptr) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeStrListPtrSmall(_ *mapDesc, _ []byte, pos, _ int, _ *noscanSlab, _ *decCtxBuf, _ int, _ *reuseStash) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}

func swissDecodeI64ListPtrSmall(_ *mapDesc, _ []byte, pos, _ int, _ *noscanSlab, _ *decCtxBuf, _ int, _ *reuseStash) (unsafe.Pointer, int, bool, error) {
	return nil, pos, false, nil
}
