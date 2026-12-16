//go:build go1.26 && !race

package codec

import "unsafe"

// Mirror of internal/abi.MapType (64-bit, Go 1.26+/1.27 interleaved layout).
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
