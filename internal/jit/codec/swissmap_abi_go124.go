//go:build go1.24 && !go1.26 && !race

package codec

import "unsafe"

// Mirror of internal/abi.SwissMapType (64-bit, Go 1.24-1.25).
type swissMapType struct {
	swissABIType
	Key       *swissABIType
	Elem      *swissABIType
	Group     *swissABIType
	Hasher    func(unsafe.Pointer, uintptr) uintptr
	GroupSize uintptr
	SlotSize  uintptr
	ElemOff   uintptr
	Flags     uint32
}

func (mt *swissMapType) keysOff() uintptr    { return 8 }
func (mt *swissMapType) keyStride() uintptr  { return mt.SlotSize }
func (mt *swissMapType) elemsOff() uintptr   { return 8 + mt.ElemOff }
func (mt *swissMapType) elemStride() uintptr { return mt.SlotSize }
