//go:build !((arm64 || amd64) && go1.24)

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
	"unsafe"

	"github.com/cloudwego/gopkg/protocol/thrift"
)

const (
	swissMapFastReady = false
	swissMapJITReady  = false
)

type swissJITSpec struct {
	slotStride int64
	valOff     int64
	keyWire    int64
	valWire    int64
}

func swissJITSpecFor(_ *mapDesc) (swissJITSpec, bool) {
	return swissJITSpec{}, false
}

func swissMeasureStrStr(_ unsafe.Pointer) int {
	return 0
}

func swissEncodeStrStr(_ []byte, _ unsafe.Pointer) (int, error) {
	return 0, nil
}

func swissMeasureMapRaw(_ *mapDesc, _ unsafe.Pointer) (int, bool, error) {
	return 0, false, nil
}

func swissEncodeMapRaw(_ *mapDesc, _ []byte, _ thrift.NocopyWriter, _ unsafe.Pointer) (int, bool, error) {
	return 0, false, nil
}
