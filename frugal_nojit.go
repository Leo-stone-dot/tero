//go:build (!arm64 && !amd64) || race || appengine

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

package frugal

import (
	"reflect"

	"github.com/cloudwego/gopkg/protocol/thrift"
)

func isNoJIT() bool { return true }

func setNoJIT(v bool) {}

func jitEncodedSize(val interface{}) int {
	panic("JIT is disabled on this build target")
}

func jitEncodeObject(buf []byte, w thrift.NocopyWriter, val interface{}) (int, error) {
	panic("JIT is disabled on this build target")
}

func jitAppendObject(dst []byte, val interface{}) ([]byte, error) {
	panic("JIT is disabled on this build target")
}

func jitDecodeObject(buf []byte, val interface{}) (int, error) {
	panic("JIT is disabled on this build target")
}

type jitReusableDecoder struct{}

func newJITReusableDecoder() *jitReusableDecoder { return nil }

func (*jitReusableDecoder) DecodeObject(buf []byte, val interface{}) (int, error) {
	panic("JIT is disabled on this build target")
}

func (*jitReusableDecoder) Reset() {}

// Pretouch is a no-op when JIT is disabled.
func Pretouch(vt reflect.Type, options ...Option) error {
	return nil
}
