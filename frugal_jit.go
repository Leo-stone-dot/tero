//go:build (arm64 || amd64) && !race && !appengine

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
	"os"
	"reflect"
	"strconv"
	"sync/atomic"

	"github.com/cloudwego/frugal/internal/jit/codec"
	"github.com/cloudwego/frugal/internal/opts"
	"github.com/cloudwego/gopkg/protocol/thrift"
)

var nojit atomic.Bool

func init() {
	if v, err := strconv.ParseBool(os.Getenv("FRUGAL_NO_JIT")); err == nil {
		nojit.Store(v)
	}
}

func isNoJIT() bool {
	return nojit.Load()
}

func setNoJIT(v bool) {
	nojit.Store(v)
}

func jitEncodedSize(val interface{}) int {
	return codec.EncodedSize(val)
}

func jitEncodeObject(buf []byte, w thrift.NocopyWriter, val interface{}) (int, error) {
	return codec.EncodeObject(buf, w, val)
}

func jitAppendObject(dst []byte, val interface{}) ([]byte, error) {
	return codec.AppendObject(dst, val)
}

func jitDecodeObject(buf []byte, val interface{}) (int, error) {
	return codec.DecodeObject(buf, val)
}

type jitReusableDecoder = codec.ReusableDecoder

func newJITReusableDecoder() *jitReusableDecoder {
	return codec.NewReusableDecoder()
}

// Pretouch compiles vt ahead-of-time to avoid JIT compilation on-the-fly, in
// order to reduce the first-hit latency.
func Pretouch(vt reflect.Type, options ...Option) error {
	if isNoJIT() || vt == nil {
		return nil
	}
	o := opts.GetDefaultOptions()
	for _, fn := range options {
		fn(&o)
	}

	for vt.Kind() == reflect.Pointer {
		vt = vt.Elem()
	}

	type item struct {
		t reflect.Type
		d int
	}
	visited := make(map[reflect.Type]bool)
	queue := []item{{t: vt, d: 1}}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if visited[cur.t] {
			continue
		}
		visited[cur.t] = true

		decDefers, err := codec.PretouchDecoder(cur.t, o)
		if err != nil {
			return err
		}
		encDefers, err := codec.PretouchEncoder(cur.t, o)
		if err != nil {
			return err
		}
		if !o.CanPretouch(cur.d) {
			continue
		}
		for s := range decDefers {
			if !visited[s] {
				queue = append(queue, item{t: s, d: cur.d + 1})
			}
		}
		for s := range encDefers {
			if !visited[s] {
				queue = append(queue, item{t: s, d: cur.d + 1})
			}
		}
	}
	return nil
}
