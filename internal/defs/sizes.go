/*
 * Copyright 2022 CloudWeGo Authors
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

package defs

import (
	"reflect"
)

const (
	IntSize   = 4 << (^uint(0) >> 63)
	StackSize = 1024
)

func GetSize(vt reflect.Type) int {
	switch vt.Kind() {
	case reflect.Bool:
		return 1
	case reflect.Int:
		return IntSize
	case reflect.Int8:
		return 1
	case reflect.Int16:
		return 2
	case reflect.Int32:
		return 4
	case reflect.Int64:
		return measureInt64(vt)
	case reflect.Float64:
		return 8
	case reflect.Map:
		return -1
	case reflect.Pointer:
		return -1
	case reflect.Slice:
		return -1
	case reflect.String:
		return -1
	case reflect.Struct:
		return measureStruct(vt)
	default:
		panic("unsupported type by Thrift")
	}
}

func measureInt64(vt reflect.Type) int {
	if vt == i64type {
		return 8
	} else {
		return 4
	}
}

func measureStruct(vt reflect.Type) int {
	fvs, err := ResolveFields(vt)
	if err != nil {
		return -1
	}
	rs := 0
	for _, fv := range fvs {
		if fv.Spec == Optional && fv.Default.IsValid() {
			return -1
		}
		fs := GetSize(fv.Type.S)
		if fs <= 0 {
			return -1
		}
		rs += fs + 3
	}
	/* all fields have fixed size, plus the STOP field */
	return rs + 1
}
