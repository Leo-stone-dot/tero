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

package opts

type Options struct {
	MaxInlineDepth   int
	MaxInlineILSize  int
	MaxPretouchDepth int
}

func (o *Options) CanInline(sp int, pc int) bool {
	return (o.MaxInlineDepth > sp || o.MaxInlineDepth == 0) && (o.MaxInlineILSize > pc || o.MaxInlineILSize == 0)
}

func (o *Options) CanPretouch(d int) bool {
	return o.MaxPretouchDepth > d || o.MaxPretouchDepth == 0
}

func GetDefaultOptions() Options {
	return Options{
		MaxInlineDepth:   MaxInlineDepth,
		MaxInlineILSize:  MaxInlineILSize,
		MaxPretouchDepth: 0,
	}
}
