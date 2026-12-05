//go:build arm64 || amd64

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
	"encoding/binary"
	"fmt"

	"github.com/cloudwego/frugal/internal/defs"
)

var fixedWireSize = [256]int{
	defs.T_bool:   1,
	defs.T_i8:     1,
	defs.T_double: 8,
	defs.T_i16:    2,
	defs.T_i32:    4,
	defs.T_i64:    8,
}

type skipFrame struct {
	kind uint8 // 0=struct, 1=list/set, 2=map
	ktag defs.Tag
	vtag defs.Tag
	rem  int
}

// skipValue skips a single Thrift Binary value of wire tag t starting at buf[pos:].
// Iterative with bounded depth (defs.StackSize), zero heap allocations.
func skipValue(buf []byte, pos int, t defs.Tag) (int, error) {
	n := len(buf)
	if sz := fixedWireSize[t]; sz > 0 {
		if pos+sz > n {
			return pos, fmt.Errorf("frugal: unexpected EOF while skipping %d bytes", sz)
		}
		return pos + sz, nil
	}
	if t == defs.T_string {
		if pos+4 > n {
			return pos, fmt.Errorf("frugal: unexpected EOF while skipping string length")
		}
		ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
		pos += 4
		if ln < 0 || pos+ln > n {
			return pos, fmt.Errorf("frugal: invalid or truncated string length %d while skipping", ln)
		}
		return pos + ln, nil
	}
	if !t.IsWireTag() {
		return pos, fmt.Errorf("frugal: invalid wire type %d while skipping", t)
	}

	var stack [64]skipFrame
	var dyn []skipFrame
	stk := stack[:]
	sp := 0

	push := func(f skipFrame) error {
		if sp >= defs.StackSize {
			return fmt.Errorf("frugal: skip depth exceeded %d", defs.StackSize)
		}
		if sp >= len(stk) {
			if dyn == nil {
				dyn = make([]skipFrame, len(stack)*2)
				copy(dyn, stack[:])
			} else {
				nd := make([]skipFrame, len(dyn)*2)
				copy(nd, dyn)
				dyn = nd
			}
			stk = dyn
		}
		stk[sp] = f
		sp++
		return nil
	}

	cur := t
	for {
		if sz := fixedWireSize[cur]; sz > 0 {
			if pos+sz > n {
				return pos, fmt.Errorf("frugal: unexpected EOF while skipping")
			}
			pos += sz
		} else {
			switch cur {
			case defs.T_string:
				if pos+4 > n {
					return pos, fmt.Errorf("frugal: unexpected EOF while skipping string")
				}
				ln := int(int32(binary.BigEndian.Uint32(buf[pos:])))
				pos += 4
				if ln < 0 || pos+ln > n {
					return pos, fmt.Errorf("frugal: unexpected EOF while skipping string body")
				}
				pos += ln
			case defs.T_struct:
				if err := push(skipFrame{kind: 0}); err != nil {
					return pos, err
				}
			case defs.T_list, defs.T_set:
				if pos+5 > n {
					return pos, fmt.Errorf("frugal: unexpected EOF while skipping list header")
				}
				et := defs.Tag(buf[pos])
				if !et.IsWireTag() {
					return pos, fmt.Errorf("frugal: invalid list element wire type %d", et)
				}
				cnt := int(int32(binary.BigEndian.Uint32(buf[pos+1:])))
				pos += 5
				if cnt < 0 {
					return pos, fmt.Errorf("frugal: negative list length %d", cnt)
				}
				if cnt > 0 {
					if fsz := fixedWireSize[et]; fsz > 0 {
						if cnt > (n-pos)/fsz {
							return pos, fmt.Errorf("frugal: unexpected EOF while skipping fixed list")
						}
						pos += cnt * fsz
					} else {
						if cnt > n-pos {
							return pos, fmt.Errorf("frugal: unexpected EOF while skipping list")
						}
						if err := push(skipFrame{kind: 1, vtag: et, rem: cnt}); err != nil {
							return pos, err
						}
					}
				}
			case defs.T_map:
				if pos+6 > n {
					return pos, fmt.Errorf("frugal: unexpected EOF while skipping map header")
				}
				kt := defs.Tag(buf[pos])
				vt := defs.Tag(buf[pos+1])
				if !kt.IsWireTag() || !vt.IsWireTag() {
					return pos, fmt.Errorf("frugal: invalid map wire types %d:%d", kt, vt)
				}
				cnt := int(int32(binary.BigEndian.Uint32(buf[pos+2:])))
				pos += 6
				if cnt < 0 {
					return pos, fmt.Errorf("frugal: negative map length %d", cnt)
				}
				if cnt > 0 {
					ksz := fixedWireSize[kt]
					vsz := fixedWireSize[vt]
					if ksz > 0 && vsz > 0 {
						pair := ksz + vsz
						if cnt > (n-pos)/pair {
							return pos, fmt.Errorf("frugal: unexpected EOF while skipping fixed map")
						}
						pos += cnt * pair
					} else {
						if cnt > (n-pos)/2 {
							return pos, fmt.Errorf("frugal: unexpected EOF while skipping map")
						}
						if err := push(skipFrame{kind: 2, ktag: kt, vtag: vt, rem: cnt * 2}); err != nil {
							return pos, err
						}
					}
				}
			default:
				return pos, fmt.Errorf("frugal: invalid wire type %d", cur)
			}
		}

		// Advance top frame to next value to skip.
	nextFrame:
		if sp == 0 {
			return pos, nil
		}
		top := &stk[sp-1]
		switch top.kind {
		case 0: // struct
			if pos >= n {
				return pos, fmt.Errorf("frugal: unexpected EOF while skipping struct")
			}
			ft := defs.Tag(buf[pos])
			pos++
			if ft == 0 {
				sp--
				goto nextFrame
			}
			if pos+2 > n {
				return pos, fmt.Errorf("frugal: unexpected EOF while skipping field id")
			}
			pos += 2
			cur = ft
		case 1: // list/set
			if top.rem == 0 {
				sp--
				goto nextFrame
			}
			top.rem--
			cur = top.vtag
		case 2: // map (alternating key, value)
			if top.rem == 0 {
				sp--
				goto nextFrame
			}
			if top.rem&1 == 0 {
				cur = top.ktag
			} else {
				cur = top.vtag
			}
			top.rem--
		}
	}
}
