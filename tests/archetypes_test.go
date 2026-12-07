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

package tests

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"reflect"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/cloudwego/frugal"
	freflect "github.com/cloudwego/frugal/internal/reflect"
	"github.com/stretchr/testify/require"
)

// ArchEnum represents a Thrift enum (int64 underlying, 4-byte wire encoding).
type ArchEnum int64

const (
	ArchEnumZero  ArchEnum = 0
	ArchEnumOne   ArchEnum = 1
	ArchEnumTwo   ArchEnum = 2
	ArchEnumThree ArchEnum = 3
)

func archStrPtr(s string) *string    { return &s }
func archI64Ptr(v int64) *int64      { return &v }
func archI32Ptr(v int32) *int32      { return &v }
func archBoolPtr(v bool) *bool       { return &v }
func archF64Ptr(v float64) *float64  { return &v }
func archEnumPtr(v ArchEnum) *ArchEnum { return &v }
func archBinPtr(b []byte) *[]byte    { return &b }

// --- Archetype 1: SmallRPCEnvelope (1-5 fields + Base at ID=255 + InitDefault) ---

type ArchRPCBase struct {
	LogID  string            `frugal:"1,default,string"`
	Caller string            `frugal:"2,default,string"`
	Addr   string            `frugal:"3,default,string"`
	Client string            `frugal:"4,default,string"`
	Extra  map[string]string `frugal:"6,optional,map<string:string>"`
}

func (b *ArchRPCBase) InitDefault() {}

type ArchSmallPayload struct {
	ID    int64   `frugal:"1,required,i64"`
	Token string  `frugal:"2,default,string"`
	Code  int32   `frugal:"3,optional,i32"`
	Tag   *string `frugal:"4,optional,string"`
}

func (p *ArchSmallPayload) InitDefault() {}

type ArchSmallRPCEnvelope struct {
	Payload *ArchSmallPayload `frugal:"1,required,ArchSmallPayload"`
	BizType ArchEnum          `frugal:"2,default,ArchEnum"`
	Base    *ArchRPCBase      `frugal:"255,optional,ArchRPCBase"`
}

func (e *ArchSmallRPCEnvelope) InitDefault() {}

func makeArchSmallRPCEnvelope() *ArchSmallRPCEnvelope {
	return &ArchSmallRPCEnvelope{
		Payload: &ArchSmallPayload{
			ID:    9876543210,
			Token: "tok_9f8e7d6c5b4a",
			Code:  200,
			Tag:   archStrPtr("prod-canary"),
		},
		BizType: ArchEnumTwo,
		Base: &ArchRPCBase{
			LogID:  "20261207143000010203040506",
			Caller: "gateway.api.v2",
			Addr:   "10.12.34.56",
			Client: "mobile-ios",
			Extra:  map[string]string{"dc": "us-east", "env": "prod"},
		},
	}
}

// --- Archetype 2: StringHeavyOptional (heavy *string + optional pointers, dense & sparse) ---

type ArchStringHeavyOptional struct {
	S1   *string   `frugal:"1,optional,string"`
	S2   *string   `frugal:"2,optional,string"`
	S3   *string   `frugal:"3,optional,string"`
	S4   *string   `frugal:"4,optional,string"`
	S5   *string   `frugal:"5,optional,string"`
	S6   *string   `frugal:"6,optional,string"`
	S7   *string   `frugal:"7,optional,string"`
	S8   *string   `frugal:"8,optional,string"`
	S9   *string   `frugal:"9,optional,string"`
	S10  *string   `frugal:"10,optional,string"`
	S11  *string   `frugal:"11,optional,string"`
	S12  *string   `frugal:"12,optional,string"`
	I1   *int64    `frugal:"13,optional,i64"`
	I2   *int64    `frugal:"14,optional,i64"`
	I3   *int64    `frugal:"15,optional,i64"`
	I4   *int64    `frugal:"16,optional,i64"`
	N1   *int32    `frugal:"17,optional,i32"`
	N2   *int32    `frugal:"18,optional,i32"`
	Flag *bool     `frugal:"19,optional,bool"`
	Kind *ArchEnum `frugal:"20,optional,ArchEnum"`
	Rate *float64  `frugal:"21,optional,double"`
}

func (s *ArchStringHeavyOptional) InitDefault() {}

func makeArchStringHeavyOptional(sparse bool) *ArchStringHeavyOptional {
	if sparse {
		return &ArchStringHeavyOptional{
			S1:   archStrPtr("user_profile_alpha_001"),
			S5:   archStrPtr("session_key_7a8b9c0d1e2f"),
			S11:  archStrPtr("region-cn-north-1"),
			I2:   archI64Ptr(1733550000),
			N1:   archI32Ptr(42),
			Flag: archBoolPtr(true),
		}
	}
	return &ArchStringHeavyOptional{
		S1:   archStrPtr("user_profile_alpha_001"),
		S2:   archStrPtr("display_name_example_string"),
		S3:   archStrPtr("https://cdn.example.com/assets/avatar/99887766.webp"),
		S4:   archStrPtr("device_fingerprint_1122334455667788"),
		S5:   archStrPtr("session_key_7a8b9c0d1e2f"),
		S6:   archStrPtr("trace_id_01928374655647382910"),
		S7:   archStrPtr("locale_zh_CN"),
		S8:   archStrPtr("app_version_28.4.1"),
		S9:   archStrPtr("channel_appstore_main"),
		S10:  archStrPtr("experiment_bucket_v3_fast"),
		S11:  archStrPtr("region-cn-north-1"),
		S12:  archStrPtr("extra_metadata_payload_text"),
		I1:   archI64Ptr(100001),
		I2:   archI64Ptr(1733550000),
		I3:   archI64Ptr(9007199254740991),
		I4:   archI64Ptr(-42),
		N1:   archI32Ptr(42),
		N2:   archI32Ptr(1024),
		Flag: archBoolPtr(true),
		Kind: archEnumPtr(ArchEnumThree),
		Rate: archF64Ptr(0.9875),
	}
}

// --- Archetype 3: DeepStructTree (5-level nested *Struct + InitDefault + ID=255) ---

type ArchTreeL4 struct {
	LeafID int64   `frugal:"1,default,i64"`
	Label  *string `frugal:"2,optional,string"`
	Score  float64 `frugal:"3,default,double"`
}

func (n *ArchTreeL4) InitDefault() {}

type ArchTreeL3 struct {
	ID    int64       `frugal:"1,default,i64"`
	Name  string      `frugal:"2,default,string"`
	Left  *ArchTreeL4 `frugal:"3,optional,ArchTreeL4"`
	Right *ArchTreeL4 `frugal:"4,optional,ArchTreeL4"`
}

func (n *ArchTreeL3) InitDefault() {}

type ArchTreeL2 struct {
	Key   string      `frugal:"1,default,string"`
	A     *ArchTreeL3 `frugal:"2,optional,ArchTreeL3"`
	B     *ArchTreeL3 `frugal:"3,optional,ArchTreeL3"`
	Count int32       `frugal:"4,default,i32"`
}

func (n *ArchTreeL2) InitDefault() {}

type ArchTreeL1 struct {
	Title string      `frugal:"1,default,string"`
	Sub1  *ArchTreeL2 `frugal:"2,optional,ArchTreeL2"`
	Sub2  *ArchTreeL2 `frugal:"3,optional,ArchTreeL2"`
}

func (n *ArchTreeL1) InitDefault() {}

type ArchDeepStructTree struct {
	ReqID int64        `frugal:"1,required,i64"`
	Main  *ArchTreeL1  `frugal:"2,optional,ArchTreeL1"`
	Alt   *ArchTreeL1  `frugal:"3,optional,ArchTreeL1"`
	Base  *ArchRPCBase `frugal:"255,optional,ArchRPCBase"`
}

func (n *ArchDeepStructTree) InitDefault() {}

func makeArchTreeL1(prefix string) *ArchTreeL1 {
	mkL3 := func(id int64, name string) *ArchTreeL3 {
		return &ArchTreeL3{
			ID:    id,
			Name:  name,
			Left:  &ArchTreeL4{LeafID: id*10 + 1, Label: archStrPtr(name + "-L"), Score: 1.25},
			Right: &ArchTreeL4{LeafID: id*10 + 2, Label: archStrPtr(name + "-R"), Score: 2.75},
		}
	}
	return &ArchTreeL1{
		Title: prefix + "-root",
		Sub1:  &ArchTreeL2{Key: prefix + "-k1", A: mkL3(1, prefix+"-a1"), B: mkL3(2, prefix+"-b1"), Count: 2},
		Sub2:  &ArchTreeL2{Key: prefix + "-k2", A: mkL3(3, prefix+"-a2"), B: mkL3(4, prefix+"-b2"), Count: 2},
	}
}

func makeArchDeepStructTree() *ArchDeepStructTree {
	return &ArchDeepStructTree{
		ReqID: 555666777,
		Main:  makeArchTreeL1("main"),
		Alt:   makeArchTreeL1("alt"),
		Base: &ArchRPCBase{
			LogID:  "tree-log-001",
			Caller: "ranker.svc",
			Addr:   "10.0.1.2",
			Client: "rpc-go",
		},
	}
}

// --- Archetype 4: ListOfPtrStructs (52.6% of all production lists) ---

type ArchListItem struct {
	ID     int64             `frugal:"1,required,i64"`
	Title  *string           `frugal:"2,optional,string"`
	Rank   *int32            `frugal:"3,optional,i32"`
	Score  float64           `frugal:"4,default,double"`
	Tags   []string          `frugal:"5,optional,list<string>"`
	Attrs  map[string]string `frugal:"6,optional,map<string:string>"`
	Status ArchEnum          `frugal:"7,default,ArchEnum"`
}

func (it *ArchListItem) InitDefault() {}

type ArchListOfPtrStructs struct {
	Items []*ArchListItem `frugal:"1,default,list<ArchListItem>"`
	Total int64           `frugal:"2,default,i64"`
	Base  *ArchRPCBase    `frugal:"255,optional,ArchRPCBase"`
}

func (l *ArchListOfPtrStructs) InitDefault() {}

func makeArchListOfPtrStructs(n int) *ArchListOfPtrStructs {
	items := make([]*ArchListItem, n)
	for i := 0; i < n; i++ {
		items[i] = &ArchListItem{
			ID:     int64(10000 + i),
			Title:  archStrPtr(fmt.Sprintf("item_title_%04d", i)),
			Rank:   archI32Ptr(int32(i + 1)),
			Score:  float64(i) * 0.125,
			Tags:   []string{"hot", "rec", fmt.Sprintf("g%d", i%8)},
			Attrs:  map[string]string{"src": "feed", "cat": fmt.Sprintf("c%d", i%5)},
			Status: ArchEnum(i % 4),
		}
	}
	return &ArchListOfPtrStructs{
		Items: items,
		Total: int64(n),
		Base:  &ArchRPCBase{LogID: "list-log", Caller: "feed.svc"},
	}
}

// --- Archetype 5: PrimAndStringSlices (list<string>, list<i64>, list<i32>, list<enum>, list<double>) ---

type ArchPrimAndStringSlices struct {
	Strings []string   `frugal:"1,default,list<string>"`
	I64s    []int64    `frugal:"2,default,list<i64>"`
	I32s    []int32    `frugal:"3,default,list<i32>"`
	Enums   []ArchEnum `frugal:"4,default,list<ArchEnum>"`
	Doubles []float64  `frugal:"5,default,list<double>"`
}

func makeArchPrimAndStringSlices(n int) *ArchPrimAndStringSlices {
	s := make([]string, n)
	i64 := make([]int64, n)
	i32 := make([]int32, n)
	en := make([]ArchEnum, n)
	dbl := make([]float64, n)
	for i := 0; i < n; i++ {
		s[i] = fmt.Sprintf("str_elem_%04d_payload", i)
		i64[i] = int64(i)*1000003 - 500000
		i32[i] = int32(i*37 - 1000)
		en[i] = ArchEnum(i % 4)
		dbl[i] = float64(i) * 1.6180339887
	}
	return &ArchPrimAndStringSlices{
		Strings: s,
		I64s:    i64,
		I32s:    i32,
		Enums:   en,
		Doubles: dbl,
	}
}

// --- Archetype 6: ProdMapMatrix (Top-10 production maps incl. map<i64/string, []*Struct>) ---

type ArchMapVal struct {
	ID    int64   `frugal:"1,default,i64"`
	Name  string  `frugal:"2,default,string"`
	Score float64 `frugal:"3,default,double"`
}

type ArchProdMapMatrix struct {
	StrStr       map[string]string            `frugal:"1,optional,map<string:string>"`
	I64Ptr       map[int64]*ArchMapVal        `frugal:"2,optional,map<i64:ArchMapVal>"`
	StrPtr       map[string]*ArchMapVal       `frugal:"3,optional,map<string:ArchMapVal>"`
	I64I64       map[int64]int64              `frugal:"4,optional,map<i64:i64>"`
	StrListStr   map[string][]string          `frugal:"5,optional,map<string:list<string>>"`
	I64ListPtr   map[int64][]*ArchMapVal      `frugal:"6,optional,map<i64:list<ArchMapVal>>"`
	StrListPtr   map[string][]*ArchMapVal     `frugal:"7,optional,map<string:list<ArchMapVal>>"`
	I64Str       map[int64]string             `frugal:"8,optional,map<i64:string>"`
	StrI64       map[string]int64             `frugal:"9,optional,map<string:i64>"`
	EnumPtr      map[ArchEnum]*ArchMapVal     `frugal:"10,optional,map<ArchEnum:ArchMapVal>"`
	NestedStrMap map[string]map[string]string `frugal:"11,optional,map<string:map<string:string>>"`
}

func makeArchProdMapMatrix() *ArchProdMapMatrix {
	m := &ArchProdMapMatrix{
		StrStr:       make(map[string]string, 12),
		I64Ptr:       make(map[int64]*ArchMapVal, 8),
		StrPtr:       make(map[string]*ArchMapVal, 8),
		I64I64:       make(map[int64]int64, 12),
		StrListStr:   make(map[string][]string, 6),
		I64ListPtr:   make(map[int64][]*ArchMapVal, 6),
		StrListPtr:   make(map[string][]*ArchMapVal, 6),
		I64Str:       make(map[int64]string, 8),
		StrI64:       make(map[string]int64, 8),
		EnumPtr:      make(map[ArchEnum]*ArchMapVal, 4),
		NestedStrMap: make(map[string]map[string]string, 4),
	}
	for i := 0; i < 12; i++ {
		m.StrStr[fmt.Sprintf("k%02d", i)] = fmt.Sprintf("val_%02d_text", i)
		m.I64I64[int64(i+1)] = int64((i + 1) * 999)
	}
	for i := 0; i < 8; i++ {
		mv := &ArchMapVal{ID: int64(i), Name: fmt.Sprintf("mv_%d", i), Score: float64(i) * 0.5}
		m.I64Ptr[int64(100+i)] = mv
		m.StrPtr[fmt.Sprintf("sk_%d", i)] = &ArchMapVal{ID: int64(200 + i), Name: fmt.Sprintf("smv_%d", i), Score: 1.5}
		m.I64Str[int64(300+i)] = fmt.Sprintf("vstr_%d", i)
		m.StrI64[fmt.Sprintf("si_%d", i)] = int64(400 + i)
	}
	for i := 0; i < 6; i++ {
		m.StrListStr[fmt.Sprintf("sl_%d", i)] = []string{"a", "bb", fmt.Sprintf("c%d", i)}
		m.I64ListPtr[int64(500+i)] = []*ArchMapVal{
			{ID: int64(i*2 + 1), Name: "elemA", Score: 1.0},
			{ID: int64(i*2 + 2), Name: "elemB", Score: 2.0},
		}
		m.StrListPtr[fmt.Sprintf("slp_%d", i)] = []*ArchMapVal{
			{ID: int64(i*3 + 1), Name: "selemA", Score: 3.0},
			{ID: int64(i*3 + 2), Name: "selemB", Score: 4.0},
		}
	}
	for i := 0; i < 4; i++ {
		m.EnumPtr[ArchEnum(i)] = &ArchMapVal{ID: int64(i), Name: fmt.Sprintf("enum_%d", i), Score: 0.25}
		m.NestedStrMap[fmt.Sprintf("ns_%d", i)] = map[string]string{"a": "1", "b": "2", "c": "3"}
	}
	return m
}

// --- Archetype 7: ScalarAndRequiredDense (24 consecutive scalars, 12 required + 12 default) ---

type ArchScalarAndRequiredDense struct {
	F1  int64    `frugal:"1,required,i64"`
	F2  int64    `frugal:"2,required,i64"`
	F3  int64    `frugal:"3,required,i64"`
	F4  int64    `frugal:"4,required,i64"`
	F5  int32    `frugal:"5,required,i32"`
	F6  int32    `frugal:"6,required,i32"`
	F7  int32    `frugal:"7,required,i32"`
	F8  int32    `frugal:"8,required,i32"`
	F9  float64  `frugal:"9,required,double"`
	F10 float64  `frugal:"10,required,double"`
	F11 bool     `frugal:"11,required,bool"`
	F12 ArchEnum `frugal:"12,required,ArchEnum"`
	F13 int64    `frugal:"13,default,i64"`
	F14 int64    `frugal:"14,default,i64"`
	F15 int32    `frugal:"15,default,i32"`
	F16 int32    `frugal:"16,default,i32"`
	F17 int16    `frugal:"17,default,i16"`
	F18 int16    `frugal:"18,default,i16"`
	F19 int8     `frugal:"19,default,byte"`
	F20 int8     `frugal:"20,default,byte"`
	F21 bool     `frugal:"21,default,bool"`
	F22 float64  `frugal:"22,default,double"`
	F23 ArchEnum `frugal:"23,default,ArchEnum"`
	F24 int64    `frugal:"24,default,i64"`
}

func makeArchScalarAndRequiredDense() *ArchScalarAndRequiredDense {
	return &ArchScalarAndRequiredDense{
		F1: 11111111111, F2: 22222222222, F3: -33333333333, F4: 44444444444,
		F5: 101, F6: -202, F7: 303, F8: 404,
		F9: 3.1415926535, F10: -2.7182818284, F11: true, F12: ArchEnumTwo,
		F13: 55555, F14: 66666, F15: 777, F16: 888,
		F17: 1234, F18: -5678, F19: 12, F20: -34,
		F21: true, F22: 99.95, F23: ArchEnumThree, F24: 9999999999,
	}
}

// --- Archetype 8: UltraWideSparse (>128 fields, >64 required -> dReqMulti*, sparse IDs up to 10005) ---

type ArchUltraWideSparse struct {
	R01 int64 `frugal:"1,required,i64"`
	R02 int64 `frugal:"2,required,i64"`
	R03 int64 `frugal:"3,required,i64"`
	R04 int64 `frugal:"4,required,i64"`
	R05 int64 `frugal:"5,required,i64"`
	R06 int64 `frugal:"6,required,i64"`
	R07 int64 `frugal:"7,required,i64"`
	R08 int64 `frugal:"8,required,i64"`
	R09 int64 `frugal:"9,required,i64"`
	R10 int64 `frugal:"10,required,i64"`
	R11 int64 `frugal:"11,required,i64"`
	R12 int64 `frugal:"12,required,i64"`
	R13 int64 `frugal:"13,required,i64"`
	R14 int64 `frugal:"14,required,i64"`
	R15 int64 `frugal:"15,required,i64"`
	R16 int64 `frugal:"16,required,i64"`
	R17 int64 `frugal:"17,required,i64"`
	R18 int64 `frugal:"18,required,i64"`
	R19 int64 `frugal:"19,required,i64"`
	R20 int64 `frugal:"20,required,i64"`
	R21 int64 `frugal:"21,required,i64"`
	R22 int64 `frugal:"22,required,i64"`
	R23 int64 `frugal:"23,required,i64"`
	R24 int64 `frugal:"24,required,i64"`
	R25 int64 `frugal:"25,required,i64"`
	R26 int64 `frugal:"26,required,i64"`
	R27 int64 `frugal:"27,required,i64"`
	R28 int64 `frugal:"28,required,i64"`
	R29 int64 `frugal:"29,required,i64"`
	R30 int64 `frugal:"30,required,i64"`
	R31 int64 `frugal:"31,required,i64"`
	R32 int64 `frugal:"32,required,i64"`
	R33 int64 `frugal:"33,required,i64"`
	R34 int64 `frugal:"34,required,i64"`
	R35 int64 `frugal:"35,required,i64"`
	R36 int64 `frugal:"36,required,i64"`
	R37 int64 `frugal:"37,required,i64"`
	R38 int64 `frugal:"38,required,i64"`
	R39 int64 `frugal:"39,required,i64"`
	R40 int64 `frugal:"40,required,i64"`
	R41 int64 `frugal:"41,required,i64"`
	R42 int64 `frugal:"42,required,i64"`
	R43 int64 `frugal:"43,required,i64"`
	R44 int64 `frugal:"44,required,i64"`
	R45 int64 `frugal:"45,required,i64"`
	R46 int64 `frugal:"46,required,i64"`
	R47 int64 `frugal:"47,required,i64"`
	R48 int64 `frugal:"48,required,i64"`
	R49 int64 `frugal:"49,required,i64"`
	R50 int64 `frugal:"50,required,i64"`
	R51 int64 `frugal:"51,required,i64"`
	R52 int64 `frugal:"52,required,i64"`
	R53 int64 `frugal:"53,required,i64"`
	R54 int64 `frugal:"54,required,i64"`
	R55 int64 `frugal:"55,required,i64"`
	R56 int64 `frugal:"56,required,i64"`
	R57 int64 `frugal:"57,required,i64"`
	R58 int64 `frugal:"58,required,i64"`
	R59 int64 `frugal:"59,required,i64"`
	R60 int64 `frugal:"60,required,i64"`
	R61 int64 `frugal:"61,required,i64"`
	R62 int64 `frugal:"62,required,i64"`
	R63 int64 `frugal:"63,required,i64"`
	R64 int64 `frugal:"64,required,i64"`
	R65 int64 `frugal:"65,required,i64"`
	R66 int64 `frugal:"66,required,i64"`
	R67 int64 `frugal:"67,required,i64"`
	R68 int64 `frugal:"68,required,i64"`
	R69 int64 `frugal:"69,required,i64"`
	R70 int64 `frugal:"70,required,i64"`

	S01 string `frugal:"71,default,string"`
	S02 string `frugal:"72,default,string"`
	S03 string `frugal:"73,default,string"`
	S04 string `frugal:"74,default,string"`
	S05 string `frugal:"75,default,string"`
	S06 string `frugal:"76,default,string"`
	S07 string `frugal:"77,default,string"`
	S08 string `frugal:"78,default,string"`
	S09 string `frugal:"79,default,string"`
	S10 string `frugal:"80,default,string"`
	S11 string `frugal:"81,default,string"`
	S12 string `frugal:"82,default,string"`
	S13 string `frugal:"83,default,string"`
	S14 string `frugal:"84,default,string"`
	S15 string `frugal:"85,default,string"`
	S16 string `frugal:"86,default,string"`
	S17 string `frugal:"87,default,string"`
	S18 string `frugal:"88,default,string"`
	S19 string `frugal:"89,default,string"`
	S20 string `frugal:"90,default,string"`

	O01 *string `frugal:"91,optional,string"`
	O02 *string `frugal:"92,optional,string"`
	O03 *string `frugal:"93,optional,string"`
	O04 *string `frugal:"94,optional,string"`
	O05 *string `frugal:"95,optional,string"`
	O06 *int64  `frugal:"96,optional,i64"`
	O07 *int64  `frugal:"97,optional,i64"`
	O08 *int64  `frugal:"98,optional,i64"`
	O09 *int32  `frugal:"99,optional,i32"`
	O10 *int32  `frugal:"100,optional,i32"`

	D01 float64 `frugal:"101,default,double"`
	D02 float64 `frugal:"102,default,double"`
	D03 float64 `frugal:"103,default,double"`
	D04 float64 `frugal:"104,default,double"`
	D05 float64 `frugal:"105,default,double"`
	D06 float64 `frugal:"106,default,double"`
	D07 float64 `frugal:"107,default,double"`
	D08 float64 `frugal:"108,default,double"`
	D09 float64 `frugal:"109,default,double"`
	D10 float64 `frugal:"110,default,double"`

	B01 bool `frugal:"111,default,bool"`
	B02 bool `frugal:"112,default,bool"`
	B03 bool `frugal:"113,default,bool"`
	B04 bool `frugal:"114,default,bool"`
	B05 bool `frugal:"115,default,bool"`
	B06 bool `frugal:"116,default,bool"`
	B07 bool `frugal:"117,default,bool"`
	B08 bool `frugal:"118,default,bool"`
	B09 bool `frugal:"119,default,bool"`
	B10 bool `frugal:"120,default,bool"`

	L01 []int64           `frugal:"121,optional,list<i64>"`
	L02 []string          `frugal:"122,optional,list<string>"`
	M01 map[string]string `frugal:"123,optional,map<string:string>"`
	M02 map[int64]int64   `frugal:"124,optional,map<i64:i64>"`
	P01 *ArchMapVal       `frugal:"125,optional,ArchMapVal"`
	P02 *ArchMapVal       `frugal:"126,optional,ArchMapVal"`
	P03 *ArchMapVal       `frugal:"127,optional,ArchMapVal"`
	P04 *ArchMapVal       `frugal:"128,optional,ArchMapVal"`
	P05 *ArchMapVal       `frugal:"129,optional,ArchMapVal"`
	P06 *ArchMapVal       `frugal:"130,optional,ArchMapVal"`

	Base       *ArchRPCBase `frugal:"255,optional,ArchRPCBase"`
	SparseHigh int64        `frugal:"10001,optional,i64"`
	SparseStr  string       `frugal:"10002,optional,string"`
	SparseFlag bool         `frugal:"10003,optional,bool"`
	SparseVal  float64      `frugal:"10004,optional,double"`
	SparseTail *string      `frugal:"10005,optional,string"`
}

func makeArchUltraWideSparse() *ArchUltraWideSparse {
	v := &ArchUltraWideSparse{
		S01: "s01", S02: "s02", S03: "s03", S04: "s04", S05: "s05",
		S06: "s06", S07: "s07", S08: "s08", S09: "s09", S10: "s10",
		S11: "s11", S12: "s12", S13: "s13", S14: "s14", S15: "s15",
		S16: "s16", S17: "s17", S18: "s18", S19: "s19", S20: "s20",
		O01: archStrPtr("opt1"), O03: archStrPtr("opt3"), O05: archStrPtr("opt5"),
		O06: archI64Ptr(600), O08: archI64Ptr(800), O09: archI32Ptr(900),
		D01: 1.1, D02: 2.2, D03: 3.3, D04: 4.4, D05: 5.5,
		D06: 6.6, D07: 7.7, D08: 8.8, D09: 9.9, D10: 10.1,
		B01: true, B03: true, B05: true, B07: true, B09: true,
		L01:        []int64{1, 2, 3, 4, 5},
		L02:        []string{"x", "y", "z"},
		M01:        map[string]string{"k1": "v1", "k2": "v2"},
		M02:        map[int64]int64{1: 10, 2: 20},
		P01:        &ArchMapVal{ID: 1, Name: "p1", Score: 1.0},
		P03:        &ArchMapVal{ID: 3, Name: "p3", Score: 3.0},
		P06:        &ArchMapVal{ID: 6, Name: "p6", Score: 6.0},
		Base:       &ArchRPCBase{LogID: "wide-log", Caller: "wide.svc"},
		SparseHigh: 987654321,
		SparseStr:  "high-id-10002",
		SparseFlag: true,
		SparseVal:  42.42,
		SparseTail: archStrPtr("tail-10005"),
	}
	rv := reflect.ValueOf(v).Elem()
	for i := 0; i < 70; i++ {
		rv.Field(i).SetInt(int64(i + 1000))
	}
	return v
}

// --- Archetype 9: NestedContainersAndSets (list<list<T>>, list<map<str,str>>, set<i64/string/enum>) ---

type ArchNestedContainersAndSets struct {
	MatI64  [][]int64           `frugal:"1,optional,list<list<i64>>"`
	MatStr  [][]string          `frugal:"2,optional,list<list<string>>"`
	MatPtr  [][]*ArchMapVal     `frugal:"3,optional,list<list<ArchMapVal>>"`
	ListMap []map[string]string `frugal:"4,optional,list<map<string:string>>"`
	SetI64  []int64             `frugal:"5,optional,set<i64>"`
	SetStr  []string            `frugal:"6,optional,set<string>"`
	SetEnum []ArchEnum          `frugal:"7,optional,set<ArchEnum>"`
}

func makeArchNestedContainersAndSets() *ArchNestedContainersAndSets {
	return &ArchNestedContainersAndSets{
		MatI64: [][]int64{
			{1, 2, 3, 4},
			{10, 20, 30},
			{-5, 0, 5},
		},
		MatStr: [][]string{
			{"a", "bb", "ccc"},
			{"hello", "world"},
		},
		MatPtr: [][]*ArchMapVal{
			{{ID: 1, Name: "m1", Score: 1.0}, {ID: 2, Name: "m2", Score: 2.0}},
			{{ID: 3, Name: "m3", Score: 3.0}},
		},
		ListMap: []map[string]string{
			{"k1": "v1", "k2": "v2"},
			{"k3": "v3"},
		},
		SetI64:  []int64{10, 20, 30, 40, 50, 60},
		SetStr:  []string{"alpha", "beta", "gamma", "delta"},
		SetEnum: []ArchEnum{ArchEnumZero, ArchEnumOne, ArchEnumTwo, ArchEnumThree},
	}
}

// --- Archetype 10: EmptyAndEdge (0-field struct, binary payload, union-like single active field) ---

type ArchEmptyStruct struct{}

type ArchBinaryPayload struct {
	ID     int64   `frugal:"1,default,i64"`
	Raw    []byte  `frugal:"2,default,binary"`
	OptRaw *[]byte `frugal:"3,optional,binary"`
}

type ArchUnionLike struct {
	AsI64    *int64            `frugal:"1,optional,i64"`
	AsStr    *string           `frugal:"2,optional,string"`
	AsBin    *[]byte           `frugal:"3,optional,binary"`
	AsSub    *ArchMapVal       `frugal:"4,optional,ArchMapVal"`
	AsList   []string          `frugal:"5,optional,list<string>"`
	AsMap    map[string]string `frugal:"6,optional,map<string:string>"`
	AsDouble *float64          `frugal:"7,optional,double"`
	AsBool   *bool             `frugal:"8,optional,bool"`
}

func makeArchBinaryPayload() *ArchBinaryPayload {
	raw := []byte(strings.Repeat("0123456789abcdef", 256)) // 4 KiB
	opt := []byte("optional-binary-chunk-payload")
	return &ArchBinaryPayload{ID: 777, Raw: raw, OptRaw: archBinPtr(opt)}
}

func makeArchUnionLike() *ArchUnionLike {
	return &ArchUnionLike{
		AsSub: &ArchMapVal{ID: 42, Name: "active-branch", Score: 9.5},
	}
}

type archetypeCase struct {
	name string
	val  interface{}
	newV func() interface{}
}

func allArchetypeCases() []archetypeCase {
	return []archetypeCase{
		{"SmallRPCEnvelope", makeArchSmallRPCEnvelope(), func() interface{} { return new(ArchSmallRPCEnvelope) }},
		{"StringHeavyOptional_Dense", makeArchStringHeavyOptional(false), func() interface{} { return new(ArchStringHeavyOptional) }},
		{"StringHeavyOptional_Sparse", makeArchStringHeavyOptional(true), func() interface{} { return new(ArchStringHeavyOptional) }},
		{"DeepStructTree", makeArchDeepStructTree(), func() interface{} { return new(ArchDeepStructTree) }},
		{"ListOfPtrStructs_8", makeArchListOfPtrStructs(8), func() interface{} { return new(ArchListOfPtrStructs) }},
		{"ListOfPtrStructs_64", makeArchListOfPtrStructs(64), func() interface{} { return new(ArchListOfPtrStructs) }},
		{"PrimAndStringSlices_32", makeArchPrimAndStringSlices(32), func() interface{} { return new(ArchPrimAndStringSlices) }},
		{"PrimAndStringSlices_256", makeArchPrimAndStringSlices(256), func() interface{} { return new(ArchPrimAndStringSlices) }},
		{"ProdMapMatrix", makeArchProdMapMatrix(), func() interface{} { return new(ArchProdMapMatrix) }},
		{"ScalarAndRequiredDense", makeArchScalarAndRequiredDense(), func() interface{} { return new(ArchScalarAndRequiredDense) }},
		{"UltraWideSparse_136F", makeArchUltraWideSparse(), func() interface{} { return new(ArchUltraWideSparse) }},
		{"NestedContainersAndSets", makeArchNestedContainersAndSets(), func() interface{} { return new(ArchNestedContainersAndSets) }},
		{"EmptyStruct", &ArchEmptyStruct{}, func() interface{} { return new(ArchEmptyStruct) }},
		{"BinaryPayload_4KB", makeArchBinaryPayload(), func() interface{} { return new(ArchBinaryPayload) }},
		{"UnionLike", makeArchUnionLike(), func() interface{} { return new(ArchUnionLike) }},
	}
}

// --- Correctness Verification Tests ---

func TestArchetypes_EncodeDecodeParity(t *testing.T) {
	dec := frugal.NewReusableDecoder()
	for _, tc := range allArchetypeCases() {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			sz := frugal.EncodedSize(tc.val)
			encBuf := make([]byte, sz)
			n, err := frugal.EncodeObject(encBuf, nil, tc.val)
			require.NoError(t, err)
			require.Equal(t, sz, n)

			// AppendObject parity (note: Go map iteration order is randomized, so verify
			// exact byte length plus round-trip DeepEqual rather than raw byte equality).
			appBuf, err := frugal.AppendObject(nil, tc.val)
			require.NoError(t, err)
			require.Equal(t, sz, len(appBuf))
			gotFromApp := tc.newV()
			dnApp, err := frugal.DecodeObject(appBuf, gotFromApp)
			require.NoError(t, err)
			require.Equal(t, len(appBuf), dnApp)
			require.True(t, reflect.DeepEqual(tc.val, gotFromApp), "AppendObject->DecodeObject mismatch")

			// Stateless DecodeObject parity
			got := tc.newV()
			dn, err := frugal.DecodeObject(encBuf, got)
			require.NoError(t, err)
			require.Equal(t, len(encBuf), dn)
			require.True(t, reflect.DeepEqual(tc.val, got), "DecodeObject mismatch")

			// Reflect backend cross-parity (JIT wire -> Reflect decode, Reflect wire -> JIT decode)
			refSz := freflect.EncodedSize(tc.val)
			require.Equal(t, sz, refSz)
			refBuf := make([]byte, refSz)
			rn, err := freflect.Append(refBuf[:0], tc.val)
			require.NoError(t, err)
			require.Equal(t, sz, len(rn))

			gotFromRef := tc.newV()
			dn2, err := frugal.DecodeObject(rn, gotFromRef)
			require.NoError(t, err)
			require.Equal(t, len(rn), dn2)
			require.True(t, reflect.DeepEqual(tc.val, gotFromRef), "Reflect->JIT decode mismatch")

			gotByRef := tc.newV()
			dn3, err := freflect.Decode(encBuf, gotByRef)
			require.NoError(t, err)
			require.Equal(t, len(encBuf), dn3)
			require.True(t, reflect.DeepEqual(tc.val, gotByRef), "JIT->Reflect decode mismatch")

			// ReusableDecoder parity: fresh -> same -> dirty -> same
			reuseDst := tc.newV()
			for pass := 0; pass < 3; pass++ {
				rn2, err := dec.DecodeObject(encBuf, reuseDst)
				require.NoError(t, err)
				require.Equal(t, len(encBuf), rn2)
				require.True(t, reflect.DeepEqual(tc.val, reuseDst), "ReusableDecoder pass %d mismatch", pass)
			}
		})
	}
}

// splitThriftTopFields splits a valid Thrift Binary struct frame into raw per-field byte slices.
func splitThriftTopFields(t *testing.T, wire []byte) [][]byte {
	t.Helper()
	var fields [][]byte
	pos := 0
	for pos < len(wire) {
		ft := wire[pos]
		if ft == 0 {
			require.Equal(t, len(wire)-1, pos)
			return fields
		}
		start := pos
		require.LessOrEqual(t, pos+3, len(wire))
		pos += 3
		pos = skipThriftVal(t, wire, pos, ft)
		fields = append(fields, append([]byte(nil), wire[start:pos]...))
	}
	t.Fatalf("missing T_STOP in wire")
	return nil
}

func skipThriftVal(t *testing.T, b []byte, pos int, ft byte) int {
	t.Helper()
	switch ft {
	case 2, 3: // bool, byte
		return pos + 1
	case 6: // i16
		return pos + 2
	case 8: // i32
		return pos + 4
	case 4, 10: // double, i64
		return pos + 8
	case 11: // string/binary
		n := int(binary.BigEndian.Uint32(b[pos : pos+4]))
		return pos + 4 + n
	case 12: // struct
		for b[pos] != 0 {
			subFT := b[pos]
			pos += 3
			pos = skipThriftVal(t, b, pos, subFT)
		}
		return pos + 1
	case 13: // map
		kt, vt := b[pos], b[pos+1]
		cnt := int(binary.BigEndian.Uint32(b[pos+2 : pos+6]))
		pos += 6
		for i := 0; i < cnt; i++ {
			pos = skipThriftVal(t, b, pos, kt)
			pos = skipThriftVal(t, b, pos, vt)
		}
		return pos
	case 14, 15: // set, list
		et := b[pos]
		cnt := int(binary.BigEndian.Uint32(b[pos+1 : pos+5]))
		pos += 5
		for i := 0; i < cnt; i++ {
			pos = skipThriftVal(t, b, pos, et)
		}
		return pos
	default:
		t.Fatalf("unsupported wire type %d at pos %d", ft, pos)
		return pos
	}
}

func encodeUnknownField(id uint16, ft byte, payload []byte) []byte {
	out := make([]byte, 3+len(payload))
	out[0] = ft
	binary.BigEndian.PutUint16(out[1:3], id)
	copy(out[3:], payload)
	return out
}

func TestArchetypes_OutOfOrderAndUnknownFields(t *testing.T) {
	unkI64 := encodeUnknownField(20001, 10, []byte{0, 0, 0, 0, 0, 0, 0, 7})
	unkStr := encodeUnknownField(20002, 11, []byte{0, 0, 0, 3, 'x', 'y', 'z'})
	unkStruct := encodeUnknownField(20003, 12, []byte{8, 0, 1, 0, 0, 0, 9, 0})

	targets := []archetypeCase{
		{"SmallRPCEnvelope", makeArchSmallRPCEnvelope(), func() interface{} { return new(ArchSmallRPCEnvelope) }},
		{"StringHeavyOptional_Dense", makeArchStringHeavyOptional(false), func() interface{} { return new(ArchStringHeavyOptional) }},
		{"StringHeavyOptional_Sparse", makeArchStringHeavyOptional(true), func() interface{} { return new(ArchStringHeavyOptional) }},
		{"ScalarAndRequiredDense", makeArchScalarAndRequiredDense(), func() interface{} { return new(ArchScalarAndRequiredDense) }},
		{"UltraWideSparse_136F", makeArchUltraWideSparse(), func() interface{} { return new(ArchUltraWideSparse) }},
		{"ProdMapMatrix", makeArchProdMapMatrix(), func() interface{} { return new(ArchProdMapMatrix) }},
	}

	for _, tc := range targets {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			wire, err := frugal.AppendObject(nil, tc.val)
			require.NoError(t, err)
			fields := splitThriftTopFields(t, wire)

			// Reverse order + inject unknown fields before, middle, and after.
			var mutated bytes.Buffer
			mutated.Write(unkI64)
			mid := len(fields) / 2
			for i := len(fields) - 1; i >= 0; i-- {
				mutated.Write(fields[i])
				if i == mid {
					mutated.Write(unkStr)
				}
			}
			mutated.Write(unkStruct)
			mutated.WriteByte(0) // T_STOP

			got := tc.newV()
			n, err := frugal.DecodeObject(mutated.Bytes(), got)
			require.NoError(t, err)
			require.Equal(t, mutated.Len(), n)
			require.True(t, reflect.DeepEqual(tc.val, got), "out-of-order + unknown fields mismatch")
		})
	}
}

func TestArchetypes_TruncatedAtEveryOffset(t *testing.T) {
	targets := []archetypeCase{
		{"SmallRPCEnvelope", makeArchSmallRPCEnvelope(), func() interface{} { return new(ArchSmallRPCEnvelope) }},
		{"StringHeavyOptional_Dense", makeArchStringHeavyOptional(false), func() interface{} { return new(ArchStringHeavyOptional) }},
		{"DeepStructTree", makeArchDeepStructTree(), func() interface{} { return new(ArchDeepStructTree) }},
		{"ScalarAndRequiredDense", makeArchScalarAndRequiredDense(), func() interface{} { return new(ArchScalarAndRequiredDense) }},
		{"ProdMapMatrix", makeArchProdMapMatrix(), func() interface{} { return new(ArchProdMapMatrix) }},
		{"NestedContainersAndSets", makeArchNestedContainersAndSets(), func() interface{} { return new(ArchNestedContainersAndSets) }},
	}

	for _, tc := range targets {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			wire, err := frugal.AppendObject(nil, tc.val)
			require.NoError(t, err)
			for cut := 0; cut < len(wire); cut++ {
				dst := tc.newV()
				_, err := frugal.DecodeObject(wire[:cut], dst)
				require.Error(t, err, "expected error for truncation at %d/%d", cut, len(wire))
			}
		})
	}
}

func TestArchetypes_RequiredFieldsAndSetUniqueness(t *testing.T) {
	// 1. Missing required field in <= 64 required bitmap (ArchScalarAndRequiredDense).
	_, err := frugal.DecodeObject([]byte{0}, new(ArchScalarAndRequiredDense))
	require.Error(t, err, "expected missing required error on ArchScalarAndRequiredDense")

	// 2. Missing required field in > 64 required multi-word bitmap (ArchUltraWideSparse: 70 required).
	wire, err := frugal.AppendObject(nil, makeArchUltraWideSparse())
	require.NoError(t, err)
	fields := splitThriftTopFields(t, wire)
	// Drop field #68 (index 67) to verify high-word (>64) required bit detection.
	var missingHigh bytes.Buffer
	for i, f := range fields {
		if i == 67 {
			continue
		}
		missingHigh.Write(f)
	}
	missingHigh.WriteByte(0)
	_, err = frugal.DecodeObject(missingHigh.Bytes(), new(ArchUltraWideSparse))
	require.Error(t, err, "expected missing required error on high-word bit 68 of ArchUltraWideSparse")

	// 3. Duplicate element in set<i64> / set<string> must fail EncodeObject under JIT.
	// (The reflect fallback used under -race / FRUGAL_NO_JIT does not enforce set uniqueness.)
	jitActive := os.Getenv("FRUGAL_NO_JIT") == ""
	if jitActive {
		if bi, ok := debug.ReadBuildInfo(); ok {
			for _, s := range bi.Settings {
				if s.Key == "-race" && s.Value == "true" {
					jitActive = false
					break
				}
			}
		}
	}
	if jitActive {
		dupSet := &ArchNestedContainersAndSets{
			SetI64: []int64{1, 2, 1},
		}
		buf := make([]byte, frugal.EncodedSize(dupSet))
		_, err = frugal.EncodeObject(buf, nil, dupSet)
		require.Error(t, err, "expected duplicate set<i64> error")

		dupStrSet := &ArchNestedContainersAndSets{
			SetStr: []string{"dup", "ok", "dup"},
		}
		buf2 := make([]byte, frugal.EncodedSize(dupStrSet))
		_, err = frugal.EncodeObject(buf2, nil, dupStrSet)
		require.Error(t, err, "expected duplicate set<string> error")
	}
}
