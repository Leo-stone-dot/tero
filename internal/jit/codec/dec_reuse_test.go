package codec_test

import (
	"reflect"
	"testing"

	"github.com/cloudwego/frugal"
)

type reuseGenericLeaf struct {
	ID   int64             `frugal:"1,default,i64"`
	Name string            `frugal:"2,default,string"`
	Tags map[string]string `frugal:"3,default,map<string:string>"`
}

type reuseGenericMapListRoot struct {
	Direct map[int32][]*reuseGenericLeaf            `frugal:"1,default,map<i32:list<reuseGenericLeaf>>"`
	Nested map[string]map[int32][]*reuseGenericLeaf `frugal:"2,default,map<string:map<i32:list<reuseGenericLeaf>>>"`
}

func TestReusableDecoder_GenericMapListPtrStruct(t *testing.T) {
	src := &reuseGenericMapListRoot{
		Direct: map[int32][]*reuseGenericLeaf{
			1: {
				{ID: 10, Name: "a", Tags: map[string]string{"k1": "v1"}},
				{ID: 20, Name: "b", Tags: map[string]string{"k2": "v2"}},
			},
		},
		Nested: map[string]map[int32][]*reuseGenericLeaf{
			"outer": {
				7: {
					{ID: 99, Name: "nested", Tags: map[string]string{"x": "y"}},
				},
			},
		},
	}

	buf, err := frugal.AppendObject(nil, src)
	if err != nil {
		t.Fatalf("AppendObject: %v", err)
	}

	dec := frugal.NewReusableDecoder()
	dst := &reuseGenericMapListRoot{}
	for i := 0; i < 4; i++ {
		if _, err := dec.DecodeObject(buf, dst); err != nil {
			t.Fatalf("DecodeObject iter %d: %v", i, err)
		}
		if !reflect.DeepEqual(src, dst) {
			t.Fatalf("iter %d mismatch:\ngot  %+v\nwant %+v", i, dst, src)
		}
	}
}
