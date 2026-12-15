//go:build (arm64 || amd64) && go1.24

package codec

import (
	"strconv"
	"testing"
	"unsafe"
)

func TestSwissMapFastReady(t *testing.T) {
	if !swissMapFastReady {
		t.Fatalf("expected swissMapFastReady == true on arm64/amd64 Go 1.24+")
	}

	// Verify multi-directory map with table splits + deletions (dirLen > 1).
	m := make(map[string]string, 4096)
	for i := 0; i < 4096; i++ {
		m["k_"+strconv.Itoa(i)] = "v_" + strconv.Itoa(i)
	}
	for i := 0; i < 4096; i += 3 {
		delete(m, "k_"+strconv.Itoa(i))
	}
	if !swissVerifyMap(m) {
		t.Fatalf("swissVerifyMap failed on 4096-entry multi-directory map with deletions")
	}

	// Verify raw dirLen > 1 so we know directory deduplication was exercised.
	raw := *(*unsafe.Pointer)(unsafe.Pointer(&m))
	hdr := (*swissMap)(raw)
	if hdr.dirLen <= 1 {
		t.Fatalf("expected dirLen > 1 for 4096-entry map, got %d", hdr.dirLen)
	}
}
