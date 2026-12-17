package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestTokenBucketRefills(t *testing.T) {
	l := &limiter{rate: 2, burst: 2, buckets: map[string]*tokenBucket{}}
	t0 := time.Unix(1000, 0)
	for i := range 2 {
		if ok, _ := l.allow("a", t0); !ok {
			t.Fatalf("request %d inside the burst was refused", i)
		}
	}
	ok, wait := l.allow("a", t0)
	if ok || wait != 500*time.Millisecond {
		t.Fatalf("third request: ok=%v wait=%v, want refused with 500ms", ok, wait)
	}
	if ok, _ := l.allow("b", t0); !ok {
		t.Fatal("buckets must be per client")
	}
	if ok, _ := l.allow("a", t0.Add(500*time.Millisecond)); !ok {
		t.Fatal("one token should have refilled after 500ms at 2/s")
	}
}

func TestAuthAndRateLimit(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {})
	h := withAuth(ok, []string{"sk-one", "sk-two"}, 1, 1)
	do := func(path, auth string) *httptest.ResponseRecorder {
		req := httptest.NewRequest("POST", path, nil)
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	for _, c := range []struct {
		path, auth string
		want       int
	}{
		{"/v1/chat/completions", "", 401},
		{"/v1/chat/completions", "Bearer sk-wrong", 401},
		{"/v1/chat/completions", "sk-one", 401}, // scheme missing
		{"/healthz", "", 200},                   // probes stay open
		{"/v1/chat/completions", "Bearer sk-one", 200},
		{"/v1/chat/completions", "Bearer sk-one", 429}, // burst of 1 used up
		{"/v1/chat/completions", "Bearer sk-two", 200}, // other key, own bucket
	} {
		rec := do(c.path, c.auth)
		if rec.Code != c.want {
			t.Errorf("%s with %q: %d, want %d", c.path, c.auth, rec.Code, c.want)
		}
		if c.want == 429 && rec.Header().Get("Retry-After") != "1" {
			t.Errorf("429 without Retry-After: %q", rec.Header().Get("Retry-After"))
		}
	}
}

func TestNoKeysNoLimitIsPassThrough(t *testing.T) {
	h := withAuth(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}), splitKeys(" , "), 0, 10)
	for range 50 {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", nil))
		if rec.Code != 200 {
			t.Fatalf("status %d", rec.Code)
		}
	}
}

// The chat UI's static files load without a key (they hold no data); its API calls need one.
func TestAuthLetsStaticUIThroughButNotTheAPI(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(200) })
	h := withAuth(ok, []string{"secret"}, 0, 1)
	for path, want := range map[string]int{"/": 200, "/app.js": 200, "/api/conversations": 401, "/v1/models": 401} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("GET", path, nil))
		if rec.Code != want {
			t.Errorf("GET %s without a key: %d, want %d", path, rec.Code, want)
		}
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", "/", nil)) // only GETs of static files are open
	if rec.Code != 401 {
		t.Errorf("POST / without a key: %d, want 401", rec.Code)
	}
}
