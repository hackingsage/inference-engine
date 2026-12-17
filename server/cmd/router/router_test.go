package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// fakeReplica answers chat requests with its own name and /healthz with 200 unless marked down.
type fakeReplica struct {
	srv  *httptest.Server
	down atomic.Bool
	hits atomic.Int64
}

func newReplicas(t *testing.T, n int) (*Router, []*fakeReplica) {
	rt := NewRouter(2, 8)
	var reps []*fakeReplica
	var urls []string
	for i := range n {
		f := &fakeReplica{}
		name := fmt.Sprint("replica-", i)
		f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/healthz" {
				if f.down.Load() {
					w.WriteHeader(http.StatusServiceUnavailable)
				}
				return
			}
			f.hits.Add(1)
			body, _ := io.ReadAll(r.Body) // the router must forward the body it read for hashing
			fmt.Fprintf(w, "%s %d", name, len(body))
		}))
		t.Cleanup(f.srv.Close)
		reps = append(reps, f)
		urls = append(urls, f.srv.URL)
	}
	if err := rt.SetBackends(urls); err != nil {
		t.Fatal(err)
	}
	rt.CheckHealth(context.Background())
	return rt, reps
}

func chat(user string, turns int) string {
	var msgs []string
	msgs = append(msgs, `{"role":"system","content":"You are helpful."}`)
	for i := range turns {
		msgs = append(msgs, fmt.Sprintf(`{"role":"user","content":"%s question %d"}`, user, i))
	}
	return `{"user":"` + user + `","messages":[` + strings.Join(msgs, ",") + `]}`
}

func send(rt *Router, body string) (replica, reason string, code int) {
	rec := httptest.NewRecorder()
	rt.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
	var n int
	fmt.Sscanf(rec.Body.String(), "%s %d", &replica, &n)
	if code = rec.Code; code == 200 && n != len(body) {
		panic(fmt.Sprintf("replica saw %d body bytes, sent %d", n, len(body)))
	}
	return replica, rec.Header().Get("X-Route-Reason"), code
}

func TestConversationStaysOnOneReplica(t *testing.T) {
	rt, _ := newReplicas(t, 3)
	used := map[string]bool{}
	for u := range 30 {
		user := fmt.Sprint("user", u)
		first, reason, _ := send(rt, chat(user, 1))
		if reason != "affinity" {
			t.Fatalf("reason %q", reason)
		}
		used[first] = true
		for turns := 2; turns <= 5; turns++ { // the conversation grows; its first 2 messages don't change
			if got, _, _ := send(rt, chat(user, turns)); got != first {
				t.Fatalf("%s turn %d went to %s, first turn to %s", user, turns, got, first)
			}
		}
	}
	if len(used) != 3 {
		t.Fatalf("30 conversations used only %v", used)
	}
}

func TestOnlyTheFailedReplicasConversationsMove(t *testing.T) {
	rt, reps := newReplicas(t, 3)
	before := map[string]string{}
	for u := range 60 {
		before[fmt.Sprint(u)], _, _ = send(rt, chat(fmt.Sprint("user", u), 1))
	}
	reps[1].down.Store(true)
	rt.CheckHealth(context.Background())
	moved := 0
	for u := range 60 {
		got, _, _ := send(rt, chat(fmt.Sprint("user", u), 1))
		if got == "replica-1" {
			t.Fatal("routed to a down replica")
		}
		if got != before[fmt.Sprint(u)] {
			if before[fmt.Sprint(u)] != "replica-1" {
				t.Fatalf("user%d moved from healthy %s to %s", u, before[fmt.Sprint(u)], got)
			}
			moved++
		}
	}
	if moved == 0 {
		t.Fatal("replica-1 had no conversations; the test proves nothing")
	}
}

func TestBusyReplicaSpillsToLeastLoaded(t *testing.T) {
	rt, _ := newReplicas(t, 2)
	body := chat("alice", 1)
	home, _, _ := send(rt, body)
	busy, _ := rt.pick(routingKey([]byte(body), "", 2)) // alice's replica
	// Pretend it has 8 requests in flight.
	busy.inflight.Store(8)
	got, reason, _ := send(rt, body)
	if reason != "spill" || got == home {
		t.Fatalf("got %s (%s), want the other replica via spill", got, reason)
	}
	busy.inflight.Store(0)
	if got, reason, _ := send(rt, body); got != home || reason != "affinity" {
		t.Fatalf("after the load dropped: %s (%s)", got, reason)
	}
}

func TestNoKeyAndNoHealthyReplica(t *testing.T) {
	rt, reps := newReplicas(t, 2)
	if _, reason, _ := send(rt, `not json`); reason != "least_loaded" {
		t.Fatalf("reason %q", reason)
	}
	for _, r := range reps {
		r.down.Store(true)
	}
	rt.CheckHealth(context.Background())
	if _, _, code := send(rt, chat("bob", 1)); code != 503 {
		t.Fatalf("status %d, want 503", code)
	}
	rec := httptest.NewRecorder()
	rt.ServeHTTP(rec, httptest.NewRequest("GET", "/metrics", nil))
	if !strings.Contains(rec.Body.String(), "router_no_backend_total 1") {
		t.Fatalf("metrics:\n%s", rec.Body)
	}
}

func TestDeadReplicaIsMarkedDownOnProxyError(t *testing.T) {
	rt, reps := newReplicas(t, 1)
	reps[0].srv.Close()
	if _, _, code := send(rt, chat("carol", 1)); code != 502 {
		t.Fatalf("status %d, want 502", code)
	}
	if _, _, code := send(rt, chat("carol", 1)); code != 503 {
		t.Fatalf("second request: %d, want 503 (replica marked down)", code)
	}
}

// Keys must spread evenly even when replica URLs differ only in one character.
func TestRendezvousSpreadsEvenly(t *testing.T) {
	rt := NewRouter(2, 8)
	rt.SetBackends([]string{"http://127.0.0.1:60449", "http://127.0.0.1:60450", "http://127.0.0.1:60451"})
	for _, b := range rt.list() {
		b.healthy.Store(true)
	}
	count := map[string]int{}
	for i := range 3000 {
		b, _ := rt.pick(routingKey([]byte(chat(fmt.Sprint("user", i), 1)), "", 2))
		count[b.url]++
	}
	for u, n := range count {
		if n < 800 || n > 1200 { // expected 1000 each; this band is > 10 standard deviations wide
			t.Errorf("%s got %d of 3000 keys: %v", u, n, count)
		}
	}
}
