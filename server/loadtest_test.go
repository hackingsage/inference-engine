package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"inference-engine/server/loadgen"
)

// slowFakeEngine is fakeEngine with a delay per token, so requests overlap and the queue fills.
func slowFakeEngine(t *testing.T, tokens []string, perToken time.Duration) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				defer conn.Close()
				bufio.NewReader(conn).ReadString('\n')
				for _, tok := range tokens {
					time.Sleep(perToken)
					b, _ := json.Marshal(map[string]string{"token": tok})
					if _, err := fmt.Fprintf(conn, "%s\n", b); err != nil {
						return
					}
				}
				fmt.Fprintf(conn, `{"done":true,"finish_reason":"length","prompt_tokens":5,"completion_tokens":%d}`+"\n", len(tokens))
			}()
		}
	}()
	return ln.Addr().String()
}

// gateway runs the real handlers over real HTTP in front of a slow fake engine.
func gateway(t *testing.T, maxQueue int) (*Server, string) {
	tokens := strings.Fields("one two three four five six seven eight") // 8 tokens
	s := &Server{
		engine:   &EngineClient{Addr: slowFakeEngine(t, tokens, 2*time.Millisecond)},
		gate:     NewGate(1, maxQueue),
		tmpl:     templates["chatml"],
		model:    "test",
		maxToken: 64,
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return s, ts.URL
}

func runLoad(t *testing.T, url string, cfg loadgen.Config) loadgen.Report {
	t.Helper()
	cfg.URL, cfg.MaxTokens, cfg.Prompts, cfg.Timeout = url+"/v1/chat/completions", 16, []string{"hi"}, 30*time.Second
	results, wall, err := loadgen.Run(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range results {
		if r.Status == "ok" && (r.Tokens < 1 || len(r.ITLms) != r.Tokens-1 || r.TTFTms <= 0 || r.TotalMs < r.TTFTms) {
			t.Errorf("inconsistent result %+v", r)
		}
	}
	rep := loadgen.Summarize(cfg, results, wall)
	var b strings.Builder
	rep.Print(&b)
	t.Logf("FAKE engine (8 tokens, 2 ms each), concurrency %d:\n%s", cfg.Concurrency, b.String())
	return rep
}

func TestLoadUnderQueueLimit(t *testing.T) {
	// 3 clients, at most 1 running + 2 waiting: the queue (limit 4) never overflows.
	_, url := gateway(t, 4)
	rep := runLoad(t, url, loadgen.Config{Concurrency: 3, Requests: 12})
	if rep.OK != 12 || rep.Rejected429+rep.Errors+rep.Timeouts != 0 {
		t.Fatalf("want 12 ok, got %+v", rep)
	}
	if rep.E2E.P50 < 16 { // 8 tokens x 2 ms each is the floor
		t.Fatalf("latencies too small to be real: %+v", rep.E2E)
	}
}

func TestLoadOverQueueLimitGets429(t *testing.T) {
	s, url := gateway(t, 2)
	rep := runLoad(t, url, loadgen.Config{Concurrency: 16, Requests: 48})
	if rep.Rejected429 == 0 || rep.OK == 0 {
		t.Fatalf("want a mix of ok and 429, got %+v", rep)
	}
	if rep.OK+rep.Rejected429 != 48 || rep.Errors+rep.Timeouts != 0 {
		t.Fatalf("every request must be ok or 429: %+v", rep)
	}

	// The gateway's own metrics must agree with what the client saw. A handler can still be in
	// its deferred bookkeeping after the client read [DONE], so give it a moment to settle.
	want := map[string]int{
		"ie_rejected_total":                    rep.Rejected429,
		"ie_time_to_first_token_seconds_count": rep.OK,
		"ie_request_duration_seconds_count":    rep.OK,
		"ie_queue_wait_seconds_count":          48,
	}
	var mismatch string
	for range 100 {
		rec := httptest.NewRecorder()
		s.handleMetrics(rec, httptest.NewRequest("GET", "/metrics", nil))
		if mismatch = metricsMismatch(rec.Body.String(), want); mismatch == "" {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal(mismatch)
}

func metricsMismatch(body string, want map[string]int) string {
	for name, w := range want {
		m := regexp.MustCompile(`(?m)^` + name + ` (\d+)$`).FindStringSubmatch(body)
		if m == nil {
			return name + " missing from /metrics:\n" + body
		}
		if got, _ := strconv.Atoi(m[1]); got != w {
			return fmt.Sprintf("%s = %d, want %d", name, got, w)
		}
	}
	return ""
}

func TestOpenLoopRate(t *testing.T) {
	// 10 requests at 200/s are due over 45 ms; the gateway serves them one at a time (~16 ms each),
	// so later ones queue. Open loop must still send all of them on schedule.
	_, url := gateway(t, 16)
	rep := runLoad(t, url, loadgen.Config{Concurrency: 16, Requests: 10, Rate: 200})
	if rep.OK != 10 {
		t.Fatalf("want 10 ok, got %+v", rep)
	}
}

func TestHistogramExposition(t *testing.T) {
	var h histogram
	for _, d := range []time.Duration{5 * time.Millisecond, 10 * time.Millisecond, 200 * time.Millisecond, 10 * time.Minute} {
		h.Observe(d)
	}
	var b strings.Builder
	h.write(&b, "x_seconds", "Help text.")
	out := b.String()
	for _, want := range []string{
		"# HELP x_seconds Help text.\n# TYPE x_seconds histogram\n",
		"x_seconds_bucket{le=\"0.01\"} 2\n", // le is inclusive: 10 ms lands in the 0.01 bucket
		"x_seconds_bucket{le=\"0.025\"} 2\n",
		"x_seconds_bucket{le=\"0.25\"} 3\n",
		"x_seconds_bucket{le=\"300\"} 3\n",
		"x_seconds_bucket{le=\"+Inf\"} 4\n", // 10 min only fits in +Inf
		"x_seconds_sum 600.215\n",
		"x_seconds_count 4\n",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	// Buckets must be cumulative (never decrease) and end at _count.
	prev := -1
	for _, m := range regexp.MustCompile(`_bucket\{le="[^"]+"\} (\d+)`).FindAllStringSubmatch(out, -1) {
		n, _ := strconv.Atoi(m[1])
		if n < prev {
			t.Fatalf("bucket counts decrease:\n%s", out)
		}
		prev = n
	}
}
