package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestParseTraceparent(t *testing.T) {
	trace, span, ok := parseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	if !ok || trace != "4bf92f3577b34da6a3ce929d0e0e4736" || span != "00f067aa0ba902b7" {
		t.Fatalf("valid header: %q %q %v", trace, span, ok)
	}
	for _, bad := range []string{
		"",
		"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",    // no flags
		"00-00000000000000000000000000000000-00f067aa0ba902b7-01", // zero trace id
		"00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01", // zero span id
		"ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", // forbidden version
		"00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01", // uppercase
	} {
		if _, _, ok := parseTraceparent(bad); ok {
			t.Errorf("accepted %q", bad)
		}
	}
}

// capturingEngine is a fake engine that records each request line and streams two tokens.
func capturingEngine(t *testing.T) (string, chan EngineRequest) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	got := make(chan EngineRequest, 4)
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			line, _ := bufio.NewReader(conn).ReadBytes('\n')
			var req EngineRequest
			json.Unmarshal(line, &req)
			got <- req
			io.WriteString(conn, "{\"token\":\"a\"}\n{\"token\":\"b\"}\n{\"done\":true,\"finish_reason\":\"stop\",\"prompt_tokens\":5,\"completion_tokens\":2}\n")
			conn.Close()
		}
	}()
	return ln.Addr().String(), got
}

// End to end inside one process: caller traceparent -> gateway spans -> engine request field ->
// OTLP JSON at a fake collector.
func TestTraceContextFlowsToEngineAndCollector(t *testing.T) {
	var mu sync.Mutex
	var spans []map[string]any
	collector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/traces" || r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("collector got %s %s", r.URL.Path, r.Header.Get("Content-Type"))
		}
		var body struct {
			ResourceSpans []struct {
				ScopeSpans []struct{ Spans []map[string]any }
			}
		}
		json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		spans = append(spans, body.ResourceSpans[0].ScopeSpans[0].Spans...)
		mu.Unlock()
	}))
	defer collector.Close()
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.URL)
	startExporter("gateway")
	t.Cleanup(func() { exporter.Store(nil) })

	addr, engineGot := capturingEngine(t)
	s := &Server{engine: &EngineClient{Addr: addr}, gate: NewGate(1, 4), tmpl: templates["chatml"], model: "test", maxToken: 64}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	h := withTelemetry(mux)

	const caller = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("traceparent", caller)
	req.Header.Set("X-Request-Id", "req-123")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if !strings.HasSuffix(rec.Body.String(), "data: [DONE]\n\n") {
		t.Fatalf("streaming broke behind the middleware:\n%s", rec.Body)
	}
	if rec.Header().Get("X-Request-Id") != "req-123" {
		t.Errorf("request id not echoed: %q", rec.Header().Get("X-Request-Id"))
	}
	ereq := <-engineGot
	trace, engineParent, ok := parseTraceparent(ereq.Traceparent)
	if !ok || trace != "4bf92f3577b34da6a3ce929d0e0e4736" {
		t.Fatalf("engine got traceparent %q", ereq.Traceparent)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	shutdownExporter(ctx) // flushes the batch
	mu.Lock()
	defer mu.Unlock()
	byName := map[string]map[string]any{}
	for _, sp := range spans {
		if sp["traceId"] != trace {
			t.Errorf("span %v in another trace", sp["name"])
		}
		byName[sp["name"].(string)] = sp
	}
	root := byName["HTTP POST /v1/chat/completions"]
	gen := byName["engine.generate"]
	if root == nil || gen == nil || byName["gateway.queue_wait"] == nil || byName["engine.stream"] == nil {
		t.Fatalf("missing spans, got %v", byName)
	}
	if root["parentSpanId"] != "00f067aa0ba902b7" || root["kind"] != float64(2) {
		t.Errorf("root span: parent %v kind %v", root["parentSpanId"], root["kind"])
	}
	if gen["spanId"] != engineParent || gen["parentSpanId"] != root["spanId"] {
		t.Errorf("engine.generate %v should be the engine's parent %v and the root's child", gen["spanId"], engineParent)
	}
	if byName["engine.stream"]["parentSpanId"] != gen["spanId"] {
		t.Errorf("engine.stream is not a child of engine.generate")
	}
}

func TestStatusMetricsCountResponses(t *testing.T) {
	// The counters are process-global, so compare before/after instead of an absolute value
	// (an absolute check fails under `go test -count=2`).
	teapots := func() int {
		var b strings.Builder
		writeStatusMetrics(&b)
		var n int
		for _, line := range strings.Split(b.String(), "\n") {
			if v, ok := strings.CutPrefix(line, `ie_http_responses_total{code="418"} `); ok {
				fmt.Sscan(v, &n)
			}
		}
		return n
	}
	before := teapots()
	h := withTelemetry(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusTeapot) }))
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", "/x", nil))
	if after := teapots(); after != before+1 {
		t.Fatalf("418 count went from %d to %d, want +1", before, after)
	}
}
