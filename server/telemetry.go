package main

// Observability for the gateway, standard library only:
//
//   - W3C Trace Context: continue the caller's trace from its `traceparent` header (or start one),
//     record spans (request, queue wait, engine call, stream) and pass the context on to the engine.
//   - OTLP/HTTP JSON export of those spans when OTEL_EXPORTER_OTLP_ENDPOINT is set; a no-op otherwise.
//   - Request ids and one access-log line per request; HTTP responses counted by status code.
//
// See the book, "Observability: Traces Through Three Languages".

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

func randHex(n int) string {
	b := make([]byte, n)
	rand.Read(b)
	return hex.EncodeToString(b)
}

// ANCHOR: span
// Span is one timed operation. A trace is the tree of spans that share a trace id.
type Span struct {
	Name                      string
	TraceID, SpanID, ParentID string
	Start, End                time.Time
	Attrs                     map[string]any
	Err                       string
}

type spanKey struct{}

// startSpan begins a child of the span in ctx, or the root of a new trace if there is none.
func startSpan(ctx context.Context, name string) (context.Context, *Span) {
	s := &Span{Name: name, SpanID: randHex(8), Start: time.Now(), Attrs: map[string]any{}}
	if parent, ok := ctx.Value(spanKey{}).(*Span); ok {
		s.TraceID, s.ParentID = parent.TraceID, parent.SpanID
	} else {
		s.TraceID = randHex(16)
	}
	return context.WithValue(ctx, spanKey{}, s), s
}

// Traceparent is the W3C header value naming this span as the parent of whatever we call next.
func (s *Span) Traceparent() string { return "00-" + s.TraceID + "-" + s.SpanID + "-01" }

func (s *Span) Fail(err error) {
	if err != nil {
		s.Err = err.Error()
	}
}

func (s *Span) EndSpan() {
	s.End = time.Now()
	exporter.Load().enqueue(s)
}

// ANCHOR_END: span

// ANCHOR: parse
var traceparentRE = regexp.MustCompile(`^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$`)

// parseTraceparent returns the caller's trace id and span id. Malformed input is ignored (the spec
// says to start a new trace rather than reject the request), as are all-zero ids and version ff.
func parseTraceparent(h string) (traceID, spanID string, ok bool) {
	m := traceparentRE.FindStringSubmatch(strings.TrimSpace(h))
	if m == nil || m[1] == "ff" || strings.Trim(m[2], "0") == "" || strings.Trim(m[3], "0") == "" {
		return "", "", false
	}
	return m[2], m[3], true
}

// ANCHOR_END: parse

// ---------------------------------------------------------------------------------------------
// OTLP/HTTP JSON exporter

type otlpExporter struct {
	url     string
	service string
	spans   chan *Span
	done    chan struct{}
	dropped atomic.Int64
}

// exporter is nil (every enqueue is a no-op) unless OTEL_EXPORTER_OTLP_ENDPOINT is set.
var exporter atomic.Pointer[otlpExporter]

func startExporter(service string) {
	base := strings.TrimRight(os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"), "/")
	if base == "" {
		return
	}
	e := &otlpExporter{url: base + "/v1/traces", service: service, spans: make(chan *Span, 4096), done: make(chan struct{})}
	exporter.Store(e)
	go e.run()
	slog.Info("exporting spans", "url", e.url)
}

// enqueue never blocks the request path: if the exporter falls behind, spans are dropped and counted.
func (e *otlpExporter) enqueue(s *Span) {
	if e == nil {
		return
	}
	defer func() { recover() }() // a span ending after shutdown closed the channel is simply dropped
	select {
	case e.spans <- s:
	default:
		e.dropped.Add(1)
	}
}

func (e *otlpExporter) run() {
	defer close(e.done)
	var batch []*Span
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	flush := func() {
		if len(batch) == 0 {
			return
		}
		if err := postSpans(e.url, e.service, batch); err != nil {
			slog.Warn("otlp export failed", "spans", len(batch), "err", err)
		}
		batch = batch[:0]
	}
	for {
		select {
		case s, ok := <-e.spans:
			if !ok {
				flush()
				return
			}
			if batch = append(batch, s); len(batch) >= 256 {
				flush()
			}
		case <-tick.C:
			flush()
		}
	}
}

// shutdownExporter sends whatever is buffered; called once on graceful shutdown.
func shutdownExporter(ctx context.Context) {
	e := exporter.Swap(nil)
	if e == nil {
		return
	}
	close(e.spans)
	select {
	case <-e.done:
	case <-ctx.Done():
	}
}

// ANCHOR: otlp
// otlpPayload builds the OTLP/JSON body by hand. Ids are hex; times are Unix nanoseconds as strings.
func otlpPayload(service string, spans []*Span) map[string]any {
	out := make([]map[string]any, 0, len(spans))
	for _, s := range spans {
		keys := make([]string, 0, len(s.Attrs))
		for k := range s.Attrs {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		attrs := make([]map[string]any, 0, len(keys))
		for _, k := range keys {
			attrs = append(attrs, map[string]any{"key": k, "value": anyValue(s.Attrs[k])})
		}
		kind := 1 // INTERNAL
		if s.ParentID == "" || strings.HasPrefix(s.Name, "HTTP ") {
			kind = 2 // SERVER: where a request enters this process
		}
		span := map[string]any{
			"traceId": s.TraceID, "spanId": s.SpanID, "parentSpanId": s.ParentID, "name": s.Name, "kind": kind,
			"startTimeUnixNano": strconv.FormatInt(s.Start.UnixNano(), 10),
			"endTimeUnixNano":   strconv.FormatInt(s.End.UnixNano(), 10),
			"attributes":        attrs,
		}
		if s.Err != "" {
			span["status"] = map[string]any{"code": 2, "message": s.Err} // STATUS_CODE_ERROR
		}
		out = append(out, span)
	}
	return map[string]any{"resourceSpans": []any{map[string]any{
		"resource":   map[string]any{"attributes": []any{map[string]any{"key": "service.name", "value": anyValue(service)}}},
		"scopeSpans": []any{map[string]any{"scope": map[string]any{"name": "inference-engine"}, "spans": out}},
	}}}
}

func anyValue(v any) map[string]any {
	switch x := v.(type) {
	case string:
		return map[string]any{"stringValue": x}
	case bool:
		return map[string]any{"boolValue": x}
	case int:
		return map[string]any{"intValue": strconv.Itoa(x)}
	case int64:
		return map[string]any{"intValue": strconv.FormatInt(x, 10)}
	case float64:
		return map[string]any{"doubleValue": x}
	default:
		return map[string]any{"stringValue": fmt.Sprint(x)}
	}
}

// ANCHOR_END: otlp

var otlpClient = &http.Client{Timeout: 5 * time.Second}

func postSpans(url, service string, spans []*Span) error {
	body, err := json.Marshal(otlpPayload(service, spans))
	if err != nil {
		return err
	}
	resp, err := otlpClient.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("collector answered %s", resp.Status)
	}
	return nil
}

// ---------------------------------------------------------------------------------------------
// Middleware: request id, root span, access log, status counts

// statusRecorder remembers the status code. Unwrap lets http.ResponseController reach the real
// writer's Flush, which SSE streaming needs.
type statusRecorder struct {
	http.ResponseWriter
	code int
}

func (r *statusRecorder) WriteHeader(code int) {
	if r.code == 0 {
		r.code = code
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Write(b []byte) (int, error) {
	if r.code == 0 {
		r.code = http.StatusOK
	}
	return r.ResponseWriter.Write(b)
}

func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

var (
	requestIDRE = regexp.MustCompile(`^[A-Za-z0-9._-]{1,64}$`)
	statusMu    sync.Mutex
	statusCount = map[int]int64{}
)

type requestIDKey struct{}

// ANCHOR: middleware
// withTelemetry gives every request an id (the caller's X-Request-Id if it's sane), a root span
// that continues the caller's trace, and one log line at the end. Probes and scrapes are left out:
// a log line every 5 seconds per Prometheus scrape would bury everything else.
func withTelemetry(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" || r.URL.Path == "/healthz" {
			next.ServeHTTP(w, r)
			return
		}
		id := r.Header.Get("X-Request-Id")
		if !requestIDRE.MatchString(id) {
			id = randHex(8)
		}
		ctx := context.WithValue(r.Context(), requestIDKey{}, id)
		if trace, parent, ok := parseTraceparent(r.Header.Get("traceparent")); ok {
			ctx = context.WithValue(ctx, spanKey{}, &Span{TraceID: trace, SpanID: parent}) // remote parent
		}
		ctx, span := startSpan(ctx, "HTTP "+r.Method+" "+r.URL.Path)
		w.Header().Set("X-Request-Id", id)
		w.Header().Set("traceparent", span.Traceparent())

		rec := &statusRecorder{ResponseWriter: w}
		next.ServeHTTP(rec, r.WithContext(ctx))
		if rec.code == 0 {
			rec.code = http.StatusOK
		}
		span.Attrs["http.status_code"] = rec.code
		span.Attrs["request_id"] = id
		if rec.code >= 500 {
			span.Err = http.StatusText(rec.code)
		}
		span.EndSpan()
		statusMu.Lock()
		statusCount[rec.code]++
		statusMu.Unlock()
		slog.Info("http", "request_id", id, "trace_id", span.TraceID, "method", r.Method, "path", r.URL.Path,
			"status", rec.code, "elapsed", span.End.Sub(span.Start))
	})
}

// ANCHOR_END: middleware

// writeStatusMetrics adds per-status-code counts (error and 429 rates) to /metrics.
func writeStatusMetrics(w io.Writer) {
	statusMu.Lock()
	defer statusMu.Unlock()
	codes := make([]int, 0, len(statusCount))
	for c := range statusCount {
		codes = append(codes, c)
	}
	sort.Ints(codes)
	fmt.Fprint(w, "# HELP ie_http_responses_total HTTP responses by status code (probes and scrapes excluded).\n# TYPE ie_http_responses_total counter\n")
	for _, c := range codes {
		fmt.Fprintf(w, "ie_http_responses_total{code=\"%d\"} %d\n", c, statusCount[c])
	}
	if e := exporter.Load(); e != nil {
		fmt.Fprintf(w, "# HELP ie_spans_dropped_total Spans dropped because the exporter fell behind.\n# TYPE ie_spans_dropped_total counter\nie_spans_dropped_total %d\n", e.dropped.Load())
	}
}
