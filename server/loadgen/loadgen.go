// Package loadgen drives load against any OpenAI-compatible /v1/chat/completions endpoint using
// streaming (SSE), and measures what a user feels: time to first token, the gaps between tokens,
// and total latency. The command-line front end is server/cmd/loadgen.
//
// # Closed loop vs. open loop (read this before trusting any number)
//
// A CLOSED-LOOP generator has N workers; each sends a request, waits for the answer, and only then
// sends the next. The server's slowness therefore slows the generator down: when the server
// stalls for 10 s, the workers stop sending for 10 s too. Requests that real users *would* have
// sent during the stall are simply never sent, so they are never measured. Gil Tene named this
// "coordinated omission": the generator coordinates with the server to omit exactly the bad
// samples, and the high percentiles come out far too rosy.
//
// An OPEN-LOOP generator sends requests on a schedule (request i at start + i/rate) whether or
// not earlier ones finished, the way independent users arrive. It measures each request's latency
// from its *scheduled* start, so if the generator itself falls behind (here: because -concurrency
// caps the requests in flight), that lateness counts against the server, as it would for a user.
//
// Use closed loop to ask "how fast can N busy clients go?" (throughput). Use open loop to ask
// "what latency do users see at R requests/s?" (latency under a given arrival rate).
package loadgen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Config describes one load test. Requests and Duration are both limits; 0 means "no limit",
// and at least one must be set.
type Config struct {
	URL         string        // full endpoint, e.g. http://127.0.0.1:8080/v1/chat/completions
	Model       string        // sent as "model"; some servers require it, ours ignores it
	Concurrency int           // closed loop: number of workers; open loop: cap on requests in flight
	Requests    int           // total requests to send (0 = until Duration)
	Duration    time.Duration // stop sending new requests after this long (0 = until Requests)
	Rate        float64       // open-loop arrivals per second; 0 = closed loop
	MaxTokens   int
	Prompts     []string // used round-robin
	Timeout     time.Duration
	Client      *http.Client `json:"-"` // nil = a client sized for Concurrency
}

// Result is one request's measurements. Times are milliseconds so the JSON is readable.
type Result struct {
	Status  string    `json:"status"` // ok | 429 | error | timeout
	Error   string    `json:"error,omitempty"`
	TTFTms  float64   `json:"ttft_ms"`  // start -> first non-empty content delta (0 if none)
	ITLms   []float64 `json:"itl_ms"`   // gaps between consecutive content deltas
	TotalMs float64   `json:"total_ms"` // start -> end of stream
	Tokens  int       `json:"tokens"`   // content deltas received (see Tokens note in Report)
}

// ANCHOR: run
// Run executes the test and returns every result plus the wall-clock time it took.
func Run(ctx context.Context, cfg Config) ([]Result, time.Duration, error) {
	if cfg.Requests <= 0 && cfg.Duration <= 0 {
		return nil, 0, errors.New("set Requests or Duration")
	}
	if cfg.Concurrency < 1 || len(cfg.Prompts) == 0 {
		return nil, 0, errors.New("need Concurrency >= 1 and at least one prompt")
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Minute
	}
	if cfg.Client == nil {
		cfg.Client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: cfg.Concurrency}}
	}
	if cfg.Duration > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, cfg.Duration)
		defer cancel()
	}
	// Each request takes a ticket; ticket i is request number i.
	var next atomic.Int64
	take := func() (int, bool) {
		i := int(next.Add(1) - 1)
		return i, (cfg.Requests <= 0 || i < cfg.Requests) && ctx.Err() == nil
	}

	var mu sync.Mutex
	var results []Result
	record := func(r Result) { mu.Lock(); results = append(results, r); mu.Unlock() }
	var wg sync.WaitGroup
	start := time.Now()

	if cfg.Rate <= 0 {
		// Closed loop: Concurrency workers, each one request at a time.
		for range cfg.Concurrency {
			wg.Go(func() {
				for i, ok := take(); ok; i, ok = take() {
					record(one(cfg, cfg.Prompts[i%len(cfg.Prompts)], time.Now()))
				}
			})
		}
	} else {
		// Open loop: request i is *due* at start + i/Rate, no matter how earlier ones are doing.
		inflight := make(chan struct{}, cfg.Concurrency) // safety cap so we can't fork-bomb ourselves
		for i, ok := take(); ok; i, ok = take() {
			due := start.Add(time.Duration(float64(i) / cfg.Rate * float64(time.Second)))
			select {
			case <-time.After(time.Until(due)):
			case <-ctx.Done():
			}
			if ctx.Err() != nil {
				break
			}
			inflight <- struct{}{} // if the cap is hit we fall behind schedule; `due` still counts it
			wg.Go(func() {
				defer func() { <-inflight }()
				record(one(cfg, cfg.Prompts[i%len(cfg.Prompts)], due))
			})
		}
	}
	wg.Wait()
	return results, time.Since(start), nil
}

// ANCHOR_END: run

// ANCHOR: one
// one sends a single streaming request. t0 is the moment the clock starts: "now" in closed loop,
// the scheduled time in open loop (the coordinated-omission correction).
func one(cfg Config, prompt string, t0 time.Time) Result {
	// Deliberately not derived from Run's ctx: when -duration ends we stop *sending*, but let
	// requests already in flight finish so their latencies are measured, not cut short.
	ctx, cancel := context.WithTimeout(context.Background(), cfg.Timeout)
	defer cancel()
	body, _ := json.Marshal(map[string]any{
		"model":      cfg.Model,
		"stream":     true,
		"max_tokens": cfg.MaxTokens,
		"messages":   []map[string]string{{"role": "user", "content": prompt}},
	})
	req, err := http.NewRequestWithContext(ctx, "POST", cfg.URL, bytes.NewReader(body))
	if err != nil {
		return Result{Status: "error", Error: err.Error()}
	}
	req.Header.Set("Content-Type", "application/json")

	res := Result{}
	fail := func(err error) Result {
		res.Status, res.Error = "error", err.Error()
		if ctx.Err() == context.DeadlineExceeded {
			res.Status = "timeout"
		}
		res.TotalMs = ms(time.Since(t0))
		return res
	}
	resp, err := cfg.Client.Do(req)
	if err != nil {
		return fail(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusTooManyRequests {
		io.Copy(io.Discard, resp.Body) // drain so the connection can be reused
		return Result{Status: "429", TotalMs: ms(time.Since(t0))}
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fail(fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg))))
	}

	var last time.Time
	done := false
	err = ReadSSE(resp.Body, func(data []byte) error {
		if string(data) == "[DONE]" {
			done = true
			return errStop
		}
		var chunk struct {
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
			Error *struct{ Message string } `json:"error"`
		}
		if err := json.Unmarshal(data, &chunk); err != nil {
			return fmt.Errorf("bad chunk: %w", err)
		}
		if chunk.Error != nil {
			return errors.New(chunk.Error.Message) // in-band error: status was already 200
		}
		if len(chunk.Choices) == 0 || chunk.Choices[0].Delta.Content == "" {
			return nil // role-only or finish chunk: not a token
		}
		now := time.Now()
		if res.Tokens == 0 {
			res.TTFTms = ms(now.Sub(t0))
		} else {
			res.ITLms = append(res.ITLms, ms(now.Sub(last)))
		}
		last = now
		res.Tokens++
		return nil
	})
	if err != nil && err != errStop {
		return fail(err)
	}
	if !done {
		return fail(errors.New("stream ended without [DONE]"))
	}
	res.Status = "ok"
	res.TotalMs = ms(time.Since(t0))
	return res
}

// ANCHOR_END: one

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

var errStop = errors.New("stop reading")

// ANCHOR: sse
// ReadSSE parses a Server-Sent Events stream and calls fn with each event's data. The format is
// lines of "field: value"; a blank line ends an event; lines starting with ':' are comments; an
// event's several "data:" lines are joined with '\n'. Returning an error from fn stops reading.
func ReadSSE(r io.Reader, fn func(data []byte) error) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	var data []byte
	have := false
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 { // end of event
			if have {
				if err := fn(data); err != nil {
					return err
				}
			}
			data, have = data[:0], false
			continue
		}
		field, value, _ := bytes.Cut(line, []byte(":"))
		if string(field) != "data" {
			continue // comment (empty field), or event:/id:/retry: which we don't need
		}
		value = bytes.TrimPrefix(value, []byte(" ")) // exactly one optional space
		if have {
			data = append(data, '\n')
		}
		data, have = append(data, value...), true
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if have { // stream ended without the final blank line
		return fn(data)
	}
	return nil
}

// ANCHOR_END: sse

// ANCHOR: percentile
// Percentile returns the nearest-rank p-th percentile (0 < p <= 100) of sorted ascending values:
// the smallest value with at least p% of the samples at or below it. No interpolation, so the
// answer is always a latency that really happened.
func Percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	rank := int(math.Ceil(p / 100 * float64(len(sorted)))) // 1-based
	return sorted[min(max(rank, 1), len(sorted))-1]
}

// ANCHOR_END: percentile

// Stats summarises one latency series, in milliseconds.
type Stats struct {
	N                             int
	Mean, P50, P90, P95, P99, Max float64
}

func summarize(v []float64) Stats {
	if len(v) == 0 {
		return Stats{}
	}
	s := slices.Clone(v)
	slices.Sort(s)
	sum := 0.0
	for _, x := range s {
		sum += x
	}
	return Stats{N: len(s), Mean: sum / float64(len(s)), P50: Percentile(s, 50), P90: Percentile(s, 90),
		P95: Percentile(s, 95), P99: Percentile(s, 99), Max: s[len(s)-1]}
}

// Report aggregates a run. Latency stats cover successful requests only: a 429 answers in a
// millisecond, and mixing it in would make an overloaded server look *faster*.
//
// Tokens counts content deltas, not model tokens. Our gateway's stop-string filter holds back a
// few bytes, so a delta can carry more than one token (and the first arrives a token or two
// late). Close enough for throughput; use the server's usage counts when you need exact numbers.
type Report struct {
	Mode                                    string
	WallSeconds                             float64
	Sent, OK, Rejected429, Errors, Timeouts int
	OutputTokens                            int
	ReqPerSec, TokensPerSec                 float64 // successful requests and their tokens, per wall second
	TTFT, ITL, E2E                          Stats
	FirstErrors                             []string `json:",omitempty"`
	ttftValues                              []float64
}

func Summarize(cfg Config, results []Result, wall time.Duration) Report {
	rep := Report{Mode: "closed loop", WallSeconds: wall.Seconds(), Sent: len(results)}
	if cfg.Rate > 0 {
		rep.Mode = fmt.Sprintf("open loop, %.2f req/s", cfg.Rate)
	}
	var itl, e2e []float64
	for _, r := range results {
		switch r.Status {
		case "ok":
			rep.OK++
			rep.OutputTokens += r.Tokens
			if r.Tokens > 0 {
				rep.ttftValues = append(rep.ttftValues, r.TTFTms)
			}
			itl = append(itl, r.ITLms...)
			e2e = append(e2e, r.TotalMs)
		case "429":
			rep.Rejected429++
		case "timeout":
			rep.Timeouts++
		default:
			rep.Errors++
		}
		if r.Error != "" && len(rep.FirstErrors) < 5 {
			rep.FirstErrors = append(rep.FirstErrors, r.Error)
		}
	}
	if s := wall.Seconds(); s > 0 {
		rep.ReqPerSec = float64(rep.OK) / s
		rep.TokensPerSec = float64(rep.OutputTokens) / s
	}
	rep.TTFT, rep.ITL, rep.E2E = summarize(rep.ttftValues), summarize(itl), summarize(e2e)
	return rep
}

// Print writes the human-readable report.
func (r Report) Print(w io.Writer) {
	fmt.Fprintf(w, "mode            %s\n", r.Mode)
	fmt.Fprintf(w, "wall time       %.2f s\n", r.WallSeconds)
	fmt.Fprintf(w, "requests        %d sent, %d ok, %d rejected (429), %d errors, %d timeouts\n",
		r.Sent, r.OK, r.Rejected429, r.Errors, r.Timeouts)
	fmt.Fprintf(w, "throughput      %.2f req/s, %.1f output tokens/s\n\n", r.ReqPerSec, r.TokensPerSec)
	fmt.Fprintf(w, "%-14s %6s %9s %9s %9s %9s %9s %9s\n", "latency (ms)", "n", "mean", "p50", "p90", "p95", "p99", "max")
	for _, row := range []struct {
		name string
		s    Stats
	}{{"TTFT", r.TTFT}, {"inter-token", r.ITL}, {"end-to-end", r.E2E}} {
		s := row.s
		fmt.Fprintf(w, "%-14s %6d %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n", row.name, s.N, s.Mean, s.P50, s.P90, s.P95, s.P99, s.Max)
	}
	if len(r.ttftValues) > 0 {
		fmt.Fprintf(w, "\nTTFT histogram (ms)\n%s", Histogram(r.ttftValues, 10, 40))
	}
	for _, e := range r.FirstErrors {
		fmt.Fprintf(w, "error: %s\n", e)
	}
}

// ANCHOR: histogram
// Histogram draws values as `bins` equal-width rows of '#', the longest row `width` wide.
func Histogram(values []float64, bins, width int) string {
	lo, hi := slices.Min(values), slices.Max(values)
	step := (hi - lo) / float64(bins)
	if step == 0 {
		step, bins = 1, 1 // all values equal: one bar
	}
	counts := make([]int, bins)
	for _, v := range values {
		counts[min(int((v-lo)/step), bins-1)]++ // the maximum belongs in the last bin
	}
	most := slices.Max(counts)
	var b strings.Builder
	for i, c := range counts {
		bar := strings.Repeat("#", (c*width+most-1)/most) // round up: any sample shows at least one '#'
		fmt.Fprintf(&b, "%9.1f - %9.1f | %-*s %d\n", lo+float64(i)*step, lo+float64(i+1)*step, width, bar, c)
	}
	return b.String()
}

// ANCHOR_END: histogram
