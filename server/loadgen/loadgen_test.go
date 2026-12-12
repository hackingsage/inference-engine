package loadgen

import (
	"errors"
	"strings"
	"testing"
)

func TestPercentileNearestRank(t *testing.T) {
	hundred := make([]float64, 100)
	for i := range hundred {
		hundred[i] = float64(i + 1) // 1..100
	}
	for _, c := range []struct {
		v    []float64
		p    float64
		want float64
	}{
		{hundred, 50, 50}, {hundred, 90, 90}, {hundred, 99, 99}, {hundred, 100, 100}, {hundred, 0.1, 1},
		{[]float64{7}, 50, 7}, {[]float64{7}, 99, 7},
		{[]float64{1, 2, 3, 4}, 50, 2}, {[]float64{1, 2, 3, 4}, 51, 3}, // rank = ceil(p% * n)
		{[]float64{10, 20, 30, 40, 1000}, 99, 1000}, // one slow request owns p99 of 5 samples
		{nil, 50, 0},
	} {
		if got := Percentile(c.v, c.p); got != c.want {
			t.Errorf("Percentile(%v, %v) = %v, want %v", c.v, c.p, got, c.want)
		}
	}
}

func TestReadSSE(t *testing.T) {
	stream := ": a comment\n" +
		"data: {\"a\":1}\n\n" +
		"event: ping\nid: 7\n\n" + // no data: no event delivered
		"data:no-space\n\n" +
		"data: line1\ndata: line2\n\n" +
		"data:  two spaces\n\n" +
		"data: [DONE]" // no trailing blank line
	var got []string
	if err := ReadSSE(strings.NewReader(stream), func(d []byte) error {
		got = append(got, string(d))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	want := []string{`{"a":1}`, "no-space", "line1\nline2", " two spaces", "[DONE]"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("got %q\nwant %q", got, want)
	}

	// The callback's error stops parsing and is returned.
	boom := errors.New("boom")
	n := 0
	err := ReadSSE(strings.NewReader("data: 1\n\ndata: 2\n\n"), func([]byte) error { n++; return boom })
	if err != boom || n != 1 {
		t.Fatalf("err %v after %d events, want boom after 1", err, n)
	}
}

func TestSummarizeIgnoresRejectedLatency(t *testing.T) {
	rs := []Result{
		{Status: "ok", TTFTms: 100, ITLms: []float64{10, 20}, TotalMs: 130, Tokens: 3},
		{Status: "ok", TTFTms: 300, ITLms: []float64{30}, TotalMs: 330, Tokens: 2},
		{Status: "429", TotalMs: 1},
		{Status: "timeout", Error: "deadline", TotalMs: 5000},
		{Status: "error", Error: "HTTP 500"},
	}
	r := Summarize(Config{}, rs, 2e9) // 2 s
	if r.OK != 2 || r.Rejected429 != 1 || r.Timeouts != 1 || r.Errors != 1 || r.OutputTokens != 5 {
		t.Fatalf("counts: %+v", r)
	}
	if r.ReqPerSec != 1 || r.TokensPerSec != 2.5 {
		t.Fatalf("throughput %v req/s %v tok/s", r.ReqPerSec, r.TokensPerSec)
	}
	if r.TTFT.N != 2 || r.TTFT.P50 != 100 || r.TTFT.Max != 300 || r.ITL.N != 3 || r.E2E.Max != 330 {
		t.Fatalf("stats: TTFT %+v ITL %+v E2E %+v", r.TTFT, r.ITL, r.E2E)
	}
}

func TestHistogram(t *testing.T) {
	h := Histogram([]float64{0, 1, 1, 9, 10}, 2, 4)
	lines := strings.Split(strings.TrimSpace(h), "\n")
	if len(lines) != 2 || !strings.HasSuffix(lines[0], "#### 3") || !strings.HasSuffix(lines[1], "###  2") {
		t.Fatalf("histogram:\n%s", h)
	}
	if h := Histogram([]float64{5, 5}, 10, 4); strings.Count(h, "\n") != 1 {
		t.Fatalf("equal values should give one bar:\n%s", h)
	}
}
