package main

import (
	"fmt"
	"io"
	"strconv"
	"sync"
	"time"
)

// latencyBuckets are the upper bounds (seconds) shared by every latency histogram. They span
// "fast prefill" (10 ms) to "stuck behind a long queue" (5 min); a value past the last bound
// still lands in the implicit +Inf bucket.
var latencyBuckets = [...]float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300}

// ANCHOR: histogram
// histogram is a Prometheus histogram, hand-written. The zero value is ready to use.
// counts[i] holds observations in (bound[i-1], bound[i]]; the last slot is (last bound, +Inf).
// Prometheus wants *cumulative* buckets, so write sums them on the way out.
type histogram struct {
	mu     sync.Mutex
	counts [len(latencyBuckets) + 1]uint64
	sum    float64
}

func (h *histogram) Observe(d time.Duration) {
	v := d.Seconds()
	i := 0
	for i < len(latencyBuckets) && v > latencyBuckets[i] {
		i++
	}
	h.mu.Lock()
	h.counts[i]++
	h.sum += v
	h.mu.Unlock()
}

func (h *histogram) write(w io.Writer, name, help string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	var cum uint64
	for i, le := range latencyBuckets {
		cum += h.counts[i]
		fmt.Fprintf(w, "%s_bucket{le=%q} %d\n", name, strconv.FormatFloat(le, 'g', -1, 64), cum)
	}
	cum += h.counts[len(latencyBuckets)]
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n", name, cum)
	fmt.Fprintf(w, "%s_sum %s\n%s_count %d\n", name, strconv.FormatFloat(h.sum, 'g', -1, 64), name, cum)
}

// ANCHOR_END: histogram
