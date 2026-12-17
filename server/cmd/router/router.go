package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// backend is one gateway+engine replica.
type backend struct {
	url      string
	proxy    *httputil.ReverseProxy
	healthy  atomic.Bool
	inflight atomic.Int64
	affinity atomic.Int64 // requests sent here because the key hashed here
	spilled  atomic.Int64 // requests sent here because the preferred replica was busy or down
}

type Router struct {
	mu       sync.RWMutex
	backends map[string]*backend // by URL; replaced wholesale on DNS refresh, entries reused

	prefixMsgs int   // messages that make up a conversation's routing key
	spillAt    int64 // in-flight requests at which the preferred replica counts as busy
	noBackend  atomic.Int64
	health     *http.Client
}

func NewRouter(prefixMsgs int, spillAt int64) *Router {
	return &Router{
		backends:   map[string]*backend{},
		prefixMsgs: prefixMsgs,
		spillAt:    spillAt,
		health:     &http.Client{Timeout: 2 * time.Second},
	}
}

// SetBackends replaces the replica set, keeping the state of replicas that stay.
// New replicas start unhealthy until their first health check passes.
func (rt *Router) SetBackends(urls []string) error {
	next := map[string]*backend{}
	rt.mu.RLock()
	for _, u := range urls {
		if b, ok := rt.backends[u]; ok {
			next[u] = b
			continue
		}
		target, err := url.Parse(u)
		if err != nil || target.Host == "" {
			rt.mu.RUnlock()
			return fmt.Errorf("bad backend URL %q", u)
		}
		b := &backend{url: u}
		b.proxy = &httputil.ReverseProxy{
			Rewrite:       func(r *httputil.ProxyRequest) { r.SetURL(target); r.SetXForwarded() },
			FlushInterval: -1, // flush every write: SSE tokens must not sit in a buffer
			ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
				if r.Context().Err() == nil { // not just a client hanging up
					b.healthy.Store(false)
					slog.Warn("backend failed, marked down", "backend", u, "err", err)
				}
				http.Error(w, `{"error":{"message":"upstream replica failed","code":502}}`, http.StatusBadGateway)
			},
		}
		next[u] = b
	}
	rt.mu.RUnlock()
	rt.mu.Lock()
	rt.backends = next
	rt.mu.Unlock()
	return nil
}

func (rt *Router) list() []*backend {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	out := make([]*backend, 0, len(rt.backends))
	for _, b := range rt.backends {
		out = append(out, b)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].url < out[j].url })
	return out
}

// CheckHealth probes every replica's /healthz (the gateway's, which also dials its engine).
func (rt *Router) CheckHealth(ctx context.Context) {
	var wg sync.WaitGroup
	for _, b := range rt.list() {
		wg.Go(func() {
			req, _ := http.NewRequestWithContext(ctx, "GET", b.url+"/healthz", nil)
			resp, err := rt.health.Do(req)
			ok := err == nil && resp.StatusCode == http.StatusOK
			if err == nil {
				resp.Body.Close()
			}
			if b.healthy.Swap(ok) != ok {
				slog.Info("backend health changed", "backend", b.url, "healthy", ok)
			}
		})
	}
	wg.Wait()
}

// Discover resolves a DNS name (a Kubernetes headless Service) to one backend per address.
func (rt *Router) Discover(ctx context.Context, hostport string) error {
	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		return err
	}
	ips, err := net.DefaultResolver.LookupHost(ctx, host)
	if err != nil {
		return err
	}
	urls := make([]string, len(ips))
	for i, ip := range ips {
		urls[i] = "http://" + net.JoinHostPort(ip, port)
	}
	return rt.SetBackends(urls)
}

// ANCHOR: key
// routingKey identifies a conversation by what stays the same as it grows: the user and the first
// few messages (system prompt + opening question). Every later turn re-sends those as the start of
// its prompt, so they are exactly the prefix a replica's KV cache may already hold.
func routingKey(body []byte, user string, n int) string {
	var req struct {
		User     string `json:"user"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(body, &req) != nil || len(req.Messages) == 0 {
		return "" // not a chat request we understand: no affinity
	}
	if user == "" {
		user = req.User
	}
	h := fnv.New64a()
	io.WriteString(h, user)
	for _, m := range req.Messages[:min(n, len(req.Messages))] {
		fmt.Fprintf(h, "\x00%s\x00%s", m.Role, m.Content)
	}
	return strconv.FormatUint(h.Sum64(), 16)
}

// ANCHOR_END: key

// ANCHOR: pick
// pick chooses a replica with rendezvous (highest-random-weight) hashing: score every healthy
// replica by hash(key, replica) and take the best. A key keeps its replica while that replica is
// up; when one goes away, only *its* keys move. That's consistent hashing without a ring.
// If the preferred replica is busy (spillAt requests in flight), we fall back to the least-loaded
// one: a warm cache doesn't help a request that has to queue behind eight others.
func (rt *Router) pick(key string) (*backend, string) {
	var best, least *backend
	var bestScore uint64
	for _, b := range rt.list() {
		if !b.healthy.Load() {
			continue
		}
		if least == nil || b.inflight.Load() < least.inflight.Load() {
			least = b
		}
		h := fnv.New64a()
		io.WriteString(h, key+"\x00"+b.url)
		if s := mix(h.Sum64()); best == nil || s > bestScore {
			best, bestScore = b, s
		}
	}
	switch {
	case best == nil:
		return nil, ""
	case key == "":
		return least, "least_loaded"
	case best.inflight.Load() >= rt.spillAt && least.inflight.Load() < best.inflight.Load():
		return least, "spill"
	}
	return best, "affinity"
}

// ANCHOR_END: pick

// mix is MurmurHash3's 64-bit finalizer. FNV alone barely changes its high bits when only the last
// bytes differ (backend URLs that differ only in the port), so one replica could win almost every
// key. Mixing spreads every input bit over the whole output.
func mix(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	return x ^ x>>33
}

func (rt *Router) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/metrics":
		rt.writeMetrics(w)
		return
	case "/healthz":
		for _, b := range rt.list() {
			if b.healthy.Load() {
				fmt.Fprintln(w, "ok")
				return
			}
		}
		http.Error(w, "no healthy replica", http.StatusServiceUnavailable)
		return
	}
	var key string
	if r.Method == http.MethodPost {
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
		if err != nil {
			http.Error(w, `{"error":{"message":"request body too large or unreadable","code":400}}`, http.StatusBadRequest)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(body)) // the proxy re-sends what we just read
		key = routingKey(body, r.Header.Get("X-User-Id"), rt.prefixMsgs)
	}
	b, reason := rt.pick(key)
	if b == nil {
		rt.noBackend.Add(1)
		w.Header().Set("Retry-After", "1")
		http.Error(w, `{"error":{"message":"no healthy replica","code":503}}`, http.StatusServiceUnavailable)
		return
	}
	if reason == "affinity" {
		b.affinity.Add(1)
	} else {
		b.spilled.Add(1)
	}
	b.inflight.Add(1)
	defer b.inflight.Add(-1)
	w.Header().Set("X-Route-Reason", reason)
	b.proxy.ServeHTTP(w, r)
}

func (rt *Router) writeMetrics(w io.Writer) {
	bs := rt.list()
	type m struct {
		name, kind, help string
		v                func(*backend) int64
	}
	for _, x := range []m{
		{"router_backend_healthy", "gauge", "1 if the replica passed its last health check.", func(b *backend) int64 {
			if b.healthy.Load() {
				return 1
			}
			return 0
		}},
		{"router_backend_inflight", "gauge", "Requests in flight to the replica.", func(b *backend) int64 { return b.inflight.Load() }},
		{"router_affinity_total", "counter", "Requests sent to the replica their conversation hashes to.", func(b *backend) int64 { return b.affinity.Load() }},
		{"router_spilled_total", "counter", "Requests sent to the least-loaded replica instead (busy, down or no key).", func(b *backend) int64 { return b.spilled.Load() }},
	} {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n", x.name, x.help, x.name, x.kind)
		for _, b := range bs {
			fmt.Fprintf(w, "%s{backend=%q} %d\n", x.name, b.url, x.v(b))
		}
	}
	fmt.Fprintf(w, "# HELP router_no_backend_total Requests refused because no replica was healthy.\n# TYPE router_no_backend_total counter\nrouter_no_backend_total %d\n", rt.noBackend.Load())
}
