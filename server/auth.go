package main

// Gateway hardening: optional bearer API keys and per-key token-bucket rate limiting.
// Both are off by default; see the book, "Deploying Like Production".

import (
	"crypto/sha256"
	"crypto/subtle"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ANCHOR: bucket
// tokenBucket allows `rate` requests per second on average and bursts of up to `burst`.
// Instead of a timer that drips tokens in, each call refills by (time since last call) * rate.
type tokenBucket struct {
	tokens float64
	last   time.Time
}

type limiter struct {
	mu      sync.Mutex
	rate    float64
	burst   float64
	buckets map[string]*tokenBucket
}

// allow takes one token for `who`. If there is none, it says how long until there will be.
func (l *limiter) allow(who string, now time.Time) (bool, time.Duration) {
	l.mu.Lock()
	defer l.mu.Unlock()
	b, ok := l.buckets[who]
	if !ok {
		if len(l.buckets) >= 10000 {
			l.prune(now)
		}
		b = &tokenBucket{tokens: l.burst, last: now}
		l.buckets[who] = b
	}
	b.tokens = math.Min(l.burst, b.tokens+now.Sub(b.last).Seconds()*l.rate)
	b.last = now
	if b.tokens >= 1 {
		b.tokens--
		return true, 0
	}
	return false, time.Duration((1 - b.tokens) / l.rate * float64(time.Second))
}

// ANCHOR_END: bucket

// prune forgets buckets that have refilled completely: they behave exactly like a new bucket.
// shortcut: O(n) under the lock once the map holds 10k clients; use an LRU if that ever shows up in a profile.
func (l *limiter) prune(now time.Time) {
	for k, b := range l.buckets {
		if b.tokens+now.Sub(b.last).Seconds()*l.rate >= l.burst {
			delete(l.buckets, k)
		}
	}
}

var authFailures, rateLimited atomic.Int64

// ANCHOR: auth
// withAuth checks `Authorization: Bearer <key>` against keys (if any) and rate-limits per key, or
// per client IP when there are no keys (rate <= 0: no limit). /healthz and /metrics stay open for
// probes and scrapers.
func withAuth(next http.Handler, keys []string, rate float64, burst int) http.Handler {
	// Compare SHA-256 digests: equal length always, so ConstantTimeCompare can't leak a key's length,
	// and the loop checks every key so timing doesn't reveal which one matched.
	digests := make([][32]byte, len(keys))
	for i, k := range keys {
		digests[i] = sha256.Sum256([]byte(k))
	}
	lim := &limiter{rate: rate, burst: float64(max(burst, 1)), buckets: map[string]*tokenBucket{}}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Open: probes, metrics, and the chat UI's static files (they hold no data; the UI's own
		// calls go to /api/, which is protected like /v1/).
		if r.URL.Path == "/healthz" || r.URL.Path == "/metrics" ||
			(r.Method == http.MethodGet && !strings.HasPrefix(r.URL.Path, "/v1/") && !strings.HasPrefix(r.URL.Path, "/api/")) {
			next.ServeHTTP(w, r)
			return
		}
		who := clientIP(r)
		if len(digests) > 0 {
			token, found := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
			got := sha256.Sum256([]byte(token))
			match := -1
			for i := range digests {
				if subtle.ConstantTimeCompare(got[:], digests[i][:]) == 1 {
					match = i
				}
			}
			if !found || match < 0 {
				authFailures.Add(1)
				w.Header().Set("WWW-Authenticate", `Bearer realm="inference-engine"`)
				writeError(w, http.StatusUnauthorized, "missing or invalid API key")
				return
			}
			who = "key-" + strconv.Itoa(match) // never the key itself: this ends up in logs and metrics
		}
		if rate > 0 {
			if ok, wait := lim.allow(who, time.Now()); !ok {
				rateLimited.Add(1)
				w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(wait.Seconds()))))
				writeError(w, http.StatusTooManyRequests, "rate limit exceeded for "+who)
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

// ANCHOR_END: auth

// clientIP is the TCP peer. We deliberately ignore X-Forwarded-For: anyone can set it, so trusting
// it would let a client pick its own rate-limit bucket. Behind a proxy, use API keys instead.
func clientIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func splitKeys(s string) []string {
	var keys []string
	for _, k := range strings.Split(s, ",") {
		if k = strings.TrimSpace(k); k != "" {
			keys = append(keys, k)
		}
	}
	return keys
}

func writeAuthMetrics(w io.Writer) {
	fmt.Fprintf(w, "# HELP ie_auth_failures_total Requests rejected for a missing or wrong API key.\n# TYPE ie_auth_failures_total counter\nie_auth_failures_total %d\n", authFailures.Load())
	fmt.Fprintf(w, "# HELP ie_rate_limited_total Requests rejected by the per-key rate limiter.\n# TYPE ie_rate_limited_total counter\nie_rate_limited_total %d\n", rateLimited.Load())
}
