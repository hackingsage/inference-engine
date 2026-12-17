// Command router is a prefix-cache-aware load balancer in front of several gateway+engine replicas.
//
//	go run ./cmd/router -addr :8000 -backends http://127.0.0.1:8081,http://127.0.0.1:8082
//	go run ./cmd/router -addr :8000 -discover inference-headless.default.svc.cluster.local:8080
//
// Each replica's engine keeps a prefix cache of recent prompts. Round-robin would scatter a
// conversation's turns over all replicas, so every turn recomputes the whole history. The router
// sends a conversation back to the replica that already holds its prefix. See the book,
// "Deploying Like Production".
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8000", "listen address")
	backends := flag.String("backends", "", "comma-separated gateway URLs (static replica list)")
	discover := flag.String("discover", "", "host:port to resolve via DNS for replicas (e.g. a Kubernetes headless Service)")
	prefixMsgs := flag.Int("prefix-messages", 2, "leading messages that identify a conversation")
	spillAt := flag.Int64("spill-at", 8, "in-flight requests at which a replica counts as busy (match the gateway's -slots)")
	interval := flag.Duration("health-interval", 5*time.Second, "how often to health-check (and re-resolve) replicas")
	flag.Parse()

	rt := NewRouter(*prefixMsgs, *spillAt)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	refresh := func() {
		if *discover != "" {
			if err := rt.Discover(ctx, *discover); err != nil {
				slog.Warn("discovery failed", "name", *discover, "err", err)
			}
		}
		rt.CheckHealth(ctx)
	}
	if *discover == "" {
		var urls []string
		for _, u := range strings.Split(*backends, ",") {
			if u = strings.TrimSpace(u); u != "" {
				urls = append(urls, strings.TrimRight(u, "/"))
			}
		}
		if len(urls) == 0 {
			slog.Error("give -backends or -discover")
			os.Exit(2)
		}
		if err := rt.SetBackends(urls); err != nil {
			slog.Error("bad -backends", "err", err)
			os.Exit(2)
		}
	}
	refresh()
	go func() {
		t := time.NewTicker(*interval)
		defer t.Stop()
		for {
			select {
			case <-t.C:
				refresh()
			case <-ctx.Done():
				return
			}
		}
	}()

	srv := &http.Server{Addr: *addr, Handler: rt, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 2 * time.Minute}
	drained := make(chan struct{})
	go func() {
		defer close(drained)
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		srv.Shutdown(shutdownCtx)
	}()
	slog.Info("router listening", "addr", *addr, "replicas", len(rt.list()))
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		slog.Error("router failed", "err", err)
		os.Exit(1)
	}
	<-drained
}
