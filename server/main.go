// Command server is an OpenAI-compatible HTTP gateway in front of the Rust inference engine.
//
//	go run . -engine 127.0.0.1:7070 -addr 127.0.0.1:8080 -template chatml
//
// Why a separate gateway? The engine should do one thing (math, fast). Everything network-facing
// (HTTP, validation, queueing, metrics, streaming, graceful shutdown) lives here, in a language
// built for it. See the book, appendix "Decision Log" (1).
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"time"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "listen address (keep 127.0.0.1 unless you add auth)")
	engineAddr := flag.String("engine", "127.0.0.1:7070", "Rust engine TCP address")
	tmplName := flag.String("template", "chatml", "chat template: chatml | llama3")
	model := flag.String("model", "local", "model name reported by /v1/models")
	slots := flag.Int("slots", 8, "requests sent to the engine at once (match the engine's --max-seqs)")
	maxQueue := flag.Int("max-queue", 16, "requests allowed to wait for the engine before returning 429")
	maxTokens := flag.Int("max-tokens", 1024, "upper bound (and default) for max_tokens")
	dataDir := flag.String("data", "data", "where the chat app stores conversations and memory")
	chatCtx := flag.Int("chat-ctx", 3072, "token budget (prompt + answer) for chat app requests")
	flag.Parse()

	tmpl, ok := templates[*tmplName]
	if !ok {
		slog.Error("unknown template", "template", *tmplName)
		os.Exit(2)
	}
	s := &Server{
		engine:   &EngineClient{Addr: *engineAddr},
		gate:     NewGate(*slots, *maxQueue), // the engine batches up to --max-seqs requests per step
		tmpl:     tmpl,
		model:    *model,
		maxToken: *maxTokens,
		chat:     chatConfig{ctxTokens: *chatCtx, maxNew: 512},
	}
	store, err := NewChatStore(*dataDir)
	if err != nil {
		slog.Error("chat store", "err", err)
		os.Exit(1)
	}
	s.store = store

	mux := http.NewServeMux() // Go 1.22+ patterns include the method
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /metrics", s.handleMetrics)

	// The chat app (chat.go): a web UI plus a small JSON API over stored conversations.
	mux.Handle("GET /", http.FileServerFS(webFS))
	mux.HandleFunc("GET /api/conversations", s.handleListConversations)
	mux.HandleFunc("POST /api/conversations", s.handleCreateConversation)
	mux.HandleFunc("GET /api/conversations/{id}", s.handleGetConversation)
	mux.HandleFunc("DELETE /api/conversations/{id}", s.handleDeleteConversation)
	mux.HandleFunc("POST /api/conversations/{id}/messages", s.handleSendMessage)
	mux.HandleFunc("GET /api/memory", s.handleListMemory)
	mux.HandleFunc("DELETE /api/memory/{id}", s.handleForget)

	srv := &http.Server{
		Addr:    *addr,
		Handler: mux,
		// Slowloris defence: a client must send headers within 10 s. No WriteTimeout, because a
		// streamed generation can legitimately take minutes.
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}

	// Graceful shutdown: on Ctrl-C stop accepting, let in-flight generations finish (up to 30 s).
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	go func() {
		<-ctx.Done()
		slog.Info("shutting down")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		srv.Shutdown(shutdownCtx)
	}()

	slog.Info("gateway listening", "addr", *addr, "engine", *engineAddr, "template", *tmplName)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		slog.Error("server failed", "err", err)
		os.Exit(1)
	}
}
