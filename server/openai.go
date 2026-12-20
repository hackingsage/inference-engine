package main

// OpenAI-compatible HTTP API (the subset clients actually use): POST /v1/chat/completions with
// optional streaming via Server-Sent Events, and GET /v1/models. Any OpenAI SDK pointed at
// base_url=http://localhost:8080/v1 works against this server.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

type Server struct {
	engine   *EngineClient
	gate     *Gate
	tmpl     chatTemplate
	model    string
	maxToken int

	requests, failures, rejected, tokens atomic.Int64
	ttft, duration, queueWait            histogram // latency distributions for /metrics

	store *ChatStore // the chat app's conversations and memory (chat.go)
	chat  chatConfig
	bg    sync.WaitGroup // background work (memory extraction) that must finish before shutdown
}

// StopList accepts OpenAI's `stop`, which may be a string or an array of strings.
type StopList []string

func (s *StopList) UnmarshalJSON(b []byte) error {
	var one string
	if json.Unmarshal(b, &one) == nil {
		*s = StopList{one}
		return nil
	}
	var many []string
	if err := json.Unmarshal(b, &many); err != nil {
		return errors.New("stop must be a string or an array of strings")
	}
	*s = many
	return nil
}

type ChatRequest struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	MaxTokens   *int      `json:"max_tokens"`
	Temperature *float64  `json:"temperature"`
	TopP        *float64  `json:"top_p"`
	Seed        *uint64   `json:"seed"`
	Stop        StopList  `json:"stop"`
	Stream      bool      `json:"stream"`

	// Native tool calling, see tools.go.
	Tools      json.RawMessage `json:"tools"`
	ToolChoice json.RawMessage `json:"tool_choice"` // "auto" | "none" | {"type":"function","function":{"name":...}}

	// {"type": "json_object"} turns on the engine's constrained decoding: the reply is one JSON object.
	ResponseFormat *struct {
		Type string `json:"type"`
	} `json:"response_format"`
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// Delta is a streamed message fragment; unset fields are omitted, as in OpenAI's API.
type Delta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`

	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
}

type Choice struct {
	Index        int      `json:"index"`
	Message      *Message `json:"message,omitempty"`
	Delta        *Delta   `json:"delta,omitempty"`
	FinishReason *string  `json:"finish_reason"`
}

type ChatResponse struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Usage   *Usage   `json:"usage,omitempty"`
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "code": code}})
}

func or[T any](p *T, def T) T {
	if p != nil {
		return *p
	}
	return def
}

// ANCHOR: handle_chat
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	arrived := time.Now()
	s.requests.Add(1)
	limit := int64(1 << 20) // untrusted input: cap the body size
	if s.tmpl.images {
		limit = 16 << 20
	}
	r.Body = http.MaxBytesReader(w, r.Body, limit)
	var req ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages must not be empty")
		return
	}
	msgs, tools, err := prepareTools(&req)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	prompt, err := applyTemplate(s.tmpl, msgs)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	images, err := engineImages(msgs)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	jsonMode := false
	if rf := req.ResponseFormat; rf != nil {
		switch rf.Type {
		case "", "text":
		case "json_object":
			jsonMode = true
		default: // e.g. "json_schema": needs a schema-to-grammar compiler we don't have
			writeError(w, http.StatusBadRequest, fmt.Sprintf("response_format type %q not supported (use text or json_object)", rf.Type))
			return
		}
	}
	if jsonMode && tools != nil {
		writeError(w, http.StatusBadRequest, "response_format json_object cannot be combined with tools")
		return
	}
	maxTokens := or(req.MaxTokens, s.maxToken)
	if maxTokens < 1 || maxTokens > s.maxToken {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("max_tokens must be in [1, %d]", s.maxToken))
		return
	}

	// Wait for a slot (the engine batches at most -slots requests). Full queue -> 429 so clients back off.
	release, err := s.gate.Acquire(r.Context())
	s.queueWait.Observe(time.Since(arrived)) // includes rejections: a 429 waited ~0 s
	if err != nil {
		s.rejected.Add(1)
		if errors.Is(err, errQueueFull) {
			w.Header().Set("Retry-After", "1")
			writeError(w, http.StatusTooManyRequests, err.Error())
		}
		return // otherwise the client already left
	}
	defer release()
	defer func() { s.duration.Observe(time.Since(arrived)) }() // admitted requests only

	ereq := EngineRequest{
		Prompt:      prompt,
		MaxTokens:   maxTokens,
		Temperature: or(req.Temperature, 0.7),
		TopP:        or(req.TopP, 0.9),
		Seed:        req.Seed,
		JSON:        jsonMode,
		Images:      images,
	}
	if tools != nil {
		ereq.Prompt += tools.prefill
	}
	filter := newStopFilter(append(append([]string{}, s.tmpl.stops...), req.Stop...))
	resp := ChatResponse{ID: newID(), Created: time.Now().Unix(), Model: s.model}

	if tools != nil {
		s.toolChat(w, r.Context(), arrived, ereq, filter, resp, tools, req.Stream)
	} else if req.Stream {
		s.streamChat(w, r.Context(), arrived, ereq, filter, resp)
	} else {
		s.blockingChat(w, r.Context(), arrived, ereq, filter, resp)
	}
}

// ANCHOR_END: handle_chat

// ANCHOR: run
// run drives one generation and reports each safe-to-send text piece to emit.
// arrived is when the HTTP request came in, so TTFT includes queueing, as the client feels it.
func (s *Server) run(ctx context.Context, arrived time.Time, ereq EngineRequest, f *stopFilter, emit func(string)) (string, Usage, error) {
	pieces, stopped, sentFirst := 0, false, false
	start := time.Now()
	final, err := s.engine.Generate(ctx, ereq, func(tok string) bool {
		pieces++
		out, hit := f.Push(tok)
		if out != "" {
			if !sentFirst {
				sentFirst = true
				s.ttft.Observe(time.Since(arrived))
			}
			emit(out)
		}
		stopped = hit
		return !hit
	})
	if err != nil {
		if ctx.Err() == nil { // a client hanging up is not an engine failure
			s.failures.Add(1)
		}
		return "", Usage{}, err
	}
	if !stopped {
		if rest := f.Flush(); rest != "" {
			emit(rest)
		}
	}
	reason := final.FinishReason
	if stopped {
		reason = "stop"
	}
	completion := max(final.CompletionTokens, pieces)
	s.tokens.Add(int64(completion))
	slog.Info("chat", "prompt_tokens", final.PromptTokens, "cached", final.CachedTokens,
		"completion_tokens", completion, "finish", reason, "tok_per_s", final.DecodeTokPerS, "elapsed", time.Since(start))
	return reason, Usage{final.PromptTokens, completion, final.PromptTokens + completion}, nil
}

// ANCHOR_END: run

func (s *Server) blockingChat(w http.ResponseWriter, ctx context.Context, arrived time.Time, ereq EngineRequest, f *stopFilter, resp ChatResponse) {
	var text []byte
	reason, usage, err := s.run(ctx, arrived, ereq, f, func(p string) { text = append(text, p...) })
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	resp.Object = "chat.completion"
	resp.Choices = []Choice{{Message: &Message{Role: "assistant", Content: string(text)}, FinishReason: &reason}}
	resp.Usage = &usage
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// ANCHOR: stream
// streamChat speaks Server-Sent Events: "data: <json>\n\n" per chunk, then "data: [DONE]\n\n".
// SSE is plain HTTP/1.1 chunked output that browsers and SDKs already understand, simpler than WebSockets.
func (s *Server) streamChat(w http.ResponseWriter, ctx context.Context, arrived time.Time, ereq EngineRequest, f *stopFilter, resp ChatResponse) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	rc := http.NewResponseController(w)
	resp.Object = "chat.completion.chunk"
	send := func(c Choice) {
		resp.Choices = []Choice{c}
		b, _ := json.Marshal(resp)
		fmt.Fprintf(w, "data: %s\n\n", b)
		rc.Flush() // without Flush, net/http buffers and the client sees nothing until the end
	}
	send(Choice{Delta: &Delta{Role: "assistant"}})
	reason, _, err := s.run(ctx, arrived, ereq, f, func(p string) { send(Choice{Delta: &Delta{Content: p}}) })
	if err != nil {
		// Headers are already sent (status 200), so report the error in-band.
		b, _ := json.Marshal(map[string]any{"error": map[string]string{"message": err.Error()}})
		fmt.Fprintf(w, "data: %s\n\n", b)
		return
	}
	send(Choice{Delta: &Delta{}, FinishReason: &reason})
	fmt.Fprint(w, "data: [DONE]\n\n")
	rc.Flush()
}

// ANCHOR_END: stream

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   []map[string]any{{"id": s.model, "object": "model", "owned_by": "local", "vision": s.tmpl.images}}, // vision: our addition, for the chat page
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), time.Second)
	defer cancel()
	var d net.Dialer
	conn, err := d.DialContext(ctx, "tcp", s.engine.Addr)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "engine unreachable")
		return
	}
	conn.Close()
	fmt.Fprintln(w, "ok")
}

// Prometheus text exposition format, written by hand: it's just lines of "name value".
func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	for _, m := range []struct {
		name, kind, help string
		v                int64
	}{
		{"ie_requests_total", "counter", "Chat requests received.", s.requests.Load()},
		{"ie_failures_total", "counter", "Requests that failed in the engine.", s.failures.Load()},
		{"ie_rejected_total", "counter", "Requests rejected (queue full or client left while queued).", s.rejected.Load()},
		{"ie_completion_tokens_total", "counter", "Tokens generated.", s.tokens.Load()},
		{"ie_queue_waiting", "gauge", "Requests waiting for the engine.", s.gate.Waiting()},
	} {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n%s %d\n", m.name, m.help, m.name, m.kind, m.name, m.v)
	}
	s.ttft.write(w, "ie_time_to_first_token_seconds", "Arrival to first streamed text (includes queue wait).")
	s.duration.write(w, "ie_request_duration_seconds", "Arrival to end of response, admitted requests.")
	s.queueWait.write(w, "ie_queue_wait_seconds", "Arrival to engine slot acquired or request rejected.")
}

func newID() string {
	b := make([]byte, 12)
	rand.Read(b)
	return "chatcmpl-" + hex.EncodeToString(b)
}
