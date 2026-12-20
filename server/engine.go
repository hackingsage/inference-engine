package main

// Client for the Rust engine's newline-delimited JSON protocol (see engine/src/server.rs).

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
)

type EngineRequest struct {
	Prompt      string  `json:"prompt"`
	MaxTokens   int     `json:"max_tokens"`
	Temperature float64 `json:"temperature"`
	TopP        float64 `json:"top_p"`
	Seed        *uint64 `json:"seed,omitempty"`
	JSON        bool    `json:"json,omitempty"` // constrain the output to one JSON object
	// One per <image> in Prompt: base64 of raw RGB pixels (image.go).
	Images      []string `json:"images,omitempty"`
	Traceparent string   `json:"traceparent,omitempty"` // W3C trace context, so the engine's spans join our trace
}

type EngineEvent struct {
	Token            string  `json:"token,omitempty"`
	Done             bool    `json:"done,omitempty"`
	Error            string  `json:"error,omitempty"`
	FinishReason     string  `json:"finish_reason,omitempty"`
	PromptTokens     int     `json:"prompt_tokens,omitempty"`
	CachedTokens     int     `json:"cached_tokens,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
	DecodeTokPerS    float64 `json:"decode_tok_per_s,omitempty"`
}

type EngineClient struct {
	Addr string
}

// ANCHOR: traced
// Generate wraps generate in two spans: "engine.generate" (the whole call) and "engine.stream"
// (first token to the end). The engine gets our span as its parent via the traceparent field.
func (c *EngineClient) Generate(ctx context.Context, req EngineRequest, onToken func(string) bool) (EngineEvent, error) {
	ctx, span := startSpan(ctx, "engine.generate")
	req.Traceparent = span.Traceparent()
	var stream *Span
	ev, err := c.generate(ctx, req, func(t string) bool {
		if stream == nil {
			_, stream = startSpan(ctx, "engine.stream")
		}
		return onToken(t)
	})
	if stream != nil {
		stream.EndSpan()
	}
	span.Attrs["prompt_tokens"] = ev.PromptTokens
	span.Attrs["cached_tokens"] = ev.CachedTokens
	span.Attrs["completion_tokens"] = ev.CompletionTokens
	span.Attrs["finish_reason"] = ev.FinishReason
	span.Fail(err)
	span.EndSpan()
	return ev, err
}

// ANCHOR_END: traced

// ANCHOR: generate
// generate streams tokens to onToken. Return false from onToken to stop early: we close the
// connection, the engine's next write fails, and it stops generating.
// The final event (with token counts) is returned. Cancelling ctx (client hung up) also closes it.
func (c *EngineClient) generate(ctx context.Context, req EngineRequest, onToken func(string) bool) (EngineEvent, error) {
	var d net.Dialer
	conn, err := d.DialContext(ctx, "tcp", c.Addr)
	if err != nil {
		return EngineEvent{}, fmt.Errorf("engine unreachable: %w", err)
	}
	defer conn.Close()
	// context.AfterFunc: when ctx is cancelled, close the socket, which unblocks the Scan below.
	stop := context.AfterFunc(ctx, func() { conn.Close() })
	defer stop()

	if err := json.NewEncoder(conn).Encode(req); err != nil {
		return EngineEvent{}, err
	}
	sc := bufio.NewScanner(conn)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	for sc.Scan() {
		var ev EngineEvent
		if err := json.Unmarshal(sc.Bytes(), &ev); err != nil {
			return EngineEvent{}, fmt.Errorf("bad engine message: %w", err)
		}
		switch {
		case ev.Error != "":
			return ev, errors.New(ev.Error)
		case ev.Done:
			return ev, nil
		case !onToken(ev.Token):
			return EngineEvent{Done: true, FinishReason: "stop"}, nil
		}
	}
	if ctx.Err() != nil {
		return EngineEvent{}, ctx.Err()
	}
	return EngineEvent{}, errors.New("engine closed the connection mid-stream")
}

// ANCHOR_END: generate
