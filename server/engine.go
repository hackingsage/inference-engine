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

// ANCHOR: generate
// Generate streams tokens to onToken. Return false from onToken to stop early: we close the
// connection, the engine's next write fails, and it stops generating.
// The final event (with token counts) is returned. Cancelling ctx (client hung up) also closes it.
func (c *EngineClient) Generate(ctx context.Context, req EngineRequest, onToken func(string) bool) (EngineEvent, error) {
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
