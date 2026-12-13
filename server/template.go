package main

// Chat templates turn a list of messages into the single prompt string the model was trained on.
// Each model family has its own; GGUF files carry the official one as a Jinja template in
// `tokenizer.chat_template`. We hardcode the two we need instead of embedding a Jinja engine.

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"` // JSON null (assistant turns with tool_calls) decodes to ""

	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`   // assistant turns, see tools.go
	ToolCallID string     `json:"tool_call_id,omitempty"` // "tool" turns: which call this is the result of
}

type chatTemplate struct {
	markers []string // special-token text that must never appear inside user content
	stops   []string
	render  func([]Message) string
}

// ANCHOR: chatml
var templates = map[string]chatTemplate{
	// ChatML: SmolLM2, Qwen, many others.
	"chatml": {
		markers: []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>"},
		stops:   []string{"<|im_end|>"},
		render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				fmt.Fprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", m.Role, m.Content)
			}
			b.WriteString("<|im_start|>assistant\n")
			return b.String()
		},
	},
	// Llama 3.x instruct.
	"llama3": {
		markers: []string{"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>"},
		stops:   []string{"<|eot_id|>"},
		render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<|begin_of_text|>")
			for _, m := range msgs {
				fmt.Fprintf(&b, "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>", m.Role, m.Content)
			}
			b.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
			return b.String()
		},
	},
}

// ANCHOR_END: chatml

// ANCHOR: apply
// applyTemplate renders messages. It rejects content containing the template's special markers:
// the engine turns marker text into real special tokens, so a user could otherwise forge a
// "system" turn ("special token injection", the chat-model cousin of SQL injection).
func applyTemplate(t chatTemplate, msgs []Message) (string, error) {
	for i, m := range msgs {
		switch m.Role {
		case "system", "user", "assistant", "tool":
		default:
			return "", fmt.Errorf("messages[%d]: unknown role %q", i, m.Role)
		}
		for _, mk := range t.markers {
			if strings.Contains(m.Content, mk) {
				return "", fmt.Errorf("messages[%d]: content contains reserved token %q", i, mk)
			}
		}
	}
	return t.render(msgs), nil
}

// ANCHOR_END: apply

// ANCHOR: stop_filter
// stopFilter holds back just enough streamed text to detect a stop string split across tokens
// ("<|im" + "_end|>"), so the client never sees a partial stop string.
type stopFilter struct {
	stops []string
	hold  int
	buf   string
}

func newStopFilter(stops []string) *stopFilter {
	f := &stopFilter{stops: stops}
	for _, s := range stops {
		f.hold = max(f.hold, len(s)-1)
	}
	return f
}

// Push adds text and returns what is safe to send, plus whether a stop string was hit.
func (f *stopFilter) Push(s string) (string, bool) {
	f.buf += s
	first := -1
	for _, st := range f.stops {
		if i := strings.Index(f.buf, st); i >= 0 && (first < 0 || i < first) {
			first = i
		}
	}
	if first >= 0 {
		out := f.buf[:first]
		f.buf = ""
		return out, true
	}
	cut := len(f.buf) - f.hold
	for cut > 0 && cut < len(f.buf) && !utf8.RuneStart(f.buf[cut]) {
		cut-- // never split a multi-byte character
	}
	if cut <= 0 {
		return "", false
	}
	out := f.buf[:cut]
	f.buf = f.buf[cut:]
	return out, false
}

// Flush returns whatever is still held back (call when generation ends without a stop string).
func (f *stopFilter) Flush() string {
	out := f.buf
	f.buf = ""
	return out
}

// ANCHOR_END: stop_filter
