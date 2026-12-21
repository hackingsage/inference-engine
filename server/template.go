package main

// Chat templates turn a list of messages into the single prompt string the model was trained on.
// Each model family has its own; GGUF files carry the official one as a Jinja template in
// `tokenizer.chat_template`. We hardcode the few we need instead of embedding a Jinja engine.

import (
	"fmt"
	"strings"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"` // JSON null (assistant turns with tool_calls) decodes to ""

	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`   // assistant turns, see tools.go
	ToolCallID string     `json:"tool_call_id,omitempty"` // "tool" turns: which call this is the result of

	Images []string `json:"-"` // data: URLs, from `content` parts or the chat app (image.go)
}

type chatTemplate struct {
	markers []string // special-token text that must never appear inside user content
	stops   []string
	images  bool // the model can see: render puts an <image> marker for each picture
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
	// Gemma 3 has no system role: the instructions go in front of the first user message.
	"gemma": {
		markers: []string{"<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"},
		stops:   []string{"<end_of_turn>"},
		render: func(msgs []Message) string {
			var b strings.Builder
			system := ""
			for _, m := range msgs {
				switch m.Role {
				case "system":
					system += m.Content + "\n\n"
					continue
				case "assistant":
					m.Role = "model"
				default:
					m.Role, m.Content, system = "user", system+m.Content, ""
				}
				fmt.Fprintf(&b, "<start_of_turn>%s\n%s<end_of_turn>\n", m.Role, strings.TrimSpace(m.Content))
			}
			b.WriteString("<start_of_turn>model\n")
			return b.String()
		},
	},
	// IBM Granite 3.
	"granite": {
		markers: []string{"<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"},
		stops:   []string{"<|end_of_text|>"},
		render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				fmt.Fprintf(&b, "<|start_of_role|>%s<|end_of_role|>%s<|end_of_text|>\n", m.Role, m.Content)
			}
			b.WriteString("<|start_of_role|>assistant<|end_of_role|>")
			return b.String()
		},
	},
	// SmolVLM, which can see. The engine replaces each <image> with the picture.
	"smolvlm": {
		markers: []string{"<|im_start|>", "<|im_end|>", "<end_of_utterance>", "<image>", "<fake_token_around_image>", "<global-img>", "<row_"},
		stops:   []string{"<end_of_utterance>"},
		images:  true,
		render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<|im_start|>")
			for _, m := range msgs {
				sep := " "
				if len(m.Images) > 0 {
					sep = strings.Repeat("<image>", len(m.Images))
				}
				fmt.Fprintf(&b, "%s:%s%s<end_of_utterance>\n", strings.ToUpper(m.Role[:1])+m.Role[1:], sep, m.Content)
			}
			b.WriteString("Assistant:")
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
		if len(m.Images) > 0 && !t.images {
			return "", fmt.Errorf("messages[%d]: this model can't read images", i)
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
	buf   string
}

func newStopFilter(stops []string) *stopFilter {
	return &stopFilter{stops: stops}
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
	// Hold back only what could be the start of a stop string. Everything else goes out at once.
	hold := 0
	for _, st := range f.stops {
		for n := min(len(st)-1, len(f.buf)); n > hold; n-- {
			if strings.HasSuffix(f.buf, st[:n]) {
				hold = n
			}
		}
	}
	cut := len(f.buf) - hold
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
