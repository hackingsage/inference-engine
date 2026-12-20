package main

// Native tool calling (OpenAI "tools" / "tool_calls"). The model never sees JSON schemas or
// tool_call ids: everything is turned into plain prompt text in the format the model was trained
// on, and the model's reply is parsed back into structured calls.
//
// Format: SmolLM2-Instruct's function-calling prompt, copied from
// https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/instructions_function_calling.md
// (the GGUF's chat_template has no tool support). The model was trained to answer with
//
//	<tool_call>[
//	{"name": "func_name1", "arguments": {"argument1": "value1"}},
//	]</tool_call>
//
// That file never feeds results back, so how tool results are rendered (<tool_response> blocks in
// a user turn) is our own design.

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"time"
)

type ToolCall struct {
	Index    *int         `json:"index,omitempty"` // only in streamed deltas
	ID       string       `json:"id,omitempty"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"` // a JSON object, encoded as a string (OpenAI's choice, not ours)
}

type ToolSpec struct {
	Type     string `json:"type"`
	Function struct {
		Name string `json:"name"`
	} `json:"function"`
}

// ANCHOR: prompt
// The system prompt SmolLM2 was trained with; {{ tools }} is json.dumps(tools) in Python.
const toolPrompt = `You are an expert in composing functions. You are given a question and a set of possible functions. 
Based on the question, you will need to make one or more function/tool calls to achieve the purpose. 
If none of the functions can be used, point it out and refuse to answer. 
If the given question lacks the parameters required by the function, also point it out.

You have access to the following tools:
<tools>%s</tools>

The output MUST strictly adhere to the following format, and NO other text MUST be included.
The example format is as follows. Please make sure the parameter type is correct. If no function call is needed, please make the tool calls an empty list '[]'.
<tool_call>[
{"name": "func_name1", "arguments": {"argument1": "value1", "argument2": "value2"}},
... (more tool calls as required)
]</tool_call>`

// ANCHOR_END: prompt

const callOpen, callClose = "<tool_call>", "</tool_call>"

var toolName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// ANCHOR: pyjson
// pyJSON re-spaces JSON the way Python's json.dumps writes it ({"a": 1, "b": 2}), because that is
// the spelling the model saw in training. It keeps the client's key order and escapes as they are.
func pyJSON(raw []byte) (string, error) {
	var c bytes.Buffer
	if err := json.Compact(&c, raw); err != nil {
		return "", err
	}
	var b strings.Builder
	inStr, esc := false, false
	for _, ch := range c.Bytes() {
		b.WriteByte(ch)
		switch {
		case esc:
			esc = false
		case inStr && ch == '\\':
			esc = true
		case ch == '"':
			inStr = !inStr
		case !inStr && (ch == ',' || ch == ':'):
			b.WriteByte(' ')
		}
	}
	return b.String(), nil
}

// ANCHOR_END: pyjson

// toolSession is what a tool-enabled request needs after rendering: which names the model may
// call, and any text we pre-filled into the assistant turn (forced tool_choice).
type toolSession struct {
	allowed map[string]bool
	prefill string
}

// ANCHOR: prepare
// prepareTools turns an OpenAI request into plain messages any chat template can render:
// tools go into the system prompt, assistant tool_calls become <tool_call> text, and tool results
// become <tool_response> blocks in a user turn. It returns a nil session when tools are off.
func prepareTools(req *ChatRequest) ([]Message, *toolSession, error) {
	var ts *toolSession
	choice, forced, err := parseToolChoice(req.ToolChoice)
	if err != nil {
		return nil, nil, err
	}
	var specs []json.RawMessage
	if len(req.Tools) > 0 {
		if err := json.Unmarshal(req.Tools, &specs); err != nil {
			return nil, nil, fmt.Errorf("tools must be an array: %v", err)
		}
	}
	if len(specs) > 0 && choice != "none" {
		ts = &toolSession{allowed: map[string]bool{}}
		for i, raw := range specs {
			var s ToolSpec
			if json.Unmarshal(raw, &s) != nil || s.Type != "function" || !toolName.MatchString(s.Function.Name) {
				return nil, nil, fmt.Errorf(`tools[%d]: want {"type":"function","function":{"name":...}} with a name of [a-zA-Z0-9_-]{1,64}`, i)
			}
			ts.allowed[s.Function.Name] = true
		}
		if forced != "" {
			if !ts.allowed[forced] {
				return nil, nil, fmt.Errorf("tool_choice names unknown tool %q", forced)
			}
			// No constrained decoding: we force the call by writing its start ourselves.
			ts.prefill = callOpen + "[\n" + `{"name": "` + forced + `", "arguments": `
		}
	} else if forced != "" {
		return nil, nil, fmt.Errorf("tool_choice names %q but no tools were given", forced)
	}

	var out []Message
	if ts != nil {
		tools, _ := pyJSON(req.Tools) // valid: unmarshalled above
		sys := fmt.Sprintf(toolPrompt, tools)
		if req.Messages[0].Role == "system" { // the client's own instructions go after ours
			sys += "\n\n" + req.Messages[0].Content
		}
		out = append(out, Message{Role: "system", Content: sys})
	}
	known := map[string]bool{} // tool_call ids issued earlier in the conversation
	for i, m := range req.Messages {
		switch {
		case i == 0 && ts != nil && m.Role == "system":
			// already merged into the tool system prompt above
		case m.Role == "assistant" && len(m.ToolCalls) > 0:
			text, err := renderCalls(m.ToolCalls, known)
			if err != nil {
				return nil, nil, fmt.Errorf("messages[%d]: %v", i, err)
			}
			if m.Content != "" {
				text = m.Content + "\n" + text
			}
			out = append(out, Message{Role: "assistant", Content: text})
		case m.Role == "tool":
			if !known[m.ToolCallID] {
				return nil, nil, fmt.Errorf("messages[%d]: tool_call_id %q does not match an earlier assistant tool call", i, m.ToolCallID)
			}
			block := "<tool_response>\n" + m.Content + "\n</tool_response>"
			if n := len(out); n > 0 && i > 0 && req.Messages[i-1].Role == "tool" {
				out[n-1].Content += "\n" + block // results of parallel calls share one turn
			} else {
				out = append(out, Message{Role: "user", Content: block})
			}
		default:
			out = append(out, Message{Role: m.Role, Content: m.Content, Images: m.Images})
		}
	}
	return out, ts, nil
}

// ANCHOR_END: prepare

func parseToolChoice(raw json.RawMessage) (choice, forced string, err error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "auto", "", nil
	}
	if json.Unmarshal(raw, &choice) == nil {
		if choice == "auto" || choice == "none" {
			return choice, "", nil
		}
		return "", "", fmt.Errorf(`tool_choice must be "auto", "none" or {"type":"function","function":{"name":...}}`)
	}
	var obj ToolSpec
	if json.Unmarshal(raw, &obj) != nil || obj.Type != "function" || obj.Function.Name == "" {
		return "", "", fmt.Errorf(`tool_choice must be "auto", "none" or {"type":"function","function":{"name":...}}`)
	}
	return "auto", obj.Function.Name, nil
}

// renderCalls writes earlier calls back in the trained format, so the model sees its own habit.
func renderCalls(calls []ToolCall, known map[string]bool) (string, error) {
	lines := make([]string, len(calls))
	for j, c := range calls {
		if c.ID == "" || !toolName.MatchString(c.Function.Name) {
			return "", fmt.Errorf("tool_calls[%d] needs an id and a valid function name", j)
		}
		args, err := pyJSON([]byte(c.Function.Arguments))
		if err != nil || !strings.HasPrefix(args, "{") {
			return "", fmt.Errorf("tool_calls[%d].function.arguments must be a JSON object string", j)
		}
		known[c.ID] = true
		lines[j] = `{"name": "` + c.Function.Name + `", "arguments": ` + args + "}"
	}
	return callOpen + "[\n" + strings.Join(lines, ",\n") + "\n]" + callClose, nil
}

// ANCHOR: parse
// parseToolCalls splits model output into plain content and tool calls. Anything malformed (bad
// JSON, an unknown tool name, arguments that aren't an object) means "this was not a tool call":
// the whole text comes back as content, so the client sees exactly what the model wrote.
func parseToolCalls(text string, allowed map[string]bool) (string, []ToolCall) {
	var content strings.Builder
	var calls []ToolCall
	rest := text
	for {
		i := strings.Index(rest, callOpen)
		if i < 0 {
			content.WriteString(rest)
			break
		}
		content.WriteString(rest[:i])
		body := rest[i+len(callOpen):]
		end := strings.Index(body, callClose)
		if end < 0 { // ran out of tokens before the closing tag: try what we have
			end, rest = len(body), ""
		} else {
			rest = body[end+len(callClose):]
		}
		cs, ok := decodeCalls(body[:end], allowed)
		if !ok {
			return text, nil
		}
		calls = append(calls, cs...)
	}
	return strings.TrimSpace(content.String()), calls
}

func decodeCalls(body string, allowed map[string]bool) ([]ToolCall, bool) {
	var items []json.RawMessage
	if json.Unmarshal([]byte(body), &items) != nil {
		var one json.RawMessage // tolerate a bare object without the list brackets
		if json.Unmarshal([]byte(body), &one) != nil || !bytes.HasPrefix(bytes.TrimSpace(one), []byte("{")) {
			return nil, false
		}
		items = []json.RawMessage{one}
	}
	calls := make([]ToolCall, 0, len(items))
	for _, it := range items {
		var c struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if json.Unmarshal(it, &c) != nil || !allowed[c.Name] {
			return nil, false
		}
		args := bytes.TrimSpace(c.Arguments)
		var s string
		if json.Unmarshal(args, &s) == nil { // arguments written as a JSON string: unwrap it
			args = []byte(s)
		}
		if len(args) == 0 || string(args) == "null" {
			args = []byte("{}")
		}
		var compact bytes.Buffer
		if json.Compact(&compact, args) != nil || !bytes.HasPrefix(compact.Bytes(), []byte("{")) {
			return nil, false
		}
		calls = append(calls, ToolCall{ID: newCallID(), Type: "function",
			Function: FunctionCall{Name: c.Name, Arguments: compact.String()}})
	}
	return calls, true
}

// ANCHOR_END: parse

// ANCHOR: holdback
// toolStream decides, while tokens stream in, what is safe to send as content. Text before
// "<tool_call>" streams normally; from the tag on, everything is buffered and parsed at the end.
// Like stopFilter, it holds back a tail that might be the start of the tag ("<tool_c").
type toolStream struct {
	buf    string
	inCall bool
}

func (t *toolStream) Push(p string) string {
	t.buf += p
	if t.inCall {
		return ""
	}
	if i := strings.Index(t.buf, callOpen); i >= 0 {
		out := t.buf[:i]
		t.buf, t.inCall = t.buf[i:], true
		return out
	}
	keep := 0
	for k := min(len(callOpen)-1, len(t.buf)); k > 0; k-- {
		if strings.HasSuffix(t.buf, callOpen[:k]) {
			keep = k
			break
		}
	}
	out := t.buf[:len(t.buf)-keep]
	t.buf = t.buf[len(t.buf)-keep:]
	return out
}

// ANCHOR_END: holdback

func newCallID() string {
	b := make([]byte, 12)
	rand.Read(b)
	return "call_" + hex.EncodeToString(b)
}

// ANCHOR: toolchat
// toolChat is blockingChat and streamChat for requests with tools. The difference: the reply is
// only known to be a tool call once "<tool_call>" appears, so that part is held back and parsed
// at the end instead of being streamed as content.
func (s *Server) toolChat(w http.ResponseWriter, ctx context.Context, arrived time.Time, ereq EngineRequest,
	f *stopFilter, resp ChatResponse, ts *toolSession, stream bool) {
	var rc *http.ResponseController
	send := func(c Choice) {
		resp.Choices = []Choice{c}
		b, _ := json.Marshal(resp)
		fmt.Fprintf(w, "data: %s\n\n", b)
		rc.Flush()
	}
	if stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		rc = http.NewResponseController(w)
		resp.Object = "chat.completion.chunk"
		send(Choice{Delta: &Delta{Role: "assistant"}})
	}
	var sent strings.Builder // content already safe to show (and, when streaming, shown)
	hold := &toolStream{}
	hold.Push(ts.prefill) // a forced call's prefill counts as model output: it opens <tool_call>
	reason, usage, err := s.run(ctx, arrived, ereq, f, func(p string) {
		if out := hold.Push(p); out != "" {
			sent.WriteString(out)
			if stream {
				send(Choice{Delta: &Delta{Content: out}})
			}
		}
	})
	if err != nil {
		if stream {
			b, _ := json.Marshal(map[string]any{"error": map[string]string{"message": err.Error()}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		} else {
			writeError(w, http.StatusBadGateway, err.Error())
		}
		return
	}
	tail, calls := hold.buf, []ToolCall(nil)
	if hold.inCall {
		tail, calls = parseToolCalls(hold.buf, ts.allowed)
	}
	if len(calls) > 0 {
		reason = "tool_calls"
	}
	if !stream {
		content := sent.String() + tail
		if len(calls) > 0 {
			content = strings.TrimSpace(content)
		}
		resp.Object = "chat.completion"
		resp.Choices = []Choice{{Message: &Message{Role: "assistant", Content: content, ToolCalls: calls}, FinishReason: &reason}}
		resp.Usage = &usage
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
		return
	}
	if tail != "" {
		send(Choice{Delta: &Delta{Content: tail}})
	}
	// One chunk per call, carrying the whole call. OpenAI usually splits arguments over many
	// chunks; clients concatenate by index either way.
	for i := range calls {
		calls[i].Index = &i
		send(Choice{Delta: &Delta{ToolCalls: calls[i : i+1]}})
	}
	send(Choice{Delta: &Delta{}, FinishReason: &reason})
	fmt.Fprint(w, "data: [DONE]\n\n")
	rc.Flush()
}

// ANCHOR_END: toolchat
