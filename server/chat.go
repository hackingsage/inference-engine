package main

// The chat app's backend: what turns a stateless /v1/chat/completions endpoint into something that
// behaves like ChatGPT. The model itself remembers nothing between requests; everything here is
// state management around it:
//   - conversations are stored and replayed into the prompt,
//   - when the history no longer fits the context window, older turns are folded into a summary,
//   - facts about the user are extracted after each turn and injected into future system prompts,
//   - before answering, a small JSON-constrained call decides whether a tool (calculator, clock) helps.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"
	"unicode"
)

type chatConfig struct {
	ctxTokens int // prompt + answer budget for chat requests
	maxNew    int // tokens reserved for each answer
}

// Wording of the memory block in the system prompt (compared at temperature 0 in the book's chat chapter).
var memoryHeader = "Facts about the user (the person you are talking to, not you), from earlier conversations. Refer to them as \"you\":"

const chatSystem = `You are a helpful, friendly assistant running locally on the user's own computer. Today is %s.
Answer clearly and concisely. Use Markdown (lists, **bold**, code blocks) when it helps. If you don't know something, say so instead of guessing.`

// shortcut: ~3 bytes per token overestimates English slightly, which keeps us under the budget;
// upgrade to exact counts by adding a tokenize request to the engine protocol.
func estimateTokens(s string) int { return len(s)/3 + 4 }

// ANCHOR: context
// buildContext turns a stored conversation into the messages we send, newest first until the token
// budget runs out. Anything older that no longer fits is folded into the running summary, so the
// model still "remembers" the start of a long chat, just in compressed form.
func (s *Server) buildContext(ctx context.Context, c *Conversation, facts []MemoryFact) ([]Message, error) {
	budget := s.chat.ctxTokens - s.chat.maxNew
	used := estimateTokens(systemPrompt(c, facts))
	start := len(c.Messages) - 1 // the newest message always goes in
	used += estimateTokens(historyText(c.Messages[start]))
	for start > c.SummarizedUpTo && used+estimateTokens(historyText(c.Messages[start-1])) <= budget {
		start--
		used += estimateTokens(historyText(c.Messages[start]))
	}
	if start > c.SummarizedUpTo {
		if err := s.summarize(ctx, c, start); err != nil {
			return nil, fmt.Errorf("summarizing earlier messages: %w", err)
		}
	}
	msgs := []Message{{Role: "system", Content: systemPrompt(c, facts)}}
	for _, m := range c.Messages[start:] {
		msgs = append(msgs, Message{Role: m.Role, Content: historyText(m)})
	}
	// Only the latest picture is shown again: small models mix several up, and each takes time to read.
	for i := len(c.Messages) - 1; i >= start && s.tmpl.images; i-- {
		if c.Messages[i].Image != "" {
			msgs[i-start+1].Images = []string{c.Messages[i].Image}
			break
		}
	}
	return msgs, nil
}

// ANCHOR_END: context

func systemPrompt(c *Conversation, facts []MemoryFact) string {
	sys := fmt.Sprintf(chatSystem, time.Now().Format("Monday, 2 January 2006"))
	if c.System != "" {
		sys += "\n\n" + c.System
	}
	if len(facts) > 0 {
		lines := make([]string, len(facts))
		for i, f := range facts {
			lines[i] = "- " + f.Text
		}
		sys += "\n\n" + memoryHeader + "\n" + strings.Join(lines, "\n")
	}
	if c.Summary != "" {
		sys += "\n\nSummary of the earlier part of this conversation:\n" + c.Summary
	}
	return sys
}

// historyText is how a stored message is replayed: assistant turns that used a tool carry a note,
// so later turns can refer back to the result.
func historyText(m ChatMessage) string {
	if m.Tool != nil && m.Role == "assistant" {
		return fmt.Sprintf("[used %s(%s) = %s]\n%s", m.Tool.Name, m.Tool.Input, m.Tool.Result, m.Content)
	}
	return m.Content
}

// summarize folds Messages[SummarizedUpTo:upTo] into the running summary with one model call.
func (s *Server) summarize(ctx context.Context, c *Conversation, upTo int) error {
	var b strings.Builder
	for _, m := range c.Messages[c.SummarizedUpTo:upTo] {
		fmt.Fprintf(&b, "%s: %s\n", strings.ToUpper(m.Role[:1])+m.Role[1:], historyText(m))
	}
	text := b.String()
	if limit := 3 * (s.chat.ctxTokens / 2); len(text) > limit { // keep the summarizer's own prompt in budget
		text = text[:limit/2] + "\n[...]\n" + text[len(text)-limit/2:]
	}
	prompt := "Summarize the conversation below in a few sentences. Keep names, numbers, decisions and anything the user asked you to remember.\n\n"
	if c.Summary != "" {
		prompt += "Summary of what came before it:\n" + c.Summary + "\n\n"
	}
	out, err := s.complete(ctx, []Message{
		{Role: "system", Content: "You write short, factual summaries of conversations."},
		{Role: "user", Content: prompt + "Conversation:\n" + text},
	}, 200, 0.3, false)
	if err != nil {
		return err
	}
	c.Summary, c.SummarizedUpTo = strings.TrimSpace(out), upTo
	return s.store.Save(c)
}

// ANCHOR: tools
const toolDecision = `You decide whether answering the user's message needs a tool. Tools:
- calculator: evaluates an arithmetic expression, e.g. "0.175 * 2480" or "sqrt(144) + 3"
- time: the current date and time
Reply with one JSON object: {"tool": "calculator", "input": "<expression>"} or {"tool": "time"} or {"tool": "none"}.

Examples:
User: What is 17.5% of 2480?
{"tool": "calculator", "input": "0.175 * 2480"}
User: what time is it
{"tool": "time"}
User: Explain what a mutex is
{"tool": "none"}
User: hi! I'm Sam
{"tool": "none"}`

// decideTool asks the model, under the JSON constraint, whether a tool is needed, then runs it.
// Constrained decoding guarantees the reply parses; deciding *well* is still up to the model.
func (s *Server) decideTool(ctx context.Context, userMsg string) (*ToolUse, error) {
	out, err := s.complete(ctx, []Message{
		{Role: "system", Content: toolDecision},
		{Role: "user", Content: userMsg},
	}, 60, 0, true)
	if err != nil {
		return nil, err
	}
	var d struct{ Tool, Input string }
	if json.Unmarshal([]byte(out), &d) != nil {
		return nil, nil // e.g. cut off by the token limit: just answer without a tool
	}
	switch d.Tool {
	case "calculator":
		if d.Input == "" {
			return nil, nil
		}
		v, err := Calculate(d.Input)
		if err != nil {
			return &ToolUse{Name: "calculator", Input: d.Input, Result: "error: " + err.Error()}, nil
		}
		return &ToolUse{Name: "calculator", Input: d.Input, Result: formatNumber(v)}, nil
	case "time":
		return &ToolUse{Name: "time", Result: time.Now().Format("Monday, 2 January 2006, 15:04 MST")}, nil
	}
	return nil, nil
}

// ANCHOR_END: tools

// ANCHOR: memory
const memoryExtraction = `You extract long-term memories. Read the user's message and list facts about the user that would help in future conversations: their name, job, projects, preferences, goals. Only include things the user said about themselves. Never include questions, requests or temporary details.
Reply with one JSON object: {"facts": ["..."]}. Use {"facts": []} if there is nothing worth remembering.

Examples:
User: hi, I'm Priya and I mostly write Go
{"facts": ["The user's name is Priya", "The user mostly writes Go"]}
User: what's 2+2?
{"facts": []}
User: I'm Lee, a nurse. Can you explain what 15% of 80 is?
{"facts": ["The user's name is Lee", "The user is a nurse"]}`

// extractMemories runs after a reply has been sent, so it never slows the answer down.
func (s *Server) extractMemories(userMsg string) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	out, err := s.complete(ctx, []Message{
		{Role: "system", Content: memoryExtraction},
		{Role: "user", Content: userMsg},
	}, 120, 0, true)
	if err != nil {
		slog.Warn("memory extraction failed", "err", err)
		return
	}
	var r struct{ Facts []string }
	if json.Unmarshal([]byte(out), &r) != nil {
		return
	}
	var keep []string
	for _, f := range r.Facts {
		f = strings.TrimSpace(f)
		// Facts are replayed into every future system prompt, so they're filtered like user input.
		lower := strings.ToLower(f)
		request := strings.Contains(lower, "wants to know") || strings.Contains(lower, "asked") || strings.Contains(lower, "is asking")
		if len(f) >= 3 && len(f) <= 200 && !strings.Contains(f, "<|") && !request && grounded(f, userMsg) && len(keep) < 3 {
			keep = append(keep, f)
		}
	}
	if added, err := s.store.Remember(keep); err != nil {
		slog.Warn("saving memories failed", "err", err)
	} else if len(added) > 0 {
		slog.Info("remembered", "facts", len(added))
	}
}

// grounded reports whether a fact is actually supported by the message it was extracted from: most
// of its content words must appear in the message. Small models otherwise "remember" things nobody
// said, including the examples in the extraction prompt itself ("The user's name is Priya").
func grounded(fact, msg string) bool {
	msg = strings.ToLower(msg)
	var content, found int
	for _, w := range strings.FieldsFunc(strings.ToLower(fact), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
		if len(w) < 3 || factFiller[w] {
			continue
		}
		content++
		if strings.Contains(msg, w) {
			found++
		}
	}
	return content > 0 && 2*found >= content+1 // a strict majority
}

var factFiller = map[string]bool{
	"the": true, "user": true, "users": true, "user's": true, "and": true, "for": true, "with": true,
	"name": true, "their": true, "they": true, "has": true, "are": true, "was": true, "who": true,
}

// ANCHOR_END: memory

// generate renders msgs, waits for an engine slot, and streams the reply through the stop filter.
func (s *Server) generate(ctx context.Context, msgs []Message, maxTokens int, temp float64, jsonMode bool, emit func(string)) (string, Usage, error) {
	prompt, err := applyTemplate(s.tmpl, msgs)
	if err != nil {
		return "", Usage{}, err
	}
	images, err := engineImages(msgs)
	if err != nil {
		return "", Usage{}, err
	}
	release, err := s.gate.Acquire(ctx)
	if err != nil {
		return "", Usage{}, err
	}
	defer release()
	ereq := EngineRequest{Prompt: prompt, MaxTokens: maxTokens, Temperature: temp, TopP: 0.9, JSON: jsonMode, Images: images}
	return s.run(ctx, time.Now(), ereq, newStopFilter(s.tmpl.stops), emit)
}

// complete is generate without streaming, for the app's internal calls.
func (s *Server) complete(ctx context.Context, msgs []Message, maxTokens int, temp float64, jsonMode bool) (string, error) {
	var b strings.Builder
	_, _, err := s.generate(ctx, msgs, maxTokens, temp, jsonMode, func(p string) { b.WriteString(p) })
	return b.String(), err
}

// ---------------------------------------------------------------- HTTP handlers

func writeJSONResp(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func (s *Server) storeErr(w http.ResponseWriter, err error) {
	if errors.Is(err, errNotFound) {
		writeError(w, http.StatusNotFound, "not found")
		return
	}
	slog.Error("chat store", "err", err)
	writeError(w, http.StatusInternalServerError, "storage error")
}

func (s *Server) handleListConversations(w http.ResponseWriter, r *http.Request) {
	list, err := s.store.List()
	if err != nil {
		s.storeErr(w, err)
		return
	}
	writeJSONResp(w, list)
}

func (s *Server) handleCreateConversation(w http.ResponseWriter, r *http.Request) {
	var body struct {
		System string `json:"system"`
	}
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	if r.ContentLength != 0 {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON")
			return
		}
	}
	if len(body.System) > 4000 {
		writeError(w, http.StatusBadRequest, "system prompt too long (max 4000 characters)")
		return
	}
	c, err := s.store.Create(body.System)
	if err != nil {
		s.storeErr(w, err)
		return
	}
	writeJSONResp(w, c)
}

func (s *Server) handleGetConversation(w http.ResponseWriter, r *http.Request) {
	c, err := s.store.Get(r.PathValue("id"))
	if err != nil {
		s.storeErr(w, err)
		return
	}
	writeJSONResp(w, c)
}

func (s *Server) handleDeleteConversation(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Delete(r.PathValue("id")); err != nil {
		s.storeErr(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleListMemory(w http.ResponseWriter, r *http.Request) {
	facts, err := s.store.Memory()
	if err != nil {
		s.storeErr(w, err)
		return
	}
	writeJSONResp(w, facts)
}

func (s *Server) handleForget(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Forget(r.PathValue("id")); err != nil {
		s.storeErr(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// ANCHOR: send
// handleSendMessage appends the user's message (or drops the last answer, to regenerate it) and
// streams the reply as Server-Sent Events: {"type": "status"|"tool"|"token"|"done"|"error", ...}.
func (s *Server) handleSendMessage(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Content     string   `json:"content"`
		Image       string   `json:"image"` // data: URL
		Regenerate  bool     `json:"regenerate"`
		Tools       *bool    `json:"tools"`
		Memory      *bool    `json:"memory"`
		Temperature *float64 `json:"temperature"`
	}
	r.Body = http.MaxBytesReader(w, r.Body, 4<<20)
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON, or larger than 4 MB")
		return
	}
	c, err := s.store.Get(r.PathValue("id"))
	if err != nil {
		s.storeErr(w, err)
		return
	}
	if body.Regenerate {
		if n := len(c.Messages); n > 0 && c.Messages[n-1].Role == "assistant" {
			c.Messages = c.Messages[:n-1]
		}
		if len(c.Messages) == 0 || c.Messages[len(c.Messages)-1].Role != "user" {
			writeError(w, http.StatusBadRequest, "nothing to regenerate")
			return
		}
	} else {
		content := strings.TrimSpace(body.Content)
		if content == "" || len(content) > 20000 {
			writeError(w, http.StatusBadRequest, "message must be 1-20000 characters")
			return
		}
		if body.Image != "" { // check it now, so that a bad picture is never saved
			if !s.tmpl.images {
				writeError(w, http.StatusBadRequest, "this model can't read images")
				return
			}
			if _, err := decodeImage(body.Image); err != nil {
				writeError(w, http.StatusBadRequest, "image: "+err.Error())
				return
			}
		}
		if len(c.Messages) == 0 {
			c.Title = titleFrom(content)
		}
		c.Messages = append(c.Messages, ChatMessage{Role: "user", Content: content, Image: body.Image, Created: time.Now()})
	}
	userMsg := c.Messages[len(c.Messages)-1].Content
	hasImage := c.Messages[len(c.Messages)-1].Image != ""
	if err := s.store.Save(c); err != nil {
		s.storeErr(w, err)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	rc := http.NewResponseController(w)
	rc.Flush() // send the headers now: they tell the page that the message is saved
	send := func(v map[string]any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		rc.Flush()
	}
	fail := func(err error) {
		if !errors.Is(err, context.Canceled) {
			send(map[string]any{"type": "error", "message": err.Error()})
		}
	}
	ctx := r.Context()

	facts := []MemoryFact{}
	if body.Memory == nil || *body.Memory {
		if facts, err = s.store.Memory(); err != nil {
			fail(err)
			return
		}
	}
	msgs, err := s.buildContext(ctx, c, facts)
	if err != nil {
		fail(err)
		return
	}

	var tool *ToolUse
	if (body.Tools == nil || *body.Tools) && !hasImage { // the tool step can't see the picture
		send(map[string]any{"type": "status", "text": "Thinking…"})
		if tool, err = s.decideTool(ctx, userMsg); err != nil {
			fail(err)
			return
		}
		if tool != nil {
			send(map[string]any{"type": "tool", "name": tool.Name, "input": tool.Input, "result": tool.Result})
			msgs = append(msgs, Message{Role: "system", Content: fmt.Sprintf(
				"Tool result: %s(%s) = %s\nUse this result in your answer. Do not recompute it.", tool.Name, tool.Input, tool.Result)})
		}
	}

	var answer strings.Builder
	temp := 0.7
	if body.Temperature != nil {
		temp = min(max(*body.Temperature, 0), 2)
	}
	_, usage, err := s.generate(ctx, msgs, s.chat.maxNew, temp, false, func(p string) {
		answer.WriteString(p)
		send(map[string]any{"type": "token", "text": p})
	})
	stopped := errors.Is(ctx.Err(), context.Canceled)
	if err != nil && !stopped {
		fail(err)
		return
	}
	// Save even a stopped answer: what the user saw is part of the conversation now.
	if answer.Len() > 0 || tool != nil {
		c.Messages = append(c.Messages, ChatMessage{Role: "assistant", Content: answer.String(), Created: time.Now(), Tool: tool, Stopped: stopped})
		if err := s.store.Save(c); err != nil && !errors.Is(err, errNotFound) { // not found: deleted meanwhile
			slog.Error("saving reply", "err", err)
		}
	}
	if !stopped {
		send(map[string]any{"type": "done", "usage": usage})
	}
	if !body.Regenerate && (body.Memory == nil || *body.Memory) {
		s.bg.Add(1) // tracked, so shutdown (and tests) wait instead of killing a half-written memory.json
		go func() {
			defer s.bg.Done()
			s.extractMemories(userMsg)
		}()
	}
}

// ANCHOR_END: send

func titleFrom(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > 48 {
		return string(r[:47]) + "…"
	}
	return s
}
