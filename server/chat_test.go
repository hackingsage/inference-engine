package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// scriptedEngine answers by looking at what kind of prompt it got, like the real app's four calls.
func scriptedEngine(t *testing.T, prompts *atomic.Int64) string {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				defer conn.Close()
				line, _ := bufio.NewReader(conn).ReadString('\n')
				var r EngineRequest
				json.Unmarshal([]byte(line), &r)
				prompts.Add(1)
				reply := "The answer is 42."
				switch {
				case strings.Contains(r.Prompt, "You decide whether"):
					reply = `{"tool": "calculator", "input": "6 * 7"}`
				case strings.Contains(r.Prompt, "You extract long-term memories"):
					reply = `{"facts": ["The user's name is Sam", "x", "` + strings.Repeat("too long ", 30) + `"]}`
				case strings.Contains(r.Prompt, "Summarize the conversation"):
					reply = "Sam asked several questions."
				}
				for _, w := range strings.SplitAfter(reply, " ") {
					b, _ := json.Marshal(map[string]string{"token": w})
					fmt.Fprintf(conn, "%s\n", b)
				}
				fmt.Fprintln(conn, `{"done":true,"finish_reason":"stop","prompt_tokens":10,"completion_tokens":5}`)
			}()
		}
	}()
	return ln.Addr().String()
}

func newChatServer(t *testing.T, ctxTokens int) (*Server, *atomic.Int64) {
	var prompts atomic.Int64
	store, err := NewChatStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	s := &Server{
		engine: &EngineClient{Addr: scriptedEngine(t, &prompts)},
		gate:   NewGate(4, 16), tmpl: templates["chatml"], model: "test", maxToken: 512,
		store: store, chat: chatConfig{ctxTokens: ctxTokens, maxNew: 64},
	}
	t.Cleanup(s.bg.Wait) // runs before TempDir's cleanup (LIFO), so no write lands after removal
	return s, &prompts
}

func sendChat(t *testing.T, s *Server, id, content string) []map[string]any {
	req := httptest.NewRequest("POST", "/api/conversations/"+id+"/messages", strings.NewReader(`{"content":`+fmt.Sprintf("%q", content)+`}`))
	req.SetPathValue("id", id)
	rec := httptest.NewRecorder()
	s.handleSendMessage(rec, req)
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	var events []map[string]any
	for _, block := range strings.Split(rec.Body.String(), "\n\n") {
		if strings.HasPrefix(block, "data: ") {
			var ev map[string]any
			json.Unmarshal([]byte(strings.TrimPrefix(block, "data: ")), &ev)
			events = append(events, ev)
		}
	}
	return events
}

func TestChatTurnUsesToolStreamsAndRemembers(t *testing.T) {
	s, _ := newChatServer(t, 4096)
	c, _ := s.store.Create("")
	events := sendChat(t, s, c.ID, "Hi, I'm Sam. What is 6 times 7?")

	var tool map[string]any
	var text strings.Builder
	for _, ev := range events {
		switch ev["type"] {
		case "tool":
			tool = ev
		case "token":
			text.WriteString(ev["text"].(string))
		case "error":
			t.Fatalf("error event: %v", ev)
		}
	}
	if tool == nil || tool["result"] != "42" {
		t.Fatalf("calculator not used correctly: %v", tool)
	}
	if text.String() != "The answer is 42." {
		t.Fatalf("streamed %q", text.String())
	}
	saved, _ := s.store.Get(c.ID)
	if len(saved.Messages) != 2 || saved.Messages[1].Tool == nil || saved.Title != "Hi, I'm Sam. What is 6 times 7?" {
		t.Fatalf("conversation not saved as expected: %+v", saved)
	}
	// Memory extraction runs in the background after the reply.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if facts, _ := s.store.Memory(); len(facts) > 0 {
			if len(facts) != 1 || facts[0].Text != "The user's name is Sam" {
				t.Fatalf("facts %+v: too-short and too-long facts must be filtered out", facts)
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("no memory extracted")
}

func TestLongChatsAreSummarized(t *testing.T) {
	s, _ := newChatServer(t, 200) // tiny budget: the 3rd turn can't fit the whole history
	c, _ := s.store.Create("")
	for i := 0; i < 3; i++ {
		sendChat(t, s, c.ID, strings.Repeat("A long message that takes up room. ", 6))
	}
	saved, _ := s.store.Get(c.ID)
	if saved.Summary != "Sam asked several questions." || saved.SummarizedUpTo == 0 {
		t.Fatalf("expected a summary of the early turns, got %q up to %d", saved.Summary, saved.SummarizedUpTo)
	}
	msgs, err := s.buildContext(t.Context(), saved, nil)
	if err != nil || !strings.Contains(msgs[0].Content, "Sam asked several questions.") {
		t.Fatalf("summary not in the system prompt: %v %v", msgs, err)
	}
}

func TestStoreRejectsPathTraversalAndDedupesMemory(t *testing.T) {
	store, _ := NewChatStore(t.TempDir())
	for _, id := range []string{"../../etc/passwd", "..", "abc", strings.Repeat("g", 16)} {
		if _, err := store.Get(id); err != errNotFound {
			t.Errorf("Get(%q) = %v, want errNotFound", id, err)
		}
	}
	store.Remember([]string{"Likes Rust"})
	added, _ := store.Remember([]string{"likes rust", "Works on GPUs"})
	if len(added) != 1 {
		t.Fatalf("dedupe failed: %+v", added)
	}
	rec := httptest.NewRecorder()
	(&Server{store: store}).handleGetConversation(rec, func() *http.Request {
		r := httptest.NewRequest("GET", "/api/conversations/x", nil)
		r.SetPathValue("id", "../memory")
		return r
	}())
	if rec.Code != http.StatusNotFound {
		t.Fatalf("traversal id got %d", rec.Code)
	}
}

func TestMemoryFactsMustBeGrounded(t *testing.T) {
	msg := "Hi! I'm Arul, I'm building an LLM inference engine in Rust. What is 17.5% of 2480?"
	for fact, want := range map[string]bool{
		"The user's name is Arul":                              true,
		"The user is building an LLM inference engine in Rust": true,
		"The user's name is Priya":                             false, // copied from the prompt's example
		"The user is a software engineer":                      false, // never said
		"The user mostly writes Go":                            false,
	} {
		if got := grounded(fact, msg); got != want {
			t.Errorf("grounded(%q) = %v, want %v", fact, got, want)
		}
	}
	if grounded("The user is a nurse", "What do you know about me?") {
		t.Error("a question can't ground a fact")
	}
}

// Deleting a chat stops its running answer, whose handler then saves what was written so far.
func TestSaveDoesNotBringBackADeletedChat(t *testing.T) {
	s, _ := newChatServer(t, 4096)
	c, err := s.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.store.Save(c); err != nil {
		t.Fatalf("saving an existing chat: %v", err)
	}
	if err := s.store.Delete(c.ID); err != nil {
		t.Fatal(err)
	}
	if err := s.store.Save(c); !errors.Is(err, errNotFound) {
		t.Fatalf("saving a deleted chat: got %v, want errNotFound", err)
	}
	if list, _ := s.store.List(); len(list) != 0 {
		t.Fatalf("the deleted chat is back: %+v", list)
	}
}

// The page takes the response's start as "your message is saved", so it can't wait for the first word.
func TestReplyStartsBeforeTheEngineAnswers(t *testing.T) {
	s, _ := newChatServer(t, 4096)
	silent, err := net.Listen("tcp", "127.0.0.1:0") // accepts connections (in its backlog), never replies
	if err != nil {
		t.Fatal(err)
	}
	defer silent.Close()
	s.engine = &EngineClient{Addr: silent.Addr().String()}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/conversations/{id}/messages", s.handleSendMessage)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	c, _ := s.store.Create("")
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", srv.URL+"/api/conversations/"+c.ID+"/messages",
		strings.NewReader(`{"content":"hello","tools":false,"memory":false}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("no response while the engine is thinking: %v", err)
	}
	resp.Body.Close()
}
