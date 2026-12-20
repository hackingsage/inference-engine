package main

// Persistent conversations and long-term memory for the chat app, stored as JSON files.
// One file per conversation plus memory.json. A database would be the production choice; files
// keep the data inspectable with a text editor and need no dependency.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

type ChatMessage struct {
	Role    string    `json:"role"` // "user" | "assistant"
	Content string    `json:"content"`
	Created time.Time `json:"created"`
	// A picture the user attached, as a data: URL.
	Image string `json:"image,omitempty"`
	// Tool the assistant used before answering, shown in the UI and given back to the model as context.
	Tool *ToolUse `json:"tool,omitempty"`
	// The answer was cut off by the user pressing stop.
	Stopped bool `json:"stopped,omitempty"`
}

type ToolUse struct {
	Name   string `json:"name"`
	Input  string `json:"input,omitempty"`
	Result string `json:"result"`
}

type Conversation struct {
	ID       string        `json:"id"`
	Title    string        `json:"title"`
	Created  time.Time     `json:"created"`
	Updated  time.Time     `json:"updated"`
	System   string        `json:"system,omitempty"` // per-conversation custom instructions
	Messages []ChatMessage `json:"messages"`
	// Running summary of Messages[:SummarizedUpTo], used once the history no longer fits the context.
	Summary        string `json:"summary,omitempty"`
	SummarizedUpTo int    `json:"summarized_up_to,omitempty"`
}

type MemoryFact struct {
	ID      string    `json:"id"`
	Text    string    `json:"text"`
	Created time.Time `json:"created"`
}

// ANCHOR: store
type ChatStore struct {
	dir string
	mu  sync.Mutex // one writer at a time; conversations are small, so this is never the bottleneck
}

// IDs become file names, so they must never contain path characters: "../../etc" stays a 404.
var convID = regexp.MustCompile(`^[0-9a-f]{16}$`)

var errNotFound = errors.New("not found")

func NewChatStore(dir string) (*ChatStore, error) {
	if err := os.MkdirAll(filepath.Join(dir, "conversations"), 0o700); err != nil {
		return nil, err
	}
	return &ChatStore{dir: dir}, nil
}

func newChatID() string {
	b := make([]byte, 8)
	rand.Read(b)
	return hex.EncodeToString(b)
}

// writeJSON writes to a temp file and renames it over the target: a crash mid-write leaves the
// old file intact instead of a half-written one (rename is atomic on the same filesystem).
func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// ANCHOR_END: store

func (s *ChatStore) path(id string) string {
	return filepath.Join(s.dir, "conversations", id+".json")
}

func (s *ChatStore) Get(id string) (*Conversation, error) {
	if !convID.MatchString(id) {
		return nil, errNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	b, err := os.ReadFile(s.path(id))
	if errors.Is(err, os.ErrNotExist) {
		return nil, errNotFound
	} else if err != nil {
		return nil, err
	}
	var c Conversation
	return &c, json.Unmarshal(b, &c)
}

// Save updates an existing conversation. A deleted one stays deleted: errNotFound.
func (s *ChatStore) Save(c *Conversation) error {
	if !convID.MatchString(c.ID) {
		return errNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := os.Stat(s.path(c.ID)); errors.Is(err, os.ErrNotExist) {
		return errNotFound
	}
	c.Updated = time.Now()
	return writeJSON(s.path(c.ID), c)
}

func (s *ChatStore) Create(system string) (*Conversation, error) {
	now := time.Now()
	c := &Conversation{ID: newChatID(), Title: "New chat", Created: now, Updated: now, System: system, Messages: []ChatMessage{}}
	s.mu.Lock()
	defer s.mu.Unlock()
	return c, writeJSON(s.path(c.ID), c)
}

func (s *ChatStore) Delete(id string) error {
	if !convID.MatchString(id) {
		return errNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.Remove(s.path(id)); errors.Is(err, os.ErrNotExist) {
		return errNotFound
	} else {
		return err
	}
}

type ConversationInfo struct {
	ID      string    `json:"id"`
	Title   string    `json:"title"`
	Updated time.Time `json:"updated"`
}

// List returns conversations, most recently updated first.
func (s *ChatStore) List() ([]ConversationInfo, error) {
	files, err := filepath.Glob(filepath.Join(s.dir, "conversations", "*.json"))
	if err != nil {
		return nil, err
	}
	out := []ConversationInfo{}
	for _, f := range files {
		c, err := s.Get(strings.TrimSuffix(filepath.Base(f), ".json"))
		if err != nil {
			continue // a corrupt or foreign file shouldn't hide every other conversation
		}
		out = append(out, ConversationInfo{c.ID, c.Title, c.Updated})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Updated.After(out[j].Updated) })
	return out, nil
}

func (s *ChatStore) memoryPath() string { return filepath.Join(s.dir, "memory.json") }

func (s *ChatStore) Memory() ([]MemoryFact, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.memoryLocked()
}

func (s *ChatStore) memoryLocked() ([]MemoryFact, error) {
	b, err := os.ReadFile(s.memoryPath())
	if errors.Is(err, os.ErrNotExist) {
		return []MemoryFact{}, nil
	} else if err != nil {
		return nil, err
	}
	var facts []MemoryFact
	return facts, json.Unmarshal(b, &facts)
}

// Remember adds facts that aren't already stored (case-insensitive), keeping at most maxFacts.
func (s *ChatStore) Remember(texts []string) ([]MemoryFact, error) {
	const maxFacts = 50
	s.mu.Lock()
	defer s.mu.Unlock()
	facts, err := s.memoryLocked()
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	for _, f := range facts {
		seen[strings.ToLower(f.Text)] = true
	}
	var added []MemoryFact
	for _, t := range texts {
		if key := strings.ToLower(t); !seen[key] {
			seen[key] = true
			f := MemoryFact{ID: newChatID(), Text: t, Created: time.Now()}
			facts = append(facts, f)
			added = append(added, f)
		}
	}
	if len(facts) > maxFacts {
		facts = facts[len(facts)-maxFacts:] // oldest facts fall off first
	}
	return added, writeJSON(s.memoryPath(), facts)
}

func (s *ChatStore) Forget(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	facts, err := s.memoryLocked()
	if err != nil {
		return err
	}
	for i, f := range facts {
		if f.ID == id {
			return writeJSON(s.memoryPath(), append(facts[:i], facts[i+1:]...))
		}
	}
	return errNotFound
}
