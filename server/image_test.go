package main

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net"
	"net/http/httptest"
	"strings"
	"testing"
)

func dataURL(t *testing.T, img image.Image) string {
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
}

func TestDecodeImage(t *testing.T) {
	// Left half red, right half see-through: white paper must show. Wider than high: gets stretched.
	img := image.NewNRGBA(image.Rect(0, 0, 1000, 300))
	for y := range 300 {
		for x := range 500 {
			img.Set(x, y, color.NRGBA{200, 10, 20, 255})
		}
	}
	rgb, err := decodeImage(dataURL(t, img))
	if err != nil || len(rgb) != imageSide*imageSide*3 {
		t.Fatalf("%d bytes, %v", len(rgb), err)
	}
	at := func(x, y int) [3]byte { i := (y*imageSide + x) * 3; return [3]byte(rgb[i : i+3]) }
	if l, r := at(50, 500), at(460, 5); l != [3]byte{200, 10, 20} || r != [3]byte{255, 255, 255} {
		t.Fatalf("left %v, right %v", l, r)
	}
	// Enlarging one pixel gives that colour everywhere.
	one := image.NewNRGBA(image.Rect(0, 0, 1, 1))
	one.Set(0, 0, color.NRGBA{1, 2, 3, 255})
	if rgb, err = decodeImage(dataURL(t, one)); err != nil || [3]byte(rgb[len(rgb)-3:]) != [3]byte{1, 2, 3} {
		t.Fatalf("one pixel: %v %v", rgb[len(rgb)-3:], err)
	}

	for name, url := range map[string]string{
		"web address":  "http://169.254.169.254/latest/meta-data",
		"not base64":   "data:image/png;base64,???",
		"not an image": "data:image/png;base64,aGVsbG8=",
		"cut off":      dataURL(t, img)[:200],
		"too large":    hugePNG(),
	} {
		if _, err := decodeImage(url); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// hugePNG is a few bytes that claim to be a 100,000 x 100,000 picture.
func hugePNG() string {
	var b bytes.Buffer
	png.Encode(&b, image.NewGray(image.Rect(0, 0, 1, 1)))
	raw := b.Bytes()
	copy(raw[16:24], []byte{0, 1, 0x86, 0xa0, 0, 1, 0x86, 0xa0}) // width and height in the header
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(raw)
}

func TestMessageContentForms(t *testing.T) {
	var m Message
	if err := json.Unmarshal([]byte(`{"role":"user","content":"hi"}`), &m); err != nil || m.Content != "hi" || m.Role != "user" {
		t.Fatalf("%+v %v", m, err)
	}
	m = Message{}
	if err := json.Unmarshal([]byte(`{"role":"assistant","content":null}`), &m); err != nil || m.Content != "" {
		t.Fatalf("%+v %v", m, err)
	}
	m = Message{}
	if err := json.Unmarshal([]byte(`{"role":"user","content":[{"type":"image_url","image_url":{"url":"U"}},{"type":"text","text":"what?"}]}`), &m); err != nil || m.Content != "what?" || len(m.Images) != 1 || m.Images[0] != "U" {
		t.Fatalf("%+v %v", m, err)
	}
	if err := json.Unmarshal([]byte(`{"role":"user","content":[{"type":"audio"}]}`), &m); err == nil {
		t.Fatal("audio accepted")
	}
}

// A picture sent to the API reaches the engine as pixels, with its marker in the right turn.
func TestImageReachesTheEngine(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	got := make(chan EngineRequest, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		line, _ := bufio.NewReader(conn).ReadString('\n')
		var r EngineRequest
		json.Unmarshal([]byte(line), &r)
		got <- r
		fmt.Fprintln(conn, `{"token":"A cat."}`)
		fmt.Fprintln(conn, `{"done":true,"finish_reason":"stop"}`)
	}()
	s := &Server{engine: &EngineClient{Addr: ln.Addr().String()}, gate: NewGate(1, 1), tmpl: templates["smolvlm"], maxToken: 64}
	ask := func() *httptest.ResponseRecorder {
		body, _ := json.Marshal(map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "What is this?"},
			map[string]any{"type": "image_url", "image_url": map[string]string{"url": dataURL(t, image.NewGray(image.Rect(0, 0, 8, 8)))}},
		}}}})
		rec := httptest.NewRecorder()
		s.handleChat(rec, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
		return rec
	}
	if rec := ask(); rec.Code != 200 || !strings.Contains(rec.Body.String(), "A cat.") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	r := <-got
	if want := "<|im_start|>User:<image>What is this?<end_of_utterance>\nAssistant:"; r.Prompt != want {
		t.Errorf("prompt %q", r.Prompt)
	}
	if len(r.Images) != 1 || len(r.Images[0]) != base64.StdEncoding.EncodedLen(imageSide*imageSide*3) {
		t.Errorf("%d images", len(r.Images))
	}

	s.tmpl = templates["chatml"] // a model that can't see must say so, not ignore the picture
	if rec := ask(); rec.Code != 400 || !strings.Contains(rec.Body.String(), "images") {
		t.Errorf("text model: %d %s", rec.Code, rec.Body)
	}
}

func TestNewTemplates(t *testing.T) {
	msgs := []Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello"}, {Role: "user", Content: "Bye"}}
	for name, want := range map[string]string{
		"gemma":   "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n",
		"granite": "<|start_of_role|>system<|end_of_role|>Be brief.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Hi<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>Hello<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Bye<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
		"smolvlm": "<|im_start|>System: Be brief.<end_of_utterance>\nUser: Hi<end_of_utterance>\nAssistant: Hello<end_of_utterance>\nUser: Bye<end_of_utterance>\nAssistant:",
	} {
		if got, err := applyTemplate(templates[name], msgs); err != nil || got != want {
			t.Errorf("%s: %v\n got %q\nwant %q", name, err, got, want)
		}
	}
	for name, text := range map[string]string{"gemma": "<end_of_turn>", "granite": "<|start_of_role|>", "smolvlm": "a <image> b"} {
		if _, err := applyTemplate(templates[name], []Message{{Role: "user", Content: text}}); err == nil {
			t.Errorf("%s: reserved text %q accepted", name, text)
		}
	}
}
