package main

// Pictures in chat messages. The engine's vision model wants raw RGB pixels in one fixed size, so this
// file turns whatever the client sent (PNG, JPEG or GIF) into that. Book: "Teaching It to See".

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"strings"
)

const (
	maxImagePixels = 40 << 20 // a small file can unpack to gigabytes: check the size before decoding
	maxImages      = 4        // per request: each costs the engine about a second
)

var imageSide = 512 // pixels a side the vision model expects: 512 for SmolVLM, 384 for SmolVLM2 2.2B (-image-side)

// ANCHOR: content_parts
// UnmarshalJSON accepts OpenAI's two forms of `content`: a string, or a list of parts such as
// {"type": "text", "text": "..."} and {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}.
func (m *Message) UnmarshalJSON(b []byte) error {
	type plain Message // same fields, without this method
	aux := struct {
		*plain
		Content json.RawMessage `json:"content"`
	}{plain: (*plain)(m)}
	if err := json.Unmarshal(b, &aux); err != nil {
		return err
	}
	if len(aux.Content) == 0 || aux.Content[0] != '[' {
		if len(aux.Content) == 0 {
			return nil
		}
		return json.Unmarshal(aux.Content, &m.Content)
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(aux.Content, &parts); err != nil {
		return err
	}
	for _, p := range parts {
		switch p.Type {
		case "text":
			m.Content += p.Text
		case "image_url":
			m.Images = append(m.Images, p.ImageURL.URL)
		default:
			return fmt.Errorf("content part type %q not supported (use text or image_url)", p.Type)
		}
	}
	return nil
}

// ANCHOR_END: content_parts

// engineImages prepares every picture in msgs, in order, for EngineRequest.Images.
func engineImages(msgs []Message) ([]string, error) {
	var out []string
	for _, m := range msgs {
		for _, url := range m.Images {
			if len(out) == maxImages {
				return nil, fmt.Errorf("at most %d images per request", maxImages)
			}
			rgb, err := decodeImage(url)
			if err != nil {
				return nil, fmt.Errorf("image %d: %w", len(out)+1, err)
			}
			out = append(out, base64.StdEncoding.EncodeToString(rgb))
		}
	}
	return out, nil
}

// ANCHOR: decode_image
// decodeImage returns the picture in a data: URL as imageSide x imageSide RGB. Other URLs are refused:
// fetching an address a client chose would let it reach things only this server can see (SSRF).
func decodeImage(url string) ([]byte, error) {
	head, data, ok := strings.Cut(url, ";base64,")
	if !ok || !strings.HasPrefix(head, "data:image/") {
		return nil, errors.New("must be a data:image/...;base64,... URL")
	}
	raw, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, errors.New("not valid base64")
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return nil, errors.New("not a PNG, JPEG or GIF")
	}
	if cfg.Width < 1 || cfg.Height < 1 || cfg.Width > maxImagePixels/cfg.Height {
		return nil, fmt.Errorf("%dx%d pixels is too large", cfg.Width, cfg.Height)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, errors.New("the file is damaged")
	}
	return resizeRGB(img, imageSide), nil
}

// ANCHOR_END: decode_image

// resizeRGB stretches img to side x side (the model was trained on stretched pictures). Each new pixel
// is a weighted average of all the old ones it covers: picking single pixels would lose thin lines.
func resizeRGB(img image.Image, side int) []byte {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	cols, rows := weights(w, side), weights(h, side)
	// First squeeze every row to the new width...
	tmp := make([]float64, side*h*3)
	line := make([]float64, w*3)
	for y := range h {
		for x := range w {
			r, g, bl, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA() // premultiplied, 0..65535
			white := float64(0xffff - a)                       // see-through parts show white paper
			line[3*x], line[3*x+1], line[3*x+2] = float64(r)+white, float64(g)+white, float64(bl)+white
		}
		for i, c := range cols {
			for j, k := range c.k {
				for ch := range 3 {
					tmp[(y*side+i)*3+ch] += k * line[(c.from+j)*3+ch]
				}
			}
		}
	}
	// ...then every column to the new height.
	out := make([]byte, side*side*3)
	for i, r := range rows {
		for x := range side * 3 {
			var v float64
			for j, k := range r.k {
				v += k * tmp[(r.from+j)*side*3+x]
			}
			out[i*side*3+x] = byte(math.Round(min(max(v/257, 0), 255)))
		}
	}
	return out
}

type span struct {
	from int
	k    []float64 // weights of old pixels from, from+1, ...; they add up to 1
}

// weights: for each of `to` new pixels, which of the `from` old ones it averages (a triangle filter).
func weights(from, to int) []span {
	scale := float64(from) / float64(to)
	reach := max(scale, 1)
	out := make([]span, to)
	for i := range out {
		center := (float64(i)+0.5)*scale - 0.5
		lo, hi := max(int(math.Ceil(center-reach)), 0), min(int(math.Floor(center+reach)), from-1)
		s := span{from: lo}
		sum := 0.0
		for j := lo; j <= hi; j++ {
			k := 1 - math.Abs(float64(j)-center)/reach
			s.k = append(s.k, k)
			sum += k
		}
		for j := range s.k {
			s.k[j] /= sum
		}
		out[i] = s
	}
	return out
}
