// Command loadgen load-tests any OpenAI-compatible /v1/chat/completions endpoint with streaming
// requests and reports TTFT, inter-token latency, end-to-end latency and throughput.
//
//	go run ./cmd/loadgen -concurrency 4 -requests 40 -max-tokens 32
//	go run ./cmd/loadgen -rate 0.5 -duration 60s -concurrency 64 -json run.json
//
// Without -rate it runs CLOSED loop (each worker waits for its answer before sending again);
// with -rate it runs OPEN loop (requests arrive on a schedule). Package loadgen's doc comment
// explains why the difference matters for latency numbers (coordinated omission).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"inference-engine/server/loadgen"
)

func main() {
	// ANCHOR: flags
	var cfg loadgen.Config
	flag.StringVar(&cfg.URL, "url", "http://127.0.0.1:8080/v1/chat/completions", "chat completions endpoint")
	flag.StringVar(&cfg.Model, "model", "local", "model name to send")
	flag.IntVar(&cfg.Concurrency, "concurrency", 4, "closed loop: workers; open loop: max requests in flight")
	flag.IntVar(&cfg.Requests, "requests", 40, "total requests (0 = no limit, needs -duration)")
	flag.DurationVar(&cfg.Duration, "duration", 0, "stop sending after this long, e.g. 60s (0 = no limit)")
	flag.Float64Var(&cfg.Rate, "rate", 0, "open-loop arrival rate in requests/s (0 = closed loop)")
	flag.IntVar(&cfg.MaxTokens, "max-tokens", 32, "max_tokens per request")
	flag.DurationVar(&cfg.Timeout, "timeout", 0, "per-request timeout (0 = 5m)")
	prompt := flag.String("prompt", "Write one sentence about the sea.", "prompt for every request")
	promptsFile := flag.String("prompts-file", "", "file with one prompt per line, used round-robin (overrides -prompt)")
	jsonOut := flag.String("json", "", "also write the report and every request's result to this JSON file")
	flag.Parse()
	// ANCHOR_END: flags

	cfg.Prompts = []string{*prompt}
	if *promptsFile != "" {
		var err error
		if cfg.Prompts, err = readLines(*promptsFile); err != nil {
			fail(err)
		}
	}

	// Ctrl-C stops sending new requests; in-flight ones finish (or hit -timeout) and still count.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	results, wall, err := loadgen.Run(ctx, cfg)
	if err != nil {
		fail(err)
	}
	report := loadgen.Summarize(cfg, results, wall)
	report.Print(os.Stdout)

	if *jsonOut != "" {
		b, _ := json.MarshalIndent(map[string]any{"config": cfg, "report": report, "results": results}, "", "  ")
		if err := os.WriteFile(*jsonOut, b, 0o644); err != nil {
			fail(err)
		}
	}
}

func readLines(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if l := strings.TrimSpace(sc.Text()); l != "" {
			lines = append(lines, l)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(lines) == 0 {
		return nil, fmt.Errorf("%s: no prompts", path)
	}
	return lines, nil
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "loadgen:", err)
	os.Exit(2)
}
