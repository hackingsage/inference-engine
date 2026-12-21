# Inference Engine: a learning journey

*by [Arul Tripathi](https://github.com/hackingsage)*

[![Read the book](https://img.shields.io/badge/read%20the%20book-Inference%20From%20Scratch-blue?style=for-the-badge)](https://hackingsage.github.io/inference-engine/)
[![CI](https://github.com/hackingsage/inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/hackingsage/inference-engine/actions/workflows/ci.yml)

> **📖 The book: [hackingsage.github.io/inference-engine](https://hackingsage.github.io/inference-engine/)**
> 46 chapters that teach every line of this repo, from the first byte of a model file to a GPU forward pass.

An LLM serving stack built from scratch, in three languages, each doing what it's best at:

```
 ┌───────────────────────┐   HTTP + SSE    ┌──────────────────────┐  TCP, JSON lines  ┌───────────────────────────┐
 │  agent/  (Python)     │ ──────────────► │  server/  (Go)       │ ────────────────► │  engine/  (Rust)          │
 │  tool-using ReAct     │  OpenAI API     │  OpenAI-compatible   │  {"prompt": ...}  │  GGUF loader, BPE         │
 │  loop, safe tools     │ ◄────────────── │  gateway: validation,│ ◄──────────────── │  tokenizer, Llama forward │
 │                       │  chat.completion│  queue, SSE, metrics │  {"token": ...}   │  pass, KV cache, sampler  │
 └───────────────────────┘                 └──────────────────────┘                   └───────────────────────────┘
```

The project comes with a book, **Inference From Scratch**, that teaches every line of it as if a
teacher were sitting next to you. It assumes only basic Rust, Go and Python syntax. Read it locally:

```powershell
cargo install mdbook mdbook-mermaid
mdbook serve book --open
```

## What works today (measured on this machine)

| | |
|---|---|
| Machine | Intel Core Ultra 9 185H (6P + 8E + 2LP cores, 22 threads), 32 GB RAM, Intel Arc iGPU, Windows 11 |
| Models | SmolLM2, Llama 3.2, Qwen2.5, Gemma 3 (sliding-window attention), Granite 3.1 MoE (mixture of experts), MiniCPM3 (latent attention) and SmolVLM (reads pictures), as GGUF files |
| Kernels | int8 activations; AVX2 and AVX-VNNI kernels for Q8_0, Q4_0, Q4_K, Q6_K (runtime-detected) |
| 360M generate / read prompt | ~123 / ~364 tok/s on the CPU, ~91 / ~1453 tok/s on the GPU (Part I baseline: ~25 / ~23) |
| 1.7B generate / read prompt | ~44 / ~101 tok/s on the CPU, ~36 / ~411 tok/s on the GPU |
| vs llama.cpp, same laptop and files | generating: tied on the 360M, ~15% slower on larger models at its best CPU settings; reading prompts: 1.8-3.4x slower on the CPU; on the GPU tied on the 360M, ~1.5x slower on larger models. [Full comparison and why](https://hackingsage.github.io/inference-engine/advanced/vs-llamacpp.html) |
| Correctness | token ids match Hugging Face 15/15 and llama.cpp 12/12; next-token probabilities within 0.01 of llama.cpp's on average (7 models); the vision encoder's output checked against llama.cpp's; Q4_K/Q6_K/Q8_0 dequant bit-identical to llama.cpp's gguf-py; batched prefill logits identical to token-by-token |
| Serving | Continuous batching over a paged KV cache with prefix sharing (`engine serve --max-seqs 8`); at 8 clients, median time to first token 11.5 s -> 3.0 s vs one-at-a-time |
| Gateway | OpenAI `/v1/chat/completions` (blocking + streaming, native tool calls), `/v1/models`, `/healthz`, `/metrics` with latency histograms |
| More models | SmolLM2, **Qwen2.5** (1.5B/3B) and **Llama 3.2** (3B): tokenizers match Hugging Face 15/15 on each family; agent evals 29/60 (SmolLM2-1.7B) -> 50/60 (Qwen2.5-3B) -> 52/60 (Llama-3.2-3B) |
| Speculative decoding | `--draft` / `--spec-k`: output identical to greedy (tested); on this CPU it's *slower* (18.9 vs 21.5 tok/s), because verifying k tokens costs ~k steps here; see the book for where it wins |
| Constrained decoding | `--json true` / `response_format: json_object`: a JSON pushdown automaton masks invalid tokens (~1 ms/step); malformed agent replies on 1.7B: 17 -> 0 |
| GPU (Vulkan, `--features vulkan`) | whole forward pass on the Intel Arc iGPU (`engine gpu-generate`), generation logits within ~5e-6 of an exact f32 CPU reference; reads prompts ~4x faster than the CPU using int8 and the integer dot product instruction |
| GPU in the server (`engine serve --gpu 1`) | the GPU reads prompts, the CPU writes answers; 1.7B time to first word: 513-token prompt 7.1 s -> 1.2 s, 4 users at once 8.4 s -> 1.4 s |
| Agent | On 1.7B: solves calculator tasks by using the tool (2/3 in a spot check); prefix caching reuses ~90% of the KV cache per step |

## About

**Inference From Scratch** is a project by **Arul Tripathi**.

Arul conceived it and designed its shape: a Rust inference engine, a Go serving gateway and a Python
agent, plus a book that teaches every line of them. Arul chose each major direction as the project
grew (SIMD kernels and K-quants, continuous batching over a paged KV cache, a Vulkan GPU backend,
constrained decoding, a ChatGPT-style chat app with memory, observability and production deployment),
and tested the results on Arul's own laptop, where every benchmark in the book was measured.

It was built with **Claude** (Anthropic) as an AI pair programmer, which wrote much of the code and
drafted the documentation under Arul's direction.

## Chat app

Run the engine and the gateway (below), then open **http://127.0.0.1:8080/**: a ChatGPT-style chat that
streams answers, keeps your conversations, remembers facts about you across chats (grounded so it can't
invent them), summarizes long chats to fit the context window, and uses a calculator and a clock when
needed. With SmolVLM you can also attach a picture and ask about it. All local.

![The chat app](book/src/advanced/chat-app.png)

How it works: [Making It Feel Like ChatGPT](https://hackingsage.github.io/inference-engine/advanced/chat-app.html).

## Quick start

Prerequisites: Rust (stable), Go ≥ 1.22, Python ≥ 3.11. No other dependencies to run.

```powershell
# 1. Get a model (386 MB)
mkdir models
curl.exe -L -o models/smollm2-360m-instruct-q8_0.gguf https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf

# 2. Build and poke at the engine
cd engine
cargo build --release
./target/release/engine info --model ../models/smollm2-360m-instruct-q8_0.gguf
./target/release/engine generate --model ../models/smollm2-360m-instruct-q8_0.gguf --temperature 0 --prompt "<|im_start|>user`nWhat is the capital of France?<|im_end|>`n<|im_start|>assistant`n"

# 3. Run the stack (three terminals)
./target/release/engine serve --model ../models/smollm2-360m-instruct-q8_0.gguf      # terminal 1
# Vulkan GPU? Build with `--features vulkan` and add `--gpu 1` to the line above (Llama-family models and Gemma 3)
cd ../server; go run . -model smollm2-360m                                            # terminal 2
cd ..; python -m agent "What is 17.5% of 2480?"                                       # terminal 3

# Or talk to the gateway directly
curl.exe -N http://127.0.0.1:8080/v1/chat/completions -d '{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}'
```

## More tools

```powershell
.\engine\target\release\engine bench --model models\smollm2-1.7b-instruct-q4_k_m.gguf   # roofline + prefill/decode speed
$env:IE_KERNELS="float"   # or scalar | avx2 | vnni: compare kernel generations (see book Part II)
cd server; go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat/completions -concurrency 4 -requests 20   # TTFT / latency percentiles
python -m agent.evals --url http://127.0.0.1:8080/v1          # 20-task agent eval suite (add --native-tools for OpenAI-style tool calls)
python -m agent "Read notes.txt" --workspace agent\evals\workspace --trace run.jsonl; python -m agent.trace run.jsonl
python -m agent "Count the words in: hello big world" --mcp "python agent/examples/mcp_echo_server.py"   # MCP tools
```

## Contributing

This is a learning project, and contributing is a good way to learn from it. [CONTRIBUTING.md](CONTRIBUTING.md) shows
how to start. Each [open issue](https://github.com/hackingsage/inference-engine/issues) says what it teaches, where
to begin and when it's done.

## Pictures

```powershell
.\engine\target\release\engine serve --model models\SmolVLM-500M-Instruct-Q8_0.gguf --mmproj models\mmproj-SmolVLM-500M-Instruct-f16.gguf
cd server; go run . -template smolvlm     # then open http://127.0.0.1:8080/ and attach a picture
```

SmolVLM2 2.2B sees much better. Use its two files instead, and start the gateway with `-template smolvlm -image-side 384`.

Other models need their own `-template`: `chatml` (SmolLM2, Qwen2.5, MiniCPM3), `llama3`, `gemma`, `granite`.

## Tests

```powershell
cd engine; cargo test --release                       # kernels, f16, tokenizer rules, sampler
cd server; go test -race ./...                        # gateway against a fake engine
node --test server/webtest/markdown.test.mjs          # the chat page's Markdown renderer (needs Node 20+, no packages)
python -m unittest discover -s agent/tests -t .       # tools sandbox, loop, tracing, evals, MCP (fake LLM)
python engine/tests/check_tokenizer.py models/smollm2-360m-instruct-q8_0.gguf models/tokenizer.json   # diff vs Hugging Face
python engine/tests/check_quants.py models/smollm2-1.7b-instruct-q4_k_m.gguf   # dequant vs llama.cpp's gguf-py
python engine/tests/check_llamacpp.py path\to\llama-server.exe models/smollm2-360m-instruct-q8_0.gguf   # token ids + probabilities vs llama.cpp
```

## CI


`.github/workflows/ci.yml` runs the commands above (minus the three model-dependent scripts) on every push: Rust on Ubuntu and
Windows (plus `--features vulkan`), Go with `-race`, Python 3.11 and 3.13, and the book (`python book/check_links.py`,
`mdbook build book`). There are no models on CI runners, so tests that need one print `skipping` and pass.
`.github/workflows/pages.yml` publishes the book to GitHub Pages on every push to `main`. See the book's "CI and Publishing".

## Repo map

| Path | What | Read first |
|---|---|---|
| `engine/src/gguf.rs` | GGUF parser (mmap, bounds-checked) | the layout comment at the top |
| `engine/src/ops.rs` | f16 decode, quantized dot products, matmul, norms | `dot_row`, `matmul` |
| `engine/src/model.rs` | Llama forward pass, RoPE, GQA, KV cache | `forward` |
| `engine/src/tokenizer.rs` | byte-level BPE, pre-tokenizer, UTF-8 streaming | `encode`, `pretokenize` |
| `engine/src/moe.rs`, `mla.rs`, `vision.rs` | mixture of experts, latent attention, the picture encoder | `route`, `attend`, `encode_pixels` |
| `engine/src/generate.rs` | sampler, generation loop, prefix reuse | `generate` |
| `engine/src/server.rs` | TCP JSON-lines protocol | whole file (short) |
| `server/` | Go gateway: `openai.go`, `template.go`, `gate.go`, `engine.go` | `handleChat` |
| `agent/` | Python agent: `loop.py`, `tools.py`, `llm.py` | `run_agent` |
| `book/` | **the book** (mdBook): chapters pull code straight from the sources | `book/src/SUMMARY.md` |
