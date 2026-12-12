# Architecture

## The life of one request

Follow `python -m agent "What is 6*7?"` through the system:

1. **Agent (Python)** builds `messages = [system prompt with tool docs, user question]` and POSTs
   them to `http://127.0.0.1:8080/v1/chat/completions` (`agent/llm.py`).
2. **Gateway (Go)** (`server/openai.go: handleChat`):
   - caps the body at 1 MiB and decodes JSON (untrusted input),
   - validates roles, `max_tokens`, and **rejects special-token text in content** (injection guard),
   - renders the chat template: messages → one string with `<|im_start|>` markers (`template.go`),
   - waits on the **gate**: one engine slot, bounded queue, 429 when full (`gate.go`),
   - opens a TCP connection to the engine and sends one JSON line (`engine.go`).
3. **Engine (Rust)** (`engine/src/server.rs` → `generate.rs`):
   - tokenizes: special tokens → pre-tokenize → byte map → BPE (`tokenizer.rs`),
   - finds the longest prefix shared with the KV cache and skips those tokens (prefix reuse),
   - runs `Model::forward` per new prompt token (prefill), then samples and runs forward per new
     token (decode), streaming each UTF-8-complete text piece back as `{"token": ...}`,
   - stops at an end-of-generation token, `max_tokens`, or when a write fails (client gone).
4. **Gateway** passes each piece through the **stop filter** (holds back text that might be the start
   of a stop string), then either streams SSE chunks or collects one JSON response.
5. **Agent** parses the first JSON object in the reply. Tool call → runs the tool in its sandbox,
   appends `Observation: ...`, loops. Answer → done.

## Process boundaries and why they're where they are

| Boundary | Protocol | Why |
|---|---|---|
| agent ↔ gateway | HTTP/1.1, OpenAI JSON, SSE | The de-facto standard. Any SDK, any tool (curl, LangChain, Open WebUI) works. |
| gateway ↔ engine | TCP, newline-delimited JSON | Simplest possible thing a Rust program and a Go program can both speak. Easy to debug with `ncat`. See DECISIONS.md #4. |

The engine knows nothing about HTTP, chat formats or users. The gateway knows nothing about tensors.
That separation is what lets you swap either side: llama.cpp's server could replace the engine, or a
Python FastAPI app could replace the gateway, and the other side wouldn't notice.

## Concurrency model

- **Engine:** one request at a time (one KV cache). *Within* a request, rayon parallelizes each
  matmul across rows and attention across heads, so all 22 threads work on one token.
- **Gateway:** one goroutine per HTTP connection (net/http default). The gate serializes access to
  the engine; `context` cancellation propagates a client disconnect into closing the engine socket.
- **Agent:** sequential; one LLM call per step.

The obvious next step is **continuous batching** (milestone M7): many sequences share each forward
pass, turning matrix-vector products into matrix-matrix ones. That's how vLLM and TGI get 10-100×
throughput, and it changes the engine protocol and the gate.

## Memory

For SmolLM2-360M, Q8_0, ctx 4096:

| What | Size | Where |
|---|---|---|
| Weights | 386 MB | mmap'd file: the OS page cache, shared and loaded lazily |
| KV cache | 2 × 32 layers × 4096 pos × 320 (5 KV heads × 64) × 4 B = 320 MiB | `State` (f32) |
| Activations | < 1 MB | `State` |

KV cache formula: `2 × n_layers × ctx × n_kv_heads × head_dim × bytes`. Grouped-query attention (5 KV
heads instead of 15) cuts it 3×. f16 or int8 KV would cut it another 2-4× (exercise).
