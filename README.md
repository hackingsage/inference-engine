# Inference Engine: a learning journey

An LLM serving stack built from scratch, in three languages, each doing what it's best at:

```
 ┌───────────────────────┐   HTTP + SSE    ┌──────────────────────┐  TCP, JSON lines  ┌───────────────────────────┐
 │  agent/  (Python)     │ ──────────────► │  server/  (Go)       │ ────────────────► │  engine/  (Rust)          │
 │  tool-using ReAct     │  OpenAI API     │  OpenAI-compatible   │  {"prompt": ...}  │  GGUF loader, BPE         │
 │  loop, safe tools     │ ◄────────────── │  gateway: validation,│ ◄──────────────── │  tokenizer, Llama forward │
 │                       │  chat.completion│  queue, SSE, metrics │  {"token": ...}   │  pass, KV cache, sampler  │
 └───────────────────────┘                 └──────────────────────┘                   └───────────────────────────┘
```

Everything here is a **reference implementation**: complete, working, heavily commented. The plan is
that you study each piece and then **rebuild it yourself**, milestone by milestone. Start with
[docs/JOURNEY.md](docs/JOURNEY.md).

## What works today (measured on this machine)

| | |
|---|---|
| Machine | Intel Core Ultra 9 185H (6P + 8E + 2LP cores, 22 threads), 32 GB RAM, Intel Arc iGPU, Windows 11 |
| Model | SmolLM2-360M-Instruct, Q8_0 GGUF (386 MB) |
| Decode speed | ~16 tok/s at 22 threads (10 tok/s at 4). Scales with threads → **compute-bound**, see milestone M3 |
| Prefill | ~65 ms/token (token-at-a-time; batched prefill is milestone M4) |
| Tokenizer | Matches Hugging Face `tokenizers` token-for-token on 11/11 tricky inputs |
| Gateway | OpenAI `/v1/chat/completions` (blocking + streaming), `/v1/models`, `/healthz`, `/metrics` |
| Agent | Tool loop works; prefix caching reuses ~90% of the KV cache per step. **The 360M model is too weak to be a reliable agent**: it calls the tool correctly, then garbles the final answer. Bigger model = milestone M5. |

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
cd ../server; go run . -model smollm2-360m                                            # terminal 2
cd ..; python -m agent "What is 17.5% of 2480?"                                       # terminal 3

# Or talk to the gateway directly
curl.exe -N http://127.0.0.1:8080/v1/chat/completions -d '{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}'
```

## Tests

```powershell
cd engine; cargo test --release                       # kernels, f16, tokenizer rules, sampler
cd server; go test -race ./...                        # gateway against a fake engine
python -m unittest discover -s agent/tests -t .       # tools sandbox, agent loop with a fake LLM
python engine/tests/check_tokenizer.py models/smollm2-360m-instruct-q8_0.gguf models/tokenizer.json   # diff vs Hugging Face
```

## Repo map

| Path | What | Read first |
|---|---|---|
| `engine/src/gguf.rs` | GGUF parser (mmap, bounds-checked) | the layout comment at the top |
| `engine/src/ops.rs` | f16 decode, quantized dot products, matmul, norms | `dot_row`, `matmul` |
| `engine/src/model.rs` | Llama forward pass, RoPE, GQA, KV cache | `forward` |
| `engine/src/tokenizer.rs` | byte-level BPE, pre-tokenizer, UTF-8 streaming | `encode`, `pretokenize` |
| `engine/src/generate.rs` | sampler, generation loop, prefix reuse | `generate` |
| `engine/src/server.rs` | TCP JSON-lines protocol | whole file (short) |
| `server/` | Go gateway: `openai.go`, `template.go`, `gate.go`, `engine.go` | `handleChat` |
| `agent/` | Python agent: `loop.py`, `tools.py`, `llm.py` | `run_agent` |
| `docs/JOURNEY.md` | **the learning path**: milestones, exercises, reading | start here |
| `docs/ARCHITECTURE.md` | how a request flows through all three processes | |
| `docs/DECISIONS.md` | every major choice: why, alternatives, trade-offs | |
| `docs/concepts/` | deep dives: transformers, tokenization, quantization, serving, agents, Vulkan | |
| `PROGRESS.md` | your progress log | update every session |
