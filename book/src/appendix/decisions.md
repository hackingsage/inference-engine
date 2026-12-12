# Decision Log

Every significant design choice in this project, in the format engineers call an **ADR**
(Architecture Decision Record): **context → decision → why → alternatives → consequences**.
The chapters explain these decisions as they come up; this page collects them in one place.
When you disagree with one (and you should, sometimes), write your own entry.

---

## 1. Three languages, three processes

**Context.** You asked for Rust inference, a Go server, and Python agents, and to learn systems engineering.

**Decision.** Three separate processes connected by network protocols, not one binary with FFI.

**Why.** Each language does what its ecosystem is built for:
- *Rust* for the hot loop: no GC pauses, explicit memory layout, SIMD-friendly, memory-safe.
- *Go* for the network edge: goroutines, `context` cancellation, `net/http`, a stdlib built for
  servers (Kubernetes, Docker and etcd are Go for this reason).
- *Python* for orchestration: fast iteration, and it's where the AI/agent ecosystem lives.

Separate processes also teach a real production pattern (llama.cpp server + LiteLLM gateway, or
vLLM engine + API server), and failure isolation: an engine crash doesn't take down the gateway.

**Alternatives.**
- *cgo/FFI* (Go calls Rust as a C library): no network hop, but FFI is painful (panics across the
  boundary, ownership of buffers, cgo build complexity on Windows). Worth doing once as an exercise.
- *All Rust* (axum for HTTP): fewer moving parts. You'd learn less Go.
- *All Python + PyTorch*: what most people do. You'd learn nothing about how inference really works.

**Consequences.** More processes to start; a protocol to keep in sync; a localhost TCP hop (~50 µs,
irrelevant next to 60 ms per token).

---

## 2. CPU first, Vulkan later

**Context.** No NVIDIA GPU. An Intel Arc iGPU (Xe-LPG, Meteor Lake) with Vulkan 1.4, sharing system RAM.

**Decision.** A correct, measurable CPU engine first. Vulkan comes later, at the `matmul` seam (see Part V).

**Why.** GPU code is hard to debug. A CPU reference gives you a ground truth to diff GPU output
against, kernel by kernel. Also, on an iGPU *sharing the same RAM*, the speedup for single-stream
decode is bounded by memory bandwidth, which both sides share. The big win is prefill and batching,
which come later anyway.

**Alternatives.** `wgpu` (portable, WGSL, no SDK, but hides Vulkan concepts); raw `ash` + GLSL
(deepest learning, most boilerplate); `vulkano` (safe wrapper, in between). SYCL/oneAPI (Intel's
native stack, not Vulkan). The roadmap doc compares them.

**Consequences.** No trait or abstraction for backends exists yet. That's deliberate: you'll design
it once you know what a second backend actually needs, instead of guessing now.

---

## 3. GGUF files, Llama architecture, byte-level BPE

**Decision.** Load GGUF (llama.cpp's format). Support `general.architecture = llama` and
`tokenizer.ggml.model = gpt2`. Tensor types: F32, F16, BF16, Q8_0, Q4_0.

**Why.** GGUF is self-contained (weights + config + tokenizer + chat template in one mmap-able file)
and it's what the local-LLM world actually ships. Llama-architecture covers SmolLM2, Llama 2/3,
TinyLlama, Mistral 7B and many fine-tunes. Q8_0 and Q4_0 are the simplest block quantizations to
understand fully.

**Alternatives.** *safetensors + tokenizer.json* (the Hugging Face standard: separate files, no
quantization). *llama2.c `.bin`* (simplest of all, toy models only). *ONNX* (graph format, a whole
different engine design).

**Consequences / known gaps.** Not supported yet: K-quants (Q4_K_M is the most popular download), so
the official SmolLM2-1.7B GGUF won't load. Also missing: SentencePiece tokenizers, Llama 3's exact
pre-tokenizer regex, and Qwen2 (Q/K/V biases). Each is a journey exercise.

---

## 4. Engine protocol: newline-delimited JSON over TCP

**Decision.** One JSON line in, a stream of JSON lines out, one request per connection.

**Why.** Trivial to implement in any language, human-readable (`ncat 127.0.0.1 7070` and type JSON),
and streaming falls out naturally. Closing the socket *is* the cancel signal.

**Alternatives.**
- *gRPC* (protobuf + HTTP/2): typed schema, codegen, built-in streaming and deadlines. The production
  choice (vLLM, Triton) and a great upgrade exercise. Costs a codegen toolchain.
- *HTTP inside the engine*: then the gateway is just a proxy, which blurs the separation.
- *Shared memory / Unix sockets*: faster, but the hop isn't the bottleneck.

**Consequences.** Cancellation is lazy: the engine notices only on its next write, i.e. one token
later. No multiplexing, so continuous batching will need a protocol change (request ids).

---

## 5. Gateway uses only Go's standard library

**Decision.** `net/http` with method-aware routing (Go 1.22+), `log/slog`, hand-written Prometheus
text metrics. No gin, echo, or chi.

**Why.** Modern `net/http` covers routing, and writing SSE and metrics by hand shows they're just
text formats. You can read every line of the gateway.

**Alternatives.** chi (minimal, idiomatic), gin/echo (batteries included), `prometheus/client_golang`
(histograms, the real thing: add it when you want latency histograms).

**Consequences.** No latency histograms yet. A good exercise: add a p50/p95 time-to-first-token metric.

---

## 6. Agent with no framework

**Decision.** A ~60-line ReAct loop with JSON actions embedded in the text, stdlib HTTP, sandboxed tools.

**Why.** LangChain, LangGraph, CrewAI, the OpenAI Agents SDK and others all wrap this loop. Once you've
written it, you can judge what a framework buys you (tracing, retries, state machines, MCP tool
discovery) instead of treating it as magic. Text-embedded JSON works with *any* model; native
tool-calling APIs need server support we haven't built.

**Alternatives.** Native tool calling (`tools` / `tool_calls` in the OpenAI API, which needs gateway +
template support: exercise). Grammar-constrained decoding (the engine *forces* valid JSON: the
best fix for small models, milestone M6). An MCP client for tools.

**Consequences.** Small models break the format often. The loop's correction message and the
few-shot example in the system prompt are the mitigations; constrained decoding is the cure.

---

## 7. Dependency policy

**Rule.** Add a dependency only when writing it yourself teaches little and costs a lot.

| Dependency | Why it earns its place | What you'd write instead |
|---|---|---|
| `memmap2` | Cross-platform mmap is OS-specific `unsafe` (`CreateFileMapping` / `mmap`) | `std::fs::read` (copies the whole model into RAM) |
| `rayon` | Work-stealing thread pool, correct and fast | `std::thread::scope` + manual chunking (**a good exercise!**) |
| `serde`, `serde_json` | JSON escaping and parsing is fiddly and security-relevant | hand-rolled parser (no) |

Written by hand on purpose: f16 conversion, argument parsing, the tokenizer, the PRNG, all the math.

---

## 8. Security boundaries

Things treated as untrusted, and what guards them:

| Input | Guard | Where |
|---|---|---|
| Model file | Every offset/length bounds-checked, array counts capped by file size | `gguf.rs` |
| Engine request | 4 MiB read cap, param clamping | `server.rs` |
| HTTP body | 1 MiB `MaxBytesReader`, role validation, `max_tokens` range | `openai.go` |
| Message content | Reject special-token text (stops users forging system turns) | `template.go` |
| Gateway exposure | Binds `127.0.0.1` by default, no auth: don't expose it without adding auth | `main.go` |
| Model output → tools | No `eval`, AST-whitelisted calculator, file access confined to workspace | `tools.py` |

The last row is the core lesson of agent security: **the model's output is attacker-controlled** the
moment it reads any external text (a web page, a file, an email). That's indirect prompt injection.
