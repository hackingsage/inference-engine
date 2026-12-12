# The Journey

You have a working reference stack. The learning happens when you **rebuild it** and then **push past
it**. Paced for roughly 5 hours a week; each milestone takes 1-3 weeks. Don't skip the "done when"
checks: they make sure you actually understood the milestone rather than just finished it.

## How to work

1. **Freeze the reference.** `git init`, commit, then `git tag reference`. It's your oracle from then on.
2. **Rebuild alongside it**, not on top of it: e.g. `cargo new engine-mine` and diff its outputs (token
   ids, logits, generated text) against `engine/`. Differential testing against a known-good
   implementation is how real inference engines get validated (llama.cpp is checked against HF transformers).
3. **Read the reference only after you've tried for real.** When stuck, use this ladder: re-read the
   concept doc, then read the reference's *comments only*, then read its code.
4. **Measure everything.** Every performance claim needs a before/after number in `PROGRESS.md`.
5. **Write it down.** After each milestone, write 5 lines in `PROGRESS.md`: what surprised you, and
   what you'd do differently. These become blog posts and interview answers.

---

## M0: Orientation (1 week)

- Run every command in the README. Run all four test suites.
- `engine info` on the model: find `head_count_kv`. Why 5 and not 15? (→ concepts/transformer.md, GQA)
- `engine tokenize` on "Hello world", " Hello world" and "hello world". Why are these all different?
- Run the thread sweep yourself: `--threads 4/8/16/22`. Record the numbers.
- Install a profiler: [samply](https://github.com/mstange/samply) (`cargo install samply`, works on
  Windows) or Intel VTune (free, and excellent on your Intel CPU). Profile `engine generate`.
  **Done when:** you can name the top 3 functions by CPU time and explain why they're on top.

## M1: Rebuild the GGUF parser (Rust): binary formats, mmap, untrusted input

- Build `info`. Skim the spec first ([gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)).
- Learn: little-endian, alignment/padding, why mmap is O(1) to "load" (page faults, the page cache),
  and why a parser of untrusted files must bounds-check everything.
- **Done when:** your `info` output matches the reference, and your parser returns an error (doesn't
  panic or hang) on a file truncated at 100 random offsets. Write that fuzz loop yourself.
- *What could be different:* `std::fs::read` + parse (simpler, but uses 2× memory); `cargo fuzz`
  (coverage-guided fuzzing: try it).

## M2: Rebuild the tokenizer: strings are bytes, Unicode, BPE

- Read concepts/tokenization.md. Implement byte map → pre-tokenizer → BPE → special tokens → decode.
- **Done when:** `engine/tests/check_tokenizer.py` passes against *your* binary, plus 10 cases you add
  (Hindi, Chinese, code, a 10 KB file).
- Stretch: replace the O(n²) merge loop with a priority queue and benchmark on a 1 MB text file.
- Stretch: implement Llama 3's pre-tokenizer regex and test against Llama-3.2-1B's tokenizer.json.

## M3: Rebuild the forward pass and sampler: the transformer, for real

- Read concepts/transformer.md and Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) `run.c`.
- Build: dequant + matmul, RMSNorm, RoPE, attention with KV cache, SwiGLU, sampling.
- **Done when:** with `--temperature 0`, your engine produces the *same tokens* as the reference for 5
  prompts. Then dump the logits of the first step from both and check max |diff| < 1e-3.
- Debug tip: when outputs diverge, compare intermediate activations layer by layer (print the first 5
  values of `x` after each layer). The first layer that differs contains the bug.

## M4: Performance I: SIMD, integer dot products, threads (the core systems milestone)

Baseline: ~16 tok/s, and speed scales with threads, so we're **compute-bound**. The Q8_0 dot product
converts every int8 to f32 before multiplying. llama.cpp instead quantizes the *activation* vector to
Q8 once, then does int8×int8→int32 dot products (AVX2 `_mm256_maddubs_epi16`, or AVX-VNNI
`vpdpbusd` on your CPU), applying scales once per block.
- Learn: `std::arch::x86_64` intrinsics, `#[target_feature]`, what VNNI is, how to read compiler
  output ([godbolt.org](https://godbolt.org), `cargo asm`), and the roofline model.
- Learn: hybrid CPUs. Your 185H has P-cores, E-cores and LP E-cores; rayon's even split makes P-cores
  wait for E-cores. Try `--threads 6` vs 16 vs 22 and explain the curve. Try `with_min_len` values.
- **Done when:** ≥2× decode tok/s with identical greedy output. Then compute your achieved GB/s
  vs your RAM's bandwidth. Are you memory-bound now?
- *What could be different:* portable SIMD (`std::simd`, nightly), relying only on auto-vectorization.

## M5: Performance II: batched prefill, K-quants, a bigger model

- Prefill processes the prompt one token at a time (~65 ms/token). Process all prompt tokens at once:
  the matmul becomes matrix × matrix and each weight byte is reused N times, so you become compute-bound
  in a good way. Learn cache blocking/tiling (the classic GEMM optimization).
- Implement Q4_K and Q6_K (read `ggml-quants.c`: `dequantize_row_q4_K`) and load
  `smollm2-1.7b-instruct-q4_k_m.gguf`. **This is what makes the agent actually work.**
- **Done when:** prefill ≥5× faster per token than decode; the 1.7B model runs; the agent solves the
  README's question.

## M6: The gateway, rebuilt and load-tested (Go)

- Rebuild `server/` yourself: routing, validation, template, stop filter, gate, SSE.
- Write a load generator in Go: N goroutines firing requests; measure **TTFT** (time to first token)
  and tokens/s, p50/p95/p99. Watch the queue fill up and the 429s start. That's queueing theory in practice.
- Add a latency histogram to `/metrics`; scrape it with Prometheus + Grafana (Docker) if you like.
- Stretch: replace JSON-lines with **gRPC** (protobuf schema, `tonic` in Rust, `grpc-go`). Compare.
- *Learn:* `context` propagation, goroutine leaks (`go test -race`, `pprof` goroutine profile), backpressure.

## M7: Constrained decoding: make small models reliable

- At each step, mask out logits of tokens that would make the output invalid JSON (or not match a
  schema). The model *cannot* produce broken tool calls. This is how llama.cpp grammars, Outlines and
  OpenAI structured outputs work.
- Build: a JSON state machine in the sampler, then a `"format": "json"` field in the protocol, then use it in the agent.
- **Done when:** the 360M model produces 100/100 parseable agent actions.

## M8: Agent engineering (Python)

- **Evals first:** write 20 tasks with checkable answers, then a script that reports success rate,
  steps, and tokens per task. Every agent change gets measured against it. This is the main thing that
  separates agent *engineering* from prompt fiddling.
- Native tool calling: support `tools`/`tool_calls` in the gateway (template work) and the agent.
- Tracing: log every step as JSON lines; build a tiny viewer.
- Tools: an MCP client, so any MCP server's tools plug in. A "run Python in a sandbox" tool (subprocess
  with a timeout in a throwaway directory; think hard about what "sandbox" really means).
- Patterns to try and *measure*: planning before acting, reflection/self-critique, memory summarization.

## M9: Continuous batching and paged attention

- Read the vLLM paper ([Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)) and Orca (iteration-level scheduling).
- Engine: multiple sequences, each with its own KV pages; every forward step processes one token from
  each active sequence. Protocol: request ids, multiplexed streams. Gateway: N slots, not 1.
- **Done when:** 8 concurrent clients get > 4× the total throughput of 1.

## M10: Vulkan backend (Intel Arc iGPU)

Follow concepts/vulkan-roadmap.md: SDK → vector-add compute shader → Q8_0 mat-vec shader → diff
against CPU → run the full forward pass on the GPU → measure. Expect prefill to win big and decode to
win little (shared memory bandwidth). Explain *why* with numbers.

## M11: Ship it

GitHub repo, CI (GitHub Actions: `cargo test`, `go test -race`, `unittest` on push), a demo GIF, a
"why this exists" README, `CONTRIBUTING.md`, a few good-first-issues, and a blog post per milestone you
found hard. Then contribute something small upstream (llama.cpp, a Rust ML crate, an MCP server).

---

## Reading list (primary sources)

| Topic | Source |
|---|---|
| Transformers | Vaswani et al. 2017 "Attention Is All You Need"; Karpathy "Let's build GPT" (video) |
| Llama specifics | RMSNorm (Zhang & Sennrich 2019), RoPE (Su et al. 2021, RoFormer), SwiGLU (Shazeer 2020), GQA (Ainslie et al. 2023) |
| Inference code | llama2.c `run.c`; llama.cpp `src/llama-model.cpp`, `ggml/src/ggml-cpu/` |
| Quantization | `ggml/src/ggml-quants.c`; "LLM.int8()" (Dettmers 2022); GPTQ; AWQ |
| Performance | *Computer Systems: A Programmer's Perspective* ch. 5-6; "What Every Programmer Should Know About Memory" (Drepper); Intel Intrinsics Guide |
| Serving | vLLM/PagedAttention paper; Orca paper; "How continuous batching enables 23x throughput" (Anyscale blog) |
| Go | *The Go Programming Language*; Go blog: "Go Concurrency Patterns: Context", "Pipelines and cancellation" |
| Agents | ReAct (Yao et al. 2022); Anthropic "Building effective agents"; OWASP Top 10 for LLM Apps (prompt injection) |
| Vulkan | vulkan-tutorial.com (compute chapter); "Vulkan Compute for People" (Lin); the Vulkan spec, synchronization chapter |
