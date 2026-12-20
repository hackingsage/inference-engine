# Summary

[Welcome](README.md)

# Getting Started

- [How to Read This Book](start/how-to-read.md)
- [Setting Up Your Machine](start/setup.md)
- [The Big Picture: One Question, Three Programs](start/big-picture.md)

# Part I: The Engine (Rust)

- [Bytes on Disk: The GGUF Format](engine/gguf.md)
- [Text to Numbers: Tokenization](engine/tokenizer.md)
- [The Math Kernels](engine/kernels.md)
- [The Transformer, One Token at a Time](engine/transformer.md)
- [Choosing the Next Token: Sampling](engine/sampling.md)
- [The Generation Loop and the KV Cache](engine/generation.md)

# Part II: Making It Fast (CPU)

- [Measure First: Profiling and the Roofline](perf/measure.md)
- [SIMD and Integer Dot Products](perf/simd.md)
- [Threads on a Hybrid CPU](perf/threads.md)
- [Batched Prefill: From Mat-Vec to Mat-Mat](perf/prefill.md)
- [K-Quants and a Bigger Model](perf/kquants.md)
- [Kernel Engineering: Chasing the Roofline](advanced/kernels.md)

# Part III: Serving (Go)

- [The Engine Protocol](serving/protocol.md)
- [An OpenAI-Compatible Gateway](serving/gateway.md)
- [Streaming, Stop Strings and Cancellation](serving/streaming.md)
- [Continuous Batching](serving/continuous-batching.md)
- [A Paged KV Cache](serving/paged-kv.md)
- [Load Testing and Latency Percentiles](serving/load-testing.md)

# Part IV: Agents (Python)

- [The Agent Loop](agents/agent-loop.md)
- [Tools and Security](agents/tools-security.md)
- [Evals and Tracing](agents/evals-tracing.md)
- [Native Tool Calling](agents/native-tools.md)
- [Constrained Decoding](agents/constrained.md)
- [MCP: Tools From Anywhere](agents/mcp.md)

# Part V: The GPU (Vulkan)

- [How a GPU Thinks](gpu/how-a-gpu-thinks.md)
- [Vulkan From Zero: Your First Compute Shader](gpu/vulkan-first-shader.md)
- [Matrix-Vector on the GPU](gpu/matvec.md)
- [Q6_K, GPU Timestamps and One Whole Layer](gpu/q6k-and-timing.md)
- [Designing the Backend Seam](gpu/backend-seam.md)
- [The Whole Forward Pass on the GPU](gpu/gpu-forward.md)
- [Making the GPU Win: Batched Prefill and Tiled Attention](advanced/gpu-batched.md)

# Part VI: Shipping

- [Testing Strategy](ship/testing.md)
- [CI and Publishing](ship/ci.md)
- [Where to Go Next](ship/next.md)

# Part VII: Advanced

- [Making It Feel Like ChatGPT](advanced/chat-app.md)
- [More Models: Llama 3 and Qwen2.5](advanced/models.md)
- [Mixture of Experts](advanced/moe.md)
- [Attention That Scales: Windows and Latents](advanced/attention-scales.md)
- [Teaching It to See](advanced/vision.md)
- [Speculative Decoding](advanced/speculative.md)
- [How Good Is It? Measuring Against llama.cpp](advanced/vs-llamacpp.md)
- [Observability: Traces Through Three Languages](advanced/observability.md)
- [Deploying Like Production](advanced/deploy.md)

---

[Glossary](appendix/glossary.md)
[Decision Log](appendix/decisions.md)
[Reading List](appendix/reading.md)
