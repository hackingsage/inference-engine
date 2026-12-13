# Where to Go Next

> **You'll learn:** which projects build naturally on this codebase, in roughly increasing order of
> difficulty, where each one plugs in, how you'd *test* each one, and how the work you've done maps
> onto real engineering roles.

You've built something most people only use: a tokenizer, a transformer, SIMD kernels, a batching
scheduler with a paged cache, an OpenAI-compatible gateway, an agent with evals, and the start of a
GPU backend. The best next step is to keep going *in this codebase*, because you know every line of
it. Each project below names the file it starts in and, just as important, the test that will tell
you it works. If you can't say how you'll test a change, you're not ready to make it.

> [!IMPORTANT]
> **Pause and predict**
>
> Before reading on: which single change would make *decode* on the 1.7B model faster, given that
> Part II measured it at about half of the memory roofline? (Think about what decode is limited by.)

Hold your answer. Two of the projects below attack exactly that limit from different sides.

## 1. Finish the drafts

The table of contents has three chapters with no page yet: **Constrained Decoding** (Part IV),
**Designing the Backend Seam** and **The Whole Forward Pass on the GPU** (Part V). They're the
nearest projects: the surrounding code already exists.

- *Constrained decoding*: at each step, mask the logits of tokens that would make the output invalid
  JSON before sampling. Starts in `engine/src/generate.rs` (the sampler). Test: a scripted grammar
  plus a fake logit vector that *prefers* an invalid token; assert it's never sampled. Then rerun the
  eval suite and see whether the "unparseable reply" retries disappear.
- *The GPU forward pass*: Part V already runs Q8_0, Q4_K and Q6_K mat-vecs and one whole layer on the
  GPU. The seam is a trait the CPU and GPU both implement, so `model.rs` doesn't care which runs.
  Test: the same equivalence test as `prefill_matches_token_by_token`, with the GPU as the fast path.

## 2. Speculative decoding

Decode reads all the weights to produce one token. A **small draft model** (the 360M) guesses the
next *k* tokens cheaply; the **target model** (the 1.7B) then checks all *k* in one batched pass,
which costs about the same as one decode step because it's still one read of the weights. Every
guess the target agrees with is a free token.

You already have the pieces: two models from the same SmolLM2 family (check first that their
vocabularies match: the engine prints `vocab` when it loads a model), and batched prefill that
processes many tokens per weight read. What's missing: `forward_prefill` returns the logits of the
*last* position only, and verification needs them for every drafted position. Then the rule is: accept
drafted tokens while they match the target's greedy choice, take the target's token at the first
mismatch, and roll the KV cache back to that point.

> [!TIP]
> **The test writes itself**
>
> With greedy sampling, speculative decoding must produce **exactly** the same text as the target
> model alone. That's an equivalence test in the style of `concurrent_greedy_matches_sequential`, and
> it's bit-exact or it's a bug. Write it before the feature. The speedup depends on the acceptance
> rate, so measure it with `engine bench`-style timing and report both numbers.

Read: Leviathan et al., 2023, *Fast Inference from Transformers via Speculative Decoding*, and Chen
et al., 2023, *Accelerating Large Language Model Decoding with Speculative Sampling* (the version
that also works with temperature > 0).

## 3. A smaller KV cache: f16, then int8

`PagedKv` in `engine/src/kv.rs` stores keys and values as `Vec<f32>`. Storing them as f16 halves
the cache's memory (twice as many concurrent sequences, or twice the context, in the same RAM) and
halves the bytes attention reads per token. int8 with a per-block scale quarters it, using the same
quantize-a-block idea as the Q8_0 activations in Part II.

Test plan: first, max logit difference against the f32 cache, the way `prefill_matches_token_by_token`
does it (expect small but nonzero). Second, because "small logit differences" isn't the same as
"answers still right", rerun the agent eval suite with `--repeat 3` and compare success rates. That's
the two-level test from [Testing Strategy](testing.md): a tolerance check for the numbers, an eval
for the behavior.

Read: Hooper et al., 2024, *KVQuant*, and Liu et al., 2024, *KIVI*: why keys and values want
different quantization axes.

## 4. More quantization formats: Q5_K, then IQ

The engine reads F32, F16, BF16, Q8_0, Q4_0, Q4_K and Q6_K. **Q5_K** is the natural next one: it's
Q4_K's layout plus one extra high bit per weight, so the Q4_K code and the Q6_K high-bit handling
together contain everything you need.

The workflow is the one you already know from [K-Quants and a Bigger Model](../perf/kquants.md):

1. Add the type to `DType` in `gguf.rs` and a scalar dequantizer.
2. Download a Q5_K_M GGUF and run `engine/tests/check_quants.py` on it. It compares *every tensor
   type in the file* against llama.cpp's `gguf` package, so the new type is covered automatically.
3. Write the scalar dot product in `quant.rs`, then the AVX2 version in `simd.rs`, and add one line
   to the `cases` table in `simd_kernels_match_scalar`.

The **IQ** formats (IQ2_XS, IQ3_S, IQ4_XS, ...) are a real step up: instead of plain integers,
groups of weights index into fixed lookup tables ("grids"), so the kernel becomes a gather. Read
llama.cpp's `ggml-quants.c` for the tables and treat it, again, as the differential reference.

## 5. A radix-tree prefix cache

Our prefix cache identifies each **full 16-token block** by a hash chain. That's simple and it works,
but it has two limits you can see in `kv.rs`: a shared prefix is only reused in whole blocks (the
last partial block is always recomputed), and finding a match means hashing the prompt block by
block from the start.

SGLang's **RadixAttention** keeps a radix tree (a compressed trie) keyed by token sequences, whose
nodes point at KV blocks. Matching is a walk down the tree; eviction removes least-recently-used
*leaves*, so a common system prompt near the root survives while old conversation tails go first.

Test: keep `alloc_release_and_prefix_reuse` passing (rewritten for the new API), add a property test
("for random prompt sets, the cached-token count is never more than the true longest common
prefix"), and rerun `concurrent_greedy_matches_sequential`: caching must never change the output.

Read: Zheng et al., 2024, *SGLang: Efficient Execution of Structured Language Model Programs*.

## 6. Many devices: tensor and pipeline parallelism

You have one CPU and one integrated GPU, so you can't *run* multi-GPU inference here. You can learn
the ideas, and even simulate them.

- **Tensor parallelism** (Megatron-LM style): split each weight matrix across devices. The first
  matmul of the MLP is split by output columns, the second by input rows, so each device works
  independently and one **all-reduce** (sum across devices) per block brings the results together.
  Attention splits naturally by heads, which you already parallelize across threads.
- **Pipeline parallelism**: device 1 runs layers 0-11, device 2 runs layers 12-23, and you keep both
  busy by feeding them different micro-batches.

> [!TIP]
> **Try it on the CPU**
>
> Simulate two-way tensor parallelism in `model.rs`: split one MLP's matmuls into two halves, run
> them as if on separate devices, and "all-reduce" by adding the partial outputs. The equivalence
> test is the same one as always: logits must match the unsplit model within float tolerance. You'll
> then understand exactly where the communication goes, which is the whole game on real clusters.

Read: Shoeybi et al., 2019, *Megatron-LM*; Pope et al., 2022, *Efficiently Scaling Transformer
Inference*.

## 7. Contribute upstream

Everything in this book has a production-grade counterpart, and they all take contributions:

| Project | Language | Where your knowledge maps |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | C/C++ | GGUF, K-quants, CPU SIMD kernels, Vulkan backend |
| [vLLM](https://github.com/vllm-project/vllm) | Python, CUDA | continuous batching, paged KV, prefix caching, OpenAI server |
| [candle](https://github.com/huggingface/candle) | Rust | tensor ops, quantized models in Rust, GGUF loading |
| [SGLang](https://github.com/sgl-project/sglang) | Python | radix prefix cache, constrained decoding |

How to start without getting lost:

1. Build it and run its tests locally. If that takes you a day, that's normal; write down what
   was confusing, because fixing *that* in the docs is a fine first contribution.
2. Read the contributing guide and a few merged pull requests, to learn what reviewers ask for.
3. Pick a small issue labeled for newcomers, or a bug you hit yourself. Reproduce it first.
4. Bring evidence. A kernel change comes with a correctness test against the scalar path and
   before/after benchmarks with the machine described: exactly what this book has trained you to do.

> [!WARNING]
> **Common mistake: the giant first PR**
>
> "I rewrote the scheduler" from a stranger is almost impossible to review, so it sits. A 30-line fix
> with a test and a clear description gets merged, and gets you the reviewer's trust for the next one.

## 8. The reading list

The [Reading List](../appendix/reading.md) collects the primary sources behind each part. To go
further than this book, the papers named above in this chapter, plus two that change how you think
about attention on real hardware: Dao et al., 2022, *FlashAttention* (attention as an IO problem),
and Shazeer, 2019, *Fast Transformer Decoding: One Write-Head is All You Need* (multi-query
attention, the ancestor of the GQA you implemented).

## What this project says about you

When someone asks what you can do, "I followed a book" undersells it. Here's what you actually
practiced, and the roles that do this work day to day:

| You did | Skill | Roles |
|---|---|---|
| GGUF parser, tokenizer, forward pass from the papers | reading specs and papers into working code | ML systems / inference engineer |
| roofline, profiling, SIMD, threads, quantization | performance engineering with measurements | performance engineer, inference engineer, HPC |
| Vulkan compute shaders, memory types, timestamps | GPU programming below the framework level | GPU / compute engineer |
| scheduler, paged KV, prefix sharing | resource management under concurrency | inference serving / ML infrastructure engineer |
| Go gateway: SSE, backpressure, 429s, metrics, load tests | building and operating network services | backend / platform engineer, SRE |
| agent, tool sandbox, evals, tracing, MCP | making unreliable components useful and safe | applied AI / agent engineer |
| equivalence and differential tests, CI, a published book | verification and communication | every role above |

> [!NOTE]
> **What could be different**
>
> You could go deep instead of broad: pick one row and spend months there. Both paths work. Breadth
> made you dangerous in a design review ("what happens to the KV cache when this request is
> cancelled?"); depth is what gets one hard thing shipped. Most careers alternate.

In an interview, the strongest material is in the [Decision Log](../appendix/decisions.md) and the
measured tables: "the SIMD kernels made decode 1.7× faster, but we were still at ~20% of the
roofline, and the bottleneck turned out to be threading overhead" is a far better answer than a
list of technologies. Explain a decision, its alternative, and what you measured.

## Exercises

1. Pick one project from this chapter. Before writing code, write the test plan: the equivalence or
   differential test, the eval (if behavior can change), and the benchmark. Then build it.
2. Answer the pause-and-predict at the top: which projects here make decode faster, and why?
3. Find one open issue in llama.cpp, vLLM or candle that touches something this book covered. Read
   the code involved and write a paragraph on how you'd approach it.
4. Write the three-sentence summary from [How to Read This Book](../start/how-to-read.md), for the
   whole book this time.

<details>
<summary><b>Solution hints</b></summary>

1. A good plan names its oracle (what it compares against), its tolerance (and why that tolerance),
   and what "faster" will be measured as, on which model and with how many threads.
2. Decode is limited by reading the weights. **Speculative decoding** gets more tokens per weight
   read; **Q5_K/IQ quants** (smaller weights) and the **f16/int8 KV cache** (fewer attention bytes,
   which matter more as context grows) shrink the reads. The radix cache speeds up *prefill* of
   shared prefixes, not decode.
3. Look for issues mentioning a quant type, a CPU kernel, the Vulkan backend (llama.cpp), prefix
   caching or scheduling (vLLM, SGLang), or GGUF loading (candle).
4. There's no hint for this one. It's yours.

</details>

That's the end of the book. Thank you for reading it with the code open. Now go build the next thing.
