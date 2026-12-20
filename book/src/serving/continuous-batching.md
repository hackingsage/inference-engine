# Continuous Batching

> **Source:** `engine/src/scheduler.rs`, `engine/src/batch.rs` · **You'll learn:** why one-at-a-time
> serving wastes the hardware, static vs. continuous (iteration-level) batching, chunked prefill,
> admission control with memory reservation, and how to prove that batching didn't change anyone's
> output.

[Load Testing](load-testing.md) ended with an uncomfortable measurement. With four users, the
engine produced tokens at the same rate as with one, and everyone else just waited: a median of
**2.7 seconds** to first token, all of it queueing. This chapter fixes that, and it's the single
most important idea in LLM serving.

## Why one-at-a-time wastes the machine

Recall from Part II what decode is limited by: reading the weights. Each step streams ~1 GB of the
1.7B model through the CPU to produce **one** token for **one** user.

> [!IMPORTANT]
> **Pause and predict**
>
> Batched prefill reused each weight row for 64 prompt tokens. What if, instead of 64 tokens of one
> prompt, the batch held one *next token* from each of 8 different users?

Same trick, same payoff. The matmul doesn't care whose token a row of activations belongs to. Load
the weights once, and produce eight users' next tokens. Batching is the reason a GPU server can serve
hundreds of users at once.

## Static batching and its problem

The obvious version: collect 8 requests, run them together until all are done, then take the next 8.

```text
time →
req A  ██████████████████████████████████████ (300 tokens)
req B  ████ (20 tokens) ................................ idle slot
req C  ██████████ (60 tokens) .......................... idle slot
new D                        waiting ................... can't join until A finishes
```

Requests finish at very different times. In static batching a finished request's slot sits idle
until the *longest* one in the batch is done, and new arrivals can't join a batch already running.

## Continuous batching: schedule every iteration

The fix (from the Orca paper, Yu et al., 2022) is to make scheduling decisions **at every step**: after
each forward pass, retire finished sequences and admit waiting ones. Slots never idle while there is
work. Our scheduler is one loop:

```rust,ignore
{{#include ../../../engine/src/scheduler.rs:run}}
```

Skip step 3 for now: it lets a GPU read long prompts, and [Part V](../advanced/gpu-batched.md#putting-it-in-the-server)
explains it. Without a GPU it does nothing.

Read step 4 carefully: it's the key idea. A sequence is just a list of tokens plus `computed`, the
number that already have K/V in the cache. Each step computes the *rest*:

- a user who's generating has exactly **one** new token (the one just sampled),
- a user who just arrived has their **whole prompt**, or the first chunk of it,

and both go into **the same forward pass**. There's no separate "prefill phase" any more: prefill and
decode are the same operation at different lengths.

### Chunked prefill and the token budget

A 2,000-token prompt processed in one step would freeze every other user's next token for seconds. So
each step has a **token budget** (`--batch-tokens`, default 256). Generating sequences go first (one
token each, so nobody's stream stalls), and prompt chunks fill what's left. A long prompt simply
takes several steps. This is **chunked prefill**, which vLLM and TensorRT-LLM also use.

> [!IMPORTANT]
> **Pause and predict**
>
> What happens to the steps of the *other* users while a big prompt chunk is in the batch?

They get slower. A step with 8 decode tokens + 248 prompt tokens takes much longer than a step with 8
decode tokens alone, so everyone's inter-token latency jumps during someone else's prefill. The
token budget is the knob trading new users' time to first token against existing users' smoothness.

## The batched forward pass

```rust,ignore
{{#include ../../../engine/src/batch.rs:item}}
```

```rust,ignore
{{#include ../../../engine/src/batch.rs:forward_batch}}
```

There are some side paths in here for models you haven't met: experts (`router`), latent attention (`mla`), a `window`,
extra norms and fixed multipliers. [Part VII](../advanced/moe.md) explains them. For a Llama model they all do nothing, so
skip them for now.

Compare the rest with `forward_prefill` from Part II: the matmuls are identical. Three things now depend on
*which sequence* a token belongs to, and the flattened `who` table answers that for each token:

1. **RoPE** uses the token's own position.
2. **The K/V write** goes into that sequence's block, via its block table
   ([A Paged KV Cache](paged-kv.md)).
3. **Attention** reads positions `0..=pos` *of the same sequence*. Other users' tokens in the batch
   are invisible to it. That's what keeps one user's conversation from leaking into another's.

And logits are computed only for items that need a new token, since a middle chunk of a prompt
predicts nothing we'll use.

## Admission: reserve before you run

```rust,ignore
{{#include ../../../engine/src/scheduler.rs:admit}}
```

We reserve KV blocks for `prompt + max_tokens` *before* a request starts. If the pool is short, the
request waits at the front of the queue (first come, first served) until someone finishes. A running
sequence can therefore never run out of memory mid-answer.

> [!IMPORTANT]
> **Pause and predict**
>
> Most answers stop well before `max_tokens`. What does that cost us, and what would vLLM do instead?

Memory reserved for tokens that are never generated, so fewer concurrent users. vLLM allocates
lazily, one block at a time, and when memory runs out it **preempts** a sequence: it frees that
sequence's blocks and recomputes them later. That's denser, at the cost of a much more complex
scheduler. We chose the simple, never-stuck version; exercise 3 asks you to build the other one.

## Proving that batching changed nothing

Batching is a performance change. It must not change anyone's output. Two tests check that, using
the real model:

- `mixed_batch_matches_separate_runs`: two prompts, one split across two steps, run in shared batches.
  Their logits are compared with each prompt run alone through Part II's `forward_prefill`.
- `concurrent_greedy_matches_sequential`: four requests through the real scheduler loop, all at once,
  compared with each one generated alone by Part I's `generate()`.

Results:

```text
mixed batch vs alone: max |logit diff| a = 0.00e0, b = 0.00e0
request 0: "A color is a pigment or a material that reflects light and appears to have a certain hue. ..."
request 1: "The expression 2+2 is a simple addition problem. To solve it, we simply add the numbers ..."
... all four identical to their sequential runs
```

> [!IMPORTANT]
> **Pause and predict**
>
> Exactly zero again. In GPU serving stacks, batched and unbatched outputs usually differ slightly.
> Why are ours bit-identical?

Every per-token computation is unchanged: the same kernel, the same int8 quantization of *that
token's* activations, and the same summation order in attention. Batching only changed the order in
which tokens are visited. GPU stacks often pick different kernels (or tile sizes, or reduction
orders) for different batch sizes, so their numbers drift. "Deterministic regardless of batch
composition" is a property people spend real effort to get on GPUs.

## Results

Same engine, same model (SmolLM2-1.7B Q4_K_M, 16 threads), same load test (closed loop, 32-token
answers), run back to back: `--max-seqs 1` (one at a time, the old behaviour) vs. `--max-seqs 8`.

| Clients | One at a time: tok/s | TTFT p50 | Batching: tok/s | TTFT p50 | ITL p50 (batching) |
|---|---|---|---|---|---|
| 1 | 15.3 | 0.48 s | 14.8 | 0.51 s | 49 ms |
| 4 | 14.9 | 5.07 s | 21.5 | **1.49 s** | 117 ms |
| 8 | 16.5 | 11.47 s | 21.1 | **2.99 s** | 230 ms |

(The laptop was thermally throttled during this run; an earlier, cooler run gave 18.2 → 26.2 tok/s at 8
clients, the same ~1.4× ratio. Compare columns within one run, never across runs.)

**Time to first token improved 3.8× at 8 clients**, because nobody waits for seven other answers to
finish before starting. That's the win users feel. **Throughput improved only ~1.3-1.4×**, and every
user's stream got slower (inter-token latency 49 → 230 ms), because they now share each step.

> [!IMPORTANT]
> **Pause and predict**
>
> Part II showed decode reads every weight per step, so 8 tokens per step should cost almost the
> same as 1. Why didn't we get anywhere near 8× the throughput?

`engine bench` measures it directly: one pure decode step for n sequences, no network, no prefill:

```rust,ignore
{{#include ../../../engine/src/bench.rs:batch_sweep}}
```

```text
decode step time vs batch size (100 cached positions each):
  forward():     42.7 ms/step  ->    23.4 tok/s   (single-sequence path, for reference)
  batch  1:    49.5 ms/step  ->    20.2 tok/s total
  batch  2:    87.3 ms/step  ->    22.9 tok/s total
  batch  4:   138.8 ms/step  ->    28.8 tok/s total
  batch  8:   242.4 ms/step  ->    33.0 tok/s total
  batch 16:   476.1 ms/step  ->    33.6 tok/s total
```

The step time grows almost **linearly** with the batch. So the weights aren't the bottleneck any
more: once each weight block is decoded once per batch, each *token* still needs its own load, sign
trick, dot product, int-to-float conversion and scaled FMA for every 32-weight block. That's about
the same instruction count per token as before. Batching amortized the *memory* traffic, and we
promptly hit the *compute* limit of our kernels. On this CPU the two limits are close together
(single-stream decode already ran at ~45% of the memory roofline), so batching has little room to work.

A GPU is the opposite case. Its compute roof sits far above its memory roof (the ridge point is
hundreds of FLOPs per byte, against single digits for our CPU), so a batch of 64 costs barely more
than a batch of 1. That's why continuous batching is a 10-100× story on GPUs and a 1.4× story here.

> [!WARNING]
> **Common mistake: tuning before measuring the right thing**
>
> While building this chapter, I first guessed that decoding each weight block once per token was the
> cost. So I wrote batched kernels that decode it once per group of 8 tokens (`simd.rs`,
> `simd_batch`). They're correct and bit-identical, and they changed the load test by **nothing
> measurable**. The batch sweep above is what showed the real shape of the cost. The second fix that
> *did* matter (`matmul_batch_fused`, fusing Q/K/V and gate/up as in Part II) only got the batch-1 step
> back to the speed of `forward()`. Measure the thing you're changing, in isolation, before and after.

> [!NOTE]
> **What could be different**
>
> - **Preemption and swapping** instead of up-front reservation (vLLM).
> - **Priority and fairness**: we serve first come, first served. Real servers add priorities,
>   per-user limits, and "shortest job first" heuristics to cut average latency.
> - **Disaggregated prefill/decode**: run prompt processing and generation on *different* machines,
>   because they stress the hardware differently (compute vs. bandwidth). It's a recent production
>   pattern at large scale.
> - **Speculative decoding** on top of batching: a small model drafts several tokens and the big model
>   verifies them in one batched pass.

## Exercises

1. Set `--max-seqs 1` and rerun the load test. You should recover the old one-at-a-time numbers. Then
   try 2, 4, 8 and 16, and plot tokens/s and median TTFT.
2. Lower `--batch-tokens` to 32 and send one 1,000-token prompt while 4 users are generating. What
   happens to their inter-token latency? And to the newcomer's TTFT?
3. Implement lazy allocation: reserve only the prompt's blocks at admission, allocate a block when a
   sequence crosses a 16-token boundary, and when `alloc` fails, preempt the youngest sequence (free
   its blocks, put it back at the front of the queue with its tokens so far).
4. The scheduler sorts by remaining tokens every step. Could that starve a long prompt? Construct a
   workload where it does, or argue why it can't.

<details>
<summary><b>Solution hints</b></summary>

1. With 1 slot, throughput matches single-stream speed and TTFT grows with concurrency. With more
   slots, total tokens/s climbs until the batch stops being bandwidth-bound and becomes
   compute-bound.
2. Each step carries 32 prompt tokens plus 4 decode tokens: other users slow down only a little, and
   the newcomer's prefill takes ~30 steps. Raise the budget and the trade-off flips.
3. Preempted sequences restart from scratch (their K/V is gone), so they need their token list *and*
   any text already streamed must not be sent twice: track how many tokens were already emitted.
4. Sorting only changes the *order* within one step's budget. A prompt chunk still gets
   `budget − (number of generating sequences)` tokens per step, which is positive as long as
   `max_seqs < max_batch_tokens`. So the prompt always progresses.

</details>
