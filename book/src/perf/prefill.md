# Batched Prefill: From Mat-Vec to Mat-Mat

> **Source:** `engine/src/model.rs` (`forward_prefill`), `engine/src/ops.rs` (`matmul_batch`) ·
> **You'll learn:** arithmetic intensity in practice, loop ordering for cache reuse, the causal mask,
> chunking, and how to prove an optimization didn't change the answer.

Here's an odd fact from the engine's log in Part I: processing a prompt token cost about the same
time as *generating* a token. That's wasteful, and fixing it is the biggest single speedup in this
book.

## Why prefill can be different

During **decode**, we must go one token at a time: token *n+1* depends on the token we sampled at
step *n*. But during **prefill**, all the prompt tokens are known up front. Nothing forces us to
process them one at a time.

> [!IMPORTANT]
> **Pause and predict**
>
> Token-by-token prefill of a 200-token prompt reads every weight from RAM 200 times. What's the
> minimum number of times it *needs* to read each weight?

Once (or once per chunk, as we'll see). If we have 64 token vectors waiting, we can load a weight
row once and compute its dot product with all 64 of them while it sits in L1 cache. That's **64×
more arithmetic per byte loaded**: we move 64× to the right on the roofline chart from
[Measure First](measure.md), from deep in memory-bound territory into compute-bound.

Mathematically, nothing new: a stack of n matrix-*vector* products is one matrix-*matrix* product.
The art is entirely in the *order of the loops*.

## The batched matmul

```rust,ignore
{{#include ../../../engine/src/ops.rs:matmul_batch}}
```

The outer (parallel) loop is over **weight rows**; the inner loop is over **tokens**. Each row's bytes
come from RAM once; the 64 tokens' int8 activations (64 × 960 bytes ≈ 60 KB for this model) stay
hot in the L2 cache and are re-read for every row.

> [!IMPORTANT]
> **Pause and predict**
>
> Why compute into a temporary `t` laid out as rows × n, then transpose, instead of writing straight
> into `out` (n × rows)?

Because of how parallel ownership works. Each parallel task owns one weight row and produces n
outputs. In the row-major `t`, those n outputs are **contiguous**, so `par_chunks_mut(n)` hands each
task its own slice, and the borrow checker can see the tasks never overlap. In the token-major `out`,
a row's outputs are scattered n places apart, and expressing "these scattered elements belong to this
task" needs `unsafe` raw pointers. The transpose costs rows × n float copies, which is negligible
next to rows × n dot products of length 960. When safe and unsafe options are this close in speed,
take the safe one.

## The batched forward pass

```rust,ignore
{{#include ../../../engine/src/model.rs:prefill}}
```

It's the same layer recipe as `forward`, operating on n tokens at a time. Three things changed.

**1. Chunking.** We process at most `PREFILL_CHUNK = 64` tokens at once. The batch activations (n ×
hidden_dim floats for the FFN) and the int8 activations must stay small enough to live in cache
while a weight row is reused. A 2,000-token prompt as a single batch would need about 130 MB of FFN
scratch for the 1.7B model (2,000 × 8,192 × 4 bytes × 2 buffers) and fall far out of cache.

**2. The causal mask is back.** In `forward`, causality was free: the cache simply didn't contain
the future yet. Now we write the **whole chunk's** K and V into the cache *before* any token attends,
so token *t* could see tokens after it. The fix is the loop bound:

```rust,ignore
let last = p0 + t;
... (0..=last).map(|p| dot(q_h, k[p]) ...)
```

Token *t* attends to positions up to and including its own, and no further. Transformer tutorials
implement this as a big matrix filled with −∞ above the diagonal and added before softmax. A loop
bound is the same thing without materializing the matrix.

**3. Only the last token's logits.** The output matmul (960 → 49,152 for this model, one of the
biggest) runs once, on the last token. The other positions would predict tokens we already have.

> [!WARNING]
> **Common mistake: rotating at the wrong position**
>
> Each token in the chunk must be rotated by RoPE at *its own* position `p0 + t`, not `p0`. Get this
> wrong and the model still produces fluent text, but every prompt token looks like it's at the same
> place. The equivalence test below catches it instantly; eyeballing output wouldn't.

## Proving it's the same computation

An optimization that changes the answer is a bug. So we test the *strongest* thing we can: batched
prefill must produce the **same logits** as running `forward` token by token.

```rust,ignore
let mut slow = Vec::new();
for (pos, &id) in ids.iter().enumerate() {
    slow = model.forward(&mut a, id, pos).to_vec();
}
let fast = model.forward_prefill(&mut b, &ids, 0).to_vec();
let max_diff = slow.iter().zip(&fast).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
```

The test uses 150 tokens (so it crosses two chunk boundaries) and also checks *resuming* mid-sequence,
which is the prefix-cache path. The result:

```text
prefill vs token-by-token: max |logit diff| = 0.00e0, resumed = 0.00e0
```

> [!IMPORTANT]
> **Pause and predict**
>
> **Exactly** zero, not 1e-6. Floating-point results usually change when you reorder work. Why
> are these identical?

Because we didn't reorder any *arithmetic*. Each token's dot products use the same kernel, the
same int8 quantization of its own activation, and the same summation order. Only the order in which
*different tokens* are visited changed. Exact equality is a stronger guarantee than "close enough",
so it's worth knowing when you can demand it.

## Results

| Model | Prefill before | Prefill after | Speedup |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 44.8 tok/s (22.3 ms/token) | **181 tok/s (5.5 ms/token)** | 4.0× |
| SmolLM2-1.7B Q4_K_M | 34.6 tok/s | 72.4 tok/s | 2.1× |

("Before" for 360M is the VNNI engine at 22 threads; "after" is 16 threads. Both 1.7B numbers are
16 threads, and the "after" includes the Q6_K SIMD kernel from the next chapter: without it, batched
prefill reached only 41 tok/s.)

For the user, that's time to first token on a 200-token prompt dropping from 4.5 seconds to 1.1.

> [!NOTE]
> **What could be different**
>
> - **Register blocking**: compute a 4-row × 4-token tile at once, keeping all 16 accumulators in
>   registers. Each loaded weight and activation is then used 4 times *in registers*, not just in L1.
>   This is how BLAS libraries reach 80-90% of peak FLOPs.
> - **Batch-aware kernels**: our kernel unpacks a K-quant block's scales *again for every token*.
>   A kernel taking all n tokens at once would unpack each block once.
> - **Batched attention**: we run one task per (token, head) with a separate softmax.
>   FlashAttention-style tiling would reuse K/V blocks across the chunk's queries.
> - **Chunked prefill across requests**: in a server, interleave chunks of one user's long prompt
>   with other users' decode steps (Part III).

## Exercises

1. Change `PREFILL_CHUNK` to 8, 16, 32, 128 and 256, and plot prefill tok/s. Explain both ends of
   the curve.
2. Break the causal mask on purpose (attend to `0..p0 + n`) and run the equivalence test. How big is
   the logit difference? Then generate text. Is the damage visible?
3. Implement exercise-grade register blocking: compute 2 rows × 4 tokens per inner iteration for the
   Q8_0 kernel. Measure.
4. Our `matmul_batch` allocates `t` every call. Measure whether moving it into a reusable buffer
   changes anything. (Predict first!)

<details>
<summary><b>Solution hints</b></summary>

1. Small chunks reuse each weight only a few times, so you stay memory-bound. Very large chunks
   overflow L2 with activations and scratch, and each (token, head) attention task gets more
   expensive as positions grow. The curve flattens or dips past 64-128.
2. Tokens see the future of their own chunk, so the logits differ a lot. The generated text might
   still *look* plausible, which is exactly why equivalence tests matter.
3. Load one activation block per token and two weight rows' blocks, and do 8 dot products into 8
   accumulator vectors. The gain comes from reusing each activation load across 2 rows.
4. Probably no measurable change: allocation is microseconds, the matmul is milliseconds. Profile
   before optimizing.

</details>

**Next:** [K-Quants and a Bigger Model](kquants.md).
