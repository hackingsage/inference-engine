# Speculative Decoding

> **Source:** `engine/src/spec.rs` · **You'll learn:** draft-and-verify decoding, the rejection
> sampling rule that keeps the output distribution exact, how to test a randomized algorithm, and
> why a famous 2-3× speedup can be a slowdown on the wrong hardware.

Decode is slow because every token needs one full pass through the big model, and the passes can't
overlap: token 6 depends on token 5. Speculative decoding (Leviathan, Kalman and Matias, 2023, and
Chen et al. the same year) breaks that chain with a cheap guesser.

## The idea

A small **draft** model (SmolLM2-135M here, about 1/12 the size of SmolLM2-1.7B) runs ahead and
guesses the next *k* tokens. The big **target** model then checks all *k* guesses in **one** batched
forward pass, the same kind of pass as [batched prefill](../perf/prefill.md). Each guess the target
agrees with is a token you got without a dedicated target step. At the first disagreement, the target's
own choice replaces the guess, and the round ends. If all *k* are accepted, the target's last row even
gives a free extra ("bonus") token.

```mermaid
sequenceDiagram
    participant D as draft (135M)
    participant T as target (1.7B)
    D->>D: guess t1, t2, t3, t4 (4 cheap steps)
    D->>T: verify [context, t1, t2, t3, t4]
    T->>T: ONE batched pass -> 5 rows of logits
    T-->>T: accept t1, t2; reject t3 -> use target's choice
    Note over D,T: 3 tokens for 1 target pass + 4 draft steps
```

```rust,ignore
{{#include ../../../engine/src/spec.rs:generate}}
```

Two caches, one per model, and a neat detail: rejected guesses don't need cleaning up. Their K/V entries
sit at positions past what we accepted, and they're simply overwritten next round. We only move the
`computed` mark back.

## Keeping the output exactly the target's

With greedy decoding the rule is obvious: accept a guess if it's the target's argmax. With sampling it's
subtler: we want every token to be distributed *exactly* as if the target had sampled it alone.

```rust,ignore
{{#include ../../../engine/src/spec.rs:accept}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> The draft proposed *x* with probability q(x); the target would give it p(x). If the draft *over*-proposes
> *x* (q > p), we keep it only p/q of the time. When we reject, why sample from max(0, p − q) and not
> simply from p?

Because the accepted tokens already supplied min(p, q) of the probability for each token. The leftover,
p − min(p, q) = max(0, p − q), is exactly what's still missing. Sampling the rejections from that
residual makes the total come out to p. Sampling them from p would double-count the tokens the draft
already got right.

## Testing something random

Two tests pin the behaviour down:

- **Greedy equivalence**, with real models: SmolLM2-360M as target and 135M as draft, for k = 1, 3 and 5,
  must produce *byte-identical* text to plain greedy decoding. It does.
- **Distribution test** for the sampling rule: a target `p = [0.5, 0.3, 0.2, 0]` and a deliberately bad draft
  `q = [0.1, 0.1, 0.4, 0.4]` that loves a token the target never picks. Over 200,000 draws, each token's
  frequency must be within ±0.01 of p. It is, including 0 for the token the draft loved.

## Results: slower, and why

> [!TIP]
> **Try it**
>
> ```powershell
> .\engine\target\release\engine generate --model models\smollm2-1.7b-instruct-q4_k_m.gguf --draft models\SmolLM2-135M-Instruct-Q8_0.gguf --spec-k 2 --temperature 0 --prompt "..."
> ```

Target SmolLM2-1.7B, greedy, 128 tokens, all configurations alternated in one session on an otherwise idle
laptop (both rounds shown):

| Draft | k | tok/s (round 1 / 2) | Accepted | Tokens per target pass |
|---|---|---|---|---|
| none (plain) | | **21.7 / 21.4** | | 1 |
| SmolLM2-135M | 2 | 18.6 / 18.9 | 53% | 2.06 |
| SmolLM2-135M | 4 | 13.3 / 13.8 | 38% | 2.50 |
| SmolLM2-135M | 6 | 10.2 / 10.3 | 25% | 2.50 |
| SmolLM2-360M | 2 | 17.0 / 17.5 | 59% | 2.19 |
| SmolLM2-360M | 4 | 9.6 / 8.4 | 40% | 2.59 |
| SmolLM2-360M | 6 | 9.6 / 6.5 | 32% | 2.92 |

Every configuration was **slower** than plain decoding, even though each target pass produced 2-3 tokens.

> [!IMPORTANT]
> **Pause and predict**
>
> Each target pass yields 2.06 tokens at k=2. Plain decoding yields 1. Where did the 2× go?

Into the verify pass. Speculative decoding assumes that checking k+1 tokens costs about the same as
generating one, which is true when decode is limited by *memory bandwidth*: the weights are streamed once
either way. But the [continuous batching](../serving/continuous-batching.md) chapter measured that on this
CPU a pass over *n* tokens costs nearly *n* times a single-token pass, because our int8 kernels become
compute-limited as soon as the weights are reused. So a 3-token verify costs about 1.6-3× a normal step,
plus two draft steps, for 2.06 tokens. Break-even at best; a loss in practice. And larger k makes it worse:
more draft work, more verify work, and acceptance falls (25% at k = 6) because guesses compound errors.

This is the same lesson twice in one book: an optimization that trades compute for fewer memory passes
only pays where you're memory-bound. Our GPU is. [Batched prefill on the GPU](gpu-batched.md) processed
277 tokens/s on this model against 33 tok/s decode, so a GPU verify pass over 3-5 tokens costs barely more
than one decode step. That's where speculative decoding's 2-3× lives (exercise 1).

> [!NOTE]
> **What could be different**
>
> - **A GPU target** (or any memory-bound setting): the verify pass becomes nearly free, the textbook case.
> - **Self-speculation / Medusa / EAGLE**: extra small heads on the target itself predict several tokens,
>   so there's no second model to run or keep in sync.
> - **Prompt lookup decoding**: guess by copying n-grams from the prompt. A zero-cost draft, very effective
>   for summarization and code editing, where outputs repeat input text.
> - **Tree speculation**: verify several alternative guess sequences in one pass.

## Exercises

1. Make the GPU model the verifier: add a GPU path that returns logits for every position of a chunk (the
   batched prefill currently drops the output head), then rerun the table.
2. Implement prompt-lookup drafting: propose the k tokens that followed the last matching n-gram in the
   context. Measure acceptance on a "rewrite this paragraph" prompt.
3. Make k adaptive: lower it after rejections, raise it after full acceptances. Does it beat any fixed k?
4. Why does acceptance fall as k grows, even with the same draft model?

<details>
<summary><b>Solution hints</b></summary>

1. In `gpu/forward.rs`, keep the final norm and output mat-mat for all tokens of the chunk instead of only
   the last. Expect the 135M draft's own speed to dominate the round cost.
2. A suffix match over the token history is enough: find the previous occurrence of the last 3 tokens and
   propose what came after it. It's free, so even 30% acceptance helps.
3. A common heuristic: k += 1 after a fully accepted round, k = max(1, k − 1) after an early rejection.
4. The j-th guess is only accepted if all guesses before it were. Acceptance of position j is roughly
   α^j, so the expected number of accepted tokens grows slowly while the cost grows linearly in k.

</details>
