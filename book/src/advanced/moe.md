# Mixture of Experts

> **Source:** `engine/src/moe.rs`, the `router` field in `engine/src/model.rs` · **You'll learn:** how a
> model can have far more parameters than it uses per word, how tokens are sent to experts, and why that
> makes results depend on who else is in the batch.

Every model so far does all its work for every token. The word "the" costs as much as a hard line of code.
That's wasteful, and it puts a price on every extra parameter: twice the parameters, half the speed.

A **mixture of experts** (MoE) breaks that link. Take the feed-forward step, where most of the parameters
are, and replace it with many small ones: the *experts*. For each token, a small **router** picks a few of
them. The rest do nothing.

```mermaid
flowchart LR
    X[token's vector] --> R[router: one score per expert]
    R -->|best 8 of 32| E1[expert 3]
    R --> E2[expert 17]
    R --> E3[...]
    E1 --> S[weighted sum]
    E2 --> S
    E3 --> S
```

Attention doesn't change at all. Our model is IBM's Granite 3.1 1B: 32 experts per layer, 8 used per token.

## Choosing the experts

```rust,ignore
{{#include ../../../engine/src/moe.rs:route}}
```

The router is one small matrix. Its scores go through softmax, the best 8 stay, and their probabilities are
rescaled to add up to 1. Those become the weights of the sum.

> [!IMPORTANT]
> **Pause and predict**
>
> The whole file is 822 MB. How much of it must be read from memory to write one token? And how much must
> be *in* memory?

Read: 268 MB, because each layer uses a quarter of its experts. In memory: all of it, since the next token may
want any expert. That's the MoE bargain. It buys **speed with memory**, which suits a machine that has plenty
of RAM but slow access to it. A laptop, for example.

## Running them

The obvious loop is "for each token, for each of its experts". It's also the slow one: it reads the same
expert's weights again for every token that wants it. [Batched prefill](../perf/prefill.md) taught us to turn
that around.

```rust,ignore
{{#include ../../../engine/src/moe.rs:moe_ffn}}
```

First, find out which tokens want which expert. Then visit each expert *once*, with all its tokens together.

The file stores the experts of a layer stacked on top of each other, as one tall matrix. So expert 5 is just a
range of rows, and nothing needs to be copied. Everything else is the same `matmul_batch` and `swiglu` as ever.

Granite also multiplies a few things by fixed numbers (the embeddings by 12, every residual addition by 0.22,
and so on). They're in the file's metadata, and the model is useless without them.

## Is it right?

| Check | Result |
|---|---|
| Token ids, 12 prompts, against llama.cpp | 12/12 |
| Same most likely next token | 12/12 |
| Difference in probability, mean / max | 0.006 / 0.11 |

## The surprise: your neighbours matter

`mixed_batch_matches_separate_runs` checks that a prompt gets the same scores alone as next to other prompts.
For Granite it failed, by up to 1.1. Here's how that was tracked down, because the first two guesses were wrong.

1. *"The expert code has a bug."* No: with the tile kernels switched off (`IE_BLOCKED=0`), the difference was
   exactly zero.
2. *"A tiny rounding difference flips the choice between two experts."* That does happen: in a 10-word
   sentence, 18 of 264 choices changed, the ones I looked at all near-ties. But Gemma has no experts, and it
   showed the same thing when tokens were run one by one instead of together.
3. The real cause: for one token we use a different kernel than for two or more, and on K-quants they differ in
   the last digit, by about one part in a million. That occasionally flips the rounding of an activation to
   int8, and 24 layers later it has grown to about 0.5 in the scores.

So this was true of *all* our K-quant models between reading a prompt and writing. It stayed hidden because
ordinary models always compared "two or more" with "two or more". Experts broke that: whether an expert gets one
token or three depends on everyone in the batch.

> [!NOTE]
> **Is it a problem?**
>
> Not for quality: the int8 rounding itself already moves the scores by this much. But it means the same
> question at temperature 0 can, rarely, get a different answer on a busy server. Big MoE services have the
> same effect. The test now switches the tiles off for this model, so it still checks our logic exactly.

## How fast?

Same 201-token prompt and 64 written tokens for both engines, alternating, median of three rounds, on the
author's laptop. Tokens per second:

| Granite 3.1 1B MoE | Reading the prompt | Writing |
|---|---|---|
| This engine | 214 | 95 |
| llama.cpp | **663** | **108** |

For a file of this size, 95 tokens per second is quick. But the memory limit for 268 MB per token is about 310,
so we're at a third of it. Each layer now starts a parallel job twice per expert, and each job is tiny.

> [!NOTE]
> **What could be different**
>
> - **Run a token's 8 experts in one parallel job** instead of 8 small ones. Probably the biggest win left here.
> - **Keep rarely used experts on disk.** The file is memory-mapped, so the operating system already does this
>   when RAM runs out. It works, slowly.
> - **Shared experts** (DeepSeek, Qwen-MoE): one expert that every token uses, next to the chosen ones.
> - **Balancing**: in training, an extra penalty keeps the router from sending everything to a few favourites.

## Exercises

1. Count how often each expert is used over a page of English, then over a page of code. Are there specialists?
2. Force `n_experts_used` to 4, then 2. How quickly does the text get worse, and how much faster is it?
3. Merge the 8 expert jobs of a single token into one parallel region and measure writing speed.

<details>
<summary><b>Solution hints</b></summary>

1. Add a counter per (layer, expert) in `moe_ffn`. Compare the two histograms layer by layer.
2. The weights are rescaled to sum to 1, so it keeps working, just with fewer opinions.
3. With one token, all 8 experts share the same input. `matmul_batch_fused` already takes several matrices that
   share an input, so the gate and up steps fit in one call. The down step has 8 different inputs.

</details>
