# Attention That Scales: Windows and Latents

> **Source:** `engine/src/batch.rs` (`forward_batch`), `engine/src/mla.rs`, `sentencepiece` in
> `engine/src/tokenizer.rs`, `engine/src/gpu/` · **You'll learn:** why attention gets slower as a chat grows, and two very
> different cures: looking at less, and remembering less per token.

Writing the 2,000th token costs more than the 20th. The matrices are the same size, but attention compares the new
token with *every* earlier one, and reads all their keys and values from memory. The cache grows with the
chat too: 448 MiB for 2,048 positions on Llama 3.2 3B.

Two newer model families attack this from opposite sides.

## Cure 1: look at less (Gemma 3)

To continue a sentence you mostly need the last few paragraphs. So in **sliding-window attention** a layer sees
only the most recent positions: 512 in Gemma 3 1B.

> [!IMPORTANT]
> **Pause and predict**
>
> If every layer saw only 512 tokens, what would go wrong with a long document? How would you fix it without
> giving up the speed?

The model could never look something up further back. Gemma mixes the two: five layers with a window, then one that
sees everything, and so on. In the code, the window is nothing more than a later starting point:

```rust,ignore
let first = (pos + 1).saturating_sub(window);
let mut att: Vec<f32> = (first..=pos) ...
```

The windowed layers also turn their [RoPE](../engine/transformer.md) angles faster (base 10,000 instead of
1,000,000), because they only need to tell nearby positions apart.

The bigger Gemmas (4B and up) add one more number. Their file says `rope.scaling.factor = 8`: the layers that see
everything turn 8 times *slower*, so that positions stay distinct over a context of 131,072 tokens. The windowed
layers don't. We had tested only the 1B, which has no such number, and the loader ignored it without a word.

How much did that hurt? I scored 2,560 tokens of this book with and without the factor, and the difference was
smaller than the noise. No short chat would ever have shown this bug. It was found by reading the file's metadata
and checking [Google's own code](https://github.com/google/gemma_pytorch), not by looking at answers.

### Does the test notice?

The comparison with llama.cpp used prompts of up to 70 tokens. With those, a window of 512 does nothing, and we
could have forgotten it entirely without a single test failing. So the script got a new prompt of 889 tokens,
which starts with "The password is heron" and ends with "The password is".

Then I broke the window on purpose. The probability of "heron" moved by 0.033, against a difference of 0.0002 with
the window in place. Now we know the check can see it.

With 1,900 tokens in the chat, writing ran at **38 tokens per second with the window and 30 without** (median of three
alternating runs). We still *store* every position, so it saves time but not memory.

### A different tokenizer

Gemma doesn't use byte-level BPE. It uses **SentencePiece**, where spaces become `▁`, and there are no words and no
merge list. Instead every token has a score, and the best-scoring neighbours merge first:

```rust,ignore
{{#include ../../../engine/src/tokenizer.rs:sentencepiece}}
```

Without words to keep the pieces short, the simple "search for the best pair, merge, repeat" would take n² steps for
the whole text. A heap of candidates fixes that. Old candidates aren't removed when a neighbour changes. They're
recognized as outdated when they come up, and skipped.

### A weight format we couldn't read

Gemma's width, 1152, doesn't divide by 256, so its file can't use the usual K-quants everywhere. It falls back to
Q5_0: 32 five-bit numbers and a scale. Writing fast kernels for it would be a chapter of its own. But look:

```rust,ignore
{{#include ../../../engine/src/quant.rs:q5_0}}
```

A five-bit number fits into eight bits, with the same scale. The conversion to Q8_0 loses *nothing*, and Q8_0
already has our fastest kernels. The price is memory: 34 bytes per block instead of 22.

## Cure 2: remember less per token (latent attention)

DeepSeek's **multi-head latent attention** (MLA) keeps every position, but stores much less for each. MiniCPM3-4B
uses it too, and fits on a laptop.

Think of what the cache holds: for each token, a key and a value *for every head*. MiniCPM3 has 40 heads. But all of
them are computed from the same token, so they're far from independent. MLA first squeezes the token into one short
**latent** vector of 256 numbers, and computes all keys and values from that. Only the latent is cached.

| Per token, all 62 layers | Bytes |
|---|---|
| Every head's keys and values | 1,587,200 |
| The latent, plus a small key for the position | **71,424** (22 times less) |

> [!IMPORTANT]
> **Pause and predict**
>
> There's a catch. To compare a new token with the cached ones, we need their keys. Those now have to be computed
> again from the latents: for every earlier token, at every step. Isn't that worse than before?

It would be. The way out is a piece of algebra. The key is `U c`: a matrix times the latent. The score is the dot
product of the query with it, and a matrix can move to the other side of a dot product:

```text
q · (U c)  =  (Uᵀ q) · c
```

So we transform the *query*, once, and compare it directly with the cached latents. The keys are never computed at
all. Values work the same way: mix the latents first, then expand the one result.

```rust,ignore
{{#include ../../../engine/src/mla.rs:mla_attend}}
```

One thing can't be moved: RoPE, because it changes the key differently at each position. That's why MLA splits it off.
Each token stores a second, small key of 32 numbers that carries only the position, shared by all heads.

## Is it right, and how fast?

| | Gemma 3 1B | MiniCPM3-4B |
|---|---|---|
| Token ids, against llama.cpp | 13/13 | 13/13 |
| Same most likely next token | 13/13 | 13/13 |
| Difference in probability, mean / max | 0.009 / 0.22 | 0.009 / 0.20 |

The 0.22 looked suspicious, so I asked the same [referee](vs-llamacpp.md) as before: our slow path, which doesn't
round activations. Averaged over the prompts, our largest error was 0.016 and llama.cpp's 0.036. The 0.22 was on
their side.

Tokens per second, 201-token prompt, 64 written, median of three alternating rounds on the author's laptop:

| | Reading: ours | Reading: llama.cpp | Writing: ours | Writing: llama.cpp |
|---|---|---|---|---|
| Gemma 3 1B | 193 | **268** | 50 | **62** |
| MiniCPM3-4B | 33 | **114** | 14 | 14 |

## Gemma on the GPU

The [GPU backend](gpu-batched.md) knew only Llama. Gemma needs six things more, and most cost almost nothing,
because a forward pass there is a list of steps, and prefill is made from that list automatically:

| Gemma's difference | On the GPU |
|---|---|
| Embeddings multiplied by √dim | the CPU does it, before the upload |
| Norms on each head's Q and K | the existing `rmsnorm.comp`, one workgroup per head |
| Norms after attention and feed-forward | the same shader again |
| GELU instead of SiLU | `silu_mul.comp`, compiled a second time with `GELU` defined |
| A window | one more number for `attention_split.comp`: a later start |
| Two sets of RoPE angles, NeoX pairs | a second table, and a new branch in `rope_batch.comp` |

Only the last one took thought.

> [!IMPORTANT]
> **Pause and predict**
>
> Llama rotates dimension `i` with `i + 1`. Gemma rotates `i` with `i + 128`, half a head away. The cache stores
> two neighbouring numbers in one 32-bit word (that's the f16 trick). What goes wrong if each invocation rotates
> one pair and writes its two results?

Dimensions 0 and 1 share a word but belong to different pairs, so two invocations would write the same word at the
same time, and one result could be lost. The fix is to let one invocation do *two* pairs: 0 with 128, and 1 with
129. Now it owns both words completely.

### Is it right?

Against the slow path that rounds nothing, the largest error was 3 millionths of the largest logit, the same as for
Llama. The tests cut the window to 24 tokens, so that a short prompt crosses it.

One check looked alarming. Reading a prompt on the GPU and continuing on the CPU differed from a CPU-only run by
28%. The referee said the *CPU* was the one far off (35%, against the GPU's 9%). The cause was my test: with a window
of 100, Gemma is outside everything it was trained on, and small rounding errors grow. With its real window of 1,024
both stay within 2% on the same prompt.

### Is it faster?

Gemma 3 4B, a 758-token prompt through the gateway, median of three alternating rounds on the author's laptop:

| | CPU only | `--gpu 1` |
|---|---|---|
| Time until the first word | 23.3 s | **3.5 s** |
| Writing (the CPU does it either way) | 9.6 tok/s | 10.1 tok/s |

The writing speeds come from answers of only a few words, so treat them as equal.

## Three forward passes, one place for new ideas

The engine has three forward passes: the simple one from Part I, batched prefill, and the server's `forward_batch`.
Teaching all of them four architectures would make twelve versions to keep in step. Instead only `forward_batch`
learned the new models. For those, the other two pass their work on to it, so the early chapters' code stays simple.
(The GPU has its own, and learned only Gemma.)

> [!NOTE]
> **What could be different**
>
> - **Drop what the window can't see.** The windowed layers could reuse a ring of 512 positions, and Gemma's cache
>   would stop growing for 5 of every 6 layers. Our cache blocks hold all layers together, so that needs a redesign.
> - **MLA plus experts** is DeepSeek-V2 and V3. Both halves are here now, but even the smallest one is a 10 GB file.
> - **Linear attention and state-space models** (Mamba) replace the growing cache with a state of fixed size.

## Exercises

1. Measure writing speed at 500, 1,000 and 2,000 tokens for Gemma with and without the window. Where do the lines part?
2. Write MLA the plain way, expanding every cached latent into keys. Check that the answers match, then measure.
3. `attend` compresses the query for each head, one row at a time. Could the 40 heads share a batched matmul?

<details>
<summary><b>Solution hints</b></summary>

1. `windowed` in `model.rs` decides which layers have one. Return `false` to switch it off. Remember that it also
   picks the RoPE frequencies.
2. Both are the same multiplication in a different order, so expect tiny rounding differences and nothing more.
3. The matrices differ per head, so no single matmul does it. But all tokens of a batch share each head's matrix.

</details>
