# The Transformer, One Token at a Time

> **Source:** `engine/src/model.rs` · **You'll learn:** embeddings, the residual stream,
> attention (queries, keys, values), multi-head and grouped-query attention, rotary position
> embeddings, the SwiGLU feed-forward network, and how to lay out an inference loop so it never
> allocates.

This is the chapter the whole book has been building towards. By the end, you'll be able to read
the 60 lines of `forward()` and explain every one of them, which is more than many people who use
LLMs every day can say.

We'll go slowly, with one concept per section, and always with the *shapes* in view. If you ever
get lost, come back to this table (from `engine info`):

| Symbol | Value | Meaning |
|---|---|---|
| `dim` | 960 | the width of every token's vector |
| `n_layers` | 32 | how many transformer blocks are stacked |
| `n_heads` | 15 | attention heads for queries |
| `n_kv_heads` | 5 | attention heads for keys and values |
| `head_dim` | 64 | 960 / 15 |
| `hidden_dim` | 2560 | the inner width of the feed-forward network |
| `vocab_size` | 49152 | output scores per step |

Here's how the model reads those numbers from the file:

```rust,ignore
{{#include ../../../engine/src/model.rs:load_shapes}}
```

## The 30-second version

```mermaid
flowchart TB
    T["token id"] --> E["embedding lookup<br/>→ x (960 floats)"]
    E --> L1
    subgraph L1 ["× 32 layers"]
      direction TB
      N1["RMSNorm"] --> ATT["attention<br/>(mixes in info from earlier tokens)"]
      ATT --> R1(("+"))
      R1 --> N2["RMSNorm"] --> FFN["feed-forward<br/>(processes each token alone)"]
      FFN --> R2(("+"))
    end
    L1 --> NF["RMSNorm"] --> OUT["output matrix<br/>→ 49152 scores"]
```

Each token becomes a vector. Thirty-two times, we let it **look at earlier tokens** (attention)
and then **think on its own** (feed-forward), adding each result back onto the vector. Finally, we
compare the vector with every vocabulary entry to score the possible next tokens.

Now let's open each box.

## 1. Embedding: from an id to a vector

```rust,ignore
dequant_row(self.tok_embd.dtype, self.tok_embd.row(token as usize), &mut s.x);
```

`token_embd` is a table with 49,152 rows of 960 numbers. Token 905 (`Ġworld`) gets row 905. That's
all an "embedding" is: a lookup. Training arranged these vectors so that related tokens point in
related directions.

## 2. The residual stream

Look at how each half of a layer *adds* to `x` instead of replacing it:

```rust,ignore
s.x.iter_mut().zip(&s.xb).for_each(|(x, d)| *x += d); // residual connection
```

Think of `x` as a shared notepad that travels through all 32 layers. Each layer reads the notepad,
computes a small *edit*, and adds it on. Nothing ever erases the notepad. This **residual
connection** is what lets 32 layers train at all: there's always a direct path from input to output.
It's also why researchers call `x` the **residual stream**.

## 3. Attention: tokens talking to each other

This is the only place where a token can use information from *other* tokens. Every other operation
works on one token in isolation.

The idea, in plain words: each token produces three vectors from its notepad:

- a **query** `q`: "here's what I'm looking for",
- a **key** `k`: "here's what I contain",
- a **value** `v`: "here's what I'll hand over if you pick me".

The current token compares its query with the keys of all earlier tokens (a dot product per token:
"how relevant are you to me?"), turns those scores into weights with softmax, and takes the weighted
average of their values.

> [!IMPORTANT]
> **Pause and predict**
>
> In the sentence "The animal didn't cross the street because **it** was too tired", when the model
> processes `it`, which earlier token should get the biggest attention weight, and why would a
> learned query/key pair be able to find it?

`animal`. Somewhere in the 32 layers, some head has learned queries for pronouns that match keys of
the nouns they could refer to. Nobody programmed that; training discovered it because it helps
predict the next word. ("tired" fits an animal, not a street.)

### Multi-head

Instead of one big attention, we run 15 small ones in parallel, each on its own 64-wide slice:
**heads**. Different heads learn different relationships: one might track syntax, another
coreference, another "what was the previous token". Their 64-wide outputs are concatenated back to
960 and mixed by the output matrix `Wo`.

### The code

```rust,ignore
{{#include ../../../engine/src/model.rs:forward}}
```

> [!TIP]
> **Two kinds of lines to skip for now**
>
> You'll see `s.xq.quantize(...)` before the matmuls, and `matmul_fused(...)` running several matmuls
> at once. Both are speed optimizations from Part II ([SIMD](../perf/simd.md) and
> [Threads](../perf/threads.md)). For understanding the transformer, read `matmul_fused` as "these
> matmuls, one after another", and ignore the quantize lines entirely.

Walk through the attention block with me:

1. `rmsnorm` the notepad, then three matmuls produce `q` (960 = 15 heads × 64) and `k`, `v` (320
   each = 5 heads × 64). **K and V are written straight into the cache** at position `pos`.
2. `rope` rotates `q` and `k` (section 4 below).
3. The parallel loop over heads: for head `h`, compute `q·k / √64` against every cached position
   `0..=pos`, softmax, then the weighted sum of `v`s.
4. `Wo` mixes the heads, and the result is added to the residual stream.

> [!IMPORTANT]
> **Pause and predict**
>
> Where is the "causal mask", the rule that a token can't look at *future* tokens? Transformer
> tutorials always have one.

It's implicit. When we process position `pos`, the cache only *contains* positions `0..=pos`: the
future hasn't been computed yet. Tutorials process all positions in one big matrix and need a mask
to hide the future. Token-by-token inference gets causality for free. (When we batch the prompt in
Part II, the mask comes back.)

### Why divide by √64?

The dot product of two random 64-dimensional vectors has a standard deviation of about √64 = 8.
Without scaling, scores in the tens push softmax towards a one-hot distribution (one weight ≈ 1, the
rest ≈ 0), and the model can't blend information. Dividing by √head_dim keeps the scores around 1.

### Grouped-query attention: why 15 query heads but only 5 KV heads?

```rust,ignore
let kv_mul = c.n_heads / c.n_kv_heads; // 3 query heads share one KV head
...
let kv_off = (h / kv_mul) * hd;
```

Query heads 0, 1, 2 all read KV head 0; heads 3, 4, 5 read KV head 1; and so on. This is
**grouped-query attention (GQA)**.

> [!IMPORTANT]
> **Pause and predict**
>
> Queries are computed fresh for each token and thrown away. Keys and values are *stored* in the
> cache for the whole conversation. Given that, why share K and V rather than Q?

Because K and V are what we cache and re-read at *every* step. Per token, our cache stores 2 (K
and V) × 32 layers × 320 floats × 4 bytes = **80 KiB**. With 15 KV heads it would be 240 KiB.
For a 2,048-token context, that's the difference between 160 MiB and 480 MiB, and every decode step
reads the whole thing. GQA cuts that by 3× with almost no quality loss. (The extreme, one KV head
for everything, is called multi-query attention, MQA.)

## 4. RoPE: telling the model *where* a token is

Attention as described so far has no idea of order: "dog bites man" and "man bites dog" contain
the same tokens, so they would produce the same set of dot products. The model needs positions.

**Rotary Position Embedding** takes each (even, odd) pair of numbers in q and k, treats it as a 2-D
point, and **rotates** it by an angle proportional to the token's position:

```rust,ignore
{{#include ../../../engine/src/model.rs:rope}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> If q is at position m (rotated by mθ) and k is at position n (rotated by nθ), what angle ends up in
> the dot product q·k?

(`rope_with` exists for later models that need a second set of speeds. The `neox` half is for Qwen and Gemma.)

Rotations compose: the dot product of two rotated vectors depends only on the angle *between* them,
`(m − n)θ`. So attention scores depend on **relative** distance, not absolute position. That's
exactly what you'd want in language ("the word 2 back" matters more than "word #4,817").

Each pair rotates at a different speed, `θ_i = base^(−2i/64)`. The first pairs spin fast (sensitive
to nearby positions), the last ones barely move (they encode long-range position). SmolLM2 uses
`base = 100000` (`rope.freq_base`); a bigger base means slower rotation, which helps long contexts.
We precompute the 32 inverse frequencies once at load time.

> [!WARNING]
> **Common mistake: which pairs to rotate**
>
> Hugging Face's Llama code rotates dimension `i` with dimension `i + 32` (two halves), while llama.cpp
> rotates neighbours `(2i, 2i+1)`. The GGUF converter **permutes the Q and K weight rows** so the
> neighbour version gives identical results. If you load HF weights directly and rotate neighbours,
> the model produces fluent-looking garbage. It's one of the most common bugs in hand-written Llama
> implementations.

## 5. The feed-forward network (SwiGLU)

After attention mixes information *between* tokens, the FFN processes each token on its own:

```rust,ignore
matmul(&mut s.hb,  &layer.w_gate, &s.xb);   // 960  -> 2560
matmul(&mut s.hb2, &layer.w_up,   &s.xb);   // 960  -> 2560
s.hb.iter_mut().zip(&s.hb2).for_each(|(g, u)| *g = silu(*g) * u);
matmul(&mut s.xb,  &layer.w_down, &s.hb);   // 2560 -> 960
```

Expand to a wider space, apply a nonlinearity, project back. The "GLU" (gated linear unit) part:
`silu(gate)` acts as a soft, learned *switch* for each of the 2,560 features, deciding how much of
`up` passes through. Researchers often describe FFN layers as where much of a model's factual
knowledge is stored, as key→value memories.

> [!IMPORTANT]
> **Pause and predict**
>
> Count the weights. Attention has Wq (960×960), Wk and Wv (960×320 each) and Wo (960×960). The FFN
> has three 960×2560 matrices. Which part of each layer holds most of the parameters?

Attention: 921,600 + 2 × 307,200 + 921,600 ≈ 2.46M. FFN: 3 × 2,457,600 ≈ 7.37M. **The FFN holds
three quarters of each layer's weights**, and therefore about three quarters of the time spent per
token, since we're bandwidth-bound.

## 6. The output: scores for every token

After 32 layers, a final RMSNorm, then one more matmul: 960 → 49,152 scores, called **logits**.

```rust,ignore
{{#include ../../../engine/src/model.rs:tied}}
```

SmolLM2 has no `output.weight` tensor: it **ties** the output matrix to the input embedding table.
The same 49,152 × 960 matrix maps ids to vectors at the start and vectors back to scores at the end.
That saves 47M parameters, 13% of this small model.

## 7. State: allocate once, reuse forever

Every buffer the forward pass needs lives in one struct, allocated once:

```rust,ignore
{{#include ../../../engine/src/model.rs:state}}
```

`forward()` never calls the allocator. Generating a token is ~300 matmuls; allocating and freeing
temporary vectors for each would add latency and fragment the heap. This "preallocate everything"
style is standard in inference engines, games and embedded systems: anywhere latency matters.

> [!WARNING]
> **Common mistake: fighting the borrow checker**
>
> `forward` returns `&mut [f32]`, a slice *inside* `state`. This doesn't compile:
>
> ```rust,ignore
> let logits = model.forward(state, id, pos);
> state.tokens.push(id);           // error: state is still mutably borrowed
> next = sampler.sample(logits);   // ...because logits is used here
> ```
>
> Rust stops you from touching `state` while `logits` still points into it. The fix in
> `generate.rs` is to finish using `logits` first and push afterwards. The compiler forced us to
> make the data flow explicit. In C++ this would compile, and it would only be a bug if `push` ever
> reallocated the buffer `logits` points into.

> [!NOTE]
> **What could be different**
>
> - **Other architectures**: Qwen2 adds biases to Q/K/V, Gemma scales embeddings and uses GeGLU,
>   Mistral uses sliding-window attention, Mixtral replaces the FFN with a *mixture of experts*
>   (route each token to 2 of 8 FFNs). Each is a few lines of difference in `forward`.
> - **f16 KV cache**: halves the cache memory and bandwidth, at a tiny accuracy cost.
> - **FlashAttention**: computes attention in tiles without ever materializing the full score array.
>   It matters for long sequences on GPUs; for one token at a time on a CPU, our loop is already fine.

## Exercises

1. Comment out both `self.rope(...)` calls and generate with `--temperature 0`. Describe the output.
   Why does it still produce *real words*?
2. Break GQA: replace `(h / kv_mul)` with `(h % c.n_kv_heads)`. The program still runs and never
   crashes. What happens to the text, and why is this kind of bug dangerous?
3. Print the attention weights of the last layer, head 0, for the prompt
   `"The cat sat on the mat. The cat"`. Which earlier positions get the most weight?
4. Compute the total parameter count from the shapes alone (embeddings + 32 layers + norms), and
   check it against the 361.8M that `engine info` reports.

<details>
<summary><b>Solution hints</b></summary>

1. Without positions, attention sees a *bag* of tokens. Local word statistics still produce real
   words, but the order and coherence fall apart: repetitive phrases, broken grammar.
2. Query heads read the wrong K/V groups. The output is plausible-looking but degraded. Silent
   numerical bugs like this are why you diff against a reference (e.g., greedy output or logits from
   llama.cpp) instead of eyeballing the text.
3. You'll often see "induction" behaviour: the second `cat` attends to the token *after* the first
   `cat` (`sat`), which is how models copy patterns from context.
4. Embeddings 49,152 × 960 = 47.19M. Per layer: 2.46M attention + 7.37M FFN + 1,920 norm weights ≈
   9.83M; × 32 = 314.6M. Plus the final norm (960) ≈ **361.8M**.

</details>

**Next:** we have 49,152 scores. How do we pick *one* token? [Sampling](sampling.md).
