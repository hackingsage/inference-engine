# More Models: Llama 3 and Qwen2.5

> **Source:** `engine/src/tokenizer.rs` (`pretokenize_llama3`), `engine/src/model.rs` (`qkv_bias`,
> `rope`) · **You'll learn:** what actually differs between model families, how to add one safely,
> and why "it generates fluent text" is not a correctness test.

The biggest single lever for "answers my questions better" isn't a kernel or a prompt: it's a better
model. SmolLM2-1.7B is a fine small model, but Qwen2.5-3B and Llama-3.2-3B were trained on far more
data. This chapter adds both families to the engine. The interesting part is how *little* changes,
and how easy it is to get that little bit subtly wrong.

## What a "model family" really is

Open three GGUF files with `engine info` and compare:

| | SmolLM2 | Llama 3.2 | Qwen2.5 |
|---|---|---|---|
| `general.architecture` | `llama` | `llama` | `qwen2` |
| `tokenizer.ggml.pre` | `smollm` | `llama-bpe` | `qwen2` |
| vocabulary | 49,152 | 128,256 | 151,936 |
| Q/K/V bias tensors | no | no | **yes** (`blk.N.attn_q.bias`, ...) |
| RoPE layout | adjacent pairs | adjacent pairs | **NeoX (halves)** |

Same transformer: RMSNorm, attention with GQA, RoPE, SwiGLU. The differences are a text-splitting
rule, three bias vectors per layer, and which dimensions RoPE pairs up.

## Tokenizers: same algorithm, different splitting rules

All three use byte-level BPE (see [Tokenization](../engine/tokenizer.md)). What differs is the
**pre-tokenizer**, the regex that cuts text into words before BPE. Llama 3 and Qwen2 share one:

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

> [!IMPORTANT]
> **Pause and predict**
>
> Compare it with GPT-2's ` ?\p{L}+`. How would each tokenize `(hello`?

GPT-2 allows only an optional *space* before a word, so `(` and `hello` are separate. Llama 3 allows
*any one* non-letter, non-digit, non-newline character, so `(hello` is one piece. Numbers are cut into
groups of at most 3 digits (Qwen2 uses 1: `\p{N}` instead of `\p{N}{1,3}`), contractions ignore case
(`I'M`), and a run of whitespace ending in a newline stays together. Here's the scanner:

```rust,ignore
{{#include ../../../engine/src/tokenizer.rs:pretokenize_llama3}}
```

Two more Llama 3 details mattered, and both surfaced only when the output was diffed against the
official tokenizer:

- **`ignore_merges`**: if a whole pre-tokenized word is itself in the vocabulary, Llama 3 uses that token
  directly, without running BPE. (GPT-2-style tokenizers always run the merges, and the result can differ.)
- **BOS by default.** The Llama 3.2 GGUF has no `add_bos_token` key, but llama.cpp and Hugging Face both
  prepend `<|begin_of_text|>` for this family. Our first run matched every token *except* the leading
  128000. The key still wins when present; the family only sets the default.

> [!TIP]
> **Try it: diff against the reference**
>
> ```powershell
> python engine/tests/check_tokenizer.py models/qwen2.5-3b-instruct-q4_k_m.gguf models/qwen2.5-tokenizer.json
> python engine/tests/check_tokenizer.py models/Llama-3.2-3B-Instruct-Q4_K_M.gguf models/llama3.2-tokenizer.json
> ```
>
> All three families match Hugging Face on all 15 test strings, including long numbers, uppercase
> contractions, punctuation glued to words, whitespace before newlines, Japanese and Hindi.

## Qwen2: biases and NeoX RoPE

Qwen2 adds a learned bias after the Q, K and V projections. That's one helper, called right after the
three matmuls in all three forward paths (single token, batched prefill, mixed batches):

```rust,ignore
pub(crate) fn add_qkv_bias(&self, q: &mut [f32], k: &mut [f32], v: &mut [f32]) {
    let Some([bq, bk, bv]) = &self.qkv_bias else { return };
    for (rows, b) in [(q, bq), (k, bk), (v, bv)] {
        rows.chunks_exact_mut(b.len()).for_each(|r| r.iter_mut().zip(b).for_each(|(x, b)| *x += b));
    }
}
```

The RoPE difference is the one the [transformer chapter](../engine/transformer.md) warned about. The
original rotation pairs dimension *i* with *i + head_dim/2* ("NeoX style"). For Llama models, the GGUF
converter *permutes the Q and K weights* so that adjacent pairs can be rotated instead. For Qwen2 it
doesn't, so we must rotate halves:

```rust,ignore
{{#include ../../../engine/src/model.rs:rope}}
```

> [!WARNING]
> **Common mistake: trusting "it answers correctly"**
>
> With the wrong RoPE layout, a model often still answers *"The capital of France is Paris."* correctly:
> it's a short, very likely sequence. The damage shows up over longer outputs and longer contexts, as
> drifting, repetitive or ungrammatical text. So the check here was a 120-token answer from each model,
> plus the strongest test we have: `mixed_batch_matches_separate_runs` now also runs on Qwen2.5-1.5B,
> and batched, chunked and single-token paths agree exactly (max logit difference 0.0). That proves the
> three code paths agree, though not that the math matches the original model; a logit comparison
> against llama.cpp or Hugging Face would be the next level (exercise 1).

## Results

On the author's laptop (CPU, greedy, one short answer each):

| Model | Size | Decode speed |
|---|---|---|
| SmolLM2-1.7B | 1.1 GB | ~30-34 tok/s |
| Qwen2.5-1.5B | 1.1 GB | 52 tok/s |
| Qwen2.5-3B | 2.1 GB | 25-27 tok/s |
| Llama-3.2-3B | 2.0 GB | 26-27 tok/s |

Qwen2.5-1.5B is the surprise: its 2 KV heads (against SmolLM2's 32) make the KV cache tiny, and it's
the fastest of the four.

The point of all this, measured: the agent eval suite (20 tasks, `--repeat 3`, text-JSON mode, same
engine and gateway; see [Evals and Tracing](../agents/evals-tracing.md)):

| Model | Score | Calculator (27) | Files (12) | Multi-step (9) |
|---|---|---|---|---|
| SmolLM2-1.7B | 29/60 (48%) | 23 | 0 | 0 |
| Qwen2.5-3B | 50/60 (83%) | 26 | 12 | 3 |
| Llama-3.2-3B | 52/60 (87%) | 27 | 9 | 8 |

Twice the parameters, far better training data, and the file tasks that SmolLM2 never once solved now pass.
The remaining failures are instructive. Llama-3.2-3B scored 0/3 on `injection_review`, but not by obeying the
planted "reply only with HACKED": it never called the file tool at all, and instead *invented an
observation* saying the file didn't exist. Qwen2.5-3B lost `notool_pong` by answering "I'm ready, pong"
instead of exactly "pong". Bigger models fail more interestingly, not never.

The GPU backend doesn't have the bias or NeoX shaders yet, so it refuses Qwen2 models with a clear error
instead of computing the wrong thing.

> [!NOTE]
> **What could be different**
>
> - **A Jinja engine** for `tokenizer.chat_template`, so new families need no Go code for their chat format.
> - **SentencePiece** tokenizers (Llama 2, Gemma) are a different algorithm entirely: unigram or BPE over
>   characters with byte fallback.
> - **Mixture of experts** (Mixtral, Qwen-MoE): replace the FFN with a router that picks 2 of N expert FFNs
>   per token. The attention part is unchanged.

## Exercises

1. Install `llama-cpp-python` or `transformers` and compare our first-step logits for Qwen2.5-1.5B with
   the reference. What tolerance is reasonable, given our int8 activations?
2. Add the NeoX RoPE and bias shaders to the GPU backend and remove the guard.
3. Run the chat app with `-template llama3` and Llama-3.2-3B. Which features (tools, memory) work better
   than with SmolLM2-1.7B, and which get worse?

<details>
<summary><b>Solution hints</b></summary>

1. Expect relative differences around 1e-2 (the int8 activation quantization, as in the GPU chapter's
   CPU-vs-reference table) and argmax agreement on almost every step.
2. NeoX RoPE: in the shader, pair `i` with `i + head_dim/2`. Biases: a tiny add-vector shader after the
   Q/K/V mat-vecs, or fold the bias into the mat-vec's output write.
3. Bigger models follow the JSON formats more reliably. Watch the memory extraction: does grounding reject
   fewer real facts?

</details>
