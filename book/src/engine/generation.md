# The Generation Loop and the KV Cache

> **Source:** `engine/src/generate.rs` · **You'll learn:** prefill vs. decode, why the KV cache
> turns O(n²) into O(n), reusing the cache across requests (prefix caching), stop conditions,
> context limits, and streaming text safely.

We have every part. This chapter wires them into the loop that turns a prompt into an answer.
It's short code, but it holds the single most important performance idea in LLM inference.

## The whole loop

```rust,ignore
{{#include ../../../engine/src/generate.rs:generate}}
```

Let's trace a real request through it.

## Phase 1: prefill

The listing above calls `model.forward_prefill`, the fast batched version from Part II. To
understand *what* prefill does, start with the simple version it replaced, which is still a perfectly
correct way to do it:

```rust,ignore
for (pos, &id) in prompt_ids.iter().enumerate().skip(reuse) {
    let logits = model.forward(state, id, pos);
    if pos == prompt_ids.len() - 1 {
        next = sampler.sample(logits);
    }
    state.tokens.push(id);
}
```

Every prompt token goes through `forward` so its keys and values land in the cache. We throw away
the logits of every position except the **last**: they're predictions of tokens we already know.
Only the last position predicts something new.

> [!IMPORTANT]
> **Pause and predict**
>
> We already know all the prompt tokens up front. Feeding them through `forward` one at a time
> means 21 separate passes over all 386 MB of weights. Can you think of a better way?

Process them **together**: load each weight once and apply it to all 21 token vectors. The
matrix-*vector* products become one matrix-*matrix* product, the weights get reused 21 times per
load, and we switch from bandwidth-bound to compute-bound. That's **batched prefill**, one of the
biggest wins in Part II, and it's what `forward_prefill` does. With the simple loop, the symptom is
easy to spot in the engine's log: prefill costs about the same *per token* as decode, a sure sign
it isn't batched.

## Phase 2: decode

```text
loop:
    if next is an end-of-generation token: stop ("stop")
    emit next's text
    if we've hit max_tokens or the context size: stop ("length")
    logits = forward(next, pos);  next = sample(logits)
```

Each iteration runs **one** forward pass for **one** token. Thanks to the cache, that pass computes
K and V for the new token only, and *reads* everyone else's from memory.

### What the KV cache saves

Without the cache, generating token n means recomputing keys and values for all n previous
positions. Total work for N tokens: 1 + 2 + … + N ≈ N²/2 token-passes. With the cache: N
token-passes, plus attention reading the cache (which is cheap by comparison until contexts get
long).

> [!TIP]
> **Try it: feel the quadratic**
>
> This is a thought experiment you can actually run: in `generate`, clear the cache before each
> decode step (`state.tokens.clear()` and re-run the whole prefix through `forward`). Generate 100
> tokens and compare the total time. Then put it back.

The cost is memory: 80 KiB per token for this model, as we computed in the last chapter. Running out
of KV-cache memory is the limit on how many users a GPU server can serve at once, which is why Part
III builds a *paged* cache, like an operating system's virtual memory.

## Prefix caching: free speed for conversations

Here's an observation about chat: every request resends the **entire conversation**. Turn 5
contains turns 1-4 word for word. If the engine still has those tokens' K/V from the previous
request, why recompute them?

```rust,ignore
let mut reuse = state.tokens.iter().zip(&prompt_ids).take_while(|(a, b)| a == b).count();
reuse = reuse.min(prompt_ids.len() - 1);
state.tokens.truncate(reuse);
```

`state.tokens` remembers which token sits at each cache position. We count how many leading tokens
of the new prompt match it, and start prefill after them. Cache entries past that point just get
overwritten.

> [!IMPORTANT]
> **Pause and predict**
>
> Why `.min(prompt_ids.len() - 1)`? What breaks if the *entire* prompt matches the cache?

If we skipped every prompt token, the prefill loop wouldn't run, and we'd have no logits to sample
the first new token from. We always re-run at least the last prompt token. That's a classic
off-by-one, and it only shows up when a client sends the same prompt twice.

Here's what that looks like with the agent from Part IV, which resends a growing conversation at
every step (real engine log):

```text
prompt 370 (cached 334) | prefill 2675 ms | 25 tokens at 14.3 tok/s | stop
prompt 431 (cached 395) | prefill 2498 ms | 25 tokens at 10.6 tok/s | stop
prompt 492 (cached 456) | prefill 2250 ms | 25 tokens at 19.9 tok/s | stop
```

Roughly **90%** of each prompt is skipped. Without reuse, each step's prefill would cost ~24 seconds
instead of ~2.5.

> [!IMPORTANT]
> **Pause and predict**
>
> Each step's prompt grows by 61 tokens (370 → 431), but only ~36 need prefill. Where did the other 25 go?

The model *generated* them in the previous step: its 25-token reply is already in the cache. The
agent sends that reply back as text, the gateway wraps it in the chat template, and the tokenizer
re-encodes it into **exactly** the same 25 ids, so they match and are reused. The ~36 tokens left are
genuinely new: the `<|im_end|>` closing the reply (we stopped as soon as we sampled it, so it never
went through `forward`), the template markers for the next turn, and the tool's `Observation: …`
message.

That match is less obvious than it looks. If re-encoding the text gave *different* ids (it can: BPE
doesn't promise `encode(decode(ids)) == ids`), the reuse would stop right at the start of the reply.
Token sequences have to match exactly; text that looks the same isn't enough.

## Stopping

Generation ends for one of three reasons:

| Reason | `finish_reason` | Where |
|---|---|---|
| The model emits an end-of-generation token | `stop` | `tok.eog.contains(&next)` |
| `max_tokens` reached, or the cache is full | `length` | the bounds check |
| The callback returns `false` (client disconnected) | `stop` | `on_text(...)` |

End-of-generation is a *list*, not one id. The GGUF's `eos_token_id` might be `<|endoftext|>`, while
the chat fine-tune actually ends its turns with `<|im_end|>`. Miss one and the model babbles on,
starting a new fake "user" turn. `Tokenizer::from_gguf` collects all the known markers.

The callback is how the engine notices a client disconnecting: the server's callback tries to write
the token to the socket, the write fails, the callback returns `false`, and we stop burning CPU on an
answer nobody will read.

## Streaming text, not tokens

```rust,ignore
let text = utf8.push(&tok.decode_bytes(next));
if !text.is_empty() && !on_text(&text) { ... }
```

Remember the snake emoji split across three tokens? `Utf8Stream` holds bytes back until they form
complete characters, so `on_text` only ever receives valid UTF-8. The emptiness check skips calls for
tokens that were *all* held back.

## Measuring

`generate` returns `Stats`, and both the CLI and the server print them:

```text
[prompt 21 tokens in 1075 ms | 7 tokens at 17.23 tok/s | stop]
```

- **prefill_ms** is what the user feels as *time to first token*.
- **decode tok/s** is reading speed. People read ~5-10 tokens/s, so anything above that feels instant.
- **cached_tokens** is prefix-reuse efficiency.

These three numbers are the vocabulary of every serving-performance discussion you'll ever have.

> [!NOTE]
> **What could be different**
>
> - **Batched prefill**: Part II.
> - **Chunked prefill**: split a huge prompt into chunks interleaved with other users' decode steps,
>   so one 100k-token prompt doesn't freeze everyone else. Part III territory.
> - **Speculative decoding**: a tiny "draft" model guesses 4-8 tokens, and the big model verifies them
>   all in *one* batched pass. If most guesses are right, you get several tokens per big-model pass.
> - **A global prefix cache**: vLLM hashes blocks of KV entries so *any* request sharing a system prompt
>   reuses them. Ours remembers only the previous request.

## Exercises

1. Run the same prompt twice through `engine serve` (use the Go gateway or `ncat`). What does the second
   request's `cached` count show, and what does `.min(len - 1)` do here?
2. Implement a `--no-cache-reuse` flag and measure an agent run with and without prefix reuse.
3. Add **time to first token** to `Stats` (from the start of `generate` until the first `on_text` call)
   and include it in the server's final JSON line.
4. Make the server answer with `finish_reason: "length"` *and* an error message if the prompt alone
   doesn't fit in the context. Today it returns only an error. Which behaviour would a client prefer?

<details>
<summary><b>Solution hints</b></summary>

1. `cached = prompt_tokens − 1`: everything except the last token, which re-runs to produce logits.
2. Expect prefill to grow linearly with conversation length without reuse, and to stay roughly flat
   with it.
3. Capture `Instant::now()` at the top of `generate`, and record the elapsed time inside the first
   successful `on_text` call (an `Option<f64>` that you set once).
4. The OpenAI API returns a 400 error for oversized prompts. Clients generally prefer a clear,
   immediate error to a truncated answer that silently ignored their input.

</details>

**Part I complete.** You now have a correct inference engine and understand every line of it. It
runs at ~16 tokens per second. In Part II we'll find out how far from the hardware's limit that is,
and close the gap.
