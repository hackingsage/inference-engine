# Constrained Decoding

> **Source:** `engine/src/json.rs`, `engine/src/generate.rs` (`sample_constrained`),
> `server/openai.go` (`response_format`) · **You'll learn:** grammars as state machines, pushdown
> automata, masking logits, why the mask can't fix *content*, and what it costs per token.

Every agent failure we've seen so far had the same shape: the model was *asked* for a JSON object and
produced something else. Prose around the JSON, a Markdown fence, two objects at once, a fake
`Observation:` line. We fought back with prompts, few-shot examples and a forgiving parser. All of
those make good output *more likely*.

This chapter makes bad output **impossible**.

## The idea in one paragraph

At every step the model gives us 49,152 logits, one per token, and we sample one. Before sampling,
ask of every token: *"if the model said this next, would the text so far still be the beginning of a
valid JSON object?"* Set the logit of every token where the answer is no to −∞. Softmax turns −∞ into a
probability of exactly 0, so those tokens can never be sampled, whatever the temperature. The model
still chooses *what* to say; we only remove the options that would break the format.

```mermaid
flowchart LR
    L["logits<br/>49,152 scores"] --> M{"for each token:<br/>still valid JSON?"}
    M -- "no" --> X["logit = -inf"]
    M -- "yes" --> K["keep"]
    X --> S["softmax + sample"]
    K --> S
    S --> A["advance the grammar<br/>state by that token"]
```

## Recognising JSON, one byte at a time

"Is this a valid prefix of a JSON object?" needs a recognizer we can feed one byte at a time. JSON has
nesting (`{"a": [1, {"b": 2}]}`), and a plain finite state machine can't count brackets. So we use a
**pushdown automaton**: a state machine plus a stack of open containers.

```rust,ignore
{{#include ../../../engine/src/json.rs:state}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> The mask has to try all 49,152 tokens at every step, each from the current state. What property must
> `JsonState` have for that to be fast?

It must be cheap to copy. Each token gets a fresh copy of the state, feeds its bytes, and the copy is
thrown away. A `Vec` for the stack would mean 49,152 heap allocations per step. Instead the stack is a
`u32` bitmask (bit *i* = 1 if the *i*-th open container is an array) plus a depth, so the whole state is
a few bytes and `Copy`. Nesting is capped at 32, which real tool calls never approach.

The transition function is a big `match` over the current mode and the next byte:

```rust,ignore
{{#include ../../../engine/src/json.rs:feed}}
```

Points worth reading slowly:

- **Strings** accept any byte except raw control characters, including UTF-8 continuation bytes, so
  `"café 🐍"` works without the recognizer knowing anything about Unicode.
- **Numbers have no closing delimiter.** `12` might become `123`. So a number "ends" at the first byte
  that can't extend it, and that byte is then processed again as whatever comes next (the recursive
  `self.feed(b)`). `{"a": 01}` is rejected because JSON forbids leading zeros.
- **Whitespace is capped** at two in a row. Without the cap, a small model can emit `\n\n\n\n…`
  forever while remaining perfectly valid JSON. That's a real failure mode, and a grammar alone
  doesn't prevent it.
- **The top level must be an object**, starting with `{` and no leading space. The agent's protocol
  says "reply with exactly ONE JSON object", and now that's enforced, not requested.

## The mask

```rust,ignore
{{#include ../../../engine/src/json.rs:mask}}
```

Two details make it correct:

1. **Special tokens are never JSON.** `<|im_start|>` decodes to the text `<|im_start|>`, which would be
   fine *inside a JSON string*. If the mask allowed it, the model could open a new chat turn in the
   middle of its own answer. So special tokens are always masked, except end-of-generation.
2. **End-of-generation is allowed only when the object is complete, and then it's the *only* option.**
   The model can't stop early (leaving broken JSON), and it can't keep talking after the closing `}`.

And the sampler applies it:

```rust,ignore
{{#include ../../../engine/src/generate.rs:sample_constrained}}
```

> [!WARNING]
> **Common mistake: the token that isn't text**
>
> The first version of `sample_constrained` advanced the grammar state with *every* sampled token,
> including end-of-generation. Its bytes are the text `<|im_end|>`, which isn't valid after a complete
> object, so the "impossible" `expect` fired on the very first real run. The panic message, after
> adding details, said exactly what happened:
>
> ```text
> masked token sampled: id 2 bytes "<|im_end|>" logit 0.9999918 state JsonState { mode: Done, ... }
> ```
>
> The mask was right; the bookkeeping after it was wrong. A detailed panic message turned a confusing
> crash into a one-line fix.

## What it does, and what it can't do

> [!TIP]
> **Try it**
>
> ```powershell
> .\engine\target\release\engine generate --model models\smollm2-360m-instruct-q8_0.gguf --temperature 1.0 --json true --prompt "<|im_start|>user`nGive me a JSON object describing a cat with fields name and age.<|im_end|>`n<|im_start|>assistant`n"
> ```

Unconstrained, the 360M model wraps its answer in a Markdown fence (```` ```json ... ``` ````), which a
strict parser rejects. Constrained, three seeds at temperature 1.0:

```text
seed 1: {  "name": "Mittens",  "age": 3 }
seed 2: {  "name": "Whiskers", "age": 5 }
seed 3: {  "name": "Whiskers", "age": 5 }
```

Clean objects, and generation stops at the closing brace. Now push the temperature to 1.5 and ask
"What is 6 times 7? Reply as JSON.":

```text
seed 2: {  "": 60,  "":14596187354612,  "": 0.012724064500187641 }
seed 3: {"6":{"value":"66"},"7":"77","productContext":[]}
seed 4: {  ":object:** unit tangyiorirmavourfourth i publisher(lampezsonchoices  all english ...
```

> [!IMPORTANT]
> **Pause and predict**
>
> All three of these are valid JSON (or valid JSON prefixes). What does that tell you about what a
> grammar constraint guarantees?

**Form, never content.** Seed 2 is perfectly valid JSON and completely meaningless, and seed 4 rambles
inside a string until it runs out of tokens. The mask removes *invalid* options; it can't make the
remaining ones *good*. If the model's probability mass is mostly on nonsense, the mask hands you
well-formed nonsense. The engine's test `constrained_output_always_parses` checks exactly the
guarantee we have: every output is a valid prefix, and every finished output parses.

## The cost

The mask feeds ~49k tokens' bytes through the recognizer every step, in parallel. On the 360M model,
constrained decoding ran at 66-71 tok/s against 72-76 unconstrained: roughly 1 ms per step, a few
percent. Production implementations make it cheaper still by precomputing, for each grammar state,
which tokens are allowed (a token trie walked once per state, or a cached mask per state).

## Using it from the API

The gateway maps OpenAI's `response_format` onto the engine's `json` flag:

```json
{"messages": [...], "response_format": {"type": "json_object"}}
```

`{"type": "json_schema", ...}` gets a clear `400`: that would need a compiler from JSON Schema to a
grammar, which we haven't built (exercise 4). Combining JSON mode with `tools` is also a `400`, because
native tool calls use the model's own `<tool_call>` format, not a bare object.

The agent and the eval runner take `--constrained`:

```powershell
python -m agent.evals --url http://127.0.0.1:8080/v1 --repeat 3 --constrained
```

## Results

The full eval suite, `--repeat 3`, text-JSON mode with and without `--constrained`, on both models
(same engine and gateway, run back to back):

| Model | Text mode | Constrained |
|---|---|---|
| SmolLM2-360M | 6/60 | 6/60 |
| SmolLM2-1.7B | 29/60 | 29/60 |

Not one task changed, on either model. Before concluding that the constraint does nothing, look at what
the traces say about the *replies*:

| Model, mode | Replies | Not a pure JSON object | Unusable as an action |
|---|---|---|---|
| 360M, text | 275 | 103 | 105 |
| 360M, constrained | 247 | 23 | 62 |
| 1.7B, text | 167 | 17 | 3 |
| 1.7B, constrained | 171 | **0** | **0** |

The constraint did exactly what it promises. On the 1.7B model **every** reply became one clean JSON
object, where text mode produced 17 malformed ones like
`{"tool": ...}\n\nObservation: 18.0`, with a hallucinated observation tacked on. On the 360M model,
malformed replies dropped from 103 to 23, and all 23 are outputs cut off by `max_tokens` while the model
rambled inside a number (`"expression": "3.141592653599999999999…`).

> [!IMPORTANT]
> **Pause and predict**
>
> Format errors went to zero on the 1.7B, but the score didn't move at all. Why?

Because format was no longer what failed. The [Evals and Tracing](evals-tracing.md) chapter's fix (keep
only the parsed action in the history) had already neutralised the junk the 1.7B model appended, so its
remaining failures are about *reasoning*: reading the wrong file, the precedence error in
`12 + 18 + 27 / 3`, inventing a review instead of reading it. The 360M model shows the other half of
"form, not content": 39 of its constrained replies were valid JSON with the wrong keys (neither `tool`
nor `answer`), which a grammar that allows *any* object can't prevent.

This is a typical result, and a useful one. Constrained decoding removes a whole class of failures
**for free** (about 1 ms per step, no prompt engineering), and it's essential when a program must parse
the output. But it can't make a model smarter. To move this score, you'd constrain the *keys* too (exercise
3), and beyond that you need a better model, better tools, or better task decomposition.

> [!NOTE]
> **What could be different**
>
> - **A general grammar engine**: llama.cpp's GBNF grammars, or Outlines and XGrammar compile any
>   context-free grammar or JSON Schema into a token-level automaton. With a schema, the mask would
>   also force the *keys* (`"tool"` and `"args"`, or `"answer"`) and the tool names, removing even more
>   failure modes.
> - **Fast masks**: precompute, for each grammar state, the bitset of allowed tokens. XGrammar splits
>   tokens into those whose validity depends only on the state and the few that need the stack, and
>   caches the first group.
> - **Native tool calling + a grammar**: constrain the arguments inside `<tool_call>` to the tool's JSON
>   Schema. That's what "strict" function calling in commercial APIs does.
> - **Token healing**: the prompt's last token can make the natural first output token awkward. Some
>   systems back up one token and let the constrained sampler redo it.

## Exercises

1. Add a test that the recognizer rejects `{"a": 1}{` and accepts deeply nested arrays up to depth 32
   but not 33.
2. Count how many tokens the mask allows right after `{` and right after `{"tool": "`. Explain the
   difference.
3. Restrict the top-level keys: after `{` allow only `"tool"`, `"args"` or `"answer"`. (Hint: add a mode
   that tracks which allowed key prefix you're inside.) Rerun the evals.
4. Sketch a compiler from a tiny JSON Schema subset (object with required string properties) to the
   recognizer's modes. What's the hardest part?

<details>
<summary><b>Solution hints</b></summary>

1. After the top-level `}` the state is `Done`, which rejects every byte. The depth check lives in
   `push`, so 33 opening brackets fail on the last one.
2. After `{`: only tokens starting with `"` or `}` (or up to 2 whitespace), a few thousand at most.
   Inside a string almost every token is allowed: any token without a raw control character or an
   unescaped `"` in the wrong place.
3. Keep a small "allowed key" trie in the state; reject bytes that leave it. Because it's a fixed set of
   short strings, it fits in a few more bytes of `Copy` state.
4. Required properties, in any order, with optional whitespace: the set of keys still missing has to
   be part of the state. That's exponential in the worst case, which is why real implementations fix
   the property order.

</details>
