# The Big Picture: One Question, Three Programs

Before we touch a single file, I want you to have a map in your head. Each later chapter zooms
into one region of that map, and you'll always know where you are.

## What a language model actually is

Strip away the hype and a large language model is **a function**:

```text
next_token_scores = model(tokens_so_far)
```

You give it a list of integers (tokens, which stand for pieces of text) and it gives back one score
for *every* token in its vocabulary: 49,152 numbers for our model. A high score means "this is a
likely next token".

That's it. The model doesn't "write a paragraph". It predicts **one** token. To get a paragraph, we
call it in a loop:

```text
tokens = tokenize("The capital of France is")
loop:
    scores = model(tokens)
    next   = pick_one(scores)        # "sampling"
    if next == END: break
    tokens.append(next)
    print(detokenize(next))
```

> [!IMPORTANT]
> **Pause and predict**
>
> If the prompt is 20 tokens and we generate 100 more, how many times do we call `model(...)`?
> And how many tokens does the model have to *look at* in total, if it re-reads everything each time?

We call it about 100 times (once per new token). If the model re-read the whole sequence each time,
it would process 20 + 21 + 22 + … + 120 ≈ **7,000** token-steps to produce 100 tokens. That
quadratic waste is why the **KV cache** exists: it lets each call do work for just *one* new token.
Keep that in mind; it's the most important optimization in the book, and it shows up again in
chapter after chapter.

## Where the "knowledge" lives

The `model(...)` function is a fixed recipe (the *architecture*: the same for every Llama-family
model) combined with ~362 million numbers (the *weights*: what training produced). The recipe is
about 150 lines of Rust in our engine. The weights are the 386 MB file you downloaded.

So "running a model" means doing the recipe's arithmetic with the file's numbers. Almost all of that
arithmetic is one operation, repeated: **multiply a matrix by a vector**. If you remember only one
thing from this chapter, remember that. It's why Part II (CPU performance) and Part V (GPU) are
mostly about making one function fast.

## The two phases of generation

Every request has two distinct phases with very different performance:

```mermaid
flowchart LR
    P["<b>Prefill</b><br/>process all prompt tokens<br/>(can be done in parallel)"] --> D["<b>Decode</b><br/>generate one token at a time<br/>(inherently sequential)"]
```

- **Prefill**: we already know all the prompt tokens, so in principle we could process them all at
  once. That's lots of parallel work, so it's limited by **compute**.
- **Decode**: each new token depends on the previous one, so we go one at a time, and each step has
  to read *all* the weights from memory to do relatively little math. That makes it limited by
  **memory bandwidth**.

Users feel prefill as **time to first token** (TTFT) and decode as **tokens per second**. Serving
systems obsess over both.

## The three programs

Now the system. Why three programs in three languages instead of one?

```mermaid
sequenceDiagram
    participant A as agent (Python)
    participant G as gateway (Go)
    participant E as engine (Rust)
    A->>G: POST /v1/chat/completions {messages}
    G->>G: validate, apply chat template, wait in queue
    G->>E: {"prompt": "<|im_start|>user..."}
    loop every token
        E->>E: forward pass + sample
        E-->>G: {"token": "Par"}
        G-->>A: data: {"delta": {"content": "Par"}}
    end
    E-->>G: {"done": true, ...}
    G-->>A: data: [DONE]
```

Each program does what its language is best at:

- **Rust engine**: the arithmetic. It needs to be as fast as C, with full control over memory
  layout, but we'd also like the compiler to catch memory bugs. No garbage collector pausing
  mid-token. The engine knows *nothing* about HTTP, users or chat formats.
- **Go gateway**: the network edge. HTTP, input validation, queueing, streaming, timeouts,
  cancellation, metrics. Go's standard library and goroutines were designed for exactly this, which
  is why Kubernetes, Docker and most cloud infrastructure are written in Go. The gateway knows
  *nothing* about tensors.
- **Python agent**: the orchestration. It decides what to ask the model, parses its answers, and
  calls tools. Python is where the AI ecosystem lives and where iteration is fastest.

> [!NOTE]
> **What could be different**
>
> Plenty of real systems are a single program: `llama.cpp`'s server is C++ end to end, and Ollama is
> Go wrapping C++. We split into three to learn three ecosystems and because this mirrors how
> production serving often works (vLLM's engine is separate from its API server, and a gateway like
> LiteLLM often sits in front). The cost is that we have protocols to design and keep in sync. You'll
> see that trade-off in Part III.

## The plan

Here's how the rest of the book walks this map:

| Part | Zoom into | Big idea |
|---|---|---|
| I | the engine | correctness: turning a file of numbers into text |
| II | the engine's hot loop | speed: measure, then optimize what matters |
| III | gateway ↔ engine | many users at once: batching, paging, backpressure |
| IV | the agent | reliability: making a small model do real work |
| V | the engine, again | the same math on a GPU |

Let's open the model file. On to [GGUF](../engine/gguf.md).
