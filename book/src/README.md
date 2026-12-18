# Inference From Scratch

> Build a large-language-model inference engine in **Rust**, an OpenAI-compatible server in **Go**,
> and a tool-using agent in **Python**, starting from the first byte of a model file and ending
> with a GPU backend. No ML frameworks and no magic: every line is explained.

Hello, and welcome.

Here is what we're going to do together. You'll type a question into a terminal:

```text
$ python -m agent "What is 17.5% of 2480?"
```

and a program *you* understand completely will answer it. Not "understand" in the sense of
"I know which library to call", but in the sense that you could point at any part of the system and
explain what it does, why it was built that way, and what else we could have done.

That question will travel through three programs:

```mermaid
flowchart LR
    A["agent (Python)<br/>decides what to do,<br/>calls tools"] -- "HTTP: OpenAI API" --> G["gateway (Go)<br/>validates, queues,<br/>streams"]
    G -- "TCP: JSON lines" --> E["engine (Rust)<br/>tokenizes, runs the<br/>transformer, samples"]
    E -- "tokens" --> G -- "text" --> A
```

By the end of the book you'll have built every box and every arrow in that picture.

## What you'll learn along the way

This is a book about inference, but inference touches almost every part of systems engineering, so
the detours are the point:

| You'll build | And learn |
|---|---|
| A GGUF model-file parser | binary formats, endianness, alignment, memory mapping, parsing untrusted input |
| A byte-level BPE tokenizer | UTF-8 in depth, regex engines, differential testing |
| A Llama transformer | attention, RoPE, grouped-query attention, the KV cache, numerical stability |
| SIMD int8 kernels | CPU microarchitecture, vector instructions, the roofline model, profiling |
| Batched prefill and K-quants | cache blocking, quantization formats, memory vs. compute bounds |
| A Go gateway | HTTP, Server-Sent Events, backpressure, cancellation, graceful shutdown |
| Continuous batching and a paged KV cache | schedulers, memory allocators, the ideas behind vLLM |
| A load tester | latency percentiles, queueing theory, Little's Law |
| An agent | the ReAct loop, tool sandboxing, prompt injection, evals |
| Constrained decoding | grammars, state machines, token masks |
| A Vulkan backend | GPU architecture, compute shaders, memory types, synchronization |

## Who this book is for

You know the *basic syntax* of Rust, Go and Python: you can write a function, a loop and a struct,
and you've seen `Result` and `?` in Rust and goroutines in Go. That's all. Everything else (what a
transformer is, what SIMD means, how Vulkan works) we build up together from nothing.

You don't need a GPU (we start on the CPU), any machine-learning background, or a math degree.
If you can multiply two numbers and add up a list, you can follow the math.

## How this book was built

This is a project by **Arul Tripathi**, who conceived it, chose what to build at every stage, and ran
and checked everything on the laptop described below. It was built with **Claude** (Anthropic) as an
AI pair programmer, which wrote much of the code and drafted this book under Arul's direction.

The book and the code live in the same repository, and every code listing is pulled straight from
the real source files when the book is built. If a listing shows `model.rs`, that *is* `model.rs`.
The book can't drift out of date with the code.

Every performance number in this book was measured on one specific laptop (an Intel Core Ultra 9
185H with 32 GB of RAM and an Intel Arc integrated GPU, running Windows 11). Your numbers will be
different, and you should measure them yourself.

Ready? Let's start with [how to read this book](start/how-to-read.md).
