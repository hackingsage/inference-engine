# Designing the Backend Seam

> **Source:** `engine/src/model.rs` (`forward`, `State`), `engine/src/gpu/forward.rs` (`GpuModel`,
> `check_against_cpu`, the `gpu_forward_matches_cpu` test)
> · **You'll learn:** what a "seam" is, why the obvious place to plug in a GPU (inside `matmul`) is
> the wrong one, what actually has to cross between the CPU and the GPU per token, what a shared
> `Backend` trait would need to look like, and why we deliberately did *not* write one yet.

The last chapter ended with a design constraint we can't argue with: one submit costs about 0.2 ms
of wall time on this laptop, so the GPU backend must record a *whole token* into one command buffer
and submit it once. This chapter is about the question that comes before any code: **where does the
GPU plug into the engine?** The next chapter builds it.

A **seam** is a place in a program where you can swap one piece of behaviour for another without
editing the code around it. A function boundary is a seam; a trait is a seam; a command-line flag
that picks between two code paths is a seam. Choosing where the seam goes is most of the design of a
backend. Get it wrong and no amount of shader tuning will save you.

## The tempting seam: inside `matmul`

Here is the CPU forward pass again. Read it with one question in mind: if you wanted the GPU to do the
heavy lifting, which line would you change?

```rust,ignore
{{#include ../../../engine/src/model.rs:forward}}
```

Part I taught you that almost all of the time is in `matmul` and `matmul_fused`. So the tempting
answer is: keep `forward()` exactly as it is, and make `ops::matmul` send its work to the GPU.
Every caller gets faster, nothing else changes. One function, one seam. Lovely.

> [!IMPORTANT]
> **Pause and predict**
>
> SmolLM2-1.7B has 24 layers and 7 mat-vecs per layer, plus the output matrix. If every `matmul`
> call became "copy `x` to the GPU, submit one dispatch, wait, copy the result back", how much time
> per token would the submissions alone cost? Compare with the ~28 ms the GPU needs for the whole
> token when it runs in one submit (next chapter's measurement).

169 mat-vecs × ~0.2 ms ≈ **34 ms per token of pure overhead**, more than the entire token takes when
it's done properly. And that's before the copies, and before the fact that the norms, RoPE,
attention and residual adds in between would still run on the CPU, so every intermediate vector has
to cross back and forth. The GPU would spend most of its time idle, waiting for the CPU to hand it
the next 8 KB.

The deeper problem is that `forward()` is written in an **eager** style: each line *executes*
before the next one starts, and its result is sitting in RAM when the line returns. A GPU wants the
opposite. It wants to be told about a long list of work up front, so it can run it without the CPU
in the loop. A seam at the op level only works if the ops don't execute when called but are
*recorded* into a list (a graph) that's executed later. That is exactly how llama.cpp's ggml works,
and it's a big redesign of `forward()`, not a change to `matmul`.

## The seam we chose: the whole `forward()`

So the seam moves up, to the whole token: `forward(token, pos) -> logits`. That signature is
already the boundary between "the model" and "everything that uses it" (`generate`, `bench`, the
tests). What changes is everything *below* it:

```mermaid
flowchart LR
    subgraph CPU["CPU (every token)"]
        T["token id, pos"] --> E["embedding row<br/>(dequantize 1 row)"]
        T --> R["RoPE cos/sin<br/>for this pos"]
        L["logits"] --> S["argmax / sample"]
    end
    subgraph GPU["GPU (everything else)"]
        W["all weights<br/>(uploaded once)"]
        KV["KV cache"]
        A["activations<br/>x, xb, q, k, v, hb, ..."]
        CB["ONE command buffer:<br/>every op of every layer"]
    end
    E --> CB
    R --> CB
    CB --> L
```

> [!IMPORTANT]
> **Pause and predict**
>
> Before you look at the table: for SmolLM2-1.7B, roughly how many bytes have to cross from the CPU
> to the GPU per token, and how many come back? Which direction is bigger, and why?

Here's what crosses the seam, for SmolLM2-1.7B (dim 2048, vocab 49,152, 24 layers, 32 KV heads of
64 dimensions):

| What | Size | How often | Where it lives |
|---|---|---|---|
| All weight matrices | 1053 MB | once, at load | GPU buffers |
| Norm weights, f32 | 0.4 MB | once | GPU buffers |
| KV cache | 384 KiB *written* per token | stays put | GPU buffers |
| Embedding row of this token, f32 | 8 KiB | in, every token | CPU computes, GPU reads |
| Position + RoPE cos/sin table | 260 bytes | in, every token | CPU computes, GPU reads |
| Logits | 192 KiB | out, every token | GPU writes, CPU reads |

Out is bigger than in: 49,152 logits × 4 bytes. That's the price of letting the CPU do sampling, and
it's cheap enough (on an iGPU it's not even a copy, just a read through a mapping). Everything that's
big *and* touched every token (the weights, the KV cache, the activations) never crosses. That's the
real design rule of the seam: **the data that's big and hot lives on the device; only small
per-token values cross.**

> [!NOTE]
> Moving sampling to the GPU would shrink "out" to 4 bytes (one token id). For greedy decoding
> that's a single argmax shader. We kept sampling on the CPU because the sampler (temperature, top-p,
> seeded RNG) is shared with `generate` and the server, and 192 KiB per token is noise next to
> 1053 MB of weights. Exercise 3 asks you to measure that claim instead of trusting it.

## What a shared trait would need

If we wanted `generate`, `bench` and the server to run on *either* backend without knowing which,
we'd need a trait. Let's design it on paper, because the design tells you what's hard.

Start with what `forward()` takes: `&self` (the model: weights), `&mut State` (the sequence: KV
cache and scratch), a token and a position. Each of those means something different on a GPU:

- **Weights.** On the CPU, a `Weight` is a slice of the memory-mapped file: zero copies. On the GPU
  it's a set of Vulkan buffers in a *different layout* (repacked Q8_0 and Q6_K). So the trait can't
  say "weights are `&[u8]`": they have to be an opaque **handle** that each backend defines.
- **State.** The CPU's `State` is a bunch of `Vec<f32>`. The GPU's is buffers *on the device*,
  allocated once, bound into descriptor sets, and baked into a recorded command buffer. Again: an
  opaque, backend-defined type.
- **The call itself.** On the CPU, `forward()` can't fail. On the GPU, it can: the device can be lost
  (a driver reset), memory can run out, a fence wait can time out. So it returns a `Result`.
- **The result.** Logits as a slice, valid until the next call. On the GPU that slice is a view of a
  host-visible buffer, which is only safe to read after the fence. So the borrow must end before the
  next submit, which is exactly what `&mut self` in the signature already guarantees.

Put together, it would look something like this (this trait is *not* in the code):

```rust,ignore
/// A way to run the Llama forward pass. Not in the engine: a sketch of the seam.
trait Backend {
    /// The model's weights in this backend's layout: mmap slices, or GPU buffers.
    type Weights<'a>;
    /// One sequence's state: KV cache and scratch, wherever this backend keeps them.
    type Seq;

    fn load<'a>(&self, model: &Model<'a>) -> Result<Self::Weights<'a>>;
    fn new_seq(&self, w: &Self::Weights<'_>, ctx: usize) -> Result<Self::Seq>;
    /// Run one token at `pos` (positions 0..pos already cached). ONE submit on a GPU.
    fn forward<'s>(&self, w: &Self::Weights<'_>, s: &'s mut Self::Seq, token: u32, pos: usize)
        -> Result<&'s [f32]>;
}
```

Three things in it are worth a second look.

1. **Associated types, not `Box<dyn ...>`.** The CPU implementation's `Weights` is just today's
   `Model` and costs nothing extra. A trait object would put a virtual call and a heap allocation
   on the CPU's path to buy flexibility we don't need: we pick the backend once, at startup.
2. **"One submit per token" isn't in the types.** Nothing in a Rust signature can say "and do it
   with one `vkQueueSubmit`". It's a performance contract, and the only way to enforce it is a
   benchmark. The trait's doc comment says it; the GPU's timestamps check it.
3. **The trait is per token, single sequence.** That's what `GpuModel` can do today. But the CPU
   can do *more*: `forward_prefill` runs a 64-token chunk at once, and `forward_batch` runs many
   sequences over a paged KV cache for the server (Part III). A trait has to decide what to do with
   those. Include them, and the GPU must implement batched prefill and paged attention before it can
   exist at all. Leave them out, and the server can't use the trait, because it needs `forward_batch`.

## Why we didn't write it (yet)

So `engine/src/gpu/forward.rs` contains a **second implementation** of the forward pass, with the same
shape as the first, and no trait joining them:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:gpu_model}}
```

`GpuModel::forward(token, pos) -> Result<(logits, timing)>` mirrors `Model::forward(state, token,
pos) -> logits`. When this was written, the only callers were `gpu-generate` and the tests.
(The server came later, [through a much narrower hook](../advanced/gpu-batched.md#putting-it-in-the-server).) We stopped there on purpose:

- **Two implementations aren't enough to know the right abstraction.** With one CPU backend and one
  GPU backend that does a third of what the CPU does, any trait we wrote today would be shaped by
  whichever one we looked at last. The usual rule of thumb is to wait for the third case, or at least
  for the second one to be complete. (A Metal or CUDA backend, or a GPU `forward_batch`, would tell us
  far more about the right trait than thinking harder would.)
- **The CPU code would pay for it.** `model.rs` is the most-read file in this book. Threading a
  generic backend parameter through `generate`, `bench`, the scheduler and the server would make
  every one of them harder to read, today, for a GPU path that only `gpu-generate` used.
- **A wrong abstraction is more expensive than duplication.** The duplication here is small: the
  sequence of steps in `GpuModel::new` repeats the structure of `forward()`, about 40 lines. If the
  trait turns out wrong, every backend has to be bent to fit it. If the duplication turns out wrong,
  you delete 40 lines.
- **The seam is defined by a test instead.** What makes two forward passes interchangeable isn't a
  shared signature, it's that they compute the same logits. That we *can* check today:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:test}}
```

That test is the contract of the seam: any backend that wants to stand in for `Model::forward` must
pass it. It feeds the same tokens through both and compares the logits step by step (the next
chapter explains the thresholds, and why the CPU is the *less* exact of the two). When a third
backend arrives, the test already exists, and the trait can be extracted from three working
implementations instead of guessed from one.

> [!WARNING]
> **Common mistake: the seam that leaks**
>
> The easiest way to wreck a backend seam is to let one backend's types show through it: a
> `vk::Buffer` in a function signature that the CPU path has to fill with a null handle, an
> `Option<&Gpu>` threaded through `generate`, or "just read the hidden state back for a moment" to
> debug a layer and forgetting to remove it (that one costs a sync point per layer, the exact thing
> the seam exists to avoid). If code above the seam ever needs to know *which* backend it's using,
> the seam is in the wrong place.

> [!WARNING]
> **Common mistake: designing the trait before the second backend works**
>
> It feels responsible to write `trait Backend` first and implement it twice. In practice, the
> first draft encodes CPU assumptions you can't see yet: that `forward` can't fail, that state can be
> resized, that intermediate tensors can be read at any time, that a call returns when the work is
> done. Every one of those is false on a GPU. Write the second implementation concretely, check it
> against the first, and *then* look at what the two have in common.

## Ownership on the device side

One thing the seam does force on us, trait or not, is a clear answer to "who owns what, and in which
order does it die?" `GpuModel<'g, 'a>` has two lifetimes, and each one is a promise the borrow
checker enforces:

- `'g`: it borrows the `Gpu` (device, queue, command pool). Every buffer and pipeline it owns was
  created from that device, so the device must outlive them. Same rule as `Buffer<'g>` and
  `Kernel<'g>` in the earlier chapters.
- `'a`: it borrows the memory-mapped GGUF file, through the embedding table it keeps
  (`embd: Weight<'a>`). The CPU reads one embedding row per token straight from the mmap, so the file
  must stay mapped while the model is alive.

Its `Drop` waits for the device to go idle, frees the command buffer and the descriptor pool, and
then lets its fields drop: the pipelines, then the buffers. If you've done the exercises in the
Vulkan chapter, you'll recognise the pattern: **wait, then destroy children before parents**.

## What could be different

> [!NOTE]
> **What could be different**
>
> - **llama.cpp (ggml)** puts the seam at the op level, and makes it work by never executing ops
>   eagerly: the model code builds a *graph* of tensor operations, and a backend (CPU, CUDA, Metal,
>   Vulkan, SYCL, ...) computes the whole graph. A scheduler can even split one graph across
>   backends, putting some layers on the GPU and the rest on the CPU. That's the most flexible seam,
>   and the most work: you need a graph representation, an allocator for intermediate tensors and a
>   scheduler before you can run a single token.
> - **Tensor-carries-its-device** (PyTorch, and Rust's candle): every tensor knows which device it
>   lives on, and each op dispatches on that. The model code reads like our eager `forward()`, but
>   GPU ops are *queued* (asynchronous) rather than executed, which hides most of the submit cost. The
>   framework does the batching of work you'd otherwise do by hand.
> - **A generic backend parameter** (Rust's burn: `Model<B: Backend>`): the whole model is generic
>   over the backend, monomorphised at compile time, so there's no runtime cost. It's the trait in
>   this chapter taken all the way, and it shows the cost we avoided: every type in the program grows
>   a `B`.
> - **CUDA Graphs** capture a sequence of kernel launches once and replay them with one call: the same
>   "record once, submit per token" idea we use with a Vulkan command buffer, on NVIDIA's stack.
> - **One API for many GPUs**: wgpu (Vulkan, Metal, DX12 behind one Rust API) would let one backend
>   run on more machines, but it doesn't change where the seam goes. Whatever API is below it, the
>   rule "big and hot data on the device, one submit per token" is the same.

## Try it

> [!TIP]
> **Try it**
>
> Find every place the engine calls `forward`, and decide for each whether it could call
> `GpuModel::forward` instead:
>
> ```powershell
> cd engine
> Select-String -Path src\*.rs -Pattern "\.forward(_prefill|_batch)?\("
> ```
>
> You'll find `generate` (prefill + decode), `bench`, the scheduler (`forward_batch`) and tests. Only
> the decode loop of `generate` is a direct fit today. That list *is* the to-do list for a real
> backend trait.

## Exercises

1. Write down the `Backend` trait above as real code in a scratch file, implement it for the CPU
   (`Model` + `State`), and see what you have to change. Which lifetime or borrow problem do you hit
   first?
2. The seam passes the embedding as an f32 row computed on the CPU. List two other things you could
   pass instead, and what each costs in bytes per token and in shader code.
3. Measure the logits readback: time `read_f32(vocab_size)` in `GpuModel::forward` for 1000 tokens.
   What fraction of the per-token wall time is it? Was the "192 KiB is noise" claim right?
4. Suppose you add `forward_batch` to the GPU (several sequences per submit). Which field of
   `GpuModel` can no longer live in `GpuModel`, and where does it go?
5. Name one thing the `gpu_forward_matches_cpu` test *can't* catch that a trait would also not catch,
   and one way to catch it.

<details>
<summary><b>Solution hints</b></summary>

1. The CPU's `forward` returns `&'s mut [f32]` borrowed from `State`, and `Model` borrows the
   mmap, so `type Weights<'a> = Model<'a>` and `type Seq = State` work, but `load` has to return a
   `Model` built from a `Gguf` the trait doesn't know about. You end up adding the `Gguf` (or the
   path) to `load`, which is the first sign that "loading" belongs outside the trait.
2. (a) The token id only (4 bytes): the GPU looks the row up itself, which needs an embedding shader
   per weight format, or a mat-vec "times a one-hot vector" (wasteful: reads the whole table).
   (b) The quantized row bytes (~1.7 KB for a Q6_K row of 2048): a small dequantize shader per
   format, and the CPU does a memcpy instead of a dequantize. Both save a few KB per token; neither
   matters next to 1 GB of weights. One code path for every format is why we kept the f32 row.
3. Wrap the `read_f32` in `Instant::now()` / `elapsed()` and sum. On the author's laptop the whole
   CPU side of a token (embedding, RoPE table, submit, wait, readback, argmax) is the gap between wall
   and GPU time in the next chapter: about 2 ms of the 12.8 ms per token for the 360M model.
   Measure the readback part of it yourself.
4. The KV cache and the per-token scratch (`x`, `q`, `pos`, ...): they're per *sequence*. They move
   into a `Seq` (one per sequence, or one paged pool like Part III's `PagedKv`), and `GpuModel`
   keeps only what's shared: weights, pipelines. The recorded command buffer can't be shared either,
   because it has the sequence's buffers baked into its descriptor sets.
5. Performance. Both backends can be correct while the GPU one submits per layer and is 5× slower.
   A benchmark with a threshold catches it (for example: assert the GPU time per token is within 2×
   of `bytes_per_token / measured bandwidth`). Correctness tests define what a seam *means*;
   benchmarks defend why it exists.

</details>

**Next:** the seam is drawn. Below it, we build every op of the Llama forward pass as a shader,
record a whole token into one command buffer, and check and time the result against the CPU.
