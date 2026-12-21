# The Whole Forward Pass on the GPU

> **Source:** `engine/src/gpu/forward.rs` (`GpuModel`, `Program`, `Step`, `record`, `forward`,
> `Reference`, `check_against_cpu`), `engine/src/gpu/shaders/rmsnorm.comp`, `rope.comp`,
> `attention.comp`, `silu_mul.comp`, `engine/src/main.rs` (`gpu-generate`)
> · **You'll learn:** how to turn an eager forward pass into a list of dispatches, how to share one
> pipeline between hundreds of dispatches, RMSNorm, RoPE and attention as shaders (with an online
> softmax), how to record a whole token *once* and resubmit it for every token, how to prove a GPU
> forward pass is right when the CPU you compare against isn't exact, and whether all of this made
> decoding faster.

Everything in Part V so far was a building block: a device, buffers, mat-vec shaders for every
weight format we use, timestamps, one layer's mat-vecs in one submit. The last chapter drew the seam:
`forward(token, pos) -> logits`, with weights, KV cache and activations living on the GPU and one
submit per token. Now we fill in everything below that line, and at the end of this chapter the GPU
generates text by itself:

```text
> engine gpu-generate --model ..\models\smollm2-1.7b-instruct-q4_k_m.gguf --prompt "Once upon a time, a small robot"
 named Zeta lived on a planet called Zorvath. Z
```

## From one function to a list of dispatches

Put the CPU's `forward()` (previous chapter) next to a blank sheet of paper and translate it line by
line into GPU work. Every line becomes one **dispatch**: one shader, run on some buffers. Here's one
layer:

| CPU `forward()` | GPU dispatch | Barrier before it? |
|---|---|---|
| `rmsnorm(xb, x, attn_norm)` | `rmsnorm.comp` | yes |
| `matmul_fused` q | mat-vec (Q8_0 / Q4_K / Q6_K) | yes |
| `matmul_fused` k | mat-vec | **no** |
| `matmul_fused` v | mat-vec | **no** |
| `rope(q)`, `rope(k)`, K/V into the cache | `rope.comp` | yes |
| the per-head attention loop | `attention.comp` | yes |
| `matmul(xb, wo, ...)` | mat-vec | yes |
| `x += xb` | `add.comp` | yes |
| `rmsnorm(xb, x, ffn_norm)` | `rmsnorm.comp` | yes |
| `matmul_fused` gate | mat-vec | yes |
| `matmul_fused` up | mat-vec | **no** |
| `hb = silu(hb) * hb2` | `silu_mul.comp` | yes |
| `matmul(xb, w_down, ...)` | mat-vec | yes |
| `x += xb` | `add.comp` | yes |

Fourteen dispatches per layer, plus two at the end (the final norm and the output matrix). For
SmolLM2-360M's 32 layers that's 32 × 14 + 2 = **450 dispatches**; for the 1.7B model's 24 layers,
**338**. The int8 `xq.quantize(...)` lines have no row in the table: the GPU keeps activations in
f32 (the matvec chapter explained why), which will matter when we check the results.

> [!IMPORTANT]
> **Pause and predict**
>
> Why do k and v get no barrier, but `rope` does? And why does the *first* rmsnorm of a layer need a
> barrier at all, when it's the first thing the layer does?

k and v only *read* `xb`, which q also only reads, and they write three different buffers. Nothing
one of them does can disturb the others, so they're free to overlap. `rope` reads q, k and v, so it
must wait for all three. The first rmsnorm reads `x`, which the previous layer's last `add` just
wrote: a read-after-write across the layer boundary. And it *writes* `xb`, which that same `add`
was reading a moment ago: a **write-after-read** hazard. A barrier orders both. The
count is 354 barriers for 450 dispatches on the 360M model.

## One pipeline per shader, one descriptor set per dispatch

In the earlier chapters, a `Kernel` was a shader *and* its buffers: pipeline, layout, descriptor pool
and one descriptor set, all in one struct. That was right for testing one matrix.

> [!IMPORTANT]
> **Pause and predict**
>
> If we built the forward pass out of `Kernel`s, one per dispatch, how many compute pipelines would
> the driver compile for SmolLM2-360M? How many different shaders are there?

450 pipelines, for 8 different shaders. Each `vkCreateComputePipelines` hands SPIR-V to the driver's
compiler, so we'd compile the Q8_0 mat-vec 225 times. The fix is to split `Kernel` in two. A
**`Program`** is the compiled shader (pipeline + layout), created once per shader. A **descriptor
set** is "these buffers, for this dispatch", and that's what we make 450 of:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:program}}
```

The table says, per shader, how many storage buffers it binds and how many 32-bit push-constant
words it takes, and `Op as usize` indexes it. Before anything touches Vulkan, `GpuModel::new`
describes every dispatch as a plain Rust value:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:step}}
```

Buffers are referred to by their index in one `Vec<Buffer>`, so describing a step doesn't need to
borrow any buffer. Descriptor sets get created later, all at once, from that list.

## Where everything lives

The activations are the CPU's `State`, field for field, as GPU buffers:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:buffers}}
```

Two of them are new: `pos` (one `u32`) and `rope_cs` (the cos and sin of this position's RoPE
angles). The second `rope_cs` table and a few branches below are for
[Gemma](../advanced/attention-scales.md#gemma-on-the-gpu), which came later; Llama ignores them. We'll see why they're buffers and not push constants when we record. Then, per layer, the
norm weights (uploaded as f32), the seven matrices (through the same `upload` the mat-vec chapters
built: repacked for Q8_0 and Q6_K, as is for Q4_K), and the KV cache:

- **One K buffer and one V buffer per layer**, `ctx × kv_dim` floats each, not one giant cache.
  At 1024 positions, the 1.7B model's cache is 24 × 2 × 8 MiB = 384 MiB. One K buffer for all 24
  layers would pass `maxStorageBufferRange` (1023 MiB) at about 5,450 positions; per layer it never
  comes close, and each layer's attention binds exactly its own cache, so no shader needs a layer
  offset.
- **The embedding table stays on the CPU.** Each token, the CPU dequantizes one row (8 KiB for the
  1.7B model) with the same `dequant_row` as `Model::forward`, and writes it into `x`.

> [!NOTE]
> **Why upload one f32 row instead of looking it up on the GPU?** A GPU lookup needs an "extract
> row r" shader for every weight format (Q8_0 for the 360M model, Q6_K for the 1.7B), and saves
> writing 8 KiB per token, next to 1 GB of weights read per token. The CPU path is one line that
> already works for every format the engine knows, including F16 and Q4_0 embeddings that have no
> GPU shader at all. Both models *tie* their output matrix to the embedding table, so the table is
> on the GPU anyway, repacked for the mat-vec; exercise 4 uses it for a GPU-side lookup.

## The new shaders

Four new shaders, each a port of a few lines of `model.rs` or `ops.rs`. You've seen every technique
in them in the earlier chapters; what's new is what they compute.

### RMSNorm: one workgroup, one reduction

```glsl
{{#include ../../../engine/src/gpu/shaders/rmsnorm.comp:rmsnorm}}
```

The vector is only 960 or 2048 floats, so a single workgroup of 256 does it: a strided sum of
squares, the same shared-memory tree as the mat-vecs, and then *every* invocation reads the total
from `partial[0]` (after the last `barrier()`, all of them see it) and scales its share. A single
workgroup leaves most of the GPU idle; spreading it wider would need a second pass to combine the
partial sums, for a vector of at most 2048 floats. Whether that idle GPU costs anything measurable is
exercise 2's question.

### RoPE and the KV-cache write, in one dispatch

```glsl
{{#include ../../../engine/src/gpu/shaders/rope.comp:rope}}
```

Three things to notice.

1. **Pairs as `vec2`.** RoPE rotates (even, odd) pairs, so the shader declares q, k and the caches
   as arrays of `vec2` and each invocation rotates one pair. `rotate` is `model.rs`'s two lines,
   verbatim.
2. **The cache write is fused in.** On the CPU, `matmul_fused` writes K and V *directly* into the
   cache slice. Our mat-vec shaders write to plain `k` and `v` buffers, and `rope.comp` stores the
   rotated K (and the untouched V) at row `pos` of this layer's cache. One dispatch and one barrier
   instead of three.
3. **The angles come from the CPU.** `cs` holds `cos` and `sin` of `pos × inv_freq[i]` for each of
   the 32 pairs of a head, computed by `GpuModel::forward` with exactly `Model::rope`'s f32
   expression.

> [!IMPORTANT]
> **Pause and predict**
>
> The shader could compute `sin(float(pos) * inv_freq[i])` itself: it's one line, and it would save
> the CPU from writing 256 bytes per token. Why might that line give a *different* answer from the
> CPU's `f32::sin_cos`, especially late in a long conversation?

Because GLSL's `sin` and `cos` are allowed to be approximate. Vulkan's precision rules only promise
an absolute error of about 2⁻¹¹ for `sin`/`cos`, and only for inputs in [−π, π]; outside that range
the accuracy is up to the implementation. The angle for the first pair is `pos × 1.0`, which is
1000 radians at position 1000, and an inaccurate range reduction there shifts every query and key
slightly. It wouldn't crash or look wrong; it would just make the GPU's attention drift from the
CPU's as the context grows, and that's the hardest kind of bug to find. 64 floats per token from the
CPU make the two backends rotate by bit-identical angles.

### Attention: one workgroup per head, with an online softmax

On the CPU, each head computes all its scores into `att[0..=pos]`, softmaxes them, then sums the
values. Porting that literally means a scores array as long as the context. In shared memory that
caps the context at a compile-time size; in a global buffer it needs memory barriers *inside* the
shader between the passes. There's a neater way that needs neither.

```glsl
{{#include ../../../engine/src/gpu/shaders/attention.comp:attn_decl}}
```

One workgroup per query head; its 64 invocations walk the cached positions in **tiles of 64**. For
each tile, invocation `tid` scores position `t0 + tid` (q · k × scale) into shared `s[]`. Then every
invocation reads the whole tile and folds it into a running result, for the output dimensions it owns
(`tid`, `tid + 64`, ...; 64-dim heads need one):

```glsl
{{#include ../../../engine/src/gpu/shaders/attention.comp:attn_main}}
```

This is the **online softmax** (the trick at the heart of FlashAttention). Softmax needs the
maximum score before it can exponentiate anything, and we don't know the maximum until we've seen
every position. So we keep three running values: `m`, the largest score so far; `l`, the sum of
`exp(score − m)` so far; and `acc`, the sum of `exp(score − m) × v` so far. The final answer is
`acc / l`.

> [!IMPORTANT]
> **Pause and predict**
>
> When a new tile contains a score larger than `m`, the shader multiplies `l` and `acc` by
> `exp(m − mt)` before adding the tile. Why is that correct, and why is it never a division by zero
> or an overflow?

Everything accumulated so far was computed as `exp(score − m)`. With the new maximum `mt`, it
*should* have been `exp(score − mt) = exp(score − m) × exp(m − mt)`. So multiplying the old sums by
`exp(m − mt)` turns them into what they'd have been had we known `mt` from the start. Since
`mt ≥ m`, that factor is at most 1: nothing can overflow. On the first tile `m` is −10³⁰, the factor
is `exp(−huge) = 0`, and it harmlessly zeroes the empty sums. Every tile contains at least one real
position, so `l` ends up at least 1 (the maximum contributes `exp(0)`), and `acc / l` is safe.

**Grouped-query attention** is one line: query head `h` reads KV head `h / kv_mul`. For SmolLM2-360M
(15 query heads, 5 KV heads) three query heads read the same cache rows; the 1.7B model has
`kv_mul = 1`.

> [!WARNING]
> **Common mistake: forgetting the barrier at the bottom of the loop**
>
> The second `barrier()` in the tile loop looks redundant: nothing is written after it. Delete it, and
> a fast invocation can race ahead into the next tile and overwrite `s[tid]` while a slow neighbour
> is still reading the old tile in its `for (j ...)` loop. The output is slightly wrong, only
> sometimes, and only on long contexts: a perfect bug. Rule: shared memory that's reused in a loop
> needs a barrier *after* its last read as well as after its write.

### SwiGLU and the residual add

```glsl
{{#include ../../../engine/src/gpu/shaders/silu_mul.comp:silu_mul}}
```

The residual add `x += xb` doesn't even need a new shader: it's Part V's very first one, `add.comp`
(`c = a + b`), dispatched with `x` bound as *both* `a` and `c`. Binding one buffer twice is allowed;
it's safe here because each invocation reads `x[i]` and then writes the same `x[i]`, and no other
invocation touches that element.

## Recording a whole token, once

Building the step list is the CPU's `forward()` again, layer by layer, in a different notation.
A mat-vec step uploads its matrix and describes the dispatch:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:matvec_step}}
```

and a layer is fourteen steps, in exactly the order of the table at the top of this chapter (the `if let` parts
add four more norms for Gemma):

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:record_layer}}
```

Then `record` turns the list into Vulkan: one descriptor pool sized for every step, one descriptor set
per step pointing at its buffers, and one command buffer with every dispatch and barrier in it:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:record}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> `record` runs once, in `GpuModel::new`. But every token has a different position, and attention
> must loop to a different `pos`. How can the *same* command buffer, submitted unchanged, do the
> right thing for token 0 and for token 500?

Because nothing in the command buffer depends on the token. The position isn't a push constant
(push constants are *recorded* into the command buffer, frozen at record time); it's the content
of the `pos` buffer, which the shaders read when they run. The token's embedding is the content of
`x`, and the RoPE angles the content of `rope_cs`. The CPU writes those buffers before each
submit, and the same commands compute a different token. The grid sizes are fixed too: attention
is always one workgroup per head, and each workgroup loops as far as `pos` says. That's why the
command buffer is begun *without* `ONE_TIME_SUBMIT`: it's submitted once per token, for the model's
whole lifetime. Re-recording 450 dispatches per token would also work, at a CPU cost per token
that we didn't measure; recording once makes the per-token CPU work almost nothing.

> [!WARNING]
> **Common mistake: a barrier that only covers reads**
>
> `barrier(..., SHADER_READ | SHADER_WRITE)` makes the earlier writes visible to the next
> dispatch's reads *and* writes. The Vulkan spec is precise about which hazard needs what: a
> write-after-read only needs the execution dependency every barrier gives, but read-after-write and
> write-after-write need a *memory* dependency with the right access flags. With only `SHADER_READ`
> as the destination access, a write-after-write (`wo` and the rmsnorm after it both write `xb`)
> isn't covered. Vulkan validation layers (the SDK's `VK_LAYER_KHRONOS_validation` with
> synchronization validation on) report this class of bug; we don't have the SDK installed here,
> which is one more reason to check results against the CPU.

## One token, from the CPU's side

Here's everything the CPU does per token:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:forward}}
```

Dequantize one embedding row, compute 32 (cos, sin) pairs, write a few small buffers, submit, wait,
read the logits. The `submit` is the same one `Gpu::run_seq` uses (it was split out of it for this
chapter), so the timestamps work as before: `Timing::gpu` is the GPU's own clock from the first
command to the last.

Generation is greedy (argmax), and **prefill is just the decode step in a loop**, one prompt token
per submit:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:greedy}}
```

That's a deliberate simplification. The CPU's batched prefill (Part II) reads each weight once per
64-token chunk; ours reads every weight once per prompt token. A real GPU prefill needs a
mat-*mat* shader, which is where the GPU's arithmetic would finally pay off (exercise 6).

## Is it right?

Our test from the last chapter compares the GPU's logits with `Model::forward`'s. But the CPU isn't
exact either: before every mat-vec it rounds the activations to int8 (Part II), and the GPU doesn't.
So when the two disagree, which one is wrong?

To answer that, `check_against_cpu` uses a *third* forward pass: `Model::forward` with f32
activations everywhere, built from Part I's `dot_row`. Slow, simple, and doing the same math as the
GPU:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:reference}}
```

and compares all three on the exact token sequence the GPU generated:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:check}}
```

Errors are reported as `max |a − b| / max |b|`: the worst logit error relative to the largest logit.
(Per-element relative error is meaningless for logits near zero.)

> [!TIP]
> **Try it**
>
> ```powershell
> cd engine
> cargo build --release --features vulkan
> .\target\release\engine gpu-generate --model ..\models\smollm2-1.7b-instruct-q4_k_m.gguf `
>     --prompt "Once upon a time, a small robot" --max-tokens 14 --check 1
> ```

One run on the author's laptop (measured; the middle lines are cut):

```text
Intel(R) Arc(TM) Graphics: uploaded 1053 MB of weights in 2219 ms | ctx 1024 | 338 dispatches, 266 barriers, 1 submit per token
 named Zeta lived on a planet called Zorvath. Z
GPU: prompt 8 tokens in 245 ms (32.6 tok/s) | decode 14 tokens at 32.6 tok/s | GPU time per token: median 27.86 ms
CPU Model::forward on the same 22 tokens:
  pos   0: gpu-cpu abs 2.36e-1 rel 9.49e-3 | gpu-ref rel 2.36e-6 | cpu-ref rel 9.44e-3 | argmax cpu 7359 gpu 7359 ref 7359
  pos   1: gpu-cpu abs 6.55e-1 rel 3.49e-2 | gpu-ref rel 2.53e-6 | cpu-ref rel 3.48e-2 | argmax cpu 253 gpu 253 ref 253
  pos   2: gpu-cpu abs 6.11e-1 rel 3.54e-2 | gpu-ref rel 3.71e-6 | cpu-ref rel 3.50e-2 | argmax cpu 655 gpu 655 ref 655
  ...
  pos  15: gpu-cpu abs 4.18e-1 rel 1.52e-2 | gpu-ref rel 1.66e-6 | cpu-ref rel 1.52e-2 | argmax cpu 1777 gpu 1777 ref 1777
  pos  16: gpu-cpu abs 4.53e-1 rel 1.88e-2 | gpu-ref rel 1.89e-6 | cpu-ref rel 1.89e-2 | argmax cpu 534 gpu 270 ref 270  <- argmax differs
  pos  17: gpu-cpu abs 4.50e-1 rel 2.21e-2 | gpu-ref rel 2.62e-6 | cpu-ref rel 2.21e-2 | argmax cpu 102 gpu 102 ref 102
  ...
  pos  21: gpu-cpu abs 4.23e-1 rel 1.90e-2 | gpu-ref rel 2.86e-6 | cpu-ref rel 1.90e-2 | argmax cpu 8810 gpu 8810 ref 8810
CPU: decode 14 tokens at 8.2 tok/s (22 threads, avx-vnni kernels)
check over 22 steps: GPU vs CPU max |diff| 6.798e-1, max rel 3.539e-2, argmax agrees 21/22 | GPU vs f32 ref max rel 3.711e-6, argmax agrees 22/22 | CPU vs f32 ref max rel 3.498e-2
```

(Ignore the CPU's 8.2 tok/s for now; the next section is about speed.) The same check on both models,
22 steps each, same prompt:

| | SmolLM2-360M Q8_0 | SmolLM2-1.7B Q4_K_M |
|---|---|---|
| GPU vs f32 reference, max rel error | 4.6e-6 | 3.7e-6 |
| CPU vs f32 reference, max rel error | 1.2e-1 | 3.5e-2 |
| GPU vs CPU, max rel error (max abs) | 1.3e-1 (2.54) | 3.5e-2 (0.68) |
| greedy argmax, GPU = CPU | 21 of 22 steps | 21 of 22 steps |
| greedy argmax, GPU = reference | 22 of 22 | 22 of 22 |

> [!IMPORTANT]
> **Pause and predict**
>
> The GPU and the CPU disagree by up to 3.5% of the largest logit (13% on the small model). Before
> reading on: is that a GPU bug? Look at the two "reference" rows.

It isn't. Read the columns as a triangle. The GPU agrees with the f32 reference to a few
*millionths*: that's ordinary float rounding, because the GPU adds things up in a different order
(tree reductions over 64 or 256 partial sums, tiles of 64 positions) than the reference's loops. The
CPU is ~10,000× further from the reference, and the GPU-vs-CPU difference is almost exactly the
CPU-vs-reference one. **Practically all of the difference is the CPU's int8 rounding of activations**,
the speed trick from Part II. It's worst on the 360M model at position 0. We haven't traced that one,
but the usual suspect is outliers: when one activation in a block of 32 is huge, the int8 scale has
to be large, and the small values next to it lose most of their precision (exercise 7).

The argmax rows tell the same story from the user's side. At one step out of 22 for each model, the
CPU picks a different token than the GPU, and both times the GPU agrees with the reference: those
are near-ties that the CPU's rounding tips over. (For the 360M model it's position 0, inside the
prompt, so it doesn't change the generated text. For the 1.7B model it's position 16, so greedy CPU
and GPU runs of this prompt should print the same text up to there and then go their own ways.) Over a
longer, 74-step run, the 360M model's argmax agreed 71/74 with the CPU and 74/74 with the reference.

That's why the `gpu_forward_matches_cpu` test from the last chapter checks three things, with
thresholds chosen from these measurements: GPU vs reference under 1e-3 relative (it measures ~5e-6,
so a real bug, which typically shows up as errors of order 1, can't hide); GPU vs CPU under 0.2
(it measures up to 0.13, which is the CPU's int8 rounding); and the GPU's argmax equal to the
reference's at every step.

> [!WARNING]
> **Common mistake: testing a backend by comparing generated text**
>
> "Both backends print the same story" feels like the strongest possible test. It's actually a weak
> and flaky one: two correct backends can print different text (position 16 above), and a subtly
> wrong one can print the same text for dozens of tokens, because greedy decoding only looks at the
> top logit. Compare *logits*, step by step, with the same input tokens fed to both (we feed the
> GPU's tokens to the CPU), and choose tolerances from a reference that tells you which side the
> error is on.

## How fast?

`gpu-generate --check 1` also times the CPU: `Model::forward` on the same tokens at the same
positions, right after the GPU run, in the same process. And `engine bench` straight after gives the
CPU's usual decode line. Here's one such back-to-back run (measured; 64 generated tokens, prompt
"The history of computing is a story of abstraction."):

```text
=== smollm2-360m-instruct-q8_0
Intel(R) Arc(TM) Graphics: uploaded 384 MB of weights in 471 ms | ctx 1024 | 450 dispatches, 354 barriers, 1 submit per token
GPU: prompt 10 tokens in 126 ms (79.1 tok/s) | decode 64 tokens at 78.3 tok/s | GPU time per token: median 11.02 ms
CPU: decode 64 tokens at 40.8 tok/s (22 threads, avx-vnni kernels)
memory bandwidth (read, all threads): 79.0 GB/s
decode:  64 tokens at 31.6 tok/s = 12.1 GB/s effective (15% of roofline)
=== smollm2-1.7b-instruct-q4_k_m
Intel(R) Arc(TM) Graphics: uploaded 1053 MB of weights in 1656 ms | ctx 1024 | 338 dispatches, 266 barriers, 1 submit per token
GPU: prompt 10 tokens in 285 ms (35.0 tok/s) | decode 64 tokens at 33.9 tok/s | GPU time per token: median 27.91 ms
CPU: decode 64 tokens at 19.4 tok/s (22 threads, avx-vnni kernels)
memory bandwidth (read, all threads): 58.1 GB/s
decode:  64 tokens at 18.6 tok/s = 19.6 GB/s effective (34% of roofline)
```

The GPU wins both, by 1.9× and 1.7×. Before you celebrate, look at the CPU's memory bandwidth line:
58.1 GB/s for the second model, in the same run as 79.0 for the first. The machine's RAM didn't
get slower. Something else was using the CPU.

> [!CAUTION]
> **These CPU numbers are not a fair fight, again.** While these measurements were made, another
> program (a second copy of this engine, from a different checkout) was running on the same laptop
> and using several cores, on and off. We ran the same comparison three times within about half an
> hour. The GPU's numbers barely moved; the CPU's swung by 2-4×:
>
> | | GPU decode (wall) | GPU time per token | CPU decode, same runs | CPU bandwidth (bench) |
> |---|---|---|---|---|
> | SmolLM2-360M | 75.1-79.3 tok/s | 10.6-11.9 ms | 26.9-48.2 tok/s | 34-79 GB/s |
> | SmolLM2-1.7B | 32.2-34.2 tok/s | 26.7-27.9 ms | 8.3-19.4 tok/s | 27-58 GB/s |
>
> So the honest comparison uses the CPU numbers Part II measured on an *idle* machine:
> **34.1 tok/s** for the 1.7B model, and 62-71 tok/s for the 360M model (the threads chapter's
> table).

With that, the verdict:

- **SmolLM2-1.7B: a tie.** 32-34 tok/s on the GPU against 34.1 on an idle CPU. The last chapter
  predicted about 41 tok/s from the mat-vecs alone (24 ms per token); we measure 27-28 ms of GPU
  time. The other ~3.5 ms are what the estimate left out: the 169 dispatches that aren't mat-vecs
  (norms, RoPE, attention, adds), the barriers between them, and each small dispatch's start-up
  cost. 1053 MB in 27.5 ms is about 38 GB/s, a bit above the CPU's idle 36.0 GB/s effective.
- **SmolLM2-360M: the GPU is modestly ahead.** 75-79 tok/s against 62-71. Its matrices are small
  (960 wide), so every dispatch does little work, and it has 450 of them; the GPU time per token
  (10.6-11.9 ms for 384 MB) is only 32-36 GB/s.
- **Wall time vs GPU time** shows the CPU's per-token share: 78.3 tok/s is 12.8 ms per token, of
  which 11.0 ms is GPU time. The remaining ~2 ms are the submit and the fence wake-up (~0.2 ms, as
  in the last chapter), reading back 192 KiB of logits, the argmax over 49,152 of them, and the
  embedding row and RoPE table.
- **Under load, the GPU wins big.** The table above is the other half of the truth: when something
  else wants the CPU's cores, CPU decoding drops to a fraction of its speed and GPU decoding doesn't
  notice. On a laptop that's also running your editor, a browser and a compiler, that matters more
  than the idle-machine tie. And while the GPU decodes, those 22 CPU threads are free.

### Long contexts

Every number so far was measured at positions under 80. Attention's cost grows with the position,
so we also ran a 501-token prompt and 32 generated tokens (measured, back to back with the CPU's
`engine generate --temperature 0` on the same prompt; the CPU was contended again):

| | GPU decode at ~510 positions | GPU time per token | CPU decode, same prompt |
|---|---|---|---|
| SmolLM2-360M | 45.4 tok/s (was ~78) | 20.4 ms (was ~11) | 33.2 tok/s |
| SmolLM2-1.7B | 24.0 tok/s (was ~34) | 39.8 ms (was ~28) | 21.9 tok/s |

> [!IMPORTANT]
> **Pause and predict**
>
> On the 360M model, 500 more positions cost the GPU ~9 ms more per token: almost as much as all of
> its 384 MB of weights. The attention shaders read about 80 KiB of K and V per position (all 32
> layers together), so ~40 MB per token at position 500: a tenth of the weights. Why does that take
> almost as long as all of them?

Because of how much of the GPU it uses. `attention.comp` runs one workgroup per query head: 15
workgroups for the 360M model, 32 for the 1.7B. This GPU can keep far more workgroups than that in
flight, and a mat-vec dispatch gives it thousands. Fifteen workgroups leave most of it idle, and each one
walks all 500 positions one tile after another, with a serial 64-step loop per tile in every
invocation. The work is small; it's just done by a tiny part of the chip, in a long chain. The fix is
to split each head's positions across many workgroups and merge their partial softmax results
afterwards ("flash-decoding"), which the online softmax makes easy: exercise 3.

And **prefill** is where this backend loses outright: the 501-token prompt took 8.4 s on the GPU
(one token per submit, every weight read 501 times) against 3.1 s for the CPU's batched prefill on a
busy machine. That's expected (we didn't write a mat-mat shader), and it's the biggest win still on
the table.

So: on this laptop, a straightforward GPU backend, with untuned kernels from the last two chapters,
**matches an idle CPU on the 1.7B model, beats it modestly on the 360M model, beats a busy CPU by
1.6-4×, slows down sharply at long contexts until attention is parallelised, and loses prefill until
it gets a mat-mat kernel.** Both processors share the same RAM, so neither can beat the roofline; the GPU's
advantages are that it gets closer to it without help from 22 cores, and that it leaves those
cores alone.

## What could be different

> [!NOTE]
> **What could be different**
>
> - **wgpu** (Rust, WGSL shaders) runs the same design on Vulkan, Metal and DX12, and you can't
>   forget a barrier, because you never write one: wgpu tracks which buffers each dispatch binds,
>   and how, and inserts the synchronization itself. The price is less control over exactly where
>   barriers go, and WGSL's more limited feature set.
> - **CUDA / HIP**: no command buffers to record; you launch kernels on a stream, and they're queued
>   asynchronously, so 450 launches don't cost 450 round trips. Ordering within a stream is
>   implicit: no barriers to forget, and none to skip either. CUDA Graphs then capture the launches
>   once and replay them, which is our "record once" exactly.
> - **SYCL** (Intel's oneAPI programming model for GPUs like *this* laptop's) is single-source C++:
>   kernels are lambdas in the host code, and an in-order queue gives CUDA-like ordering. llama.cpp's
>   SYCL backend targets Intel GPUs this way.
> - **llama.cpp's ggml-vulkan** is the grown-up version of this chapter: the same Vulkan, GLSL and
>   SPIR-V, but it compiles with glslc (8- and 16-bit types, subgroup operations), has mat-vec shaders
>   that do several rows per workgroup, a mat-mat path for prefill, fused ops, and a "flash attention"
>   shader that splits long contexts across workgroups. It records ggml's graph into command buffers
>   and submits them in a few large batches per token, never one per op.
> - **Metal** on Apple silicon has the same unified-memory situation as our iGPU (CPU and GPU share
>   RAM), with command buffers and compute encoders playing the roles of our command buffer and
>   dispatches. Barriers are mostly automatic within an encoder, like wgpu.

## Exercises

1. Remove the barrier before `rope` (set its `wait` to `false`) and run `gpu-generate --check 1`.
   What happens to the "gpu-ref" column? Then put it back and remove the one before the *first*
   rmsnorm of each layer instead. Which mistake is easier to spot, and why?
2. Add per-dispatch timestamps (a query pool with one query per step) and print the GPU time per
   shader, summed over the layers. At position ~10, what fraction is mat-vecs? At position ~500?
3. Make attention scale: split each head's positions across several workgroups (each computes `m`,
   `l` and `acc` for its share), then add a second tiny shader that merges the partial results with
   the same rescaling rule as the online softmax. Measure decode speed at 500 tokens before and after.
4. Do the embedding lookup on the GPU: the output matrix *is* the embedding table for both models.
   Write a shader that dequantizes row `token` of a Q8_0 or Q6_K matrix (from its repacked buffers)
   into `x`, with `token` read from a buffer like `pos`.
5. Fuse the residual add into the mat-vec: give the mat-vec shaders an "accumulate" push constant
   so `wo` and `w_down` do `o[row] += sum` directly into `x`. How many dispatches and barriers per
   layer does that save, and what does it do to the GPU time per token?
6. Prefill: write a mat-mat shader that multiplies a weight matrix by 64 activation vectors at once,
   and use it for prompt tokens. How much faster than the decode-in-a-loop prefill is it, and how does
   it compare with the CPU's batched prefill?
7. Find out why the CPU's error is ~5× larger at position 0 of the 360M model than anywhere else.
   Print, for that token, the largest |value| of each input that `xq.quantize` sees, next to the
   median |value|. Is the outlier hypothesis right? Which layer is it?

<details>
<summary><b>Solution hints</b></summary>

1. Without the barrier, `rope` may start before q, k and v are written and rotate stale values
   (the previous layer's or the previous token's). When that happens, the gpu-ref error jumps from
   ~1e-6 to something of order 1, and the text degrades. But "may" is the important word: if the
   mat-vecs happen to finish first, the result is still right. The first-rmsnorm barrier is an
   even better example, because the previous `add` is tiny and usually done before the next dispatch
   gets going. Missing barriers are timing-dependent, which is what makes them dangerous, and why the
   check compares *every* step on a real model rather than trusting one good-looking run.
2. You need `steps.len() + 1` queries: one `cmd_write_timestamp(BOTTOM_OF_PIPE, i + 1)` after each
   dispatch, and sum the differences per `Op`. Expect mat-vecs to dominate at short context, and
   attention to take a large share at 500 positions: one workgroup per head is only 15 or 32
   workgroups, far too few to fill the GPU, and each one walks all positions serially.
3. This is "split-K" or flash-decoding. With, say, 8 splits per head you get 8× the workgroups.
   Each split writes (m, l, acc[head_dim]) to a scratch buffer; the merge shader computes
   M = max of the m's, then sums `l_i × exp(m_i − M)` and `acc_i × exp(m_i − M)`, and divides.
   One extra dispatch and barrier per layer.
4. Bind the output matrix's buffers (they're already uploaded), and port `dequant_row`'s inner loop
   for one row. The mat-vec shaders already contain the indexing; a row of Q8_0 is `cols / 32`
   blocks starting at block `token × cols / 32`. Check it with `--check 1`: if gpu-ref stays ~1e-6,
   the lookup is right. Then remove `embd` from `GpuModel`.
5. Two adds per layer: 2 dispatches and 2 barriers per layer, 64 of each on the 360M model. The
   saving is small per dispatch but grows with layer count; measure the GPU time to see whether it's
   visible above the noise. (Careful: with `+=`, the output buffer must not also be the input.)
6. Start from the mat-vec shader, but have each workgroup produce the outputs of one row for 4-8
   tokens at once, so each weight it loads is used several times. That's the change from bandwidth-
   bound to compute-bound, and it's what the CPU's batched prefill does with its `matmul_batch`.
7. Add a temporary `eprintln!` in `QVec::quantize` (or copy it into a test) that prints
   `max |x|` and the median `|x|` for each call during the first `forward`. If one call shows a
   maximum hundreds of times the median, that block's int8 step is hundreds of times too coarse for
   its other 31 values. Compare with position 1 to see the difference. (This is why some
   quantization schemes keep outlier channels in higher precision.)

</details>

**Next:** Part VI, shipping. The GPU path is checked by a test that skips itself when there's no
GPU or no model file; next we make sure tests like that actually run somewhere, every time.
