# Making the GPU Win: Batched Prefill and Tiled Attention

> **Source:** `engine/src/gpu/shaders/matmat.comp`, `rope_batch.comp`, `attention_split.comp`,
> `attn_merge.comp`, `engine/src/gpu/forward.rs` (`Opts`, the graph rewrite, `prefill`),
> `engine/src/gpu/bench.rs` (`engine gpu-bench`), `engine/build.rs` (one shader source, several
> SPIR-V files)
> · **You'll learn:** why a GPU loses prefill with mat-vec shaders and wins it with a tiled
> mat-mat, shared-memory tiling and register blocking, how to turn a decode graph into a prefill
> graph without writing a second forward pass, split-K ("flash-decoding") attention and how to
> merge partial softmaxes, what an f16 KV cache costs in accuracy, the Windows GPU timeout, and
> how to measure two processors fairly on a machine that won't hold still.

At the end of [The Whole Forward Pass on the GPU](../gpu/gpu-forward.md) we had an honest but
unflattering scorecard for this laptop's Intel Arc iGPU:

- **Decode, short context:** a tie with an idle CPU on the 1.7B model, a modest win on the 360M.
- **Decode, long context:** the GPU slowed down sharply, because `attention.comp` gives each query
  head one workgroup: 15 or 32 workgroups for a chip that wants thousands.
- **Prefill:** a clear loss. One token per submit means every weight is read once *per prompt
  token*, while the CPU's batched prefill from [Part II](../perf/prefill.md) reads it once per chunk.

This chapter fixes the last two and adds one more thing: a KV cache stored as f16. All three are
switches in one small struct, so the old design stays available as the baseline we measure against.

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:opts}}
```

## Why prefill lost

> [!IMPORTANT]
> **Pause and predict**
>
> The 1.7B model's weights are about 1 GB. Prefilling a 500-token prompt one token per submit,
> how many bytes of weights does the GPU read? And how many floating-point operations does it do
> per byte it reads?

500 × 1 GB = **500 GB**. And for every weight it reads (about half a byte, in Q4_K) it does one
multiply and one add: roughly 4 FLOPs per byte. That's the mat-vec's arithmetic intensity, and
it's hopeless: at a few tens of GB/s, half a terabyte takes many seconds, whatever the arithmetic
units could do. The previous chapter measured exactly that: 8.4 s for a 501-token prompt.

The CPU's fix was to stop reading each weight once per token. Prefill knows all the prompt tokens
up front, so a weight row loaded once can be dotted with 64 token vectors while it's still in cache.
A stack of mat-vecs becomes one **mat-mat**, and the arithmetic per byte goes up by the number of
tokens that share each load. The GPU needs the same idea, in the GPU's own terms: the "cache" we
control is **shared memory**, 32 KiB per workgroup on this chip (`gpu-info` prints
`maxComputeSharedMemorySize`).

## The mat-mat shader: tiles in shared memory

The output of one prefill mat-mat is `Y[token][row]`, for a chunk of tokens and every row of the
weight matrix. Cut that grid into tiles and give each tile to one workgroup:

```text
                     tokens  t0 .. t0+63
                   +--------------------+
     rows          |                    |
     r0 .. r0+127  |   one workgroup    |   256 invocations, each owning 8 rows x 4 tokens
                   |                    |   = 32 outputs in registers
                   +--------------------+
```

The workgroup walks the shared dimension (the matrix's columns, the activations' features) 32 at a
time. For each step it **stages** two slabs into shared memory: 128 rows × 32 weights, dequantized,
and 64 tokens × 32 activations. Then every invocation computes its 32 outputs' share of the dot
products from shared memory alone. Here are the declarations:

```glsl
{{#include ../../../engine/src/gpu/shaders/matmat.comp:mm_decl}}
```

and the loop:

```glsl
{{#include ../../../engine/src/gpu/shaders/matmat.comp:mm_main}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> In this shader, how many times is each weight dequantized for a 128-token chunk? How many times
> is each activation read from global memory? And why is the token tile (64) smaller than the row
> tile (128)?

Each weight is dequantized once per **token tile**: twice for a 128-token chunk (two tiles of 64),
instead of 128 times. Each activation is read once per **row tile**: for a 2048-row matrix, 16 times.
So the global-memory traffic per FLOP drops by 64× on the weight side, and the reuse the CPU got
from its L2 cache now comes from shared memory and registers.

The tile shape is about the inner loop and the budget. Per `k`, an invocation does three `vec4`
loads from shared memory (two for its 8 rows, one for its 4 tokens) and 32 multiply-adds. The more
outputs each invocation owns, the more multiply-adds per shared-memory load (this is
**register blocking**). The cost is registers and shared memory: `ws` is 128 × 32 floats (16 KiB)
and `xs` 64 × 32 (8 KiB), 24 of our 32 KiB. A first version with 64-row tiles (4 × 4 outputs per
invocation, two loads per 16 multiply-adds) was measurably slower: 159-163 tok/s against 174-197
for 128-row tiles on the 1.7B model, and 588-668 against 728-769 on the 360M, alternating the two
binaries back to back. Those ranges are noisy, but they never overlapped.

Why `ws[k * 32 + r / 4][r % 4]`, a `vec4` per 4 rows? So that the inner loop's loads are whole
`vec4`s. Writing *into* it during staging uses a dynamic component index (`[i % 4u]`), which is
slower than a full store, but staging happens once per 32 `k`s and the inner loop 32 times.

### One shader source, three weight formats

Only one thing differs between Q8_0, Q4_K and Q6_K: how to turn the stored bits into four floats.
So `matmat.comp` has one `load4` per format, selected by the preprocessor:

```glsl
{{#include ../../../engine/src/gpu/shaders/matmat.comp:mm_load4}}
```

Each one is the mat-vec shader's index arithmetic run backwards: the mat-vec started from a loop
counter ("my unit u of this row") and computed which weights it covers; `load4` starts from a weight
index `k` and computes where its bits live. The Q6_K one is a direct transcription of
`quant::q6_k_unpack`'s layout: weight `128n + l + 32kk` comes from `ql` byte `64n + l` (or
`+ 32`), nibble `kk / 2`, and `qh` byte `32n + l`, bits `2kk`.

`build.rs` compiles the file three times, each with one name defined. naga's GLSL front end takes
the defines as an option, so this costs one line per variant:

```rust,ignore
{{#include ../../../engine/build.rs:shaders}}
```

> [!WARNING]
> **Common mistake: forgetting the second barrier**
>
> `mm_main` has two `barrier()`s per step. The first is obvious: nobody may read the slabs before
> everyone has written them. The second, after the inner loop, is the one people drop: without it,
> a fast invocation starts staging the *next* slab while a slow one is still reading this one.
> That's a write-after-read race, and like every race in Part V it usually doesn't happen, so a
> test on one model can pass with it. The logit check below (error ~1e-6 against the f32
> reference) is what tells you it's right.

## Prefill is the decode graph, rewritten

We now have the hard shader. The tempting next step is to write a second forward pass: a
`prefill_steps()` next to the decode steps, layer by layer. Don't. Look at the decode graph from
the last chapter and ask, for each step, what changes when there are 128 tokens instead of one:

| decode step | prefill step |
|---|---|
| `rmsnorm.comp`, 1 workgroup | the same shader, 1 workgroup per token (it now offsets by `gl_WorkGroupID.x`) |
| mat-vec | mat-mat, same weight buffers |
| `rope.comp` | `rope_batch.comp`: one invocation per (token, pair) |
| `attention.comp` | `attention_split.comp` + `attn_merge.comp`, causal |
| `add.comp`, `silu_mul.comp` | the same shaders, 128× the elements |
| final norm, output head | dropped: prefill only fills the KV cache |

Every row is a *rewrite* of a decode step: same weights, same norms, same caches, chunk-sized
activation buffers instead of single vectors. So that's how `GpuModel::new` builds it, after the
decode steps exist:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:prefill_graph}}
```

`twin` maps each decode activation buffer to a chunk-sized twin; anything not in the map (weights,
norm vectors, the KV caches, `pos`) is shared between the two graphs. Decode and prefill are recorded
separately and never run at the same time, so sharing is safe. (Prefill is recorded in eight parts. The
"Common mistake" below explains why.)

> [!IMPORTANT]
> **Pause and predict**
>
> The prefill graph is recorded once, for a full chunk of 128 tokens. A 500-token prompt
> is 3 full chunks and one of 116. What goes wrong in the last chunk if the shaders don't know?

Two things, one harmless and one not. Harmless: the mat-mats, norms and adds compute 12 rows of
garbage from stale activations, which nobody reads. **Not** harmless: `rope_batch` would write K
and V for positions 500 to 511 into the cache, and with a prompt that ends near `ctx`, past the end
of the cache buffer. So the CPU writes the real token count next to the start position, in the
`pos` buffer the decode graph already had, and the shaders that touch the cache (or could skip
work) check it:

```glsl
{{#include ../../../engine/src/gpu/shaders/rope_batch.comp:rope_batch}}
```

(The `neox` half is for [Gemma](attention-scales.md#gemma-on-the-gpu). Llama takes the short branches at the end.)

The CPU side is a loop over chunks: dequantize the chunk's embedding rows, write the position and
count, the RoPE table for each token, and submit.

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:prefill}}
```

No logits come out. `run_gpu` prefills all prompt tokens but the last, then runs the last one
through the ordinary decode `forward`, which produces the logits for the first generated token.
That costs one decode step (10-30 ms) and saves an output-head path in the prefill graph.

> [!WARNING]
> **Common mistake: one huge submit**
>
> Bigger chunks mean fewer submits and bigger tiles, so the first thing everyone tries is
> `--chunk 512`. On the 1.7B model, this is what happened (measured):
>
> ```text
> error: waiting for the GPU: The logical device has been lost.
> ```
>
> Windows watches every GPU job, and one that runs for more than about 2 seconds gets the device
> reset (**TDR**, Timeout Detection and Recovery). A 512-token chunk of the 1.7B model is over 2 s
> of work on this GPU, so the driver killed it. 128 and 256 gave the same throughput (162-169 vs
> 154-182 tok/s, alternating), so the default became 128: around half a second per submit on this model.
>
> That wasn't the end of it. A small chunk is not a bound: a submit also grows with the model and with the
> length of the chat. On an 8B model (Hermes 3, Q4_K_M), 128 tokens took 1.2 s at the start of a prompt. Much later in
> a long chat the GPU was lost again, and halving the chunk only bought time: at position 3,200, even 64
> tokens took 1.56 s. So now each chunk is cut by *layers* as well, into `PREFILL_SUBMITS = 8` command buffers.
> The longest submit for the same prompt is 0.44 s, and a 3,445-token prompt gets its answer.

Where may we cut? Each step says whether it needs a barrier, and that barrier waits for everything submitted before
it, earlier command buffers included. A step without one was only safe next to its neighbours. So a new part always
starts with a barrier:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:cut}}
```

Eight submits instead of one cost about 4% on a 2.2B model (median of two undisturbed pairs, 726 tokens). On the
4B and 8B the laptop's changing speed hid any difference. Linux has the same kind of limit with other values.

## Long contexts: split the positions, then merge

Now attention. Here's the problem again from the last chapter: one workgroup per query head walks
*all* cached positions, in tiles of 64, one tile after another. At 1500 positions that's 24 tiles
in a chain, on 15 (or 32) workgroups. The fix is to give each head **S** workgroups, each taking a
contiguous slice of the positions:

```glsl
{{#include ../../../engine/src/gpu/shaders/attention_split.comp:split_main}}
```

The body is `attention.comp`'s online softmax with two changes: the loop runs over
`[begin, end)` instead of `[0, n)` (`window` is for [Gemma](attention-scales.md#gemma-on-the-gpu); for Llama
`first` is always 0), and the result is written *unnormalised*, as the triple
(m, l, acc): the running max, the sum of `exp(score − m)`, and the weighted sum of V rows.

> [!IMPORTANT]
> **Pause and predict**
>
> Split 0 saw positions 0-93 and ended with max m₀ = 4.1; split 1 saw 94-187 and ended with
> m₁ = 7.3. Each has its own l and acc, relative to its own max. How do you combine them into the
> softmax over all 188 positions?

Rescale both to the larger max, exactly as the online softmax does between two tiles: multiply split
0's `l` and `acc` by `exp(m₀ − 7.3)`, leave split 1's alone, add, and divide the summed `acc` by the
summed `l`. That's the whole merge shader:

```glsl
{{#include ../../../engine/src/gpu/shaders/attn_merge.comp:merge}}
```

A **split-K** reduction like this is the standard trick whenever a dot product (here, attention's
weighted sum over positions) is too long for one workgroup: llama.cpp and FlashAttention call the
attention version "flash-decoding".

Two details make it fit our record-once design. The number of splits S is fixed when the command
buffer is recorded (it's the grid size), but the position changes every token, so each split's
*length* is computed in the shader from `pos`: `len = ceil(n / S)`. At position 10 most of the 16
splits are empty, write `l = 0`, and contribute `exp(−1e30 − M) × 0 = 0` to the merge. And the
same shader serves prefill: the grid's second dimension is the token, and token `t` of a chunk
starting at `p0` sees positions `0..=p0 + t`. That loop bound **is** the causal mask, as it was in
the CPU's `forward_prefill`.

Decode gets the split by the same kind of rewrite as prefill: the attention step becomes two steps.

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:split_steps}}
```

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:decode_split}}
```

How many splits? We tried 16, 32 and 64 for decode at ~1400 positions on the 1.7B model: 29.6,
29.6 and 29.2 ms of GPU time per token. No difference worth having, so the default is 16: on the
1.7B model that's 32 × 16 = 512 workgroups per layer, and the merge stays cheap. Prefill uses 4,
because a chunk already supplies 128 × n_heads independent (token, head) pairs.

## An f16 KV cache

At position 1500, the 1.7B model's attention reads 24 layers × 1500 positions × 2048 values × 2
(K and V) = 147 million floats per token: 590 MB in f32, more than half the weights. Storing them as
16-bit floats halves that, and halves the cache's memory: 805 MB → 403 MB at a 2048-token context.

The natural GLSL would be a `float16_t` buffer, which needs device features and a compiler that
accepts them. There's a simpler route that only uses GLSL 450: `packHalf2x16` turns a `vec2` into
one `uint`, two f16s, and `unpackHalf2x16` turns it back. Our caches are already addressed in
pairs (RoPE rotates pairs), so a pair becomes a `uint`. Look back at `rope_batch.comp`: with
`KV_F16` defined, `STORE(x)` is `packHalf2x16(x)` and the cache is a `uint[]`. In
`attention_split.comp`, `PAIR(x)` is `unpackHalf2x16(x)`. Two more entries in `build.rs`'s table,
and nothing else changes: the arithmetic stays f32, only the storage is f16.

> [!IMPORTANT]
> **Pause and predict**
>
> f16 has an 11-bit significand: about 3 decimal digits. Every K and V value gets rounded to that.
> How much will the logits move, compared with the CPU's int8 activations (relative error 2-4% in
> the last chapter)?

Measured, as relative error of the logits (max over the steps, relative to the largest logit):

| | GPU f32 KV vs f32 reference | GPU f16 KV vs f32 reference | CPU (int8 activations) vs reference |
|---|---|---|---|
| SmolLM2-360M, test prompt (7 steps after a 3-chunk prefill) | 2.2e-6 | 3.2e-4 | 1.9e-2 |
| SmolLM2-1.7B, same | 1.8e-6 | 2.1e-4 | 2.5e-2 |

f16 moves the logits 100-150× more than f32 does, and still 60-120× *less* than the CPU's own int8
rounding. The benchmark below compares f16 against f32 directly at 16, 500 and 1500 cached
positions: 2.2e-4 to 3.6e-4, and the argmax agreed at all 48 steps on both models. So the test
gets a looser threshold for f16 (3e-3 instead of 1e-3), chosen from these measurements:

```rust,ignore
{{#include ../../../engine/src/gpu/forward.rs:test_fast}}
```

The test uses chunks of 16 on a 34-token prompt on purpose: its first 33 tokens are prefilled as
16 + 16 + 1, so the chunk boundaries (`p0 > 0`) and the token-count guard are exercised, not just
one full chunk.

## Measuring: `engine gpu-bench`

The last chapter's lesson was that this laptop won't hold still: it throttles when hot, and other
programs take CPU time and memory bandwidth. So the benchmark does everything **in one process,
back to back**: the CPU, then the GPU configurations (the int8 one comes later in this chapter), then the CPU again, to see whether the
machine changed under us.

```rust,ignore
{{#include ../../../engine/src/gpu/bench.rs:bench_order}}
```

Every configuration decodes the *same* tokens (the text's own next tokens, not the argmax), so the
logits can be compared step by step. Here's one run (measured; another copy of this engine was
running on the same laptop, and the CPU load before each model was 63% and 74%):

> [!TIP]
> **Try it**
>
> ```powershell
> cargo build --release --features vulkan
> .\target\release\engine gpu-bench --model ..\models\smollm2-1.7b-instruct-q4_k_m.gguf
> ```
>
> Run it twice. The differences between your two runs are the noise floor: don't believe any
> difference smaller than that.

**Prefill, 500-token prompt** (tok/s):

| | SmolLM2-360M Q8_0 | SmolLM2-1.7B Q4_K_M |
|---|---|---|
| CPU batched prefill (`forward_prefill`) | 143.9 | 56.0 |
| GPU, one decode step per token (last chapter) | 59.2 | 32.2 |
| **GPU batched prefill, f32 KV** | **1071.1** | **277.1** |
| GPU batched prefill, f16 KV | 1051.9 | 253.3 |
| CPU again, at the end | 132.5 | 43.2 |

**Decode** (tok/s, wall clock; in brackets the median GPU time per token from timestamps):

| SmolLM2-360M | ~16 positions | ~500 | ~1500 |
|---|---|---|---|
| CPU (`forward`) | 38.9 | 32.4 | 24.0 |
| GPU, last chapter (1 workgroup per head) | 87.1 (9.8 ms) | 46.5 (20.1 ms) | 23.0 (41.6 ms) |
| GPU, split attention, f32 KV | 87.4 (9.6 ms) | 80.4 (10.5 ms) | 62.6 (14.7 ms) |
| GPU, split attention, f16 KV | 86.5 (9.9 ms) | 80.4 (10.6 ms) | **65.4 (12.7 ms)** |

| SmolLM2-1.7B | ~16 positions | ~500 | ~1500 |
|---|---|---|---|
| CPU (`forward`) | 33.0 | 26.7 | 20.9 |
| GPU, last chapter (1 workgroup per head) | 37.1 (25.7 ms) | 27.8 (34.6 ms) | 18.4 (52.8 ms) |
| GPU, split attention, f32 KV | 32.8 (30.7 ms) | 32.9 (28.7 ms) | 25.6 (35.7 ms) |
| GPU, split attention, f16 KV | 35.4 (25.8 ms) | 33.8 (27.1 ms) | **29.5 (31.5 ms)** |

Every GPU configuration's logits agreed with the CPU's to the usual int8 gap (1.8-2.8e-2), with the
same argmax at 47 of 48 steps on the 360M model and 48 of 48 on the 1.7B, and batched prefill's
next-token logits matched token-by-token prefill's to 1e-6 (360M) and 2e-6 (1.7B).

> [!CAUTION]
> **Read the CPU rows with the last chapter's caveat.** They were measured on a busy machine.
> The 1.7B model's CPU decode (33.0 tok/s) is close to the idle 34.1 from Part II, but its CPU
> prefill (56.0, then 43.2 at the end) is well below Part II's idle 72.4, and the 360M model's
> CPU decode (38.9) is far below its idle 62-71. Where the GPU's lead depends on the CPU numbers,
> compare against the idle ones too; we do below.
>
> And one cell is strange: the 1.7B model's split f32 configuration at ~16 positions, 30.7 ms of GPU
> time against 25.7 and 25.8 for its neighbours. The attention change can't cost 5 ms at 16
> positions (the 360M row shows the same configuration at 9.6 ms, equal to the others). An earlier
> run of the same benchmark, minutes before, measured it at 25.5 ms, against 25.6 and 25.8.
> That's the machine, not the code, and it's why you run things twice.

## The verdict

Where the GPU wins now:

- **Prefill, by a lot.** 1071 tok/s against 144 on the same busy CPU for the 360M model (7.4×), and
  277 against 56 for the 1.7B (4.9×). Against Part II's *idle* CPU (181 and 72.4 tok/s), still
  **5.9×** and **3.8×**. And 18× (360M) and 8.6× (1.7B) faster than the last chapter's GPU prefill.
  The 500-token prompt that took the last chapter 8.4 s on the 1.7B model now takes under 2 s.
- **Long-context decode.** At ~1500 positions, the last chapter's GPU lost to the CPU on the 1.7B
  model (18.4 vs 20.9 tok/s); with split attention and an f16 cache it's 29.5 (1.4× the CPU). On the
  360M model, 65.4 against 24.0 (and the old GPU path managed 23.0). The extra GPU time from 16 to
  1500 positions fell from 32 ms to 2.8 ms (360M) and from 27 ms to 5.7 ms (1.7B).
- **f16 KV** helps exactly where the reasoning said it would: at long context (35.7 → 31.5 ms on the
  1.7B at 1500 positions, 14.7 → 12.7 ms on the 360M), not at short. It halves the cache's memory,
  for an accuracy cost far below the CPU's.

Where it doesn't:

- **Short-context decode on the 1.7B model is still a tie**: 33-37 tok/s against 33.0 (34.1 idle).
  Decode streams 1 GB of weights per token from the same RAM both processors share; neither can
  beat that roofline, and this chapter didn't touch the mat-vecs. (The 360M model's 87 tok/s beats
  even its idle CPU's 62-71, as it did in the last chapter.)
- **Split attention costs a little at short context**: one extra dispatch and barrier per layer.
  It's below the noise in these runs (9.6-9.9 ms vs 9.8 on the 360M model).
- **The mat-mat uses a fraction of the chip.** 277 tok/s × roughly 3.2 GFLOP per token (two per
  non-embedding weight) is about 0.9 TFLOPS on the 1.7B model; the 360M, about 0.7. Plain f32
  multiply-adds through shared memory is the simplest possible design. The next section fixes part of this
  with integer dot products; subgroup operations, cooperative matrices and tiles tuned for one GPU are
  where llama.cpp's Vulkan backend goes further.
- **f16 prefill was not faster** (1052 vs 1071, 253 vs 277 tok/s). Prefill is dominated by the
  mat-mats, which don't touch the cache, so the packing work is cost without benefit there; the
  difference is within the run-to-run noise we saw for prefill.
- **No batched decode.** Several sequences per decode submit would turn the mat-vecs into small
  mat-mats, the GPU version of Part III's continuous batching. It's exercise 5.

## Integers on the GPU

The shader above converts every weight to a float before multiplying. [Measuring against
llama.cpp](vs-llamacpp.md) showed what that costs: with its integer dot product instruction switched off,
llama.cpp fell to our speed. So here's the fix, and it's Part II's lesson again: **round the activations to int8
and multiply integers**.

The instruction takes two 32-bit words, treats each as four int8 values, multiplies the pairs and adds them
up. Two new shaders use it:

1. `quantize.comp` turns the activations into int8, with one scale per block of 32 values, exactly like the
   CPU's `QVec`. Q, K and V all read the same input, so it runs once for the three of them.
2. `matmat_int.comp` is `matmat.comp` with the same tiles, but four weights fit in one word instead of one
   `vec4`. Shared memory traffic drops by four, and floats appear only once per block, to apply the scales.

```glsl
{{#include ../../../engine/src/gpu/shaders/matmat_int.comp:mi_main}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> Q6_K stores weights as 0..63 and subtracts 32. The shader does that to four bytes at once with
> `^ 0x20202020` and a multiply by 6. Why does flipping bit 5 work?

Subtracting 32 from a 6-bit number is the same as flipping its top bit and reading the result as
*signed*. The multiply then copies that sign bit into the byte's two unused top bits.

**The compiler doesn't know the instruction.** naga can write it, but its GLSL front end has no function for
it. We already repair `barrier()` in `build.rs`, so we use the same trick: the shader declares an empty
`idot4`, and the build script swaps in the real body.

```rust,ignore
{{#include ../../../engine/build.rs:integer_dot}}
```

**Not every GPU has it.** It's an optional Vulkan feature: we ask whether it exists, then enable it. Without
it, the engine quietly keeps the float shader. `--int8 0` forces the float one, for comparing.

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:int_dot_feature}}
```

Reading a 201-token prompt, float and int8 alternating, median of three rounds:

| | float | int8 | |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 991 tok/s | **1453 tok/s** | 1.5× |
| SmolLM2-1.7B Q4_K_M | 223 tok/s | **411 tok/s** | 1.8× |
| Llama-3.2-3B Q4_K_M | 131 tok/s | **248 tok/s** | 1.9× |

The price is accuracy. Against the exact reference the logits are now off by 0.7-1.0% instead of about 0.03%,
so this path gets its own, looser limit in the test above. The CPU's int8 kernels are off by 1.9-2.5% on the
same prompt, and the top token still matched the reference at every step.

About 7% of the 1.7B's speed came from one condition. A 201-token prompt fills tiles of 64, 64, 64 and *8*
tokens, and the last tile did a full tile's work. Now invocations without a token skip the maths.

Generating text still uses the float mat-vec shaders, so its speed didn't change.

## Putting it in the server

Until now only `gpu-generate` used any of this. The chat app talks to `engine serve`, which ran on the CPU.

> [!IMPORTANT]
> **Pause and predict**
>
> The obvious move is to run everything on the GPU when there is one. Look at the numbers in this chapter and
> in [the llama.cpp comparison](vs-llamacpp.md). Why isn't that the best choice on this laptop?

Because each processor wins at something different. The GPU reads prompts about four times faster. But on the
1.7B the CPU *writes* faster at short context (44 against 36 tok/s), and only the CPU path can serve several
users at once. So `--gpu 1` splits the work: **the GPU reads the prompt, the CPU writes the answer.**
Big serving systems do this too, with separate machines, and call it *disaggregated prefill*.

What connects the two is the KV cache. It's all that reading a prompt leaves behind, so handing over a
conversation means copying its keys and values. The scheduler only needs a small hook:

```rust,ignore
{{#include ../../../engine/src/scheduler.rs:prefill_hook}}
```

And the GPU's side of it:

```rust,ignore
{{#include ../../../engine/src/gpu/serve.rs:gpu_prefill}}
```

Four details matter:

- **The GPU has room for one sequence, the server has many.** `held` records which tokens the GPU's cache
  describes. If another user's turn came in between, or the start of the prompt was already cached on the
  CPU, the missing part is copied in first.
- **The last prompt token stays on the CPU.** Its output is what we sample the first word from.
- **Very short pieces stay on the CPU too.** While the GPU reads, the CPU waits, and so does everyone it was
  writing for. `--gpu-min` sets the smallest number of waiting tokens worth a trip (default 32). For a single user
  a lower number may answer short messages sooner; we haven't measured where the best value lies.
- **The GPU can fail, the server shouldn't.** On an error, the scheduler drops the GPU and reads the rest of the
  prompt itself. A test breaks a stand-in GPU halfway through and checks the answers don't change.

> [!WARNING]
> **Common mistake: reading back from the wrong kind of memory**
>
> The first version took 1.6 s for a 513-token prompt, when the GPU's own speed predicted about 1 s. The driver
> offers two kinds of shared memory. We had always taken the first, which the CPU *doesn't cache*. That's
> fine for writing, but reading it back is very slow. Asking for `HOST_CACHED` memory for the K and V
> buffers cut it to 1.2 s.

Time until the first word, SmolLM2-1.7B, mean of two runs each, alternating:

| | CPU only | `--gpu 1` | |
|---|---|---|---|
| 193-token prompt | 2.5 s | **0.47 s** | 5× |
| 513-token prompt | 7.1 s | **1.2 s** | 6× |
| Follow-up question (192 tokens already cached) | 1.15 s | **0.27 s** | 4× |
| 4 users at once, ~215 tokens each (median) | 8.4 s | **1.4 s** | 6× |

Writing speed is unchanged (25-32 tok/s either way), because the CPU still does it. The cost is memory: a second
copy of the weights, and a GPU cache of 1.5 GiB for 4096 positions on this model (`--gpu-ctx` sets the number).

> [!TIP]
> **Try it**
>
> ```powershell
> cargo build --release --features vulkan
> .\target\release\engine serve --model ..\models\Llama-3.2-3B-Instruct-Q4_K_M.gguf --gpu 1
> ```
>
> Then, in another terminal, from `server/`: `go run . -template llama3`, and open <http://127.0.0.1:8080/>.

What it doesn't do yet: the two processors take turns, so while the GPU reads a chunk (about 0.25 s on this
model) everyone else's answer pauses. And at long context, where the GPU also *writes* faster, it isn't used for that.

> [!NOTE]
> **What could be different**
>
> - **Cooperative matrices** (`VK_KHR_cooperative_matrix`) let a subgroup multiply small matrix
>   tiles in one instruction, using matrix hardware where the GPU has it. llama.cpp's Vulkan
>   backend uses them for prefill. We'd need glslc (or a newer naga) to compile them.
> - **Integer dot products for decode too**: only prefill uses them. The mat-vec shaders could do the same,
>   though decode is closer to the memory limit, so expect a smaller gain.
> - **FlashAttention for prefill**: our prefill attention gives each (token, head) its own
>   workgroups, so the K and V rows are re-read for every query token. FlashAttention tiles the
>   *queries* too: a workgroup takes 16-64 query tokens and streams K/V tiles through shared memory
>   once for all of them. At 500 positions attention is a small part of prefill; at 32k it's most
>   of it.
> - **Choosing S per position.** Our S is fixed at record time. Recording a few decode command
>   buffers (say S = 1, 4, 16) and picking one per token by position would remove the short-context
>   overhead.
> - **Paged KV on the GPU.** Part III's paged cache gives each sequence blocks of 16 positions. The
>   attention shaders would read a block table instead of one contiguous buffer; that's what makes
>   batched decode of many sequences fit in memory.

## Exercises

1. Remove the second `barrier()` in `matmat.comp` and run
   `cargo test --release --features vulkan -- --include-ignored gpu_batched`. Run it five times. Does
   it fail every time? Now make the race more likely: what could you change to make one invocation
   much slower than its neighbours?
2. Change the tile to 64 rows × 64 tokens (4 × 4 outputs per invocation) and to 128 × 128 (8 × 8).
   Measure prefill on both models with `gpu-generate --chunk 128`, alternating binaries. Which wins,
   and what limits the bigger one (look at `maxComputeSharedMemorySize`, and think about registers)?
3. Add per-dispatch timestamps to the prefill command buffer and print the GPU time of mat-mats,
   attention and everything else for a 500-token prompt. Then for a 1500-token prompt. At what
   prompt length does attention become a quarter of prefill?
4. Make attention's inner loops cheaper: compute `exp(s[j] − mt)` once per position (each
   invocation for its own position, into shared memory) instead of 64 times per tile, and load K as
   `vec4` (or `uvec2` for f16) instead of pairs. Measure decode at ~1500 positions before and after.
5. Batched decode: build a command buffer that runs B sequences' next tokens through the mat-mat
   path (each with its own position and KV cache), and measure tok/s for B = 1, 2, 4, 8 against
   Part III's `engine bench` batch sweep on the CPU.
6. An f16 *weights* experiment: dequantize one Q4_K matrix to f16 and store that instead. Is the
   mat-vec faster or slower than reading Q4_K? Explain with bytes per weight.

<details>
<summary><b>Solution hints</b></summary>

1. It usually passes, which is the point of the exercise: races depend on timing. Making one
   invocation slow (an `if (tid == 0)` loop that spins for a few thousand iterations before the
   inner loop) widens the window until the race shows up as a gpu-ref error of order 1. Put the
   barrier back before you forget.
2. 128 × 64 beat 64 × 64 in this chapter's measurements; 128 × 128 is yours to try. 128 × 128 needs 32 KiB
   of shared memory for the two slabs (exactly the limit, with nothing left over) and 64
   accumulators per invocation, which spills registers on many GPUs. The general lesson: bigger
   register blocks raise arithmetic intensity until registers or shared memory run out; past that,
   occupancy drops and the GPU can't hide memory latency.
3. One query per timestamp, `steps.len() + 1` queries, summed per `Op`. Attention's cost grows with
   the square of the prompt length (each token sees all earlier ones) and the mat-mats' linearly,
   so the crossover exists; where it is depends on your GPU.
4. Write `s[tid] = exp(sc - mt)` after the max is known (one more barrier between reading `s` for
   the max and overwriting it), then the accumulation loop only reads. The `vec4` K load cuts the
   number of load instructions in the score loop by 2× (f32) or 4× (f16). Expect a modest gain: at
   1500 positions on the 1.7B model, split attention with f16 adds about 5.7 ms over short context,
   and the f16 cache's own reading time is a few ms of that.
5. Reuse the prefill graph with `chunk = B` and a per-token position table instead of `p0 + t`.
   Attention is the part that changes: each token reads its *own* sequence's cache. Expect B = 2-8
   to cost little more than B = 1, as on the CPU, because decode is bandwidth-bound and the weights
   are read once for all B.
6. Q4_K is 4.5 bits per weight, f16 is 16: the f16 matrix is 3.6× more bytes. Decode is
   bandwidth-bound, so it gets slower, even though dequantizing f16 is free. Quantized weights are
   a *speed* optimization for decode, not just a memory one.

</details>

**Next:** Part VI, shipping. The new test joins `gpu_forward_matches_cpu` in the ignored-by-default
set: it needs a GPU and the model files, and skips itself without them.
