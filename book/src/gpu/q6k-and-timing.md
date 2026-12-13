# Q6_K, GPU Timestamps and One Whole Layer

> **Source:** `engine/src/gpu/shaders/matvec_q6_k.comp`, `engine/src/gpu/mod.rs` (`repack`, `grid`,
> `run_seq`, `pick_queue_family`, `MatVec`), `engine/src/gpu/cmd.rs` (`layer`)
> · **You'll learn:** how to read a format whose blocks don't line up with 32-bit words, how to
> work on four packed bytes at once inside one `uint`, how to dispatch more workgroups than one
> grid dimension allows, how to time the GPU with its own clock instead of the CPU's, and how to
> answer "is a GPU backend worth building?" with one measurement.

The last chapter ended with two lines that should bother you:

```text
blk.0.ffn_down.weight: Q6_K, no GPU shader yet, skipped
token_embd.weight: Q6_K, no GPU shader yet, skipped
```

The 1.7B model has 25 Q6_K tensors: the embedding table (which is also the output layer), and
`attn_v` and `ffn_down` in half of the layers (the K-quants chapter in Part II lists them). Without
a Q6_K shader there's no GPU forward pass. So we write one. Then we fix the clock we've been timing
with, and finally run the seven mat-vecs of one real transformer layer back to back, which is the
measurement that decides whether the GPU backend is worth building.

## 210 bytes don't fit in `uint`s

A reminder of the layout, from Part II:

```text
Q6_K super-block: 256 weights in 210 bytes
ql: 128 bytes (low 4 bits) │ qh: 64 bytes (high 2 bits) │ scales: 16 × i8 │ d: f16
weight = d × scale[i/16] × (q − 32)
```

> [!IMPORTANT]
> **Pause and predict**
>
> Our shaders can only load whole, 4-byte-aligned `uint`s. Super-block 0 starts at byte 0. Where
> does super-block 1 start, and what does that do to every load in it?

At byte 210, and 210 = 4 × 52 + 2. Every odd super-block starts in the *middle* of a `uint`, so each
"load 4 bytes of `ql`" becomes two loads and a funnel of shifts, and the index arithmetic for that
leaks into every line of the shader. Q4_K didn't have this problem (144 = 4 × 36); Q8_0 did (34
bytes), and we fixed it by **repacking on upload**. Q6_K has a lucky property: the one awkward piece,
the 2-byte `d`, sits at the *end*. Take it out, and what's left is 208 bytes = 52 `uint`s, aligned
for every super-block. So the Q8_0 helper grows one parameter, "where in the block is the f16":

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:repack}}
```

`repack(data, 34, 0)` for Q8_0, `repack(data, 210, 208)` for Q6_K. The file's bytes go to the GPU
in a different order but not one byte more, so bandwidth numbers stay comparable with the CPU's.

> [!NOTE]
> **What could be different**
>
> The other choice was **byte-addressed extraction**: keep the file's layout and write a
> `uint load_u32(uint byte_offset)` that, for an unaligned offset, loads the two `uint`s it
> straddles and shifts them together. Its advantage is real: a backend that wants to use the
> memory-mapped GGUF file *directly* (zero copies, zero extra RAM) can't repack. We already copy
> every weight into a Vulkan buffer, so repacking is free for us and keeps the shader simple.
> llama.cpp's Vulkan backend sidesteps the whole question: it compiles with glslc, which supports
> 8- and 16-bit storage types, so it reads `ql` and `qh` bytes in place.

## Four weights per `uint`, without a single loop

Here's how the CPU unpacks one 128-weight half (`n` = 0 or 1) of a super-block, from
`quant::q6_k_unpack`:

```text
for l in 0..32:
    out[l]      = (ql[l]      & 0x0f) | ((qh[l]      & 3) << 4)    then - 32
    out[l + 32] = (ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)
    out[l + 64] = (ql[l]      >>  4)  | (((qh[l] >> 4) & 3) << 4)
    out[l + 96] = (ql[l + 32] >>  4)  | (((qh[l] >> 6) & 3) << 4)
```

One `qh` byte feeds four weights, 32 apart. Now load four *consecutive* `l`s at once: one `uint` of
`qh` and the two `uint`s of `ql` at `l` and `l + 32`. Every line above becomes the same operation
on all four bytes of a `uint` in parallel, if we use masks with a copy per byte: `0x0f0f0f0f`
instead of `0x0f`, `0x03030303` instead of `3`. That's **SWAR**, "SIMD within a register": the
same idea as Part II's AVX2 kernel, which does it 32 bytes wide; here it's 4.

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q6_k.comp:q6k_helpers}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> For the high nibbles the shader calls `six(ql0 >> 4, ...)`. Shifting the whole `uint` right by 4
> moves the low nibble of byte 1 into the *top* of byte 0. Isn't byte 0 now corrupted?

Its top half is, but `six` only keeps the bottom half of each byte (`& 0x0f0f0f0f`), and the bottom
half of byte 0 is now exactly the old top half. The junk that slid in is masked away. The same
reasoning covers `qh >> 2`, `>> 4`, `>> 6` and the `& 0x03030303`. And because each byte's value
fits in 6 bits after the OR, no byte ever carries into its neighbour.

So the unit of work is "one `qh` `uint`" = 16 weights, and a super-block has 16 of them. The rest of
the shader is the same shape as the Q8_0 and Q4_K ones: 64 invocations stride along the row, each
accumulates, a shared-memory tree adds the 64 partial sums.

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q6_k.comp:q6k_main}}
```

Unlike Q4_K, there's no min to subtract: Q6_K stores signed values (q − 32) and a signed scale, so
the sum is just `d × Σ scale × dot(q, x)`. And unlike Q8_0, we don't sign-extend the weights with
shifts: the 6-bit values are unsigned until we subtract 32 *as floats*, which is cheaper. The scales
*are* signed bytes, so `scale()` sign-extends them with the shift trick from Q8_0.

> [!TIP]
> **Check the index arithmetic on the CPU first**
>
> The unit test `repack_q6_k_matches_shader_indexing` is the shader's loop body ported back to Rust:
> the same `sb`, `j`, `n`, `l`, `base`, the same masks. It decodes two random super-blocks and must
> match `ops::dequant_row` *exactly*. When an index is off by one, a Rust test tells you which
> weight is wrong; a GPU tells you only that the final sum is. Run it with
> `cargo test --release --features vulkan repack_q6_k`.

## More rows than one dispatch allows

`maxComputeWorkGroupCount` is 65,536 per dimension here, and we use one workgroup per row. The
embedding table has 49,152 rows, so it fits, but a model with a 128k vocabulary would not. The fix
costs one line per shader: dispatch a **2-D grid** and number the rows across it.

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:grid}}
```

and in every mat-vec shader:

```glsl
uint row = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
```

`gl_NumWorkGroups.x` is the grid width we dispatched, so the shader doesn't need to know the limit.
The last grid row usually sticks out past the matrix, and the existing `if (row >= p.rows) return;`
skips those slots. Since none of our matrices is tall enough to need it, `gpu-test` runs every
matrix a second time on a grid only 1000 workgroups wide and checks the output is *identical*.
Code that only runs on hardware you don't have is code you haven't tested.

The other limit, `maxStorageBufferRange` (1023 MiB per binding), is checked in `MatVec::new`, which
now owns the whole "upload a matrix, build its kernel" step:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:matvec}}
```

Our biggest binding is the 82.6 MB embedding table, far from the limit. Exercise 4 is what to do
when a matrix isn't.

## Two clocks

Until now every GPU time in this part was **wall time**: `Instant::now()` before `vkQueueSubmit`,
`elapsed()` after the fence wait. That measures the GPU's work *plus* the driver building the
submission, the kernel-mode hop, the GPU's scheduler, the interrupt when the fence signals and
the OS waking our thread. All real costs, but not the kernel's.

The GPU has its own clock, and Vulkan lets a command buffer write it into a **query pool**:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:run}}
```

The four steps, in the order they run:

1. `cmd_reset_query_pool`: a query must be reset before it's written, and the reset is itself a
   command, recorded in the same buffer.
2. `cmd_write_timestamp(TOP_OF_PIPE, 0)` before the first dispatch, and
   `cmd_write_timestamp(BOTTOM_OF_PIPE, 1)` after the last. The stage says *when* the value is
   taken: at `BOTTOM_OF_PIPE`, once every earlier command has completely finished.
3. After the fence, `get_query_pool_results` with `TYPE_64` (64-bit values) and `WAIT`.
4. Ticks to time: the difference, masked to the queue family's `timestamp_valid_bits` (36 here, so
   the counter wraps; `wrapping_sub` plus the mask handles that), times `timestampPeriod`, which
   `gpu-info` reported as 52.08 ns per tick.

> [!WARNING]
> **Common mistake: timestamps without `WAIT`, or without a reset**
>
> Without the `WAIT` flag, `get_query_pool_results` returns `NOT_READY` if the GPU hasn't written the
> value yet (ash turns that into an error). Ours only reads after the fence, but `WAIT` keeps the
> code correct even if someone moves the read. Forgetting `cmd_reset_query_pool` is worse: writing a
> query that wasn't reset is undefined behaviour, and one possible outcome is reading the previous
> run's value. Your benchmark then looks wonderfully stable.

While we were in `Gpu::new`, the queue choice changed too. `gpu-info` showed a family with only
`COMPUTE` (family 1, four queues) next to the do-everything family 0. We now prefer the compute-only
one:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:pick_queue_family}}
```

On GPUs with separate compute hardware, work there doesn't have to queue up behind the desktop's
drawing. We haven't measured family 0 against family 1 on this iGPU (exercise 6), but the choice
costs nothing, and `gpu-test` now prints which family it got: `queue family 1 (compute-only)`.

## The numbers

> [!TIP]
> **Try it**
>
> ```powershell
> cd engine
> cargo build --release --features vulkan
> .\target\release\engine gpu-test --model ..\models\smollm2-1.7b-instruct-q4_k_m.gguf
> ```

One run on the author's laptop (measured):

```text
device: Intel(R) Arc(TM) Graphics, queue family 1 (compute-only)
timestampPeriod 52.083332 ns

vector add, n = 1000003: max abs error 0e0  [ok]

blk.0.attn_q.weight: Q4_K, 2048 x 2048, 2.36 MB of weights
  vs exact f32/f64 reference         max abs err 1.717e-5, rel 5.134e-7 (max |ref| 33.43)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 2.043e-1, rel 6.112e-3 (max |ref| 33.43)
  2-D grid, 1000 workgroups wide       identical [ok]
  GPU, 1 dispatch per submit:    wall best 0.274 ms, median 0.294 ms | GPU 0.103 ms -> 22.8 GB/s
  GPU, 20 dispatches per submit: wall 0.064 ms each           | GPU 0.055 ms each -> 42.7 GB/s
  CPU ops::matmul, 22 threads:   best 0.255 ms -> 9.3 GB/s

blk.0.attn_v.weight: Q6_K, 2048 x 2048, 3.44 MB of weights
  vs exact f32/f64 reference         max abs err 9.537e-7, rel 1.417e-7 (max |ref| 6.73)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 2.617e-2, rel 3.892e-3 (max |ref| 6.72)
  2-D grid, 1000 workgroups wide       identical [ok]
  GPU, 1 dispatch per submit:    wall best 0.234 ms, median 0.262 ms | GPU 0.096 ms -> 36.0 GB/s
  GPU, 20 dispatches per submit: wall 0.044 ms each           | GPU 0.037 ms each -> 93.2 GB/s
  CPU ops::matmul, 22 threads:   best 0.303 ms -> 11.3 GB/s

blk.0.ffn_up.weight: Q4_K, 8192 x 2048, 9.44 MB of weights
  vs exact f32/f64 reference         max abs err 5.305e-6, rel 3.765e-7 (max |ref| 14.09)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 4.116e-2, rel 2.922e-3 (max |ref| 14.09)
  2-D grid, 1000 workgroups wide       identical [ok]
  GPU, 1 dispatch per submit:    wall best 0.494 ms, median 0.522 ms | GPU 0.307 ms -> 30.7 GB/s
  GPU, 20 dispatches per submit: wall 0.237 ms each           | GPU 0.224 ms each -> 42.1 GB/s
  CPU ops::matmul, 22 threads:   best 0.797 ms -> 11.8 GB/s

blk.0.ffn_down.weight: Q6_K, 2048 x 8192, 13.76 MB of weights
  vs exact f32/f64 reference         max abs err 3.815e-6, rel 1.299e-7 (max |ref| 29.37)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 9.378e-2, rel 3.194e-3 (max |ref| 29.36)
  2-D grid, 1000 workgroups wide       identical [ok]
  GPU, 1 dispatch per submit:    wall best 0.435 ms, median 0.468 ms | GPU 0.243 ms -> 56.7 GB/s
  GPU, 20 dispatches per submit: wall 0.248 ms each           | GPU 0.238 ms each -> 57.8 GB/s
  CPU ops::matmul, 22 threads:   best 0.645 ms -> 21.3 GB/s

token_embd.weight: Q6_K, 49152 x 2048, 82.58 MB of weights
  vs exact f32/f64 reference         max abs err 1.192e-6, rel 9.217e-8 (max |ref| 12.93)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 3.614e-2, rel 2.798e-3 (max |ref| 12.92)
  2-D grid, 1000 workgroups wide       identical [ok]
  GPU, 1 dispatch per submit:    wall best 1.759 ms, median 1.825 ms | GPU 1.526 ms -> 54.1 GB/s
  GPU, 20 dispatches per submit: wall 1.304 ms each           | GPU 1.292 ms each -> 63.9 GB/s
  CPU ops::matmul, 22 threads:   best 3.328 ms -> 24.8 GB/s
```

(The GB/s after `|` use the GPU time when there is one.) The Q6_K shader is right: about 1e-7 from
the exact answer, f32 rounding, on all three Q6_K matrices including the 82.6 MB embedding table.

> [!CAUTION]
> **These CPU numbers are not a fair fight.** While these runs were made, another benchmark was
> using the CPU's cores. Compare the embedding-sized matrix: the CPU reached 70.3 GB/s on an idle
> machine in the last chapter, and 24.8 here. A second run minutes later gave the CPU 1.6 GB/s on
> `attn_v` (from 11.3). The GPU numbers moved much less, because the GPU was idle apart from us.
> When we compare with the CPU below, we use Part II's measurement from an idle machine instead.

> [!IMPORTANT]
> **Pause and predict**
>
> For `attn_q`, one dispatch per submit: wall 0.274 ms, GPU 0.103 ms. What is the other 0.17 ms?
> And why does the *GPU* time drop to 0.055 ms per dispatch when 20 run back to back?

The 0.17 ms is submission and completion: driver, kernel, scheduler, fence interrupt, thread wake-up.
It's the same ~0.2 ms the last chapter estimated by subtraction, now measured directly. Batching
amortises it: with 20 dispatches, the wall time per dispatch (0.064) is only a little above the GPU
time (0.055).

The second question is subtler. A lone dispatch finds the GPU idle: clocks low, caches cold. In a
batch of 20, the later dispatches find it warm, and since all 20 read *the same* 2.4 MB, they find
the weights already in the GPU's cache. That's why small matrices "reach" 93 GB/s (and 144 GB/s for
`attn_v` in the second run): no RAM delivers that here; it's a cache. A real forward pass never
reads the same matrix twice in a row, so batched numbers on small matrices flatter the GPU. The
honest test is a sequence of *different* matrices, which is the next section.

## One whole layer

Decode runs seven mat-vecs per layer. Some depend on each other, some don't:

```rust,ignore
{{#include ../../../engine/src/gpu/cmd.rs:layer}}
```

All seven go into **one command buffer**, with a pipeline barrier only where decode really has a
dependency: q, k and v all read the same input, so they can overlap; o needs the attention
output (which needs q, k, v); gate and up need o's result; down needs gate and up. Seven dispatches,
three barriers, one submit, one fence. Every matrix is different, so there's no cache reuse to
flatter us, and the whole thing is checked against `ops::matmul` before it's timed.

The same run, continued:

```text
one layer (blk.0), 43.16 MB of weights: attn_q Q4_K 2048x2048, attn_k Q4_K 2048x2048, attn_v Q6_K 2048x2048, attn_output Q4_K 2048x2048, ffn_gate Q4_K 8192x2048, ffn_up Q4_K 8192x2048, ffn_down Q6_K 2048x8192
  all 7 outputs vs ops::matmul: worst rel err 6.112e-3 (the CPU's int8 x, as above)
  GPU, 7 dispatches + 3 barriers in one submit (20 submits):
    wall (submit -> fence): best 1.216 ms, median 1.305 ms
    GPU time (timestamps):  best 0.995 ms, median 1.054 ms -> 43.4 GB/s
  CPU, the same 7 ops::matmul, 22 threads: best 4.321 ms -> 10.0 GB/s
```

A second run gave GPU best 1.040 ms (41.5 GB/s), median 1.092: stable. The CPU line gave 7.058 ms:
not stable, for the reason in the caution box. Layer 0 is one of the heavier layers (it has the
6-bit `attn_v` and `ffn_down`; half the layers have 4-bit ones), so it's a slightly pessimistic
sample.

## So: is a GPU backend worth it?

Let's do the arithmetic with numbers we trust. Part II measured, on an idle machine, that a decode
step of this model reads **1053 MB** of weights, and the CPU engine decodes at **34.1 tok/s**, an
effective 36.0 GB/s. The roofline (the RAM's limit) was 70.2 tok/s.

If every layer's mat-vecs ran at the 43.4 GB/s we just measured, 1053 MB would take
1053 / 43.4 ≈ 24 ms: about **41 tok/s from the mat-vecs alone**, before attention, norms and
the rest, which are small but not free. So the honest headline is:

- **Today's untuned GPU kernels are about 1.2× the CPU's effective bandwidth**, not 4× (the 4.3 ms
  CPU line is the busy machine talking). Both sit well under the same roofline, because on an iGPU
  they share the same RAM. "Putting the model on the GPU" buys arithmetic units, not bandwidth.
- **There's headroom.** The GPU's big single matrices reached 54-64 GB/s (and 88 in the second
  run), but the layer averages 43, dragged down by the four 2048 × 2048 matrices, which are too
  small to keep the GPU busy, and by Q4_K's instruction overhead from the last chapter. Several
  rows per workgroup and decoding Q4_K scales once (last chapter's exercises 2 and 3) attack
  exactly that.
- **Submission overhead decides the design.** One submit costs ~0.2 ms of wall time here. One
  submit per layer would add 24 × 0.2 ≈ 5 ms per token, a fifth of the whole budget. The backend
  must record the *entire* token (all 24 layers, attention included) into one command buffer and
  submit it once. That rules out "call the GPU for each matmul from `model.rs`" as a design.
- **The CPU is freed.** While the GPU decodes, 22 CPU threads are idle: for the gateway, for
  tokenizing the next request, or simply for a cooler, quieter laptop. On a shared machine (like the
  one these numbers came from) that's worth something by itself.
- **Prefill is where the GPU should really win.** Prefill is compute-bound (Part II: 72 tok/s on
  the CPU), and arithmetic is what the GPU has more of. That needs a mat-*mat* kernel, not this one.

So yes, worth building, with the right expectations: a modest decode win that grows with kernel
tuning, a bigger prefill win, and a design constraint (one submit per token) that we now know is
non-negotiable.

> [!NOTE]
> **What could be different**
>
> - **Calibrated timestamps** (`VK_KHR_calibrated_timestamps`) give you the GPU clock and the CPU
>   clock *at the same instant*, so you can draw CPU and GPU work on one timeline. Useful once the
>   backend interleaves both.
> - **`vkCmdWriteTimestamp2`** (Vulkan 1.3, synchronization2) is the same query with the newer, more
>   precise stage flags. We stay on 1.1 APIs so the prototype runs on older drivers.
> - **Per-dispatch timestamps**: a query pool with 2 × N entries times each mat-vec separately inside
>   one submit. Exercise 2 below.
> - **Vendor profilers** (Intel VTune's GPU analyses, NVIDIA Nsight, AMD's Radeon GPU Profiler) show
>   per-kernel time, occupancy and memory traffic without changing your code. Timestamps are what
>   you build into the program; a profiler is what you reach for when a number surprises you.
> - **CUDA** has the same two clocks: `cudaEventRecord` before and after is the timestamp query,
>   and `std::chrono` around `cudaDeviceSynchronize` is our wall time.

## Exercises

1. Set every `wait` in `LAYER` to `false` and rerun. How much did the three barriers cost? Why
   would that faster version be *wrong* in a real forward pass, even though `gpu-test` still passes?
2. Give the query pool 16 entries and write a timestamp after every dispatch of the layer. Which of
   the seven matrices gets the worst GB/s? Does it match your guess from the shapes?
3. Run all 24 layers (168 mat-vecs, ~1 GB of weights) in one command buffer. Compare the GPU time
   with 24 × the one-layer number. Which is closer to what a real backend will see, and why?
4. Suppose a matrix needs more than `maxStorageBufferRange` (1023 MiB) in one binding. Sketch how
   to run it anyway, changing only `MatVec` and one push constant.
5. Write the byte-addressed version of the Q6_K shader (no `repack`, the file's 210-byte layout as
   is) and measure it against the repacked one.
6. Force family 0 (graphics + compute) in `pick_queue_family` and compare the one-layer GPU time
   and wall time, once with the desktop idle and once while a video plays.

<details>
<summary><b>Solution hints</b></summary>

1. Measure it: with three barriers among seven dispatches, the difference tells you how much
   barrier placement will matter in the backend. The faster version is wrong because in a real layer `o` reads what attention wrote, which reads what
   q/k/v wrote. Without a barrier the GPU may start `o` before its input exists. `gpu-test` still
   passes because here every mat-vec reads the same, already-written `x`: the test has no data
   dependency for a missing barrier to break. A test that can't fail doesn't test.
2. Write `cmd_write_timestamp(BOTTOM_OF_PIPE, i + 1)` after dispatch `i`. Read 8 values; consecutive
   differences are per-dispatch times. Note that q, k and v may overlap (no barrier between them),
   so their individual times can overlap too: report them as a group. Expect the 2048 × 2048
   matrices to be worst: 2048 workgroups is little work per dispatch for this GPU.
3. 24 separate layers can't hit in cache the way repeated runs of one layer partly can, so the full
   run is the realistic one. Expect it to be the same or a little slower per layer; then divide
   1053 MB by its time for the honest decode estimate.
4. Split the rows: several `MatVec`s, each owning a contiguous block of rows small enough for one
   binding, each writing its slice of the output. Add a `row0` push constant so a shader writes
   `o[row0 + row]` (or bind the output buffer with an offset). The dispatches don't depend on each
   other, so no barriers between them.
5. Write `uint u32_at(uint byte)`: if `byte % 4 == 0`, one load; otherwise load `w[byte / 4]` and
   `w[byte / 4 + 1]` and combine with `>> (8 * (byte % 4))` and `<< (32 - 8 * (byte % 4))`. On a
   bandwidth-bound kernel the extra loads mostly hit the same cache lines, so the difference may be
   small; that's exactly why it's worth measuring rather than assuming.
6. With nothing else using the GPU, expect little difference. The compute-only family matters when
   something else (the desktop compositor, a video, a game) keeps the graphics queue busy, so the
   second measurement is the interesting one.

</details>

**Next:** we know the kernels are right, we know what they cost on the GPU's own clock, and we know
the backend must submit a whole token at once. Next we design how the engine chooses between CPU and
GPU without `model.rs` caring which it got.
