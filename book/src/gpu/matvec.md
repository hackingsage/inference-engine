# Matrix-Vector on the GPU

> **Source:** `engine/src/gpu/shaders/matvec_q8_0.comp`, `matvec_q4_k.comp`, `engine/src/gpu/cmd.rs`
> · **You'll learn:** how to split one matrix-vector product across thousands of invocations,
> coalesced memory access, shared-memory reductions with barriers, reading quantized formats with
> nothing but 32-bit loads and bit shifts, how to check a GPU kernel against the CPU, and how to read
> the timings honestly.

In Part I you learned that ~99% of inference time is one function: `ops::matmul`, a weight matrix
times a vector. In this chapter we write it again, for the GPU, for the two formats our models use:
Q8_0 (SmolLM2-360M) and Q4_K (SmolLM2-1.7B). Then we check every output against the CPU and time
it. No forward pass yet: this is the kernel the GPU backend will be built on.

## From rows to workgroups

The CPU version gives each thread a batch of rows, and each row is one dot product:

```rust,ignore
{{#include ../../../engine/src/ops.rs:matmul}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> The GPU has thousands of invocations. The obvious port is "one invocation per row". For the
> 960 × 960 query matrix, how many invocations is that, and what's wrong with it?

960 invocations, each looping over 960 weights alone. Two problems. First, 960 is *few* for a GPU:
it hides memory waits by switching between many ready invocations, and 960 isn't many. Second,
and worse, look at what neighbouring invocations read at the same moment: invocation 0 reads byte 0
of row 0, invocation 1 reads byte 0 of row 1, 960 bytes away. The memory system works in chunks
(typically 64 bytes): it serves a whole chunk at once, and here each chunk serves one invocation.

So we turn it around: **one workgroup per row, and 64 invocations cooperate on that row**.
Invocation `t` reads 4 weights (one `uint`) at position `t`, then `t + 64`, `t + 128`, ... Now
neighbouring invocations read *neighbouring* `uint`s, and one 64-byte chunk feeds 16 invocations at
once. This pattern is called **coalesced** access, and it's the single most important rule of GPU
memory performance.

```text
row r of the weights, as uints:   [ 0 ][ 1 ][ 2 ] ... [63 ][64 ][65 ] ... [127][128] ...
invocation that reads it:           t0   t1   t2  ...  t63  t0   t1   ...  t63  t0  ...
```

Each invocation ends with a partial sum. We need the 64 partials added into one number: a
**reduction**.

## Why x stays in f32

The CPU engine quantizes the activation vector `x` to int8 before each matmul (Part II), so that
the inner loop is int8 × int8 and AVX-VNNI can do 32 multiplies per instruction. On the GPU we
**dequantize the weights in the shader and keep `x` in f32**. Three reasons:

1. **The limit is weight bytes, not arithmetic.** A mat-vec reads every weight once and does 2 FLOPs
   with it. Turning a byte into a float in a register costs a couple of ALU instructions, which the
   GPU has to spare while it waits for the next bytes. `x` itself is tiny (960 floats = 3.8 KB) and
   every workgroup reads the same one, so it's served from cache.
2. **The tools.** Fast int8 math on GPUs needs 8-bit types or the integer-dot-product extension
   (`GL_EXT_shader_integer_dot_product`). naga's GLSL frontend, which we use to avoid the Vulkan
   SDK, supports neither. It also has no `subgroupAdd`. So we load plain 32-bit `uint`s, pull bytes
   out with shifts and masks, and reduce through shared memory. All of that is portable GLSL 450.
3. **Accuracy.** Without quantizing `x`, the GPU computes the *exact* product of the stored weights
   and `x`, up to f32 rounding. That makes it a great reference, as you'll see in the error numbers.

For *prefill* (a whole prompt at once), point 1 flips: there, the arithmetic is the limit and int8
math would pay off. That's for a later chapter.

## Q8_0: first, fix the layout

A Q8_0 block is 34 bytes: an f16 scale and 32 int8 weights. GLSL can only load whole, 4-byte-aligned
`uint`s from our buffers, and 34 isn't a multiple of 4: every other block starts in the middle of a
`uint`. We could handle that with more shifting in the shader, but there's a cleaner way. We have to
copy the weights into the GPU buffer anyway, so we **repack** them on the way:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:repack}}
```

For Q8_0 we call it as `repack(data, 34, 0)`: the scale is the first 2 bytes of each block. (The
next chapter reuses it for Q6_K.) All the int8 weights go in one array (row `r`, weight `i` at byte `r * cols + i`, always aligned),
all the scales in another. Same number of bytes as the file, so our bandwidth numbers stay honest.
The unit test `repack_q8_0_keeps_every_weight` rebuilds every weight from the repacked arrays the
way the shader does and compares it with the CPU's `dequant_row`.

## The Q8_0 shader

The declarations: four buffers, two push constants, and 64 floats of shared memory.

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q8_0.comp:q8_decl}}
```

And the body:

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q8_0.comp:q8_main}}
```

Three tricks to look at.

**Sign extension by shifting.** A `uint` holds 4 int8 weights. `int(w << 24) >> 24` moves byte 0 to
the top 8 bits, reinterprets the 32 bits as a signed `int`, and shifts back down. Shifting a signed
integer right copies the sign bit in from the left (*arithmetic* shift), so byte `0xFE` comes out as
`-2`, not `254`. It's the GLSL version of Rust's `w as i8 as i32`.

**`unpackHalf2x16`** turns a `uint` holding two f16 values into a `vec2` of floats: the same job as
`ops::f16_to_f32`, done by the hardware.

**The reduction.** Each invocation writes its partial sum to `partial[tid]`. Then the tree:

```text
step s=32:  partial[0]  += partial[32]   ...  partial[31] += partial[63]
step s=16:  partial[0]  += partial[16]   ...  partial[15] += partial[31]
   ...
step s=1:   partial[0]  += partial[1]          -> the row's dot product
```

Six steps instead of 63 sequential additions, with a `barrier()` between steps so no invocation
reads a slot before its neighbour has finished writing it.

> [!WARNING]
> **Common mistake: a barrier inside a branch**
>
> It's tempting to write `if (tid < s) { partial[tid] += partial[tid + s]; barrier(); }`. Don't. A
> `barrier()` must be reached by *every* invocation of the workgroup, or by none. Here invocations
> with `tid >= s` never arrive, and the others wait forever (or, depending on the driver, don't
> wait at all). The rule: barriers live in *uniform* control flow, where every invocation of the
> workgroup takes the same path. That's why ours sits outside the `if`, and why the early
> `return` at the top is only allowed because `row` is the same for the whole workgroup.

> [!IMPORTANT]
> **Pause and predict**
>
> `x` is declared as `vec4 x[]`, and the shader reads `x[i]`, four floats at a time. What does that
> silently assume about `cols`?

That `cols` is a multiple of 4, or the last `vec4` would read past the end. In fact the shader
assumes `cols` is a multiple of 32 (whole Q8_0 blocks), which every GGUF Q8_0 matrix is. A real
backend would check this on the CPU before dispatching. Here `DType::bytes_for` already rejects
partial blocks when the matrix is loaded.

## Q4_K: no repacking needed

A Q4_K super-block is 144 bytes = 36 `uint`s, so every block is already aligned, and we upload the
bytes exactly as they are in the file. The format (Part II) packs 8 six-bit scales and 8 six-bit
mins into 12 bytes; here's the CPU unpacking next to its GLSL port:

```rust,ignore
{{#include ../../../engine/src/quant.rs:q4_k_scales}}
```

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q4_k.comp:q4k_scales}}
```

Line for line the same logic, with `sbyte` standing in for `s[k]`. Porting a CPU reference this
literally is a good habit: when the GPU result is wrong, you can diff the two by eye.

The main loop gives each invocation one `uint` of weights per step, which holds 8 weights: the low
nibbles belong to sub-block `2c`, the high nibbles to sub-block `2c + 1`, 32 weights further on.

```glsl
{{#include ../../../engine/src/gpu/shaders/matvec_q4_k.comp:q4k_main}}
```

The `- dm.y * (...)` part is the same algebra as `quant::dot_q4_k`: instead of subtracting the min
from every weight, `sum((d*sc*q - dmin*m) * x) = d*sc*sum(q*x) - dmin*m*sum(x)`.

## Checking it: two references

```rust,ignore
{{#include ../../../engine/src/gpu/cmd.rs:matvec_check}}
```

We compare the GPU output with two CPU results:

- **exact**: dequantize each row with `ops::dequant_row` and accumulate in `f64`. This is the
  mathematically right answer for these stored weights.
- **the engine's own `ops::matmul`**, which quantizes `x` to int8 first (Part II).

Errors are reported as the maximum absolute difference, and that difference relative to the largest
output. (Relative error per element is meaningless for outputs that happen to be near zero.)

> [!TIP]
> **Try it**
>
> ```powershell
> cd engine
> cargo build --release --features vulkan
> .\target\release\engine gpu-test --model ..\models\smollm2-360m-instruct-q8_0.gguf
> .\target\release\engine gpu-test --model ..\models\smollm2-1.7b-instruct-q4_k_m.gguf
> ```

Here's one run on the author's laptop (measured; Intel Arc iGPU, Core Ultra 9 185H, 22 CPU threads): This run is from
before the next chapter added timestamps and the Q6_K shader, so today's `gpu-test` prints more:

```text
device: Intel(R) Arc(TM) Graphics

vector add, n = 1000003: max abs error 0e0  [ok]

blk.0.attn_q.weight: Q8_0, 960 x 960, 0.98 MB of weights
  vs exact f32/f64 reference         max abs err 1.907e-6, rel 1.081e-7 (max |ref| 17.64)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 4.634e-2, rel 2.633e-3 (max |ref| 17.60)
  GPU, 1 dispatch per submit:   best 0.207 ms, median 0.232 ms -> 4.7 GB/s (best)
  GPU, 20 dispatches per submit: 0.039 ms each -> 25.1 GB/s
  CPU ops::matmul, 22 threads: best 0.062 ms -> 15.9 GB/s

blk.0.ffn_up.weight: Q8_0, 2560 x 960, 2.61 MB of weights
  vs exact f32/f64 reference         max abs err 1.907e-6, rel 1.290e-7 (max |ref| 14.78)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 4.518e-2, rel 3.059e-3 (max |ref| 14.77)
  GPU, 1 dispatch per submit:   best 0.240 ms, median 0.258 ms -> 10.9 GB/s (best)
  GPU, 20 dispatches per submit: 0.059 ms each -> 44.5 GB/s
  CPU ops::matmul, 22 threads: best 0.122 ms -> 21.4 GB/s

blk.0.ffn_down.weight: Q8_0, 960 x 2560, 2.61 MB of weights
  vs exact f32/f64 reference         max abs err 3.815e-6, rel 9.758e-8 (max |ref| 39.09)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 8.344e-2, rel 2.135e-3 (max |ref| 39.08)
  GPU, 1 dispatch per submit:   best 0.220 ms, median 0.238 ms -> 11.9 GB/s (best)
  GPU, 20 dispatches per submit: 0.050 ms each -> 52.6 GB/s
  CPU ops::matmul, 22 threads: best 0.121 ms -> 21.5 GB/s

token_embd.weight: Q8_0, 49152 x 960, 50.14 MB of weights
  vs exact f32/f64 reference         max abs err 1.907e-6, rel 1.696e-7 (max |ref| 11.25)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 3.954e-2, rel 3.511e-3 (max |ref| 11.26)
  GPU, 1 dispatch per submit:   best 1.324 ms, median 1.409 ms -> 37.9 GB/s (best)
  GPU, 20 dispatches per submit: 0.741 ms each -> 67.6 GB/s
  CPU ops::matmul, 22 threads: best 0.713 ms -> 70.3 GB/s
```

and for the 1.7B model:

```text
blk.0.attn_q.weight: Q4_K, 2048 x 2048, 2.36 MB of weights
  vs exact f32/f64 reference         max abs err 1.717e-5, rel 5.134e-7 (max |ref| 33.43)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 2.043e-1, rel 6.112e-3 (max |ref| 33.43)
  GPU, 1 dispatch per submit:   best 0.247 ms, median 0.271 ms -> 9.6 GB/s (best)
  GPU, 20 dispatches per submit: 0.092 ms each -> 25.6 GB/s
  CPU ops::matmul, 22 threads: best 0.095 ms -> 24.9 GB/s

blk.0.ffn_up.weight: Q4_K, 8192 x 2048, 9.44 MB of weights
  vs exact f32/f64 reference         max abs err 5.305e-6, rel 3.765e-7 (max |ref| 14.09)
  vs ops::matmul (avx-vnni, int8 x)  max abs err 4.116e-2, rel 2.922e-3 (max |ref| 14.09)
  GPU, 1 dispatch per submit:   best 0.478 ms, median 0.500 ms -> 19.8 GB/s (best)
  GPU, 20 dispatches per submit: 0.290 ms each -> 32.5 GB/s
  CPU ops::matmul, 22 threads: best 0.258 ms -> 36.5 GB/s

blk.0.ffn_down.weight: Q6_K, no GPU shader yet, skipped

token_embd.weight: Q6_K, no GPU shader yet, skipped
```

A second run a minute later moved the numbers by up to ~20% (for example the 50 MB matrix: GPU
67.8 GB/s batched, CPU 57.4 GB/s). The machine was busy with other benchmarks at the time, so treat
these as rough, and measure your own.

## Reading the numbers

> [!IMPORTANT]
> **Pause and predict**
>
> The GPU result is ~1e-7 (relative) away from the exact answer, but ~3e-3 away from the engine's
> CPU result. Is the GPU kernel slightly wrong?

No: the *CPU* result is the one that's further from exact. `ops::matmul` quantizes `x` to int8,
throwing away information on purpose to go faster, and 3e-3 is the size of that choice. The GPU
agrees with the exact answer to f32 rounding (1e-7 is about the precision of an f32). This is why
we kept two references: comparing against only the engine, a reader might have "fixed" the GPU
kernel towards the CPU's error.

**Launch overhead dominates small matrices.** For the 1 MB query matrix, one dispatch per submit
took 0.207 ms, but 20 dispatches in one submit took 0.039 ms each. So roughly 0.17 ms of every
single submit is the cost of getting work to the GPU and hearing back that it's done, not the work
itself. Now do the arithmetic for a whole token of SmolLM2-360M: 32 layers × 7 matrices + the output
projection = 225 mat-vecs. Submitting them one by one would cost about 225 × 0.2 ms ≈ 45 ms of
mostly-waiting per token, before counting the work. The lesson for the backend: **record a whole
forward pass into one command buffer and submit it once.** That's the design question of the next
chapter.

**On big matrices, GPU and CPU meet at the same wall.** On the 50 MB embedding matrix, the batched
GPU kernel reached 67.6 GB/s and the CPU's `ops::matmul` 70.3 GB/s in the same run. Two very
different processors, the same number. That's the shared RAM from the first chapter of this part:
both are reading the same memory through the same pipe, and that pipe is the limit. (The CPU's
numbers on the *small* matrices are flattered: a 1-2 MB matrix read 5 times in a row most likely
stays in the CPU's caches. The big matrix doesn't fit, which is why it's the honest comparison.)

**Q4_K gets less bandwidth than Q8_0.** For matrices of similar size, the Q4_K kernel reached fewer
GB/s (32.5 on the 9.4 MB matrix vs 44-53 for the 2.6 MB Q8_0 ones, batched). Each Q4_K `uint` holds
8 weights instead of 4, so there's twice the arithmetic per byte, and every invocation re-decodes
the 6-bit scales from scratch, 12 byte-extractions per step. The GPU is starting to be limited by
instructions, not memory. Exercise 3 fixes it.

> [!CAUTION]
> These timings are wall time from `vkQueueSubmit` to the fence, with the weights already uploaded.
> They include driver and OS scheduling noise (the median and best differ by ~10%). For kernel-only
> time, use timestamp queries: the next chapter adds them, and `gpu-test`'s output now shows both.
> And never compare a GPU number that includes upload with a CPU number that doesn't, or the other
> way around.

> [!NOTE]
> **What could be different**
>
> - **llama.cpp's Vulkan backend** reads quantized blocks in place (it compiles with glslc, so it has
>   8- and 16-bit loads), computes several rows per workgroup, reduces with `subgroupAdd`, and uses
>   integer dot-product instructions where the GPU has them. It's the best reference to read next.
> - **More rows per workgroup**: each workgroup computes 2-4 rows, sharing the `x` loads and cutting
>   the number of workgroups and reductions. Usually a win on small matrices.
> - **Subgroup reductions**: `subgroupAdd(acc)` sums a whole subgroup in one instruction, leaving only
>   2 values for shared memory. Available in WGSL through naga, or in GLSL through glslc.
> - **CUDA**: the same kernel with `__shfl_down_sync` warp shuffles for the reduction and `__dp4a`
>   for int8 dot products. On NVIDIA, libraries like cuBLAS and llama.cpp's MMVQ kernels do this.
> - **SYCL / oneAPI**: Intel's route to this same iGPU, with sub-group functions built into the
>   language and oneMKL for float GEMM.
> - **Metal**: `simd_sum` for the reduction; on Apple's unified memory the same bandwidth reasoning
>   applies, with a wider bus.

## Exercises

1. Change the workgroup size to 32 and to 128 (shader *and* the reduction's starting `s`). Measure
   the 960 × 960 and the 49152 × 960 matrices. Which size wins where, and why might small
   matrices prefer a different size than big ones?
2. Make each workgroup compute 2 rows. How do the small-matrix numbers change?
3. In the Q4_K shader, every invocation decodes the scales of its super-block on every step. Decode
   all 8 `(scale, min)` pairs once per super-block into `shared` memory (or restructure so each
   invocation stays within one sub-block) and measure the GB/s again.
4. Write `matvec_q6_k.comp` so the 1.7B model's `ffn_down` and `token_embd` matrices are covered.
   Start from `quant::q6_k_unpack` and port it literally. (The next chapter walks through one
   solution; try yours first.)
5. Remove the `barrier()` *inside* the reduction loop and run the test a few times. What happens?
   Would you trust a passing result?

<details>
<summary><b>Solution hints</b></summary>

1. With 32 invocations per row, a 960-wide Q8_0 row is 240 `uint`s, so each invocation does ~8
   steps; with 128, only ~2, and the reduction (log2 of the size, with a barrier per step) becomes a
   bigger share of the time. Big matrices have enough workgroups to keep the GPU busy at any size;
   small ones are mostly overhead.
2. Each invocation loads `x[i]` once and uses it for two rows' weights. Use
   `row = gl_WorkGroupID.x * 2 + k` for `k` in `0..2`, two accumulators, and two reductions (or one
   `partial[2][64]` array). Dispatch `rows.div_ceil(2)` workgroups and guard the second row.
3. Load the 12 scale bytes as 3 `uint`s once per step instead of calling `sbyte` 6+ times, or
   reorganise so that invocation `t` handles sub-block `t / 8` of each super-block for several
   super-blocks, so the scale is decoded once and reused.
4. 210-byte blocks aren't 4-byte aligned (210 = 52.5 uints), so either repack like Q8_0 (separate
   `ql`, `qh`, `scales`, `d` arrays) or write a `byte_at(offset)` helper that handles any alignment.
   Remember the scales are *signed* int8: sign-extend them like Q8_0's weights.
5. It might still pass: whether the race shows depends on how the hardware schedules subgroups.
   On this machine, even the subgroup-scoped barrier naga emits by default passed every check (see
   the previous chapter). A missing barrier is a bug whether or not a test catches it.

</details>

**Next:** we have fast, verified kernels for two formats and a measured lesson about submission
overhead. Next we cover the third format, Q6_K, learn to time the GPU with its own clock, and run a
whole layer's worth of mat-vecs in one go:
[Q6_K, GPU Timestamps and One Whole Layer](q6k-and-timing.md).
