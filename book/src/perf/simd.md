# SIMD and Integer Dot Products

> **Source:** `engine/src/quant.rs`, `engine/src/simd.rs`, `engine/src/ops.rs` (`kernels()`) ·
> **You'll learn:** quantizing activations, integer dot products, SIMD registers and intrinsics,
> AVX2's `maddubs` and the sign trick, AVX-VNNI, `#[target_feature]` and runtime CPU detection,
> and why "faster arithmetic" sometimes isn't.

The last chapter ended with a diagnosis: our inner loop handles weights the slow way. Let's
count. For each weight, the Part I kernel loads one byte, sign-extends it to 32 bits, converts it to
a float, multiplies by an activation and adds to an accumulator. With AVX2, each of those steps
handles **8** lanes (a 256-bit register holds 8 floats).

But the same 256-bit register holds **32** bytes. If we could multiply bytes by bytes, every
instruction would do 4× the work, and there'd be no conversions at all.

## Step 1: quantize the activations too

The weights are already int8 (Q8_0). The obstacle is the *activation* vector `x`: it's f32. So we
quantize it, once per matmul, with the same block scheme the weights use:

```rust,ignore
{{#include ../../../engine/src/quant.rs:qvec}}
```

Per block of 32: find the largest magnitude, set `d = max / 127`, and round each value to the nearest
multiple of `d`. That costs one pass over 960 floats, then the matmul reuses the result for all its
thousands of rows.

We also store each block's **sum** of quantized values. Hold that thought; the K-quants chapter
needs it.

> [!IMPORTANT]
> **Pause and predict**
>
> We're now rounding *both* sides of every multiplication to 8 bits. Won't the model get noticeably worse?

Less than you'd fear. The rounding error per value is at most half a step (`d/2`), it's random in
sign, and a dot product of 960 terms averages these errors out. llama.cpp has done exactly this for
years. In our tests the greedy output stays the same ("The capital of France is Paris."), and the
logits change in the third or fourth significant digit.

## Step 2: the integer dot product, in plain Rust

With both sides in int8, a block's dot product is an integer sum, and we multiply by both scales once:

```rust,ignore
{{#include ../../../engine/src/quant.rs:dot_q8_0}}
```

`d_w × d_x × Σ(w_i × x_i)`, with the sum in `i32` so it's exact. (The largest possible block sum is
32 × 127 × 127 ≈ 516,000, comfortably inside an `i32`.)

> [!IMPORTANT]
> **Pause and predict**
>
> This version does the same number of multiplies as Part I's float kernel, but with integers and no
> conversions. How much faster do you think it is?

Here's the measurement (SmolLM2-360M, 22 threads; `IE_KERNELS` picks the kernel set):

| Kernels | Decode tok/s | Prefill tok/s |
|---|---|---|
| `float` (Part I) | 25.2 | 22.8 |
| `scalar` (integer, plain Rust) | 22.5 | 23.7 |

**No faster.** It's within the noise, maybe even slower. Integers alone don't help: LLVM didn't turn
this loop into the instructions we're after, because the tricks needed are too specialized for the
auto-vectorizer to find. Time to write them ourselves.

## Step 3: SIMD intrinsics

**SIMD** (Single Instruction, Multiple Data) instructions operate on whole registers of lanes at
once. Rust exposes each x86 instruction as a function in `std::arch::x86_64`, called an
**intrinsic**: `_mm256_add_epi32` is "add eight 32-bit integers", `_mm256_loadu_si256` is "load 32
bytes from an unaligned address", and so on. The naming scheme is ugly but regular:
`_mm256` (256-bit) + operation + element type (`epi8` = packed signed 8-bit, `ps` = packed single floats).

### The instruction we want, and its catch

AVX2 has `vpmaddubsw` (`_mm256_maddubs_epi16`): multiply 32 pairs of bytes and add adjacent pairs
into 16 sixteen-bit results. That's 32 multiplies and 16 adds in one instruction. The catch is in the
name: it multiplies **u**nsigned bytes by **s**igned bytes. Our weights and activations are *both*
signed.

> [!IMPORTANT]
> **Pause and predict**
>
> You have two signed bytes `a` and `b`, and a machine that only multiplies unsigned × signed. How
> can you still compute `a × b`?

Move the sign. `a × b = |a| × (b × sign(a))`. `|a|` is non-negative, so it fits in an unsigned byte,
and `b × sign(a)` is still signed. AVX2 even has an instruction for "multiply by the sign of":
`_mm256_sign_epi8(b, a)` negates `b` where `a` is negative and zeroes it where `a` is zero. This is
the **sign trick**, and it's the heart of every int8 kernel in llama.cpp:

```rust,ignore
{{#include ../../../engine/src/simd.rs:helpers}}
```

After `maddubs`, a second instruction `madd_epi16` (multiply by 1 and add adjacent pairs) widens the
16-bit results to eight 32-bit sums.

> [!WARNING]
> **Common mistake: forgetting saturation**
>
> `maddubs` *saturates*: if a pair's sum exceeds 32,767, it clamps instead of wrapping. With `|a| ≤
> 128` and `|b| ≤ 127`, the worst pair is 2 × 128 × 127 = 32,512. That's safe, but only just. If you
> ever feed it full-range *unsigned* values (0-255), results will silently clip. Always do this
> arithmetic when you choose an instruction.

### AVX-VNNI: the same thing in one instruction

Newer CPUs, including the Core Ultra in the author's laptop, have **AVX-VNNI** ("Vector Neural Network
Instructions"). `vpdpbusd` (`_mm256_dpbusd_avx_epi32`) multiplies u8 × i8, sums each group of four,
and adds to a 32-bit accumulator, all in one instruction, with no 16-bit intermediate to saturate.
The macro above picks `dpbusd` for the VNNI build and `maddubs` + `madd` for plain AVX2.

### The Q8_0 kernel

```rust,ignore
{{#include ../../../engine/src/simd.rs:simd_q8_0}}
```

Per block: two 32-byte loads, the sign trick, one integer dot, convert 8 integers to floats, and one
FMA that scales and accumulates into a vector we only reduce to a scalar (`hsum`) at the very end.

Notice the f16 scale conversion uses `_mm_cvtph_ps`, the F16C hardware instruction, instead of our
hand-written bit-twiddling from Part I. Same answer, one instruction.

## `#[target_feature]`: compiling for features the CPU might not have

```rust,ignore
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe fn dot_q8_0_vnni(row: &[u8], x: QRef) -> f32 { ... }
```

`#[target_feature]` tells the compiler it may use those instructions *inside this function*. The
function is `unsafe` because running it on a CPU without AVX-VNNI is an illegal-instruction crash:
the caller must promise the feature exists. We keep that promise in exactly one place:

```rust,ignore
{{#include ../../../engine/src/ops.rs:kernels}}
```

`is_x86_feature_detected!` asks the CPU (via the `CPUID` instruction) at runtime, once, and the
chosen function pointers are cached in a `OnceLock`. The `checked!` macro wraps each `unsafe`
kernel in a safe `fn`. That's sound *only because* it's only ever installed after the check. This
pattern of "an unsafe core, a safe wrapper, and one place where the invariant is checked" is how
good Rust code contains `unsafe`.

> [!WARNING]
> **Common mistake: closures don't inherit target features**
>
> The first version of the Q6_K kernel computed its bit masks inside a small closure. It worked, but
> closures in Rust do **not** inherit their parent function's `#[target_feature]`, so in a portable
> build the intrinsics inside it compile to slow out-of-line function calls. It only ran fast here
> because our `.cargo/config.toml` sets `target-cpu=native`, which enables everything globally. The
> fixed version uses plain `let` statements. The same trap applies to helper functions without
> `#[inline(always)]`.

## Testing SIMD code

Every SIMD kernel has a scalar twin in `quant.rs`, and the test `simd_kernels_match_scalar` runs
both on pseudo-random rows and compares the results. When a SIMD kernel is wrong, it's usually
*plausibly* wrong (off by a lane, a sign, or a nibble order), and the model still produces fluent
text. Never trust "the output looks fine" for kernels.

## Results

| Kernels | Decode tok/s | Prefill tok/s | % of roofline (decode) |
|---|---|---|---|
| `float` (Part I) | 25.2 | 22.8 | 11% |
| `scalar` int8 | 22.5 | 23.7 | 10% |
| `avx2` | 42.3 | 42.0 | 23% |
| `vnni` | 41.4 | 44.8 | 20% |

(SmolLM2-360M, 22 threads, measured with three other compile jobs running, so read these as ±15%.)

**1.7× faster.** AVX2 and VNNI are within noise of each other. VNNI saves an instruction per block,
but the block loop isn't the bottleneck any more.

> [!IMPORTANT]
> **Pause and predict**
>
> We made the arithmetic ~4× cheaper and got 1.7×. And we're at only ~20% of the memory roofline. So
> what's limiting us now?

Not memory, not arithmetic. Spoiler: it's the **threads**, specifically the cost of starting and
finishing ~230 parallel loops per token on a CPU with three different kinds of cores. That's the
next chapter, and it's the most surprising result in Part II.

> [!NOTE]
> **What could be different**
>
> - **`std::simd` (portable SIMD)**: write vector code once for x86, ARM NEON and WebAssembly. It's
>   still nightly-only, and it can't express `maddubs` or `dpbusd`.
> - **AVX-512 / AMX**: server CPUs have 512-bit registers and even matrix tiles (AMX). Meteor Lake
>   laptops have neither.
> - **ARM**: Apple Silicon and Graviton have `sdot` (int8 dot products) and `smmla` (int8 matrix
>   multiply), the same idea on a different ISA.
> - **Use a library**: llama.cpp's ggml kernels are the state of the art for CPU inference. Ours are
>   simpler versions of the same ideas.

## Exercises

1. Run `engine bench` with `IE_KERNELS=float`, `scalar`, `avx2` and `vnni` on your machine (in
   PowerShell: `$env:IE_KERNELS="avx2"`). Interleave the runs and report medians.
2. Look at the assembly of `dot_q8_0_vnni` (`cargo install cargo-show-asm`, then
   `cargo asm --release engine::simd::dot_q8_0_vnni`). Find `vpdpbusd`. How many instructions are in
   the loop body?
3. The Q8_0 loop has a single accumulator chain through `_mm256_fmadd_ps`. Unroll it to process two
   blocks per iteration with two accumulators. Does it help? Why or why not, given the last question?
4. Prove the saturation bound for the Q4_K kernel: its unsigned values are nibbles (0-15). What's
   the largest pair sum `maddubs` can see?

<details>
<summary><b>Solution hints</b></summary>

1. Expect float ≈ scalar < avx2 ≈ vnni. If VNNI is clearly faster on your machine, your bottleneck is
   closer to the instructions than the author's.
2. Roughly a dozen instructions per 32 weights: two loads, two `vpsignb`, `vpdpbusd`, the f16
   conversion and scale multiply, `vcvtdq2ps`, and `vfmadd`. Compare that with ~7 per *8* weights
   in the float kernel.
3. Probably within noise: the FMA chain only matters when the loop is limited by instruction latency,
   and we're limited by threading overhead (next chapter). That's a good example of an
   optimization that's correct in principle but doesn't help yet.
4. 2 × 15 × 127 = 3,810, nowhere near 32,767. That's why Q4 kernels don't need the sign trick on the
   weight side: nibbles are already unsigned.

</details>

**Next:** [Threads on a Hybrid CPU](threads.md).
