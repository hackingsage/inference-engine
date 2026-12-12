# The Math Kernels

> **Source:** `engine/src/ops.rs` · **You'll learn:** how floats are laid out in bits, what
> quantization really is, why a dot product needs eight accumulators, parallel loops with rayon,
> and the numerical tricks that keep a softmax from exploding.

Here's a claim that should change how you think about AI: **about 99% of the time spent running
a language model goes into one function**: multiplying a matrix by a vector. Everything else
(normalization, softmax, the activation function) is a rounding error. This chapter builds that
function and its small helpers. It's the most important file in the engine, and Parts II and V are
both about making it faster.

## Numbers in a file

Our model has 362 million weights, and the file is 386 MB. That's about **1.07 bytes per weight**.
A normal `f32` takes 4 bytes. So how are the weights stored?

### Floats, in bits

An `f32` is 32 bits: 1 sign bit, 8 exponent bits, 23 mantissa bits. The value is
`(-1)^sign × 1.mantissa × 2^(exponent − 127)`.

```text
f32:  s eeeeeeee mmmmmmmmmmmmmmmmmmmmmmm
f16:  s eeeee    mmmmmmmmmm                  (bias 15, max 65504)
bf16: s eeeeeeee mmmmmmm                     (the top half of an f32)
```

**f16** ("half") keeps 10 mantissa bits but only 5 exponent bits, so its range is tiny (the largest
value is 65,504). **bf16** ("brain float") keeps f32's full 8-bit exponent and throws away mantissa
precision instead. ML researchers found range matters more than precision, which is why bf16 took
over training.

Converting bf16 to f32 is a single shift, `(h as u32) << 16`. Converting f16 to f32 means re-biasing
the exponent and handling the special cases. Here's the whole thing, written out so you can see
every case:

```rust,ignore
{{#include ../../../engine/src/ops.rs:f16}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> What's going on in the subnormal branch (`exp == 0`, `mant != 0`), and why is there a loop?

When the exponent field is 0, the number has no implicit leading 1 (it's *subnormal*: tiny values
near zero). f32 has a much wider exponent range, so these values become *normal* f32 numbers. To get
there, we shift the mantissa left until a 1 reaches the implicit-bit position, decreasing the
exponent once per shift. The test `f16_known_values` checks the edge cases (1.0, −2.0, 65504, the
smallest subnormal 2⁻²⁴, −0, ∞, NaN). Writing tests for exactly these boundaries is a habit worth
building.

### Quantization: Q8_0

Even f16 is 2 bytes. To reach ~1 byte per weight, we store **8-bit integers plus a scale**:

```text
Q8_0 block (34 bytes, covers 32 weights):
┌────────┬─────┬─────┬─────┬─ ─ ─┬─────┐
│ d: f16 │ q0  │ q1  │ q2  │ ... │ q31 │      weight_i = d × q_i     (q_i is an i8, -128..127)
└────────┴─────┴─────┴─────┴─ ─ ─┴─────┘
```

34 bytes for 32 weights = **8.5 bits per weight**, which matches our file size.

> [!IMPORTANT]
> **Pause and predict**
>
> Why one scale per **32** weights? Why not one scale for a whole matrix, which would get us to
> exactly 8 bits?

Because of **outliers**. If one weight in a matrix is 50.0 and the rest are around 0.01, a single
scale must stretch to cover 50, so `d = 50/127 ≈ 0.39`. Every small weight then rounds to 0 and
disappears. With a scale per block of 32, an outlier only ruins precision in its own block. Neural
network weights have plenty of outliers, so block-wise quantization is the standard approach.

**Q4_0** pushes further: 4-bit values (0-15, stored as `nibble − 8`), two per byte, 18 bytes per 32
weights = 4.5 bits per weight. The model gets a bit worse, but it's half the size.

## The dot product, and why it has 8 accumulators

Everything rests on this:

```rust,ignore
{{#include ../../../engine/src/ops.rs:dot}}
```

Why not simply `a.iter().zip(b).map(|(x, y)| x * y).sum()`? Let's look at what the CPU sees.

```text
acc = acc + a[0]*b[0]     <- must finish before...
acc = acc + a[1]*b[1]     <- ...this can start, which must finish before...
acc = acc + a[2]*b[2]     <- ...this one
```

Each addition depends on the previous one. A floating-point add takes about 4 cycles of
**latency**, so we're limited to one add every 4 cycles, even though the CPU could start a new add
*every cycle* (and on 8 floats at once with AVX2).

> [!IMPORTANT]
> **Pause and predict**
>
> The compiler is smart. Why doesn't it just reorder the sum into 8 parallel chunks by itself?

Because **floating-point addition is not associative**: `(a + b) + c` can give a different result
from `a + (b + c)` due to rounding. The compiler isn't allowed to change your program's results, so
it must add in exactly the order you wrote. (C compilers do it with `-ffast-math`, which gives
permission to cheat. Rust has no global fast-math.)

So we reorder it ourselves. With 8 independent accumulators, `acc[k] += a[8i+k] * b[8i+k]`, the
eight chains don't depend on each other, and LLVM turns the inner loop into a single 256-bit AVX2
**fused multiply-add** (`vfmadd231ps`) handling all 8 at once. We changed the rounding slightly,
but *we* chose to, which is the point.

(Look closely and you'll see this is still *one* chain, of 256-bit vectors this time. It's 8× better
than the naive loop, but not the CPU's peak. We'll come back to that in Part II.)

> [!TIP]
> **Try it**
>
> Change `dot` to the naive `.sum()` version and rerun `engine generate`. The attention part of the
> model uses `dot`, so you'll see the speed drop. Then look at the assembly with
> `cargo install cargo-show-asm` and `cargo asm --release engine::ops::dot`, and look for `ymm`
> registers (256-bit AVX).

## Dot product with a quantized row

Now the version that reads weights straight from their storage format:

```rust,ignore
{{#include ../../../engine/src/ops.rs:dot_row}}
```

Focus on the `Q8_0` arm. For each block, we read the scale `d` once, sum `q_i × x_i` across the
block, then multiply the *sum* by `d`. That's one multiply per block instead of 32: we've **factored
the scale out of the inner loop**.

Notice what we *don't* do: we never expand the weights to f32 and store them. That would take 4×
the memory and, more importantly, 4× the memory *traffic*. As you're about to see, traffic is what
limits us.

## Matrix-vector multiply

A weight matrix is a view into the mmap'd file:

```rust,ignore
{{#include ../../../engine/src/ops.rs:weight}}
```

and multiplying it by a vector is one dot product per row:

```rust,ignore
{{#include ../../../engine/src/ops.rs:matmul}}
```

(The `match kernels()...` part chooses between this chapter's float `dot_row` and the faster
integer kernels from Part II. Here, focus on the `None` arm: one `dot_row` per output row.)

`par_iter_mut()` comes from **rayon**. It splits the output rows across a pool of worker threads
using *work stealing*: idle threads take work from busy ones, so the load balances itself. Each
thread writes only its own `out[i]`, so there's no data race, and the borrow checker *proves* that:
`par_iter_mut` hands each closure an exclusive `&mut` to one element.

> [!WARNING]
> **Common mistake: tasks that are too small**
>
> Without `.with_min_len(16)`, rayon may create a task for each single row, and scheduling a task
> costs more than one 960-element dot product. Parallelism has overhead, and the work per task has
> to be big enough to pay for it.

### Is this fast? A back-of-envelope check

For one token, our model multiplies ~362M weights, each read once from memory and used once.

- Data read: ~386 MB per token.
- Arithmetic: 2 operations (a multiply and an add) per weight ≈ 0.7 GFLOP per token.
- So we do about **2 FLOPs per byte**. That ratio is called **arithmetic intensity**.

A modern CPU core can do ~50+ GFLOP/s, and your RAM delivers maybe 60-100 GB/s for all cores
combined. At 2 FLOPs/byte, memory runs out long before compute does. So in theory, *token generation
is memory-bandwidth bound*, and the best possible speed is roughly `bandwidth / model size`. Hold on
to that idea; in Part II we'll measure whether our code actually reaches it. (Spoiler: at first it
doesn't, and finding out why is a great lesson.)

## The small helpers

### RMSNorm

```rust,ignore
{{#include ../../../engine/src/ops.rs:rmsnorm}}
```

As vectors pass through 32 layers, their magnitudes drift. RMSNorm rescales each vector so its
root-mean-square is 1, then multiplies by learned per-feature weights `w`. The `eps` (1e-5)
prevents division by zero for an all-zero vector. It's simpler than the LayerNorm in the original
Transformer (no mean subtraction, no bias), works just as well, and is cheaper.

### Softmax

Softmax turns arbitrary scores into probabilities: `p_i = exp(x_i) / Σ exp(x_j)`.

```rust,ignore
{{#include ../../../engine/src/ops.rs:softmax}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> Mathematically, subtracting the max changes nothing (it cancels in the division). So why do it?

`exp(89)` overflows `f32` to infinity, and `∞/∞ = NaN`. Model scores can easily reach the
hundreds. Subtracting the max makes the largest exponent `exp(0) = 1` and all others ≤ 1, so
nothing can overflow. The test `softmax_sums_to_one_and_survives_large_inputs` feeds it scores
around 1000. Remove the `- max` and watch it fail.

### SiLU

`silu(x) = x · sigmoid(x) = x / (1 + e^(−x))`: a smooth version of ReLU that lets a small negative
signal through. You'll see it used in the feed-forward network in the next chapter.

> [!NOTE]
> **What could be different**
>
> - **A tensor library** (`ndarray`, `candle`, `burn`): shapes, broadcasting and many ops for free.
>   We use plain slices because an inference engine for one architecture needs very few ops, and a
>   slice hides nothing.
> - **Dequantize the whole model at load time**: simpler kernels, but 4× the memory and 4× the
>   bandwidth per token, so it's much slower *and* bigger.
> - **Hand-written SIMD intrinsics**: that's Part II. We start with code the compiler can vectorize
>   on its own, measure it, and only then go lower-level.
> - **BLAS (OpenBLAS, MKL)**: excellent for f32 matrices, but it knows nothing about Q8_0 blocks.

## Exercises

1. Compute by hand the f16 bit pattern of `0.5` and of `-3.0`, then check with a unit test.
2. Write `quantize_q8_0(x: &[f32]) -> Vec<u8>`: per block, `d = max|x| / 127`, `q = round(x / d)`.
   Then measure the round-trip error. What's the worst-case error per weight, in terms of `d`?
3. Benchmark `dot` with 1, 8, 16, 32 and 64 accumulators on vectors of length 4096. Where does the speed
   stop improving, and why there? (Hint: count how many FMA units your CPU has, and their latency.)
4. Remove `with_min_len(16)` and measure tokens per second. Then try 4 and 64.

<details>
<summary><b>Solution hints</b></summary>

1. 0.5 = 1.0 × 2⁻¹ → exponent field = −1 + 15 = 14 = `01110`, mantissa 0 → `0 01110 0000000000` =
   `0x3800`. −3.0 = −1.5 × 2¹ → sign 1, exponent 16 = `10000`, mantissa .5 = `1000000000` → `0xC200`.
2. Rounding error is at most `d/2` per weight. Also handle `max|x| = 0` (set d = 0 and all q = 0, or
   you'll divide by zero).
3. 8 scalar accumulators fill exactly **one** AVX2 register, which is still *one* dependency chain. With
   2 FMA units and ~4 cycles of latency, you need about 2 × 4 = 8 independent *vector* chains (64
   floats) to keep both units busy, so speed keeps improving up to 32-64 accumulators, as long as the
   data sits in L1 cache. Past that, loads become the limit. (This is why Part II's kernels use
   several vector accumulators.)
4. Too-small tasks increase scheduling overhead; too-large ones (64) leave threads idle at the end of
   each matmul. Measure, don't guess.

</details>

**Next:** we have the toolbox. Now let's assemble a transformer:
[The Transformer, One Token at a Time](transformer.md).
