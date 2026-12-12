# K-Quants and a Bigger Model

> **Source:** `engine/src/quant.rs`, `engine/src/simd.rs` · **You'll learn:** super-blocks and
> two-level quantization, bit-packing, the "min" trick and how precomputed sums pay for it,
> mixed-precision files, and differential testing against a reference implementation.

Everything so far ran SmolLM2-360M. It's a fine model for learning, but in Part IV's agent it
couldn't reliably finish a two-step task. SmolLM2-1.7B is much better at following instructions,
but the official GGUF is only published as **Q4_K_M**, a format our engine couldn't read. This
chapter adds it, and with it, the format most people actually download from Hugging Face.

## Why Q4_0 isn't good enough

Recall Q4_0: 32 weights, one f16 scale, 4-bit values centred on 8. That's 4.5 bits per weight, and two
things are wasted:

- **The scale costs 0.5 bits per weight** (16 bits / 32 weights).
- **The range is symmetric** around zero. If a block's weights run from −0.1 to +0.5, half the 16 levels
  cover values that never appear.

**K-quants** (introduced to llama.cpp in 2023) fix both with a second level of quantization.

## Q4_K: quantizing the scales too

```text
Q4_K super-block: 256 weights in 144 bytes = 4.5 bits per weight
┌─────────┬──────────┬──────────────────────────┬─────────────────────────────┐
│ d: f16  │ dmin: f16│ scales: 12 bytes          │ qs: 128 bytes               │
│         │          │ 8 × (6-bit scale, 6-bit min)│ 256 × 4-bit values          │
└─────────┴──────────┴──────────────────────────┴─────────────────────────────┘
sub-block j (32 weights):  weight = d × scale_j × q  −  dmin × min_j
```

Each 32-weight sub-block gets its own scale *and* its own minimum (an offset, so ranges like −0.1 to
+0.5 are covered tightly). But those 16 numbers are stored as **6-bit integers**, which are themselves
scaled by the two f16 super-block values `d` and `dmin`. Quantizing the quantization parameters is the
whole idea.

### Bit-packing

Sixteen 6-bit numbers = 96 bits = 12 bytes, with no byte boundaries to help. Here's how they're
unpacked:

```rust,ignore
{{#include ../../../engine/src/quant.rs:q4_k_scales}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> For j < 4, scale j is simply the low 6 bits of byte j. Where do the *top two bits* of bytes 0-7 go?

They're recycled. Bytes 0-3 hold scales 0-3 in their low 6 bits; bytes 4-7 hold mins 0-3. That leaves
2 spare bits in each of those 8 bytes, and they become the **high 2 bits** of scales and mins 4-7,
whose low 4 bits live in bytes 8-11. Every bit is used. This is the kind of code that's impossible to
get right from a description, which is why we test it against the reference (below).

## The dot product, and why we stored sums

For one sub-block with activations `x_i ≈ d_x × xq_i`:

```text
Σ weight_i × x_i = Σ (d·sc·q_i − dmin·m) × d_x·xq_i
                 = d_x × ( d·sc × Σ q_i·xq_i   −   dmin·m × Σ xq_i )
                                 ^^^^^^^^^^^               ^^^^^^^
                           integer dot product     sum of the activation block
```

The min term needs the **sum of the quantized activations** in the block. That's why `QVec` stores
`sum[b]`, computed once during quantization and reused by every row of the matrix. Without it, we'd
add up 32 activations again for every one of the thousands of rows.

```rust,ignore
{{#include ../../../engine/src/quant.rs:dot_q4_k}}
```

The 4-bit values are **unsigned** (0-15), so the SIMD version doesn't even need the sign trick: they go
straight into `maddubs`/`dpbusd` as the unsigned operand. And one 32-byte load holds two sub-blocks
(low nibbles and high nibbles):

```rust,ignore
{{#include ../../../engine/src/simd.rs:simd_q4_k}}
```

## Q6_K: six bits, split in two

Q4_K_M ("medium") isn't pure Q4_K. llama.cpp's quantizer gives some tensors more bits, the ones
where errors hurt most. Here's what's in our file:

```text
$ engine info --model models/smollm2-1.7b-instruct-q4_k_m.gguf
   144 tensors  Q4_K
    25 tensors  Q6_K   (token_embd, 12 × attn_v, 12 × ffn_down)
    49 tensors  F32    (norm weights)
```

The embedding table (which is also the output layer, since this model ties them), the value
projections, and half the FFN down-projections get 6-bit **Q6_K**:

```text
Q6_K super-block: 256 weights in 210 bytes = 6.56 bits per weight
ql: 128 bytes (low 4 bits) │ qh: 64 bytes (high 2 bits) │ scales: 16 × i8 │ d: f16
weight = d × scale[i/16] × (q − 32)
```

Six bits don't divide a byte, so each value is split: 4 low bits in `ql`, 2 high bits in `qh` (four
values share each `qh` byte). The SIMD kernel reassembles 32 values at a time with shifts, masks and
an OR:

```rust,ignore
{{#include ../../../engine/src/simd.rs:simd_q6_k}}
```

Scales cover 16 weights here, so one 32-wide vector spans two of them. After the dot product, the 8
i32 lanes hold partial sums over groups of 4 weights: lanes 0-3 belong to the first 16 weights, lanes
4-7 to the next 16. One `mullo` against a vector of `[s₀,s₀,s₀,s₀,s₁,s₁,s₁,s₁]` applies both scales at once.

> [!WARNING]
> **Common mistake: a scalar kernel in a batched loop**
>
> We first shipped Q6_K with only the scalar kernel, which unpacks a whole super-block per call. Batched
> prefill calls the kernel once per (row, token), up to 64 times per row, so the unpacking was repeated
> 64×. Prefill on the 1.7B model reached only **41 tok/s**. With the SIMD kernel: **72 tok/s**. A
> kernel that's "only used for a few tensors" can still dominate once everything else is fast.

## Testing against the reference: bit-exact or bust

The specification for these formats is, in practice, llama.cpp's C source. A wrong bit-shift gives a
model that *mostly* works. So we test against llama.cpp's own Python implementation (the `gguf`
package), tensor type by tensor type:

> [!TIP]
> **Try it**
>
> ```powershell
> pip install gguf numpy
> python engine/tests/check_quants.py models/smollm2-1.7b-instruct-q4_k_m.gguf
> ```

```text
ok   Q6_K  token_embd.weight            row      0  max|diff| = 0.00e+00
ok   Q6_K  token_embd.weight            row  24576  max|diff| = 0.00e+00
ok   Q6_K  token_embd.weight            row  49151  max|diff| = 0.00e+00
ok   Q4_K  blk.0.ffn_gate.weight        row      0  max|diff| = 0.00e+00
ok   Q4_K  blk.0.ffn_gate.weight        row   4096  max|diff| = 0.00e+00
ok   Q4_K  blk.0.ffn_gate.weight        row   8191  max|diff| = 0.00e+00

2 tensor types checked, 0 failures
```

**Bit-identical.** The script uses the new `engine tensor` command, which prints any row of any
weight. It's useful on its own whenever you want to *see* what a model's numbers look like.

## The payoff

The 1.7B model on our engine (16 threads):

```text
weights read per token:              1053 MB
roofline for decode:                 70.2 tok/s
prefill: 201 tokens in 2777 ms = 72.4 tok/s (13.8 ms/token)
decode:  64 tokens at 34.1 tok/s = 36.0 GB/s effective (49% of roofline)
```

34 tokens per second for a 1.7-billion-parameter model on a laptop CPU, at about half the
theoretical memory limit. And it's *useful*: here's the agent from Part IV, unchanged, on the
bigger model:

```text
=== What is 17.5% of 2480?
[1] calculator({"expression": "0.175 * 2480"}) -> '434.0'
[2] answer
17.5% of 2480 is 434.

=== What is (1234 * 5678) - 999?
[1] calculator({"expression": "(1234 * 5678) - 999"}) -> '7005653'
[2] answer
7005653
```

Both correct, both by using the tool. (The 360M model got the first one *partly* right and garbled its
answer.) It still fails a third task, listing files, by insisting on the absolute path `/workspace`,
which the sandbox correctly refuses. Part IV picks that up.

> [!NOTE]
> **What could be different**
>
> - **Q5_K, Q3_K, Q2_K**: the same family at other bit widths. They're the same exercise with different
>   packing.
> - **I-quants (IQ2_XXS, IQ4_NL…)**: values come from small *codebooks* (lattices) instead of uniform
>   levels, which gets usable models at 2-3 bits per weight.
> - **GPTQ / AWQ**: choose the rounding using calibration data, to minimize the *output* error rather
>   than per-weight error. The storage can look similar; the quantization step is smarter.
> - **Dequantize-at-load**: convert Q4_K to Q8_0 once at startup. That's simpler (one kernel), but it
>   uses 1.8× the memory and bandwidth.

## Exercises

1. Compute the bits per weight for Q4_K and Q6_K from their byte layouts. Then compute the average
   bits per weight of the whole Q4_K_M file from its size and parameter count.
2. Write `dot_q5_k` (look up the layout in llama.cpp's `ggml-common.h`), and test it with a Q5_K_M file
   and `check_quants.py`.
3. Our Q4_K kernel calls `q4_k_scale_min` for every sub-block of every row *for every token* during
   prefill. Write a batched version that unpacks a super-block's scales once and loops over the tokens
   inside. Measure the prefill change.
4. Why do you think `attn_v` and `ffn_down` were the tensors chosen for extra bits? (Think about where
   errors end up in the residual stream.)

<details>
<summary><b>Solution hints</b></summary>

1. Q4_K: 144 × 8 / 256 = 4.5 bits. Q6_K: 210 × 8 / 256 = 6.5625 bits. The file is 1,056 MB for ~1.71B
   parameters, about 4.9 bits per weight on average, pulled up by the Q6_K embedding table.
2. Q5_K is Q4_K plus a `qh` array holding one extra high bit per weight.
3. Pass all n tokens to one kernel call; keep per-sub-block `(d·sc, dmin·m)` in registers while you loop
   over tokens. This is the "batch-aware kernels" idea from the prefill chapter.
4. Both write directly into the residual stream: `ffn_down` is the FFN's output projection, and `attn_v`
   feeds attention's output. Errors there aren't filtered by any later nonlinearity in that block,
   and they accumulate across layers.

</details>

**Part II complete.** From ~25 to ~76 tokens per second on the small model, prefill 4× faster, and a
1.7B model running at half the memory roofline. Every step was measured, and every kernel was tested
against a reference.
