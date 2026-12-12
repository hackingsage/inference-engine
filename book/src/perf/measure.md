# Measure First: Profiling and the Roofline

> **Source:** `engine/src/bench.rs` · **You'll learn:** how to benchmark honestly on a noisy laptop,
> the roofline model, arithmetic intensity, and how to tell whether code is limited by memory,
> by compute, or by something else entirely.

Part I gave us a correct engine. It runs SmolLM2-360M at roughly 25 tokens per second. Is that good?

You can't answer that question yet, and neither could I when I first wrote the engine. "25 tok/s"
means nothing until you know what the hardware *could* do. This chapter is about finding that
number before touching a single line of optimization code. Skipping this step is the most common
way engineers waste weeks speeding up the wrong thing.

## The two questions

Every performance investigation starts with two questions:

1. **What is the fastest this could possibly be?** (the *bound*)
2. **Where does the time actually go?** (the *profile*)

The gap between the answer to (1) and your current speed tells you how much is left to gain. The
answer to (2) tells you where to look.

## Question 1: what's the bound?

Recall the back-of-envelope from [The Math Kernels](../engine/kernels.md): to generate one token, we
read every weight once and do about 2 floating-point operations per weight. For SmolLM2-360M in
Q8_0, that's:

- **384 MB** of weights read per token (`engine bench` prints this exactly),
- about **0.7 GFLOP** of arithmetic per token.

Your CPU has two separate limits: how fast it can *compute*, and how fast it can *move bytes from
RAM*. Whichever runs out first is the ceiling. Let's measure the memory one.

### Measuring memory bandwidth

```rust,ignore
{{#include ../../../engine/src/bench.rs:membw}}
```

Three details make this measurement honest:

- **1 GiB buffer**: far bigger than every CPU cache (this laptop has 24 MB of L3), so every pass
  really streams from DRAM.
- **Touch every page first**: the first write to fresh memory triggers page faults (remember mmap?).
  We don't want to time the OS handing us pages.
- **`black_box`**: the sum is never used, and an optimizing compiler would happily delete the whole
  loop. `std::hint::black_box` tells it "pretend someone looks at this value".

> [!TIP]
> **Try it**
>
> ```powershell
> .\engine\target\release\engine bench --model models\smollm2-360m-instruct-q8_0.gguf
> ```

On the author's laptop:

```text
memory bandwidth (read, all threads): 86.1 GB/s
weights read per token:              384 MB
roofline for decode:                 224.1 tok/s  (bandwidth / bytes per token)

prefill: 201 tokens in 7043 ms = 28.5 tok/s (35.0 ms/token)
decode:  64 tokens at 28.5 tok/s = 10.9 GB/s effective (13% of roofline)
```

> [!IMPORTANT]
> **Pause and predict**
>
> 86 GB/s divided by 384 MB per token gives a ceiling of about **224 tokens per second**. We're doing
> 28. Before reading on: what fraction of the RAM's bandwidth is the engine using? And what does
> that tell you about whether we're "memory-bound"?

We use **13%** of it. So the textbook claim "decode is memory-bound" is *not true of our code*,
even though it's true of the *problem*. Something else is slowing us down long before memory
does. That's the most valuable thing a measurement can tell you: your mental model is wrong.

## The roofline model

The idea we just used has a name and a picture. Define **arithmetic intensity** as FLOPs performed per
byte moved from memory. Then:

```text
achievable FLOP/s = min( peak compute,  bandwidth × arithmetic intensity )
```

```text
 GFLOP/s (log)
      │                          compute roof
  800 ┤                    ┌──────────────────────────
      │                  ╱ │
      │                ╱   │ ridge point ≈ 9 FLOP/byte
      │              ╱     │
  172 ┤ ·  ·  ·  · ●       │      (800 GFLOP/s ÷ 86 GB/s)
      │          ╱ │
      │        ╱   │  ● = single-token decode, ~2 FLOP/byte:
      │      ╱     │      ceiling = 2 × 86 GB/s = 172 GFLOP/s
      │    ╱  memory roof (slope = 86 GB/s)
      └────┴───────┴───────┴────────────────────────── FLOP per byte (log)
          0.5      2       9
```

(Illustrative: 800 GFLOP/s assumes ~16 cores × 50 GFLOP/s. Both axes are logarithmic, which is why
the memory roof is a straight line.)

The sloped part is the **memory roof** (bandwidth × intensity); the flat part is the **compute
roof**. Single-token decode sits far to the left, at about 2 FLOP/byte, on the slope. So its
ceiling is set by bandwidth: 2 × 86 = 172 GFLOP/s at most, which is the "224 tok/s" above.

The point where the roofs meet is the intensity you need before compute becomes the limit.
Remember that for later: **batched prefill** works by moving us to the right on this chart.

> [!NOTE]
> **What could be different**
>
> The roofline is a model, not the truth. Real chips have several roofs: L1, L2 and L3 bandwidth,
> SIMD versus scalar compute, and the reduced bandwidth one core can pull on its own (we'll measure
> that one in [Threads on a Hybrid CPU](threads.md)). Intel VTune and the "Empirical Roofline
> Toolkit" draw all of them for your machine.

## Benchmarking on a laptop: noise is real

Here is the same command run three times in a row:

```text
decode:  64 tokens at 28.2 tok/s   (13% of roofline)
decode:  64 tokens at 24.2 tok/s   (11% of roofline)
decode:  64 tokens at 21.4 tok/s   (10% of roofline)
```

Same code, same input, a **30%** spread, and slower each time. The laptop is heating up and the CPU
lowers its clock to protect itself (**thermal throttling**). On top of that, Windows Update, a
browser tab or a background compile can steal cores at any moment.

> [!WARNING]
> **Common mistake: comparing two single runs**
>
> If version A ran once at 28 tok/s and version B once at 24, you have learned nothing: the noise is
> bigger than the difference. Rules that work:
>
> - Run each version several times, **interleaved** (A, B, A, B), so drift hits both equally.
> - Report the **median**, not the best or the mean.
> - Plug in the charger and use the same power mode for every run.
> - Be suspicious of any speedup smaller than your measured noise.
>
> All the numbers in Part II were taken this way, and each chapter says so when the noise is large.

## Question 2: where does the time go?

The roofline says we're *not* memory-bound. So what is the CPU doing? There are two ways to find
out, and you should know both.

**Sampling profilers** (samply, Intel VTune, `perf` on Linux) interrupt the program thousands of
times a second and record which function is running. You get a flame graph of where time goes,
with zero code changes. Our `Cargo.toml` keeps debug line tables in release builds
(`debug = "line-tables-only"`) exactly so profilers can show function names.

> [!TIP]
> **Try it**
>
> ```powershell
> cargo install samply
> samply record .\engine\target\release\engine generate --model models\smollm2-360m-instruct-q8_0.gguf --max-tokens 100 --prompt "Once upon a time"
> ```
>
> It opens the Firefox Profiler in your browser. Look at the "inverted call tree": the function at the
> top is where the CPU spends its time.

**Manual instrumentation** means putting timers around the code you suspect and accumulating the
totals. It's crude, but it answers precise questions like "what fraction of wall time is inside
matmul?" A sampling profiler struggles with that in a multithreaded program, where 22 threads each
show their own picture. We'll use instrumentation in the threads chapter.

For our engine, the timers in the threads chapter show that matmul takes **82-94% of wall
time** (depending on thread count). So we look inside the matmul's inner loop: the `Q8_0` arm of
`dot_row`. Per weight it loads a byte, sign-extends it, converts it to f32, multiplies and adds,
handling 8 weights per instruction at best. Meanwhile the CPU has instructions that do 32 int8
multiply-adds in *one*. That's the next chapter.

## Exercises

1. Run `engine bench` five times in a row and compute the median and the spread (max − min) / median.
   What's your machine's noise level?
2. Change the bandwidth test's buffer from 1 GiB to 8 MiB. Why does the "bandwidth" jump? What are
   you measuring now?
3. Change `par_chunks(1 << 16)` to a plain sequential `.iter().sum()`. How much bandwidth can *one*
   core pull? Divide that into 384 MB: that's the single-thread roofline.
4. Using the numbers from `engine bench` on your machine, compute how many FLOP/byte decoding would
   need before compute became the limit, assuming ~50 GFLOP/s per core and your core count.

<details>
<summary><b>Solution hints</b></summary>

1. Expect 5-30% on a laptop and less than 3% on a quiet desktop. Any optimization claim must beat that.
2. 8 MiB fits in L3 cache, so you're measuring cache bandwidth (often 2-5× DRAM).
3. One core typically reaches 8-15 GB/s. On the author's machine it's about 9 GB/s, so the
   single-thread ceiling is ~24 tok/s, which is suspiciously close to what the *whole* Part I engine
   achieved with 22 threads.
4. Peak ≈ cores × 50 GFLOP/s (say 16 × 50 = 800). Then 800 / 86 ≈ 9 FLOP/byte: about 5× the
   intensity of single-token decode. Batching 5+ tokens per weight read gets you there.

</details>

**Next:** make the inner loop do more work per instruction: [SIMD and Integer Dot Products](simd.md).
