# Kernel Engineering: Chasing the Roofline

> **Source:** `engine/src/threadpool.rs`, `engine/src/ops.rs` (`prof`, `matmul_fused_pool`),
> `engine/src/simd.rs` (tiles, `quantize_avx2`), `engine/src/bench.rs` (`--profile`, `--ab`) ·
> **You'll learn:** how to A/B on a noisy laptop, a per-op time breakdown, building a spin-wait
> thread pool (and how a naive one fails), hybrid-CPU topology from Windows, register blocking,
> and why most of the ideas you're sure about turn out not to matter.

Part II left decode at about half of the memory roofline, and the batch sweep in
[Continuous Batching](../serving/continuous-batching.md) showed a step for 16 sequences costing
almost 16 times a step for one. Two different problems:

- **Decode (one token)** should be limited by memory bandwidth. It isn't yet: something other than
  reading weights is eating half the time.
- **Batched decode** reads each weight once for all n tokens, so it's limited by *instructions per
  token*. Fewer instructions per (weight, token) pair means a faster step.

This chapter attacks both, and keeps score honestly.

## Rule zero: A/B in the same run

On this laptop, the same command run twice a minute apart can differ by 2x. The CPU throttles when
it heats up, and in this project other programs (a gateway, an eval, a compiler) are often running
too. I learned this the hard way during this chapter: one baseline run measured 83.7 GB/s of
bandwidth, a later one 31.5 GB/s, because another process was hammering memory.

So every comparison in this chapter is **interleaved within one run**: variant A for a few steps,
then B, then A again, five rounds, and we report the **median**. Noise then hits both sides
equally. `engine bench --ab <what>` does exactly that:

```rust,ignore
{{#include ../../../engine/src/bench.rs:ab}}
```

> [!WARNING]
> **Common mistake: comparing two runs**
>
> "Before: 33 tok/s. After: 45 tok/s." If those come from two separate runs on a laptop, you have
> measured two thermal states, not two programs. If you can't toggle the change at runtime, run the
> two *binaries* alternately in a loop and take medians, which is what the final table below does.

## Step 1: where does the time go?

Before touching anything: a per-op breakdown. A tiny opt-in timer adds each op's wall time to a
global counter; whatever isn't timed is "other".

```rust,ignore
{{#include ../../../engine/src/ops.rs:prof}}
```

The matmuls start a timer on their first line (`let _t = prof::time(prof::MATMUL);`), the timer stops
when `_t` is dropped at the end of the function, and `QVec::quantize` and the attention loop do the
same. When profiling is off, the cost is one relaxed atomic load per op.

> [!TIP]
> **Try it**
>
> ```powershell
> .\target\release\engine bench --model ..\models\smollm2-360m-instruct-q8_0.gguf --profile 1
> ```

Here it is on SmolLM2-360M, with the spin pool from Step 2 already in (more on that in a moment):

```text
  forward():     9.5 ms/step  ->   105.3 tok/s
      matmul 78.5%  attention  6.4%  quantize  8.4%  other  6.7%
  batch 16:     78.3 ms/step  ->   204.4 tok/s total
      matmul 52.2%  attention  9.6%  quantize 21.3%  other 16.9%
```

> [!IMPORTANT]
> **Pause and predict**
>
> `quantize` turns activations into int8 once per matmul input. It touches a few thousand floats per
> layer, against millions of weight bytes for the matmuls. Why could it possibly take **21%** of a
> batch-16 step?

Two reasons. It's **single-threaded** (it runs on the calling thread, between parallel regions,
while 13 other cores wait), and it's **scalar** (one float at a time, with a branchy rounding). Its
cost grows with the batch, so at 16 tokens it's a fifth of the step. A profile like this is how you
find the work nobody thought about. We'll come back to it in Step 4.

## Step 2: a persistent spin-wait thread pool

[Threads on a Hybrid CPU](../perf/threads.md) measured ~30 µs of overhead per rayon parallel region,
and a decode step has about 120 of them. The "What could be different" box there suggested
llama.cpp's approach: keep the threads alive and **spinning** between regions, so starting one is a
single atomic store.

### Version 1, and how it failed

My first pool was the textbook design: workers spin on an `epoch` counter, grab tasks with
`fetch_add` on a shared index, and the region ends when **every worker** has checked in (a barrier,
`remaining.fetch_sub(1)`). With `--threads 16` it was a triumph. With the default, every logical CPU,
it was a catastrophe (SmolLM2-360M, same-run A/B):

| `--threads` | rayon | spin pool v1 | speedup |
|---|---|---|---|
| 16 | 18.6 ms/token | 9.5 ms/token | **1.96x** |
| 22 | 48.0 ms/token | 406.1 ms/token | **0.12x** |

> [!IMPORTANT]
> **Pause and predict**
>
> 22 threads on a 22-thread CPU. What happens when Windows needs a core for *anything* else (a
> system service, the terminal, another program), and why does a barrier make it so much worse?

With 22 spinning threads on 22 logical CPUs, there is no idle CPU, so every time anything else
wants to run, Windows takes a CPU away from one of our workers for a whole scheduling quantum
(milliseconds). The barrier waits for *every* worker, including the one that's been descheduled. A
region that should take 30 µs now takes a few milliseconds, and there are 120 regions per token.
rayon degrades gracefully here because its idle threads *sleep*; a spinning pool assumes it owns the
machine.

### Version 2: finish when the *tasks* are done

The fix is to stop caring about workers. A region is done when all its **tasks** are done; a worker
that never woke up in time simply doesn't take part. That needs one thing to be safe: a late worker
must never claim a task from a region that has already moved on. So the region's state lives in one
64-bit word, and a claim is a compare-and-swap that checks the region's epoch and the bound together:

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:word}}
```

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:claim}}
```

The caller publishes the job, works on it too, and then waits for `done` to reach `n`:

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:run}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> `f` is a closure borrowed from the caller's stack, and `run` erases its lifetime to hand it to
> other threads. A worker might read `sh.job` *after* the caller has returned and the stack frame is
> gone. Why is that still sound?

Because a worker only **dereferences** the job pointer after a successful claim, and a successful
claim of task i in epoch e means region e isn't finished (task i hasn't reported `done` yet), so the
caller is still waiting inside `run` and the closure is alive. A stale pointer may be *loaded*, but
it's never *used*: the claim fails first, because the epoch in the word has changed.

The workers spin for 2 ms after the last region, then park, so an idle server doesn't burn 14 cores:

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:worker}}
```

Same-run A/B, rayon vs spin pool v2, SmolLM2-360M:

| `--threads` | step | rayon | spin v2 | speedup |
|---|---|---|---|---|
| 22 | forward() | 18.4 ms | 18.5 ms | 1.00x |
| 22 | batch 16 | 99.0 ms | 147.9 ms | 0.67x |
| 16 | forward() | 21.5 ms | 10.2 ms | **2.11x** |
| 16 | batch 16 | 94.8 ms | 91.5 ms | 1.04x |

No more catastrophe at 22 threads, but no win either. At 16, decode is twice as fast. The
batch-16 step barely moves at any thread count: its regions are long (milliseconds), so a 30 µs
overhead was never its problem. That's the shape you'd predict from the overhead model.

### Which cores? Asking Windows

So which threads should we use? `GetLogicalProcessorInformationEx` tells us each core's
`EfficiencyClass` (P-cores rank higher) and which logical CPUs share each cache. The low-power
E-cores on Meteor Lake's SoC tile are the ones that don't share the main L3:

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:topology}}
```

On the author's machine it reports CPUs 0-1 and 10-19 as P-core hyper-thread pairs, 2-9 as E-cores,
and 20-21 as low-power cores, matching the table in the threads chapter. The pool's default is
**one thread per physical P- and E-core**: 14 here, no hyper-thread siblings, no low-power cores.

```rust,ignore
{{#include ../../../engine/src/threadpool.rs:default_threads}}
```

With that default, SmolLM2-1.7B, same-run A/B (rayon keeps its own default of 22):

| step | rayon (22) | spin (14) | speedup |
|---|---|---|---|
| forward() | 83.7 ms | 46.3 ms | 1.81x |
| batch 1 | 92.9 ms | 49.8 ms | 1.87x |
| batch 4 | 214.9 ms | 169.1 ms | 1.27x |
| batch 16 | 607.6 ms | 621.9 ms | 0.98x |

(This run happened while the machine was busy with other work, hence the slow absolute times. The
*ratios* are what same-run A/B buys you.)

### What did NOT help

- **Pinning threads to cores** (`IE_POOL=pinned`, `SetThreadAffinityMask` in the order P, E,
  P-siblings, low-power). At 14 threads, same-run: 9.7 vs 10.2 ms for decode, 1.00x for batch 1,
  0.87x to 1.15x for the batch sizes: noise. Windows already places 14 busy threads sensibly on 14
  physical cores. Pinning did rescue 22 threads (9.7 ms pinned vs 144.5 ms unpinned), but that
  comparison is unfair to the unpinned side: creating the pinned pool pins the *calling* thread too,
  which then fights an unpinned worker for CPU 0. Pinning is still there, off by default.
- **Task size.** 8, 16, 32 and 64 weight rows per task, interleaved processes, 1.7B decode:
  28.6, 27.5, 26.8, 26.7 ms. Within 7% end to end and mostly noise, so it stays at 16.

> [!NOTE]
> **What could be different**
>
> - **One region per layer** (llama.cpp's graph executor does roughly this): each thread runs every op
>   of the layer on its slice, separated by barriers. That removes the caller's serial work between
>   regions (norms, RoPE, quantize), which is what "other" in the profile is.
> - **Per-core-type chunk sizes**: give E-cores smaller tasks so they finish together with P-cores.
>   Dynamic claiming already gets most of that for free.
> - **`catch_unwind` in workers**: today a panicking task hangs the region (there's a `shortcut:`
>   comment saying so). Fine for kernels; not for user code.

> [!WARNING]
> **Common mistake: a benchmark winner that loses in production**
>
> Every measurement above is the engine alone, owning the CPU. After this chapter was written, the
> spin pool went into `engine serve` and the load tester ran 8 clients against it, alternating pools
> run by run:
>
> | Pool | Run 1 | Run 2 | Run 3 | Median |
> |---|---|---|---|---|
> | spin | 69 tok/s | 43 | 175 | 69 |
> | rayon | 92 | 77 | 131 | 92 |
>
> In the server, 14 always-spinning threads share the CPU with the connection threads, the scheduler
> thread and the gateway process. Whoever gets descheduled holds everyone up, so results swing wildly.
> So `engine serve` now defaults to rayon (`IE_POOL=spin` opts back in), and the spin pool stays the
> default for `generate` and `bench`. The general lesson: test an optimization in the environment it
> will run in, not just in the benchmark it was tuned on.

## Step 3: register-blocked microkernels

Now the batched path. Recall the batched Q4_K kernel from [Continuous Batching](../serving/continuous-batching.md):
for each weight row, for each group of 8 tokens, it decodes each 32-weight sub-block once and then,
*per token*, does: load activations, integer dot product, unpack this sub-block's 6-bit scale and
min, two scalar multiplies, broadcast, convert, FMA, and a scalar "min" correction (load the
activation sum, convert, two more multiplies, add). Roughly a dozen instructions per (row, token,
32 weights), and much of it scalar.

Register blocking reorganizes the loop into **tiles**: R weight rows x T tokens, with all R x T
accumulators held in registers:

```text
            token t0    t1    t2    t3
row r0    [ acc00 ] [acc01] [acc02] [acc03]    each activation vector: loaded once, used for R rows
row r1    [ acc10 ] [acc11] [acc12] [acc13]    each decoded weight vector: used for T tokens
```

Three things get cheaper at once:

1. Each activation vector is loaded once per tile and reused for both rows.
2. Each row's scales are unpacked once per super-block and reused for all T tokens.
3. The Q4_K "min" correction is computed for all 8 sub-blocks with **one** vector multiply per
   (row, token, super-block), and subtracted straight into the accumulator: its 8 lanes get summed at
   the end anyway, so it doesn't matter which lane holds what.

What's left per (row, token, 32 weights) is: dot product, convert, multiply, FMA.

```rust,ignore
{{#include ../../../engine/src/simd.rs:blocked_q4_k}}
```

The tile sizes are const generics, so `for r in 0..R` and `for t in 0..T` are fully unrolled and
`acc` never touches memory. A small macro covers the edges with smaller tiles:

```rust,ignore
{{#include ../../../engine/src/simd.rs:tiles}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why 2 x 4, and not 4 x 4 or 1 x 8?

Registers. AVX2 has 16 vector registers. 2 x 4 = 8 accumulators, plus 2 decoded weight vectors, 2
broadcast scales, one activation vector and one activation scale: 14, leaving two for temporaries.
A 4 x 4 tile needs 16 accumulators alone, and the compiler would spill them to the stack, which is
the thing we're trying to avoid. (AVX-512 has 32 registers, which is why its kernels use bigger tiles.)

The Q6_K tile also changes the *scale* trick: instead of `dpbusd` followed by a 32-bit multiply by the
16-bit-group scales (`mullo_epi32`, slow: 10 cycles of latency), it uses `maddubs` into 16-bit pairs and
then `madd_epi16` **with the scales** as the second operand: "multiply by the scale and widen to 32
bits" in one instruction. That's safe because |q| ≤ 32 and |x| ≤ 127, so a pair sum is at most
8128 and the 16-bit intermediate can't saturate.

### Testing a kernel that changed its summation order

The old batched kernels were bit-identical to the per-token ones. These aren't: the min correction
now enters the accumulator at a different point. So the test is two-part:

- every (row, token) matches the per-token kernel within a relative 1e-4;
- every (row, token) is **bit-identical** to the same row and token run through a 1 x 1 tile. A
  token's result must not depend on which tile, or which batch, it landed in. That's what keeps
  `mixed_batch_matches_separate_runs` and `concurrent_greedy_matches_sequential` green: the same
  token gets the same logits whether it's batched with 1 or 15 others.

(An earlier version of this page said "0 or 15". That was wrong. A token *alone* in its batch uses the per-token
kernel, whose last digit can differ. [Mixture of Experts](moe.md) tells how that came to light, and what it does.)

### The results (same-run A/B, `--ab kernels`)

| step | 1.7B (Q4_K/Q6_K) per-row | 1.7B blocked | speedup | 360M (Q8_0) speedup |
|---|---|---|---|---|
| forward() | 27.2 ms | 27.1 ms | 1.00x | 1.01x |
| batch 2 | 49.6 ms | 38.0 ms | **1.31x** | 1.01x |
| batch 4 | 83.2 ms | 61.3 ms | **1.36x** | 1.03x |
| batch 8 | 149.0 ms | 121.5 ms | **1.23x** | 0.97x |
| batch 16 | 299.7 ms | 226.4 ms | **1.32x** | 1.02x |

Two honest surprises:

- **Q8_0 gained nothing.** In hindsight the count says why: Q8_0 has no packed scales and no min, so the
  old batched kernel was already sign, dot, convert, multiply, FMA per token. Blocking saved one load
  per (row, token), and a load from L1 is nearly free. Register blocking pays where there is per-row
  work to amortize, and Q4_K had plenty of it.
- **Tiles made single-token decode slower.** My first version used 2 x 1 tiles for decode too, and
  same-run it measured 0.91x on the 1.7B model. With T = 1 there's nothing to amortize the
  super-block setup over (building the min vector through memory, eight scale unpacks), and the
  per-row kernel was already memory-bound. Tiles are now used only for n ≥ 2, and the forward()
  row in the table is the per-row kernel on both sides.

## Step 4: the "tiny" ops

Back to the profile. `quantize` was 8.4% of a 360M decode step and 21.3% of batch 16.

My first guess: `f32::round` compiles to a C library call per element on our baseline x86-64 target
(no SSE4.1 assumed), so I rewrote the rounding as truncate-and-compare, which LLVM *could* vectorize.
It didn't, and the rewrite was no faster. Guess number two was the right one: write it with AVX2
intrinsics, and make it **bit-identical** to the scalar loop (the same multiply, and an exact
half-away-from-zero rounding built from truncation, since AVX's own rounding instruction only does
halves-to-even):

```rust,ignore
{{#include ../../../engine/src/simd.rs:quantize_avx2}}
```

Same-run microbenchmark (`cargo test --release -- --ignored --nocapture quantize_speed`), one decode
step's activations on the 1.7B model: **scalar 770 µs, AVX2 92-97 µs**. For batches, `QVec::quantize`
also splits big inputs across the pool. SwiGLU (`silu(gate) * up`, one `exp` per hidden element) got
the same treatment as a parallel `ops::swiglu`.

The profile afterwards (one run, so compare the shares, not the milliseconds):

```text
SmolLM2-360M
  forward():   matmul 83.9%  attention  6.9%  quantize  1.4%  other  7.9%
  batch 16:    matmul 66.1%  attention 12.8%  quantize  1.6%  other 19.5%
SmolLM2-1.7B
  forward():   matmul 88.3%  attention  4.2%  quantize  1.0%  other  6.5%
  batch 16:    matmul 75.6%  attention  9.2%  quantize  0.8%  other 14.4%
```

`quantize` went from a fifth of the batch step to under 2%. The new biggest non-matmul item is
"other", and most of it is RoPE: a `sin_cos` per dimension pair per head per layer per token,
recomputed every time even though it depends only on the position. That's your exercise 3.

## The scoreboard

Baseline (the commit before this chapter) against the final engine, both built in release, run
**alternately** as separate processes, five rounds, medians:

| SmolLM2-360M (Q8_0) | baseline | final | speedup |
|---|---|---|---|
| decode, `generate` | 67.6 tok/s | 94.8 tok/s | 1.40x |
| forward() step | 13.9 ms | 9.7 ms | 1.43x |
| batch 1 | 15.7 ms | 9.6 ms | 1.64x |
| batch 4 | 31.9 ms | 18.4 ms | 1.73x |
| batch 16 | 85.3 ms | 48.8 ms | 1.75x |

At ~84 GB/s measured bandwidth the 360M roofline is ~218 tok/s, so a 9.7 ms forward() step is about
**47%** of it, up from 33%. The best individual runs reach 7.4 ms, or 62%.

The same comparison for SmolLM2-1.7B (Q4_K_M) ran while other programs were loading the machine
heavily: the bandwidth test inside those ten runs ranged from 27 to 82 GB/s. Here are the medians
anyway, because hiding a messy measurement is worse than showing it:

| SmolLM2-1.7B (Q4_K_M) | baseline | final | speedup |
|---|---|---|---|
| decode, `generate` | 15.1 tok/s | 18.6 tok/s | 1.23x |
| forward() step | 65.9 ms | 33.4 ms | 1.97x |
| batch 1 | 58.5 ms | 43.1 ms | 1.36x |
| batch 4 | 185.1 ms | 91.9 ms | 2.01x |
| batch 16 | 484.8 ms | 292.4 ms | 1.66x |

Read it as "every row got faster, by somewhere between 1.2x and 2x", not as precise speedups. The
best of the five forward() steps was 48.6 ms before and 22.1 ms after; 22.1 ms is 45 tok/s, about
**57%** of the 1.7B roofline (~80 tok/s at 84 GB/s). The in-process A/B tables above, where both
sides share the noise, are the stronger evidence for each individual change.

> [!CAUTION]
> Notice what *didn't* happen: nothing reached the roofline. Even the best 360M step is ~60% of it.
> The remaining gap is the serial work between parallel regions (RoPE, norms, residuals: "other"),
> attention, and the fact that 14 cores issuing loads still don't saturate this memory system on
> short matmuls. Each is a smaller, harder step than the ones in this chapter.

## What we learned

- **Overhead hides in the gaps between kernels.** The spin pool doubled decode speed on a small
  model without making any kernel faster.
- **A spinning pool must not need every thread.** Design for the scheduler stealing a core from you.
- **Register blocking pays for per-row work, not for loads.** It sped up Q4_K batches by ~1.3x and
  did nothing for Q8_0.
- **Profile the small stuff.** A single-threaded scalar loop over a few thousand floats was a fifth
  of a batch step.
- **Measure in the same run.** On a shared laptop it is the only kind of number worth writing down.

## Exercises

1. Run `engine bench --ab pool --threads N` for N = 8, 14 and 22 on your machine. Where does the
   spin pool stop winning, and why there?
2. Change `TILE_R`/`TILE_T` (and the `match` in `tiles!`) to 1 x 8 and to 4 x 2. Predict, then measure
   with `--ab kernels`. Check the generated assembly for stack spills (`cargo asm` or `objdump`).
3. RoPE recomputes `sin_cos` for every pair of every head on every layer. Precompute a table of
   (cos, sin) per position once per token. How much of "other" disappears?
4. Put the spin pool back to version 1's rule (wait until every worker has checked in) and run with
   22 threads. Reproduce the catastrophe, then explain it in two sentences to someone else.

<details>
<summary><b>Solution hints</b></summary>

1. On the author's machine the spin pool wins clearly up to the number of physical P+E cores (14)
   and stops winning once threads outnumber free cores: then a descheduled worker holding a claimed
   task stalls the region, and spinning threads steal cycles from working ones.
2. 1 x 8 loses the activation reuse and keeps 8 accumulators; 4 x 2 keeps 8 accumulators but
   needs 4 weight vectors and 4 scales live, so expect spills. Measure before believing either.
3. The angles depend on (position, pair) only, not on the head or the layer: compute
   `head_dim / 2` sin/cos pairs once per token and reuse them for all heads and all 24 layers.
4. The barrier waits for the slowest *thread*, and with as many threads as CPUs some thread is
   always waiting for its turn on a CPU. Waiting for *tasks* instead lets the region finish without it.

</details>

**Next:** the same ideas (keep the machine busy, amortize per-block work, measure the gaps) are what
a GPU forces on you from day one: [How a GPU Thinks](../gpu/how-a-gpu-thinks.md).
