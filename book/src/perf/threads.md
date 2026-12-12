# Threads on a Hybrid CPU

> **Source:** `engine/src/ops.rs` (`matmul_fused`), `engine/src/model.rs` · **You'll learn:**
> fork-join parallelism and what it costs, P-cores vs E-cores, why more threads can be slower,
> single-core bandwidth, how to measure where wall time goes, and fusing parallel regions.

After the SIMD chapter we were at ~42 tokens per second, about 20% of the memory roofline. The
kernels are no longer the obvious problem. This chapter is about the thing *around* the kernels:
how we split the work across cores.

## Experiment 1: the thread sweep

Here's decode speed for every thread count from 4 to 22 (SmolLM2-360M, VNNI kernels):

| Threads | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|
| tok/s | 51.2 | 47.4 | 46.9 | 44.9 | 45.5 | 55.3 | 51.4 | 44.2 | 45.4 | 37.1 |

> [!IMPORTANT]
> **Pause and predict**
>
> Five times more threads, *no* speedup, and the default (22, every logical CPU) is the slowest of all.
> If we were limited by memory bandwidth, what shape would this curve have? And if we were limited by
> compute?

If memory-bound: rising with threads until the bandwidth saturates, then flat at the roofline (≈ 220
tok/s, far above this). If compute-bound: rising roughly linearly with cores. **It's neither.** A flat
curve far below both roofs means the time is going somewhere that adding cores doesn't help.

## Meet your CPU

The author's Core Ultra 9 185H isn't 22 identical cores. It's three kinds:

| Kind | Count | Threads | What they're for |
|---|---|---|---|
| P-cores (performance) | 6 | 12 (hyper-threading) | big, fast, out-of-order |
| E-cores (efficiency) | 8 | 8 | smaller, slower, share an L2 cache in groups of 4 |
| LP E-cores (low power) | 2 | 2 | on a separate tile, far from the main L3, very slow |

Windows decides which thread runs where. rayon knows none of this: it treats all 22 threads as equals.

## Experiment 2: where does the wall time go?

A sampling profiler struggles to answer "how much of the *wall-clock* time is inside matmul?" when
22 threads are involved. So we answer it directly: wrap `matmul` in a timer, add the elapsed
nanoseconds to a global atomic counter, and compare with the total time.

```rust,ignore
let t = std::time::Instant::now();
// ... the parallel matmul ...
PROF_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
PROF_N.fetch_add(1, Ordering::Relaxed);
```

(This was a throwaway experiment, so it's not in the repository. Add it yourself in exercise 1.)

| Threads | Avg time per matmul | Matmul share of wall time | Decode tok/s |
|---|---|---|---|
| 1 | 190.7 µs | 94% | 22.1 |
| 4 | 69.0 µs | 88% | 56.1 |
| 16 | 52.7 µs | 84% | 71.0 |
| 22 | 58.3 µs | 82% | 61.7 |

Read this table slowly. Three discoveries are hiding in it.

**Discovery 1: one thread is already at its roofline.** With `--threads 1`, the bandwidth test
measures what *one core* can pull from RAM: about 9.5 GB/s, which gives a single-thread ceiling of
24.6 tok/s. We achieve 22.1, or **90%**. The SIMD kernels are now good enough that a single core is
genuinely memory-bound. A single core simply can't keep enough memory requests in flight to use
the whole memory system; you need many cores *just to generate enough loads*.

**Discovery 2: the matmuls are too short.** An average matmul reads ~1.6 MB of weights. At 86 GB/s,
that's about **19 µs** of work. With 16 threads it takes 53 µs. Roughly 30 µs per matmul is
*overhead*, and it happens ~230 times per token.

**Discovery 3: 22 threads is worse than 16.** Adding the two LP E-cores and the hyper-thread
siblings makes each matmul *slower*.

## Why parallel loops cost something

`out.par_iter_mut().for_each(...)` is a **fork-join**: split the work, hand pieces to worker threads,
wait until *every* piece is done, then continue. Each fork-join pays for:

1. **Waking threads.** Idle rayon workers spin briefly, then go to sleep in the OS. Waking a sleeping
   thread on Windows can take tens of microseconds.
2. **Splitting and stealing.** Work-stealing is cheap, but not free, per task.
3. **Waiting for the slowest worker.** The loop isn't done until the last chunk is. If one chunk lands on
   an LP E-core, everyone waits for it. That's discovery 3.

When the work inside the loop is 19 µs, overheads of 10-30 µs dominate. The general lesson:

> **Parallelism has a fixed cost per region. Make regions big enough to pay for it.**

## The fix: fewer, bigger regions

Look at a transformer layer's matmuls. Q, K and V all read the *same* input `xb`. So do gate and up.
There's no reason to run them as separate parallel loops with a full join in between. One loop over
all of their rows does the same work with one fork-join instead of three:

```rust,ignore
{{#include ../../../engine/src/ops.rs:matmul_fused}}
```

Each "job" is an output slice plus its weight matrix. `flat_map` turns the list of jobs into one
parallel stream of rows, so rayon balances Q's 960 rows, K's 320 and V's 320 as a single pool of work.
The forward pass calls it like this:

```rust,ignore
matmul_fused(
    &mut [
        (&mut s.q, &layer.wq),
        (&mut s.key_cache[cache_off..cache_off + kv_dim], &layer.wk),
        (&mut s.value_cache[cache_off..cache_off + kv_dim], &layer.wv),
    ],
    &s.xb,
    &s.xq,
);
```

> [!IMPORTANT]
> **Pause and predict**
>
> Three mutable borrows into one array, from inside one struct `s`, all used in parallel. Why does
> the borrow checker accept this?

Because they're borrows of *different fields* (`s.q`, `s.key_cache`, `s.value_cache`), and Rust
tracks borrows per field. Inside `matmul_fused`, rayon hands out each output element exactly once.
If you tried to put `&mut s.q` in the list twice, it wouldn't compile: the data race is ruled out
before the program ever runs.

That takes each layer from 7 parallel matmul regions down to 4. Measured at 16 threads: **71 → 76
tok/s**. That's a real gain, but smaller than the overhead estimate suggested, because the attention
loop and the remaining matmuls still pay the fork-join cost.

## Choosing the thread count

On this machine, 14-16 threads is consistently the sweet spot, and the default of 22 is
consistently worse. But that's specific to *this* CPU: on a desktop with only P-cores, all threads
might win. The engine therefore keeps rayon's default and exposes `--threads N`, and you should
sweep it on your own machine.

> [!NOTE]
> **What could be different**
>
> - **A persistent spin-wait thread pool** (llama.cpp's approach): workers never sleep during a
>   forward pass. They spin on an atomic counter, and every op ends with a spin barrier. That cuts the
>   per-region overhead to around a microsecond, at the cost of burning CPU while waiting.
> - **Core-aware scheduling**: detect core types (CPUID leaf 0x1A, or Windows'
>   `GetLogicalProcessorInformationEx`), pin threads to P- and E-cores, and give E-cores smaller
>   chunks.
> - **Fuse more aggressively**: one parallel region per *layer*, with each thread running every op on
>   its own slice of rows plus barriers. That's essentially what GPUs do with a single kernel launch
>   per layer.

## Exercises

1. Add the `PROF_NS` timer yourself and reproduce the table above on your machine. Which thread count
   minimizes "time per matmul"?
2. Run with `--threads 6` and then `--threads 12`. On a 6-P-core machine, 12 threads means
   hyper-threading. Does it help a bandwidth-bound loop? Why or why not?
3. Why can't `wo` be fused with Q/K/V into one region? (Hint: look at what it reads.)
4. Implement a minimal spin barrier with `AtomicUsize` and compare it with rayon's join on an empty
   parallel loop of 16 tasks, repeated 10,000 times.

<details>
<summary><b>Solution hints</b></summary>

1. On the author's machine the minimum was at 16 threads (52.7 µs).
2. Hyper-threads share a core's load units and L1/L2. For a loop that's limited by memory requests
   per core, a second thread can help a little by hiding latency, but it often makes no difference.
3. `wo` reads the *attention output*, which depends on Q, K and V having finished. Fusion only works
   for independent matmuls with the same input.
4. Expect rayon's empty fork-join to cost several µs and a spin barrier well under 1 µs, *if* all
   threads are already awake and spinning. That "if" is the whole trade-off.

</details>

**Next:** we've squeezed decode. Prefill has a much bigger trick available:
[Batched Prefill: From Mat-Vec to Mat-Mat](prefill.md).
