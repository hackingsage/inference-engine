# Quantization and CPU performance

## Quantization formats used here

Weights are stored in **blocks of 32** with one f16 scale per block:

| Format | Bytes per 32 weights | Bits/weight | Dequantize |
|---|---|---|---|
| F32 | 128 | 32 | |
| F16 / BF16 | 64 | 16 | bit conversion (`ops.rs`) |
| Q8_0 | 2 + 32 = 34 | 8.5 | `d * q` (q: i8) |
| Q4_0 | 2 + 16 = 18 | 4.5 | `d * (nibble − 8)` |

Why blocks? One scale for a whole 960×960 matrix would be ruined by outliers. A scale per 32 weights
adapts locally. K-quants (Q4_K etc.) go further: super-blocks of 256 with quantized per-sub-block scales.

Why it works: networks tolerate noise in weights; 8-bit is nearly lossless, and 4-bit is mildly lossy.

## Why token generation is (usually) memory-bound

For one token, each weight is read once and used in one multiply-add: ~2 FLOPs per weight.

- SmolLM2-360M Q8_0: ~380 MB read per token.
- Your LPDDR5x RAM: on the order of 60-100 GB/s peak, so the memory bound is ~150-250 tok/s.
- We measure ~16 tok/s, and it scales with threads. So **we are compute-bound, far from the memory
  roof**: our kernel spends its time converting i8 → f32, not waiting on RAM. That's milestone M4.

This is the **roofline model**: performance = min(peak FLOPs, bandwidth × arithmetic intensity).
Identify which roof you're under before optimizing: optimizing compute when memory-bound wastes time.

## Measured baseline (this machine, 128 tokens, greedy)

| Threads | tok/s |
|---|---|
| 4 | 10.1 |
| 6 | 9.5 |
| 8 | 10.9 |
| 12 | 12.5 |
| 16 | 15.5 |
| 22 | 16.4 |

Exercise: explain why 6 is slower than 4 (hint: what kind of cores do threads 5-6 land on, and what
does an even split across fast and slow cores do to the slowest chunk?).

## Optimizations in the reference

- `target-cpu=native` (`.cargo/config.toml`): enables AVX2/FMA codegen.
- 8 independent accumulators in dot products, so LLVM can vectorize a float reduction.
- Scale factored out of the inner block loop.
- `with_min_len(16)` on the parallel row loop: amortizes task overhead.
- mmap: zero-copy weights, instant load.

## Next optimizations (in order of expected payoff)

1. Quantize the activation to Q8 once per matmul, then integer dot products (AVX-VNNI `vpdpbusd`).
2. Batched prefill (GEMM with cache blocking).
3. Thread pinning / an uneven work split for P vs E cores.
4. f16 or int8 KV cache.
5. Fusing ops (e.g. rmsnorm into the following matmul's input quantization).

## Profiling on Windows

- `samply record ./target/release/engine generate ...`: a sampling profiler that opens the Firefox
  Profiler UI. `debug = "line-tables-only"` in Cargo.toml makes symbols available.
- Intel VTune: microarchitecture analysis (memory-bound vs core-bound %) on your Intel CPU. It's the
  best tool for M4.
