//! The math kernels. Almost all inference time is spent in `matmul`, so this file is where
//! performance work happens (and where a Vulkan backend will plug in later: see the book, Part V).
//!
//! A "weight row" is stored in its on-disk format (F16, Q8_0, ...) and dequantized on the fly
//! inside the dot product. We never expand the whole model to f32: that would need 4x the memory
//! and, worse, 4x the memory *bandwidth*, which is the real bottleneck of token generation.

use rayon::prelude::*;

use crate::gguf::DType;
use std::sync::OnceLock;

use crate::quant::{self, QK_K, QRef, QVec, le16};
use crate::threadpool::{self, SharedMut};
#[cfg(target_arch = "x86_64")]
use crate::simd;

/// IEEE 754 half -> single precision, by hand so you can see the bit layout:
/// f16 = 1 sign | 5 exponent (bias 15) | 10 mantissa;  f32 = 1 | 8 (bias 127) | 23.
#[inline]
// ANCHOR: f16
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign, // +-0
        0 => {
            // Subnormal: value = mant * 2^-24. Shift until the implicit leading 1 appears.
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mant << 13), // inf / NaN
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}
// ANCHOR_END: f16

/// bfloat16 is just the top 16 bits of an f32, so conversion is a shift.
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}


/// Sum with 8 independent accumulators. A single `acc += a*b` chain forces the CPU to wait for each
/// add (floating-point addition isn't associative, so the compiler can't reorder it). Eight lanes
/// let LLVM emit one 256-bit AVX2 FMA per step.
#[inline]
// ANCHOR: dot
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let chunks = a.len() / 8 * 8;
    for (ca, cb) in a[..chunks].chunks_exact(8).zip(b[..chunks].chunks_exact(8)) {
        for k in 0..8 {
            acc[k] += ca[k] * cb[k];
        }
    }
    let tail: f32 = a[chunks..].iter().zip(&b[chunks..]).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}
// ANCHOR_END: dot

/// Dot product of one stored weight row with an f32 activation vector.
// ANCHOR: dot_row
pub fn dot_row(dtype: DType, row: &[u8], x: &[f32]) -> f32 {
    match dtype {
        // Only for reading files: model.rs converts Q5_0 to Q8_0 when it loads a weight.
        DType::Q5_0 => {
            let mut full = vec![0f32; x.len()];
            dequant_row(dtype, row, &mut full);
            dot(&full, x)
        }
        DType::F32 => {
            let mut acc = [0f32; 8];
            for (i, (b, xv)) in row.chunks_exact(4).zip(x).enumerate() {
                acc[i % 8] += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xv;
            }
            acc.iter().sum()
        }
        DType::F16 | DType::BF16 => {
            let cvt = if dtype == DType::F16 { f16_to_f32 } else { bf16_to_f32 };
            let mut acc = [0f32; 8];
            for (i, (b, xv)) in row.chunks_exact(2).zip(x).enumerate() {
                acc[i % 8] += cvt(le16(b)) * xv;
            }
            acc.iter().sum()
        }
        DType::Q8_0 => {
            // Per block: d * sum(q_i * x_i). The scale is factored out of the inner loop.
            let mut acc = [0f32; 8];
            for (blk, xs) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(le16(blk));
                let qs = &blk[2..34];
                let mut s = [0f32; 8];
                for j in 0..32 {
                    s[j % 8] += (qs[j] as i8) as f32 * xs[j];
                }
                for k in 0..8 {
                    acc[k] += d * s[k];
                }
            }
            acc.iter().sum()
        }
        DType::Q4_0 => {
            // Byte j holds weight j in its low nibble and weight j+16 in its high nibble, offset by 8.
            let mut acc = 0f32;
            for (blk, xs) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(le16(blk));
                let qs = &blk[2..18];
                let mut s = [0f32; 8];
                for j in 0..16 {
                    let lo = (qs[j] & 0x0f) as i32 - 8;
                    let hi = (qs[j] >> 4) as i32 - 8;
                    s[j % 8] += lo as f32 * xs[j] + hi as f32 * xs[j + 16];
                }
                acc += d * s.iter().sum::<f32>();
            }
            acc
        }
        DType::Q4_K | DType::Q6_K => {
            // Float path for K-quants: dequantize one super-block at a time, then dot.
            let bytes = dtype.bytes_for(QK_K).unwrap();
            let mut buf = [0f32; QK_K];
            row.chunks_exact(bytes)
                .zip(x.chunks_exact(QK_K))
                .map(|(blk, xs)| {
                    dequant_row(dtype, blk, &mut buf);
                    dot(&buf, xs)
                })
                .sum()
        }
    }
}
// ANCHOR_END: dot_row

/// Expand one stored row to f32 (used for embedding lookup and small norm vectors).
pub fn dequant_row(dtype: DType, row: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q5_0 => {
            for (o, b) in out.chunks_exact_mut(32).zip(row.chunks_exact(22)) {
                let d = f16_to_f32(le16(b));
                o.iter_mut().zip(quant::q5_0_ints(b)).for_each(|(o, q)| *o = d * q as f32);
            }
        }
        DType::F32 => {
            for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        DType::F16 => out.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = f16_to_f32(le16(b))),
        DType::BF16 => out.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = bf16_to_f32(le16(b))),
        DType::Q8_0 => {
            for (blk, os) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(le16(blk));
                for j in 0..32 {
                    os[j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        DType::Q4_0 => {
            for (blk, os) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(le16(blk));
                for j in 0..16 {
                    os[j] = d * ((blk[2 + j] & 0x0f) as i32 - 8) as f32;
                    os[j + 16] = d * ((blk[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        DType::Q4_K => row.chunks_exact(144).zip(out.chunks_exact_mut(QK_K)).for_each(|(b, o)| quant::dequant_q4_k(b, o)),
        DType::Q6_K => row.chunks_exact(210).zip(out.chunks_exact_mut(QK_K)).for_each(|(b, o)| quant::dequant_q6_k(b, o)),
    }
}

/// A 2-D weight matrix in storage format: `rows` rows of `cols` elements, borrowed from the mmap.
#[derive(Clone, Copy)]
// ANCHOR: weight
pub struct Weight<'a> {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: &'a [u8],
}
// ANCHOR_END: weight

impl<'a> Weight<'a> {
    pub fn row(&self, i: usize) -> &'a [u8] {
        &self.data[i * self.row_bytes..(i + 1) * self.row_bytes]
    }
}

// ANCHOR: kernels
/// A quantized dot product: one weight row (storage format) . int8 activations.
pub type QDot = fn(&[u8], QRef) -> f32;

/// The kernel set, chosen once at startup from what the CPU supports.
/// Override with IE_KERNELS=float|scalar|avx2|vnni to compare versions (the book does).
pub struct Kernels {
    pub name: &'static str,
    /// [Q8_0, Q4_0, Q4_K, Q6_K]; None = the float path (ops::dot_row), version 1 of the engine.
    quant: Option<[QDot; 4]>,
    /// Batched variants (one row x n tokens) for [Q8_0, Q4_K, Q6_K]; matmul_batch uses them if present.
    batch: Option<[QDotN; 3]>,
    /// Register-blocked tiles (several rows x several tokens) for [Q8_0, Q4_K, Q6_K]: the spin-pool
    /// matmuls use them when `blocked()` is on (Kernel Engineering chapter).
    tiled: Option<[QDotTile; 3]>,
}

/// `nrows` consecutive weight rows x n tokens -> `out` (nrows x n, row-major).
pub type QDotTile = fn(&[u8], usize, &QVec, usize, &mut [f32]);

/// One weight row against n tokens: `out[t]` = row . (token t's activations, at element t * cols).
pub type QDotN = fn(&[u8], &QVec, usize, &mut [f32]);

impl Kernels {
    fn for_dtype(&self, dtype: DType) -> Option<QDot> {
        let q = self.quant?;
        match dtype {
            DType::Q8_0 => Some(q[0]),
            DType::Q4_0 => Some(q[1]),
            DType::Q4_K => Some(q[2]),
            DType::Q6_K => Some(q[3]),
            DType::Q5_0 | DType::F32 | DType::F16 | DType::BF16 => None,
        }
    }

    fn tiled_for_dtype(&self, dtype: DType) -> Option<QDotTile> {
        let b = self.tiled?;
        match dtype {
            DType::Q8_0 => Some(b[0]),
            DType::Q4_K => Some(b[1]),
            DType::Q6_K => Some(b[2]),
            _ => None,
        }
    }

    fn batch_for_dtype(&self, dtype: DType) -> Option<QDotN> {
        let b = self.batch?;
        match dtype {
            DType::Q8_0 => Some(b[0]),
            DType::Q4_K => Some(b[1]),
            DType::Q6_K => Some(b[2]),
            _ => None,
        }
    }
}

/// Wrap an `unsafe` SIMD kernel as a safe fn pointer. Sound only because `kernels()` installs it
/// after checking that the CPU has the required features.
#[cfg(target_arch = "x86_64")]
macro_rules! checked {
    ($f:path) => {{
        fn wrapper(row: &[u8], x: QRef) -> f32 {
            unsafe { $f(row, x) }
        }
        wrapper as QDot
    }};
    (tile $f:path) => {{
        fn wrapper(rows: &[u8], nrows: usize, x: &QVec, n: usize, out: &mut [f32]) {
            unsafe { $f(rows, nrows, x, n, out) }
        }
        wrapper as QDotTile
    }};
    (batch $f:path) => {{
        fn wrapper(row: &[u8], x: &QVec, cols: usize, out: &mut [f32]) {
            unsafe { $f(row, x, cols, out) }
        }
        wrapper as QDotN
    }};
}

pub fn kernels() -> &'static Kernels {
    static K: OnceLock<Kernels> = OnceLock::new();
    K.get_or_init(|| {
        let scalar: [QDot; 4] = [quant::dot_q8_0, quant::dot_q4_0, quant::dot_q4_k, quant::dot_q6_k];
        let forced = std::env::var("IE_KERNELS").unwrap_or_default();
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
            let vnni = avx2 && is_x86_feature_detected!("avxvnni");
            match forced.as_str() {
                "float" => return Kernels { name: "float", quant: None, batch: None, tiled: None },
                "scalar" => return Kernels { name: "scalar", quant: Some(scalar), batch: None, tiled: None },
                "avx2" if avx2 => {
                    return Kernels {
                        name: "avx2",
                        quant: Some([checked!(simd::dot_q8_0_avx2), checked!(simd::dot_q4_0_avx2), checked!(simd::dot_q4_k_avx2), checked!(simd::dot_q6_k_avx2)]),
                        batch: Some([checked!(batch simd::dot_q8_0_avx2_n), checked!(batch simd::dot_q4_k_avx2_n), checked!(batch simd::dot_q6_k_avx2_n)]),
                        tiled: Some([checked!(tile simd::q8_0_avx2_b), checked!(tile simd::q4_k_avx2_b), checked!(tile simd::q6_k_avx2_b)]),
                    };
                }
                "" | "vnni" if vnni => {
                    return Kernels {
                        name: "avx-vnni",
                        quant: Some([checked!(simd::dot_q8_0_vnni), checked!(simd::dot_q4_0_vnni), checked!(simd::dot_q4_k_vnni), checked!(simd::dot_q6_k_vnni)]),
                        batch: Some([checked!(batch simd::dot_q8_0_vnni_n), checked!(batch simd::dot_q4_k_vnni_n), checked!(batch simd::dot_q6_k_vnni_n)]),
                        tiled: Some([checked!(tile simd::q8_0_vnni_b), checked!(tile simd::q4_k_vnni_b), checked!(tile simd::q6_k_vnni_b)]),
                    };
                }
                "" if avx2 => {
                    return Kernels {
                        name: "avx2",
                        quant: Some([checked!(simd::dot_q8_0_avx2), checked!(simd::dot_q4_0_avx2), checked!(simd::dot_q4_k_avx2), checked!(simd::dot_q6_k_avx2)]),
                        batch: Some([checked!(batch simd::dot_q8_0_avx2_n), checked!(batch simd::dot_q4_k_avx2_n), checked!(batch simd::dot_q6_k_avx2_n)]),
                        tiled: Some([checked!(tile simd::q8_0_avx2_b), checked!(tile simd::q4_k_avx2_b), checked!(tile simd::q6_k_avx2_b)]),
                    };
                }
                "" => {}
                other => eprintln!("IE_KERNELS={other} unavailable on this CPU; using scalar"),
            }
        }
        if forced == "float" {
            return Kernels { name: "float", quant: None, batch: None, tiled: None };
        }
        Kernels { name: "scalar", quant: Some(scalar), batch: None, tiled: None }
    })
}
// ANCHOR_END: kernels


// ANCHOR: prof
/// Opt-in wall-clock breakdown by op (`engine bench --profile 1`). Each timed region adds its
/// elapsed time to a global counter; everything untimed is "other" (norms, RoPE, residuals, glue).
/// Timing the *caller's* wall time, not per-thread CPU time, is what answers "where does a token go?".
pub mod prof {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    pub const MATMUL: usize = 0;
    pub const ATTENTION: usize = 1;
    pub const QUANTIZE: usize = 2;
    pub const NAMES: [&str; 3] = ["matmul", "attention", "quantize"];
    pub static ON: AtomicBool = AtomicBool::new(false);
    static NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    /// Starts a timer for one op; it stops when dropped. Costs one atomic load when profiling is off.
    pub fn time(op: usize) -> Timer {
        Timer(op, ON.load(Relaxed).then(Instant::now))
    }
    pub struct Timer(usize, Option<Instant>);
    impl Drop for Timer {
        fn drop(&mut self) {
            if let Some(t) = self.1 {
                NS[self.0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
        }
    }
    /// Read and reset the counters (nanoseconds per op).
    pub fn take() -> [u64; 3] {
        std::array::from_fn(|i| NS[i].swap(0, Relaxed))
    }
}
// ANCHOR_END: prof

// ANCHOR: matmul
/// out = W @ x. One output per weight row; rows are split across CPU threads by rayon.
/// `xq` must hold `x` quantized (QVec::quantize); quantized weights use it, float weights use `x`.
/// For a single token this is a matrix-*vector* product: every weight byte is read once and used
/// for 2 FLOPs, so speed is bounded by memory bandwidth, not compute. (Batching fixes that.)
pub fn matmul(out: &mut [f32], w: &Weight, x: &[f32], xq: &QVec) {
    assert_eq!(x.len(), w.cols, "matmul: input length != weight cols");
    assert_eq!(out.len(), w.rows, "matmul: output length != weight rows");
    if threadpool::spinning() {
        return matmul_fused_pool(&mut [(out, w)], x, xq); // the spin pool (Kernel Engineering chapter)
    }
    let _t = prof::time(prof::MATMUL);
    let rows = out.par_iter_mut().with_min_len(16).enumerate(); // don't spawn a task per row
    match kernels().for_dtype(w.dtype) {
        Some(dot_q) => {
            let xr = xq.slice(0, w.cols);
            rows.for_each(|(i, o)| *o = dot_q(w.row(i), xr));
        }
        None => rows.for_each(|(i, o)| *o = dot_row(w.dtype, w.row(i), x)),
    }
}
// ANCHOR_END: matmul

// ANCHOR: matmul_fused
/// Several matmuls that share one input (Q/K/V, or gate/up), run as ONE parallel region.
/// Each parallel region costs a fork-join: waking threads and waiting for the slowest one. At
/// decode time a region's real work is only ~20 us, so that overhead is a big share. Fusing 7
/// regions per layer into 4 removes it where it's cheapest to remove.
pub fn matmul_fused(jobs: &mut [(&mut [f32], &Weight)], x: &[f32], xq: &QVec) {
    let k = kernels();
    for (out, w) in jobs.iter() {
        assert_eq!(x.len(), w.cols, "matmul: input length != weight cols");
        assert_eq!(out.len(), w.rows, "matmul: output length != weight rows");
    }
    if threadpool::spinning() {
        return matmul_fused_pool(jobs, x, xq);
    }
    let _t = prof::time(prof::MATMUL);
    let xr = xq.slice(0, x.len());
    jobs.par_iter_mut()
        .flat_map(|(out, w)| {
            let w: &Weight = w;
            let dot_q = k.for_dtype(w.dtype);
            out.par_iter_mut().with_min_len(16).enumerate().map(move |(i, o)| (w, dot_q, i, o))
        })
        .for_each(|(w, dot_q, i, o)| {
            *o = match dot_q {
                Some(f) => f(w.row(i), xr),
                None => dot_row(w.dtype, w.row(i), x),
            }
        });
}
// ANCHOR_END: matmul_fused

// ANCHOR: matmul_batch
/// OUT = X @ W^T for a batch of n token vectors (X is n x cols, OUT is n x rows, token-major).
/// The loop order is the whole point: for each weight row (loaded from RAM once, then sitting in
/// L1 cache) we compute its dot product with *all n tokens*. One weight byte now feeds 2n FLOPs
/// instead of 2, which turns prefill from memory-bound into compute-bound.
pub fn matmul_batch(out: &mut [f32], w: &Weight, x: &[f32], xq: &QVec, n: usize) {
    matmul_batch_fused(&mut [(out, w)], x, xq, n);
}

/// Several batched matmuls sharing one input (Q/K/V, gate/up) in ONE parallel region, like
/// `matmul_fused` does for single tokens: every fork-join costs ~30 us, so fewer is faster.
pub fn matmul_batch_fused(jobs: &mut [(&mut [f32], &Weight)], x: &[f32], xq: &QVec, n: usize) {
    let k = kernels();
    for (out, w) in jobs.iter() {
        assert_eq!(x.len(), n * w.cols, "matmul_batch: input is not n x cols");
        assert_eq!(out.len(), n * w.rows, "matmul_batch: output is not n x rows");
    }
    if threadpool::spinning() {
        return matmul_batch_fused_pool(jobs, x, xq, n);
    }
    let _t = prof::time(prof::MATMUL);
    // Compute into row-major (rows x n) buffers so each task owns one contiguous output chunk...
    let ws: Vec<&Weight> = jobs.iter().map(|(_, w)| *w).collect();
    let mut ts: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; w.rows * n]).collect();
    ts.par_iter_mut()
        .zip(ws.par_iter())
        .flat_map(|(t, &w)| {
            let (dot_q, dot_n) = (k.for_dtype(w.dtype), if n > 1 { k.batch_for_dtype(w.dtype) } else { None });
            // At least ~16 dot products per task: with n = 1 a task per row costs more than its work.
            t.par_chunks_mut(n).with_min_len((16 / n).max(1)).enumerate().map(move |(i, outs)| (w, dot_q, dot_n, i, outs))
        })
        .for_each(|(w, dot_q, dot_n, i, outs)| {
            let row = w.row(i);
            if let Some(f) = dot_n {
                return f(row, xq, w.cols, outs); // decode each weight block once for up to 8 tokens
            }
            for (tok, o) in outs.iter_mut().enumerate() {
                *o = match dot_q {
                    Some(f) => f(row, xq.slice(tok * w.cols, w.cols)),
                    None => dot_row(w.dtype, row, &x[tok * w.cols..(tok + 1) * w.cols]),
                };
            }
        });
    // ...then transpose to token-major. Sequential: it's a small copy, not worth a fork-join.
    for ((out, w), t) in jobs.iter_mut().zip(&ts) {
        for tok in 0..n {
            for (i, o) in out[tok * w.rows..(tok + 1) * w.rows].iter_mut().enumerate() {
                *o = t[i * n + tok];
            }
        }
    }
}
// ANCHOR_END: matmul_batch


/// Use the register-blocked batch kernels (several weight rows per call)? On by default;
/// IE_BLOCKED=0 or `bench --ab kernels` turns them off.
static BLOCKED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn blocked() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match BLOCKED.load(Relaxed) {
        0 => {
            let on = std::env::var("IE_BLOCKED").as_deref() != Ok("0");
            set_blocked(on);
            on
        }
        b => b == 2,
    }
}

pub fn set_blocked(on: bool) {
    BLOCKED.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

// ANCHOR: matmul_pool
/// Rows per task. Small enough that 20 threads share a 960-row matmul evenly, big enough that the
/// shared `fetch_add` isn't hammered.
const ROWS_PER_TASK: usize = 16;

/// `matmul_fused` on the spin pool. Same math, same order per row: bit-identical outputs.
/// The task space is flat over all jobs: task t is rows [16c, 16c + 16) of whichever job owns t.
fn matmul_fused_pool(jobs: &mut [(&mut [f32], &Weight)], x: &[f32], xq: &QVec) {
    let _t = prof::time(prof::MATMUL);
    let k = kernels();
    let xr = xq.slice(0, x.len());
    let mut first = 0;
    let parts: Vec<_> = jobs
        .iter_mut()
        .map(|(out, w)| {
            assert_eq!(x.len(), w.cols, "matmul: input length != weight cols");
            assert_eq!(out.len(), w.rows, "matmul: output length != weight rows");
            let p = (SharedMut::new(out), *w, k.for_dtype(w.dtype), first);
            first += w.rows.div_ceil(ROWS_PER_TASK);
            p
        })
        .collect();
    threadpool::run(first, &|t| {
        let (out, w, dot_q, f) = parts.iter().rev().find(|p| p.3 <= t).unwrap();
        let r0 = (t - f) * ROWS_PER_TASK;
        let rows = ROWS_PER_TASK.min(w.rows - r0);
        let o = unsafe { out.slice(r0, rows) }; // task t is the only one writing these rows
        for (i, o) in o.iter_mut().enumerate() {
            *o = match dot_q {
                Some(f) => f(w.row(r0 + i), xr),
                None => dot_row(w.dtype, w.row(r0 + i), x),
            };
        }
    });
}
// ANCHOR_END: matmul_pool

/// `matmul_batch_fused` on the spin pool: identical per-row work, so identical results.
fn matmul_batch_fused_pool(jobs: &mut [(&mut [f32], &Weight)], x: &[f32], xq: &QVec, n: usize) {
    let _t = prof::time(prof::MATMUL);
    let k = kernels();
    let per_task = (ROWS_PER_TASK / n).max(2); // >= 2: a tile is 2 rows
    // Tiles only for n >= 2: for one token the per-row kernels measured faster (book: Kernel Engineering).
    let tiled = |w: &Weight| if blocked() && n > 1 { k.tiled_for_dtype(w.dtype) } else { None };
    let mut ts: Vec<Vec<f32>> = jobs.iter().map(|(_, w)| vec![0f32; w.rows * n]).collect();
    let mut first = 0;
    let parts: Vec<_> = ts
        .iter_mut()
        .zip(jobs.iter())
        .map(|(t, (_, w))| {
            let dot_n = if n > 1 { k.batch_for_dtype(w.dtype) } else { None };
            let p = (SharedMut::new(t), *w, k.for_dtype(w.dtype), dot_n, first);
            first += w.rows.div_ceil(per_task);
            p
        })
        .collect();
    threadpool::run(first, &|t| {
        let (buf, w, dot_q, dot_n, f) = parts.iter().rev().find(|p| p.4 <= t).unwrap();
        let r0 = (t - f) * per_task;
        let rows = per_task.min(w.rows - r0);
        let outs = unsafe { buf.slice(r0 * n, rows * n) };
        if let Some(tile) = tiled(w) {
            return tile(&w.data[r0 * w.row_bytes..(r0 + rows) * w.row_bytes], rows, xq, n, outs);
        }
        for (i, outs) in outs.chunks_mut(n).enumerate() {
            let row = w.row(r0 + i);
            if let Some(f) = dot_n {
                f(row, xq, w.cols, outs);
                continue;
            }
            for (tok, o) in outs.iter_mut().enumerate() {
                *o = match dot_q {
                    Some(f) => f(row, xq.slice(tok * w.cols, w.cols)),
                    None => dot_row(w.dtype, row, &x[tok * w.cols..(tok + 1) * w.cols]),
                };
            }
        }
    });
    for ((out, w), t) in jobs.iter_mut().zip(&ts) {
        for tok in 0..n {
            for (i, o) in out[tok * w.rows..(tok + 1) * w.rows].iter_mut().enumerate() {
                *o = t[i * n + tok];
            }
        }
    }
}

/// RMSNorm (Zhang & Sennrich, 2019): x * w / sqrt(mean(x^2) + eps). LayerNorm without the mean.
// ANCHOR: rmsnorm
pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for ((o, xv), wv) in out.iter_mut().zip(x).zip(w) {
        *o = xv * inv * wv;
    }
}
// ANCHOR_END: rmsnorm

/// Numerically stable softmax: subtracting the max keeps exp() from overflowing.
// ANCHOR: softmax
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}
// ANCHOR_END: softmax

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ANCHOR: swiglu
/// gate = silu(gate) * up, elementwise. One `exp` per element: 8192 per layer per token on the
/// 1.7B model, ~200k per decode step, which is worth spreading across the pool when there are many.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    gated(gate, up, silu)
}

fn gated(gate: &mut [f32], up: &[f32], act: impl Fn(f32) -> f32 + Sync) {
    let f = |g: &mut [f32], u: &[f32]| g.iter_mut().zip(u).for_each(|(g, u)| *g = act(*g) * u);
    const CHUNK: usize = 2048;
    if gate.len() < 2 * CHUNK {
        return f(gate, up);
    }
    threadpool::for_each_chunk(gate, CHUNK, |i, g| f(g, &up[i * CHUNK..]));
}
// ANCHOR_END: swiglu

/// Gemma's `swiglu`: GELU (its tanh approximation) instead of SiLU.
pub fn geglu(gate: &mut [f32], up: &[f32]) {
    gated(gate, up, gelu)
}

pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0); // largest f16
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.1).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    /// Quantized dot product must equal dequantize-then-dot.
    #[test]
    fn q8_0_and_q4_0_dot_match_dequant() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        // Two Q8_0 blocks, scale 0.5 (f16 0x3800) and 2.0 (0x4000).
        let mut q8 = Vec::new();
        for (scale, base) in [(0x3800u16, 0i32), (0x4000, 50)] {
            q8.extend_from_slice(&scale.to_le_bytes());
            q8.extend((0..32).map(|j| (base - j * 3) as i8 as u8));
        }
        // Two Q4_0 blocks.
        let mut q4 = Vec::new();
        for scale in [0x3c00u16, 0x3400] {
            q4.extend_from_slice(&scale.to_le_bytes());
            q4.extend((0..16u8).map(|j| (j % 16) | ((15 - j) << 4)));
        }
        for (dtype, row) in [(DType::Q8_0, q8), (DType::Q4_0, q4)] {
            let mut deq = vec![0f32; 64];
            dequant_row(dtype, &row, &mut deq);
            let want: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot_row(dtype, &row, &x);
            assert!((got - want).abs() < 1e-3, "{dtype:?}: {got} vs {want}");
        }
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut v = vec![1000.0, 1001.0, 1002.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }
}
