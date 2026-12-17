//! Hand-written x86 SIMD kernels (AVX2, plus AVX-VNNI where the CPU has it).
//!
//! Each kernel computes exactly what its scalar twin in quant.rs computes; the tests check that.
//! Why intrinsics at all, when LLVM vectorizes the scalar loops? Two tricks it won't find on its own:
//! the sign trick that feeds signed*signed bytes into an unsigned*signed instruction, and keeping
//! one f32 accumulator vector across blocks instead of reducing to a scalar per block.
//!
//! Every function here is `unsafe` for two reasons: they use raw unaligned loads, and they must only
//! run on CPUs that have the features. `kernels()` in ops.rs checks the CPU once at startup.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

use crate::quant::{QK, QRef, QVec, le16, q4_k_scale_min};

// ANCHOR: helpers
/// 32 x (u8 * i8) products, summed in groups of 4 into 8 x i32.
/// AVX2: `maddubs` multiplies u8*i8 and adds adjacent pairs into i16; `madd` with 1s widens pairs to i32.
/// AVX-VNNI: `dpbusd` does all of that in one instruction (and without the i16 saturation step).
macro_rules! mul_sum_u8_i8 {
    (vnni, $u:expr, $s:expr) => {
        _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), $u, $s)
    };
    (avx2, $u:expr, $s:expr) => {
        _mm256_madd_epi16(_mm256_maddubs_epi16($u, $s), _mm256_set1_epi16(1))
    };
}

/// i8 * i8 via the sign trick: |a| * (b * sign(a)) == a * b, and |a| fits in u8.
macro_rules! mul_sum_i8_i8 {
    ($isa:tt, $a:expr, $b:expr) => {{
        let (a, b) = ($a, $b);
        mul_sum_u8_i8!($isa, _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a))
    }};
}

/// f16 -> f32 with the F16C instruction (one lane of `vcvtph2ps`).
macro_rules! f16 {
    ($h:expr) => {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128($h as i32)))
    };
}

/// Horizontal sum of 8 f32 lanes.
#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

#[inline(always)]
unsafe fn load(p: *const u8) -> __m256i {
    _mm256_loadu_si256(p as *const __m256i)
}
// ANCHOR_END: helpers

// ANCHOR: tiles
/// Tile sizes: R weight rows x T tokens = 8 accumulators, which leaves registers (AVX2 has 16) for
/// the decoded weights, scales and one activation vector. Edges use smaller tiles.
const TILE_R: usize = 2;
const TILE_T: usize = 4;

/// Cover nrows x n with tiles, dispatching each to a `tile::<R, T>` monomorphized for its size
/// (const generics make every loop over R and T fully unrolled, so `acc` stays in registers).
macro_rules! tiles {
    ($tile:ident, $w:expr, $rb:expr, $nrows:expr, $x:expr, $bpt:expr, $n:expr, $out:expr) => {{
        let (w, rb, nrows, n, out) = ($w, $rb, $nrows, $n, $out.as_mut_ptr());
        let mut r = 0;
        while r < nrows {
            let rr = (nrows - r).min(TILE_R);
            let (wr, outr) = (w.add(r * rb), out.add(r * n));
            let mut t = 0;
            while t < n {
                let tt = (n - t).min(TILE_T);
                match (rr, tt) {
                    (2, 4) => $tile::<2, 4>(wr, rb, $x, $bpt, t, outr, n),
                    (2, 3) => $tile::<2, 3>(wr, rb, $x, $bpt, t, outr, n),
                    (2, 2) => $tile::<2, 2>(wr, rb, $x, $bpt, t, outr, n),
                    (2, 1) => $tile::<2, 1>(wr, rb, $x, $bpt, t, outr, n),
                    (1, 4) => $tile::<1, 4>(wr, rb, $x, $bpt, t, outr, n),
                    (1, 3) => $tile::<1, 3>(wr, rb, $x, $bpt, t, outr, n),
                    (1, 2) => $tile::<1, 2>(wr, rb, $x, $bpt, t, outr, n),
                    _ => $tile::<1, 1>(wr, rb, $x, $bpt, t, outr, n),
                }
                t += tt;
            }
            r += rr;
        }
    }};
}
// ANCHOR_END: tiles

// ANCHOR: quantize_avx2
pub fn has_avx2() -> bool {
    static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *A.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// `QVec::quantize`, 8 lanes at a time, bit-identical to the scalar loop: the same multiply, and the
/// same rounding as `f32::round` (halves away from zero), built from truncation plus a comparison
/// of the exact remainder with 0.5. AVX's own `round_ps` can only do halves-to-even.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_avx2(x: &[f32], d: &mut [f32], sum: &mut [i32], qs: &mut [i8]) {
    let nb = x.len() / QK;
    assert!(d.len() >= nb && sum.len() >= nb && qs.len() >= nb * QK);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let (half, one) = (_mm256_set1_ps(0.5), _mm256_set1_epi32(1));
    for b in 0..nb {
        let p = x.as_ptr().add(b * QK);
        let v = [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16)), _mm256_loadu_ps(p.add(24))];
        let m = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v[0], abs_mask), _mm256_and_ps(v[1], abs_mask)),
            _mm256_max_ps(_mm256_and_ps(v[2], abs_mask), _mm256_and_ps(v[3], abs_mask)),
        );
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let amax = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        let db = amax / 127.0;
        let id = _mm256_set1_ps(if db > 0.0 { 1.0 / db } else { 0.0 });
        let mut r = [_mm256_setzero_si256(); 4];
        for k in 0..4 {
            let y = _mm256_mul_ps(v[k], id);
            let a = _mm256_and_ps(y, abs_mask);
            let t = _mm256_cvttps_epi32(a);
            let up = _mm256_castps_si256(_mm256_cmp_ps(_mm256_sub_ps(a, _mm256_cvtepi32_ps(t)), half, _CMP_GE_OQ));
            // sign_epi32 negates where y < 0 (its sign bit), zeroes where y's bits are 0: like the scalar.
            r[k] = _mm256_sign_epi32(_mm256_add_epi32(t, _mm256_and_si256(up, one)), _mm256_castps_si256(y));
        }
        let s = _mm256_add_epi32(_mm256_add_epi32(r[0], r[1]), _mm256_add_epi32(r[2], r[3]));
        let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        // i32 -> i8 (values are within +-127, so the saturating packs are exact), then undo the
        // per-128-bit-lane interleaving of the packs.
        let q = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
        let q = _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(qs.as_mut_ptr().add(b * QK) as *mut __m256i, q);
        d[b] = db;
        sum[b] = _mm_cvtsi128_si32(s);
    }
}
// ANCHOR_END: quantize_avx2

/// Generate AVX2 and AVX2+VNNI versions of each kernel from one body.
macro_rules! kernels {
    ($isa:tt, $features:literal, $q8_0:ident, $q4_0:ident, $q4_k:ident, $q6_k:ident, $q8_0_n:ident, $q4_k_n:ident, $q6_k_n:ident, $q8_0_b:ident, $q4_k_b:ident, $q6_k_b:ident) => {
        // ANCHOR: simd_q8_0
        #[target_feature(enable = $features)]
        pub unsafe fn $q8_0(row: &[u8], x: QRef) -> f32 {
            let nb = row.len() / 34;
            assert!(x.qs.len() >= nb * QK && x.d.len() >= nb);
            let mut acc = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = row.as_ptr().add(b * 34);
                let d = f16!(le16(&row[b * 34..])) * *x.d.get_unchecked(b);
                let p = mul_sum_i8_i8!($isa, load(blk.add(2)), load(x.qs.as_ptr().add(b * QK) as *const u8));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc);
            }
            hsum(acc)
        }
        // ANCHOR_END: simd_q8_0

        #[target_feature(enable = $features)]
        pub unsafe fn $q4_0(row: &[u8], x: QRef) -> f32 {
            let nb = row.len() / 18;
            assert!(x.qs.len() >= nb * QK && x.d.len() >= nb && x.sum.len() >= nb);
            let mask = _mm256_set1_epi8(0x0f);
            let (mut acc, mut corr) = (_mm256_setzero_ps(), 0f32);
            for b in 0..nb {
                let blk = row.as_ptr().add(b * 18);
                let d = f16!(le16(&row[b * 18..])) * *x.d.get_unchecked(b);
                // 16 bytes -> 32 nibbles: low nibbles are weights 0..16, high nibbles weights 16..32.
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask);
                let p = mul_sum_u8_i8!($isa, w, load(x.qs.as_ptr().add(b * QK) as *const u8));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc);
                corr += d * *x.sum.get_unchecked(b) as f32;
            }
            hsum(acc) - 8.0 * corr
        }

        // ANCHOR: simd_q4_k
        #[target_feature(enable = $features)]
        pub unsafe fn $q4_k(row: &[u8], x: QRef) -> f32 {
            let nsb = row.len() / 144;
            assert!(x.qs.len() >= nsb * 256 && x.d.len() >= nsb * 8 && x.sum.len() >= nsb * 8);
            let mask = _mm256_set1_epi8(0x0f);
            let (mut acc, mut corr) = (_mm256_setzero_ps(), 0f32);
            for sb in 0..nsb {
                let blk = &row[sb * 144..sb * 144 + 144];
                let (d, dmin) = (f16!(le16(blk)), f16!(le16(&blk[2..])));
                for c in 0..4 {
                    // One 32-byte load = two sub-blocks: low nibbles and high nibbles.
                    let q = load(blk.as_ptr().add(16 + 32 * c));
                    let halves = [_mm256_and_si256(q, mask), _mm256_and_si256(_mm256_srli_epi16(q, 4), mask)];
                    for (h, w) in halves.into_iter().enumerate() {
                        let j = 2 * c + h;
                        let b = sb * 8 + j;
                        let (sc, m) = q4_k_scale_min(j, &blk[4..16]);
                        let dx = *x.d.get_unchecked(b);
                        let p = mul_sum_u8_i8!($isa, w, load(x.qs.as_ptr().add(b * QK) as *const u8));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc as f32 * dx), _mm256_cvtepi32_ps(p), acc);
                        corr += dmin * m as f32 * dx * *x.sum.get_unchecked(b) as f32;
                    }
                }
            }
            hsum(acc) - corr
        }
        // ANCHOR_END: simd_q4_k

        // ANCHOR: simd_q6_k
        #[target_feature(enable = $features)]
        pub unsafe fn $q6_k(row: &[u8], x: QRef) -> f32 {
            let nsb = row.len() / 210;
            assert!(x.qs.len() >= nsb * 256 && x.d.len() >= nsb * 8);
            let (m4, m2, off) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(3), _mm256_set1_epi8(32));
            let mut acc = _mm256_setzero_ps();
            for sb in 0..nsb {
                let blk = &row[sb * 210..sb * 210 + 210];
                let d = f16!(le16(&blk[208..]));
                let scales = &blk[192..208];
                for n in 0..2 {
                    let ql0 = load(blk.as_ptr().add(64 * n));
                    let ql1 = load(blk.as_ptr().add(64 * n + 32));
                    let qh = load(blk.as_ptr().add(128 + 32 * n));
                    // Reassemble four vectors of 32 six-bit values (4 low bits from ql, 2 high from qh),
                    // then subtract 32 so they are signed: exactly q6_k_unpack, 32 lanes at a time.
                    // (Not a closure: closures don't inherit #[target_feature], so the intrinsics
                    // inside one may compile as slow out-of-line calls.)
                    let h0 = _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4);
                    let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4);
                    let h4 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4);
                    let h6 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4);
                    let q = [
                        _mm256_or_si256(_mm256_and_si256(ql0, m4), h0),
                        _mm256_or_si256(_mm256_and_si256(ql1, m4), h2),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), h4),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), h6),
                    ];
                    for (k, qk) in q.into_iter().enumerate() {
                        let b = sb * 8 + 4 * n + k; // activation block
                        let g = 8 * n + 2 * k; // first of the two 16-wide scale groups
                        let p = mul_sum_i8_i8!($isa, _mm256_sub_epi8(qk, off), load(x.qs.as_ptr().add(b * QK) as *const u8));
                        // i32 lanes 0..4 cover weights 0..16 (scale g), lanes 4..8 weights 16..32 (scale g+1).
                        let sc = _mm256_set_epi32(
                            scales[g + 1] as i8 as i32, scales[g + 1] as i8 as i32, scales[g + 1] as i8 as i32, scales[g + 1] as i8 as i32,
                            scales[g] as i8 as i32, scales[g] as i8 as i32, scales[g] as i8 as i32, scales[g] as i8 as i32,
                        );
                        let ps = _mm256_cvtepi32_ps(_mm256_mullo_epi32(p, sc));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * *x.d.get_unchecked(b)), ps, acc);
                    }
                }
            }
            hsum(acc)
        }
        // ANCHOR_END: simd_q6_k

        // ANCHOR: simd_batch
        // Batched kernels: one weight row against n tokens (token t's activations start at element
        // t * cols of `x`). Each weight block is loaded and decoded ONCE per group of up to 8 tokens,
        // with one accumulator register per token; the per-token kernels above decode it n times.
        #[target_feature(enable = $features)]
        pub unsafe fn $q4_k_n(row: &[u8], x: &QVec, cols: usize, out: &mut [f32]) {
            let (n, nsb, bpt) = (out.len(), row.len() / 144, cols / QK);
            assert!(nsb * 256 == cols && x.qs.len() >= n * cols && x.d.len() >= n * bpt && x.sum.len() >= n * bpt);
            let mask = _mm256_set1_epi8(0x0f);
            for g in (0..n).step_by(8) {
                let m = (n - g).min(8);
                let (mut acc, mut corr) = ([_mm256_setzero_ps(); 8], [0f32; 8]);
                for sb in 0..nsb {
                    let blk = &row[sb * 144..sb * 144 + 144];
                    let (d, dmin) = (f16!(le16(blk)), f16!(le16(&blk[2..])));
                    for c in 0..4 {
                        let q = load(blk.as_ptr().add(16 + 32 * c));
                        let halves = [_mm256_and_si256(q, mask), _mm256_and_si256(_mm256_srli_epi16(q, 4), mask)];
                        for (h, w) in halves.into_iter().enumerate() {
                            let j = 2 * c + h;
                            let (sc, mn) = q4_k_scale_min(j, &blk[4..16]);
                            let (dsc, dm) = (d * sc as f32, dmin * mn as f32);
                            for t in 0..m {
                                let b = (g + t) * bpt + sb * 8 + j;
                                let dx = *x.d.get_unchecked(b);
                                let p = mul_sum_u8_i8!($isa, w, load(x.qs.as_ptr().add(b * QK) as *const u8));
                                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dsc * dx), _mm256_cvtepi32_ps(p), acc[t]);
                                corr[t] += dm * dx * *x.sum.get_unchecked(b) as f32;
                            }
                        }
                    }
                }
                for t in 0..m {
                    out[g + t] = hsum(acc[t]) - corr[t];
                }
            }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn $q8_0_n(row: &[u8], x: &QVec, cols: usize, out: &mut [f32]) {
            let (n, nb) = (out.len(), row.len() / 34);
            assert!(nb * QK == cols && x.qs.len() >= n * cols && x.d.len() >= n * nb);
            for g in (0..n).step_by(8) {
                let m = (n - g).min(8);
                let mut acc = [_mm256_setzero_ps(); 8];
                for b in 0..nb {
                    let w = load(row.as_ptr().add(b * 34 + 2));
                    let (dw, aw) = (f16!(le16(&row[b * 34..])), _mm256_sign_epi8(w, w));
                    for t in 0..m {
                        let xb = (g + t) * nb + b;
                        let xv = load(x.qs.as_ptr().add(xb * QK) as *const u8);
                        let p = mul_sum_u8_i8!($isa, aw, _mm256_sign_epi8(xv, w));
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * *x.d.get_unchecked(xb)), _mm256_cvtepi32_ps(p), acc[t]);
                    }
                }
                for t in 0..m {
                    out[g + t] = hsum(acc[t]);
                }
            }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn $q6_k_n(row: &[u8], x: &QVec, cols: usize, out: &mut [f32]) {
            let (n, nsb, bpt) = (out.len(), row.len() / 210, cols / QK);
            assert!(nsb * 256 == cols && x.qs.len() >= n * cols && x.d.len() >= n * bpt);
            let (m4, m2, off) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(3), _mm256_set1_epi8(32));
            for g in (0..n).step_by(8) {
                let m = (n - g).min(8);
                let mut acc = [_mm256_setzero_ps(); 8];
                for sb in 0..nsb {
                    let blk = &row[sb * 210..sb * 210 + 210];
                    let d = f16!(le16(&blk[208..]));
                    let scales = &blk[192..208];
                    for nh in 0..2 {
                        let ql0 = load(blk.as_ptr().add(64 * nh));
                        let ql1 = load(blk.as_ptr().add(64 * nh + 32));
                        let qh = load(blk.as_ptr().add(128 + 32 * nh));
                        let h0 = _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4);
                        let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4);
                        let h4 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4);
                        let h6 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4);
                        let q = [
                            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4), h0), off),
                            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4), h2), off),
                            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), h4), off),
                            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), h6), off),
                        ];
                        for (k, qk) in q.into_iter().enumerate() {
                            let gi = 8 * nh + 2 * k;
                            let (s0, s1) = (scales[gi] as i8 as i32, scales[gi + 1] as i8 as i32);
                            let sc = _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0);
                            let aq = _mm256_sign_epi8(qk, qk);
                            for t in 0..m {
                                let b = (g + t) * bpt + sb * 8 + 4 * nh + k;
                                let xv = load(x.qs.as_ptr().add(b * QK) as *const u8);
                                let p = mul_sum_u8_i8!($isa, aq, _mm256_sign_epi8(xv, qk));
                                let ps = _mm256_cvtepi32_ps(_mm256_mullo_epi32(p, sc));
                                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * *x.d.get_unchecked(b)), ps, acc[t]);
                            }
                        }
                    }
                }
                for t in 0..m {
                    out[g + t] = hsum(acc[t]);
                }
            }
        }
        // ANCHOR_END: simd_batch

        // ANCHOR: blocked_q4_k
        // Register-blocked kernels: a tile of R weight rows x T tokens per inner loop, with all R*T
        // accumulators living in registers. Each activation vector is loaded once per tile and used
        // for R rows; each decoded weight vector is used for T tokens. Per (row, token, 32 weights)
        // the inner loop is just: dot product, convert, multiply, FMA.
        // `rows` holds `nrows` consecutive weight rows; `out` is nrows x n, row-major.
        #[target_feature(enable = $features)]
        pub unsafe fn $q4_k_b(rows: &[u8], nrows: usize, x: &QVec, n: usize, out: &mut [f32]) {
            #[target_feature(enable = $features)]
            unsafe fn tile<const R: usize, const T: usize>(w: *const u8, rb: usize, x: &QVec, bpt: usize, t0: usize, out: *mut f32, n: usize) {
                let mask = _mm256_set1_epi8(0x0f);
                let (xd, xs, xq) = (x.d.as_ptr(), x.sum.as_ptr(), x.qs.as_ptr() as *const u8);
                let mut acc = [[_mm256_setzero_ps(); T]; R];
                for sb in 0..rb / 144 {
                    // The "min" term of all 8 sub-blocks at once: sum_j dmin*m_j * d_x[j]*sum_x[j].
                    // Subtracted straight into the accumulators: their 8 lanes get summed at the end anyway.
                    let mut dxs = [_mm256_setzero_ps(); T];
                    for t in 0..T {
                        let b = (t0 + t) * bpt + sb * 8;
                        dxs[t] = _mm256_mul_ps(_mm256_loadu_ps(xd.add(b)), _mm256_cvtepi32_ps(_mm256_loadu_si256(xs.add(b) as *const __m256i)));
                    }
                    let mut sc = [[0f32; 8]; R];
                    for r in 0..R {
                        let blk = std::slice::from_raw_parts(w.add(r * rb + sb * 144), 144);
                        let (d, dmin) = (f16!(le16(blk)), f16!(le16(&blk[2..])));
                        let mut mins = [0f32; 8];
                        for j in 0..8 {
                            let (s, m) = q4_k_scale_min(j, &blk[4..16]);
                            sc[r][j] = d * s as f32;
                            mins[j] = dmin * m as f32;
                        }
                        let mv = _mm256_loadu_ps(mins.as_ptr());
                        for t in 0..T {
                            acc[r][t] = _mm256_fnmadd_ps(mv, dxs[t], acc[r][t]);
                        }
                    }
                    for j in 0..8 {
                        let mut wq = [_mm256_setzero_si256(); R];
                        let mut sv = [_mm256_setzero_ps(); R];
                        for r in 0..R {
                            let q = load(w.add(r * rb + sb * 144 + 16 + 32 * (j / 2)));
                            wq[r] = _mm256_and_si256(if j % 2 == 0 { q } else { _mm256_srli_epi16(q, 4) }, mask);
                            sv[r] = _mm256_set1_ps(sc[r][j]);
                        }
                        for t in 0..T {
                            let b = (t0 + t) * bpt + sb * 8 + j;
                            let xv = load(xq.add(b * QK));
                            let dx = _mm256_set1_ps(*xd.add(b));
                            for r in 0..R {
                                let p = mul_sum_u8_i8!($isa, wq[r], xv);
                                acc[r][t] = _mm256_fmadd_ps(_mm256_mul_ps(sv[r], dx), _mm256_cvtepi32_ps(p), acc[r][t]);
                            }
                        }
                    }
                }
                for r in 0..R {
                    for t in 0..T {
                        *out.add(r * n + t0 + t) = hsum(acc[r][t]);
                    }
                }
            }
            let rb = rows.len() / nrows;
            let bpt = rb / 144 * 8;
            assert!(rb % 144 == 0 && out.len() == nrows * n && x.qs.len() >= n * bpt * QK && x.d.len() >= n * bpt && x.sum.len() >= n * bpt);
            tiles!(tile, rows.as_ptr(), rb, nrows, x, bpt, n, out);
        }
        // ANCHOR_END: blocked_q4_k

        #[target_feature(enable = $features)]
        pub unsafe fn $q8_0_b(rows: &[u8], nrows: usize, x: &QVec, n: usize, out: &mut [f32]) {
            #[target_feature(enable = $features)]
            unsafe fn tile<const R: usize, const T: usize>(w: *const u8, rb: usize, x: &QVec, bpt: usize, t0: usize, out: *mut f32, n: usize) {
                let (xd, xq) = (x.d.as_ptr(), x.qs.as_ptr() as *const u8);
                let mut acc = [[_mm256_setzero_ps(); T]; R];
                for b in 0..bpt {
                    let (mut wq, mut aw, mut dw) = ([_mm256_setzero_si256(); R], [_mm256_setzero_si256(); R], [_mm256_setzero_ps(); R]);
                    for r in 0..R {
                        let p = w.add(r * rb + b * 34);
                        wq[r] = load(p.add(2));
                        aw[r] = _mm256_sign_epi8(wq[r], wq[r]);
                        dw[r] = _mm256_set1_ps(f16!((p as *const u16).read_unaligned()));
                    }
                    for t in 0..T {
                        let xb = (t0 + t) * bpt + b;
                        let xv = load(xq.add(xb * QK));
                        let dx = _mm256_set1_ps(*xd.add(xb));
                        for r in 0..R {
                            let p = mul_sum_u8_i8!($isa, aw[r], _mm256_sign_epi8(xv, wq[r]));
                            acc[r][t] = _mm256_fmadd_ps(_mm256_mul_ps(dw[r], dx), _mm256_cvtepi32_ps(p), acc[r][t]);
                        }
                    }
                }
                for r in 0..R {
                    for t in 0..T {
                        *out.add(r * n + t0 + t) = hsum(acc[r][t]);
                    }
                }
            }
            let rb = rows.len() / nrows;
            let bpt = rb / 34;
            assert!(rb % 34 == 0 && out.len() == nrows * n && x.qs.len() >= n * bpt * QK && x.d.len() >= n * bpt);
            tiles!(tile, rows.as_ptr(), rb, nrows, x, bpt, n, out);
        }

        #[target_feature(enable = $features)]
        pub unsafe fn $q6_k_b(rows: &[u8], nrows: usize, x: &QVec, n: usize, out: &mut [f32]) {
            #[target_feature(enable = $features)]
            unsafe fn tile<const R: usize, const T: usize>(w: *const u8, rb: usize, x: &QVec, bpt: usize, t0: usize, out: *mut f32, n: usize) {
                let (m4, m2, off) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(3), _mm256_set1_epi8(32));
                let (xd, xq) = (x.d.as_ptr(), x.qs.as_ptr() as *const u8);
                let mut acc = [[_mm256_setzero_ps(); T]; R];
                for sb in 0..rb / 210 {
                    for k8 in 0..8 {
                        // Activation block k8 = weights 32*k8.. of this super-block: half nh, quarter k.
                        let (nh, k) = (k8 / 4, k8 % 4);
                        let (mut aq, mut sq, mut sc, mut dv) =
                            ([_mm256_setzero_si256(); R], [_mm256_setzero_si256(); R], [_mm256_setzero_si256(); R], [_mm256_setzero_ps(); R]);
                        for r in 0..R {
                            let blk = w.add(r * rb + sb * 210);
                            let ql = load(blk.add(64 * nh + 32 * (k % 2)));
                            let qh = load(blk.add(128 + 32 * nh));
                            let lo = if k < 2 { _mm256_and_si256(ql, m4) } else { _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4) };
                            let hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * k as i32)), m2), 4);
                            let q = _mm256_sub_epi8(_mm256_or_si256(lo, hi), off);
                            (aq[r], sq[r]) = (_mm256_sign_epi8(q, q), q);
                            // 16-bit scales for madd: bytes 0..16 of the vector use scale g, 16..32 scale g+1.
                            let g = 8 * nh + 2 * k;
                            let (s0, s1) = (*blk.add(192 + g) as i8 as i16, *blk.add(192 + g + 1) as i8 as i16);
                            sc[r] = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
                            dv[r] = _mm256_set1_ps(f16!((blk.add(208) as *const u16).read_unaligned()));
                        }
                        for t in 0..T {
                            let b = (t0 + t) * bpt + sb * 8 + k8;
                            let xv = load(xq.add(b * QK));
                            let dx = _mm256_set1_ps(*xd.add(b));
                            for r in 0..R {
                                // |q| <= 32 and |x| <= 127, so maddubs' i16 pair sums can't saturate. Then
                                // madd with the scales does "multiply by scale and widen to i32" in one step.
                                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq[r], _mm256_sign_epi8(xv, sq[r])), sc[r]);
                                acc[r][t] = _mm256_fmadd_ps(_mm256_mul_ps(dv[r], dx), _mm256_cvtepi32_ps(p), acc[r][t]);
                            }
                        }
                    }
                }
                for r in 0..R {
                    for t in 0..T {
                        *out.add(r * n + t0 + t) = hsum(acc[r][t]);
                    }
                }
            }
            let rb = rows.len() / nrows;
            let bpt = rb / 210 * 8;
            assert!(rb % 210 == 0 && out.len() == nrows * n && x.qs.len() >= n * bpt * QK && x.d.len() >= n * bpt);
            tiles!(tile, rows.as_ptr(), rb, nrows, x, bpt, n, out);
        }
    };
}

kernels!(avx2, "avx2,fma,f16c", dot_q8_0_avx2, dot_q4_0_avx2, dot_q4_k_avx2, dot_q6_k_avx2, dot_q8_0_avx2_n, dot_q4_k_avx2_n, dot_q6_k_avx2_n, q8_0_avx2_b, q4_k_avx2_b, q6_k_avx2_b);
kernels!(vnni, "avx2,fma,f16c,avxvnni", dot_q8_0_vnni, dot_q4_0_vnni, dot_q4_k_vnni, dot_q6_k_vnni, dot_q8_0_vnni_n, dot_q4_k_vnni_n, dot_q6_k_vnni_n, q8_0_vnni_b, q4_k_vnni_b, q6_k_vnni_b);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{self, QVec};

    /// Deterministic pseudo-random bytes (no rand crate needed).
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// Random quantized rows with sane f16 scales (random bytes could be NaN/inf scales).
    fn row(block: usize, nblocks: usize, scale_offsets: &[usize], seed: u64) -> Vec<u8> {
        let mut r = bytes(block * nblocks, seed);
        for b in 0..nblocks {
            for &o in scale_offsets {
                r[b * block + o..b * block + o + 2].copy_from_slice(&0x2e66u16.to_le_bytes()); // ~0.1
            }
        }
        r
    }

    #[test]
    fn simd_kernels_match_scalar() {
        let x: Vec<f32> = bytes(1024, 99).iter().map(|&b| b as f32 / 25.0 - 5.0).collect();
        let mut xq = QVec::default();
        xq.quantize(&x);
        let xr = xq.slice(0, 1024);
        let cases: [(&str, Vec<u8>, fn(&[u8], QRef) -> f32, [unsafe fn(&[u8], QRef) -> f32; 2]); 4] = [
            ("q8_0", row(34, 32, &[0], 1), quant::dot_q8_0, [dot_q8_0_avx2, dot_q8_0_vnni]),
            ("q4_0", row(18, 32, &[0], 2), quant::dot_q4_0, [dot_q4_0_avx2, dot_q4_0_vnni]),
            ("q4_k", row(144, 4, &[0, 2], 3), quant::dot_q4_k, [dot_q4_k_avx2, dot_q4_k_vnni]),
            ("q6_k", row(210, 4, &[208], 4), quant::dot_q6_k, [dot_q6_k_avx2, dot_q6_k_vnni]),
        ];
        let vnni = is_x86_feature_detected!("avxvnni");
        for (name, r, scalar, simd) in cases {
            let want = scalar(&r, xr);
            for (i, f) in simd.iter().enumerate() {
                if i == 1 && !vnni {
                    continue;
                }
                let got = unsafe { f(&r, xr) };
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{name}[{i}]: {got} vs {want}");
            }
        }
    }

    #[test]
    fn batched_kernels_match_per_token() {
        let (cols, n) = (512, 11); // 11 tokens: one full group of 8 plus a partial group
        let x: Vec<f32> = bytes(cols * n, 7).iter().map(|&b| b as f32 / 20.0 - 6.0).collect();
        let mut xq = QVec::default();
        xq.quantize(&x);
        type One = unsafe fn(&[u8], QRef) -> f32;
        type Many = unsafe fn(&[u8], &QVec, usize, &mut [f32]);
        let vnni = is_x86_feature_detected!("avxvnni");
        let cases: [(&str, Vec<u8>, One, Many, bool); 6] = [
            ("q8_0 avx2", row(34, cols / 32, &[0], 5), dot_q8_0_avx2, dot_q8_0_avx2_n, true),
            ("q4_k avx2", row(144, cols / 256, &[0, 2], 6), dot_q4_k_avx2, dot_q4_k_avx2_n, true),
            ("q6_k avx2", row(210, cols / 256, &[208], 7), dot_q6_k_avx2, dot_q6_k_avx2_n, true),
            ("q8_0 vnni", row(34, cols / 32, &[0], 5), dot_q8_0_vnni, dot_q8_0_vnni_n, vnni),
            ("q4_k vnni", row(144, cols / 256, &[0, 2], 6), dot_q4_k_vnni, dot_q4_k_vnni_n, vnni),
            ("q6_k vnni", row(210, cols / 256, &[208], 7), dot_q6_k_vnni, dot_q6_k_vnni_n, vnni),
        ];
        for (name, r, one, many, run) in cases {
            if !run {
                continue;
            }
            let mut got = vec![0f32; n];
            unsafe { many(&r, &xq, cols, &mut got) };
            for (t, g) in got.iter().enumerate() {
                let want = unsafe { one(&r, xq.slice(t * cols, cols)) };
                assert_eq!(*g, want, "{name} token {t}"); // same operations in the same order: bit-identical
            }
        }
    }

    /// Blocked kernels change the summation order (the Q4_K min term is folded into the vector
    /// accumulators), so they match the per-token kernels to a tolerance, not bit for bit. But a
    /// token's result must NOT depend on which tile it landed in: that is checked bit for bit by
    /// comparing every (nrows, n) shape against the 1 x 1 tile.
    #[test]
    fn blocked_kernels_match_per_token() {
        let cols = 512;
        let vnni = is_x86_feature_detected!("avxvnni");
        type One = unsafe fn(&[u8], QRef) -> f32;
        type Blk = unsafe fn(&[u8], usize, &QVec, usize, &mut [f32]);
        let cases: [(&str, usize, &[usize], One, Blk, bool); 6] = [
            ("q8_0 avx2", 34, &[0], dot_q8_0_avx2, q8_0_avx2_b, true),
            ("q4_k avx2", 144, &[0, 2], dot_q4_k_avx2, q4_k_avx2_b, true),
            ("q6_k avx2", 210, &[208], dot_q6_k_avx2, q6_k_avx2_b, true),
            ("q8_0 vnni", 34, &[0], dot_q8_0_vnni, q8_0_vnni_b, vnni),
            ("q4_k vnni", 144, &[0, 2], dot_q4_k_vnni, q4_k_vnni_b, vnni),
            ("q6_k vnni", 210, &[208], dot_q6_k_vnni, q6_k_vnni_b, vnni),
        ];
        for (name, bb, offs, one, blk, run) in cases {
            if !run {
                continue;
            }
            let per_row = cols / if bb == 34 { 32 } else { 256 };
            for (nrows, n) in [(1, 1), (2, 4), (3, 7), (5, 1), (4, 11)] {
                let x: Vec<f32> = bytes(cols * n, 7 + n as u64).iter().map(|&b| b as f32 / 20.0 - 6.0).collect();
                let mut xq = QVec::default();
                xq.quantize(&x);
                let w = row(bb, per_row * nrows, offs, 5 + nrows as u64);
                let rb = bb * per_row;
                let mut got = vec![0f32; nrows * n];
                unsafe { blk(&w, nrows, &xq, n, &mut got) };
                for r in 0..nrows {
                    for t in 0..n {
                        let wr = &w[r * rb..(r + 1) * rb];
                        let want = unsafe { one(wr, xq.slice(t * cols, cols)) };
                        let g = got[r * n + t];
                        assert!((g - want).abs() <= 1e-4 * want.abs().max(1.0), "{name} ({nrows}x{n}) row {r} tok {t}: {g} vs {want}");
                        // Same token, same row, through a 1x1 tile: bit-identical.
                        let mut single = [0f32];
                        let mut q1 = QVec::default();
                        q1.quantize(&x[t * cols..(t + 1) * cols]);
                        unsafe { blk(wr, 1, &q1, 1, &mut single) };
                        assert_eq!(single[0], g, "{name} ({nrows}x{n}) row {r} tok {t} depends on its tile");
                    }
                }
            }
        }
    }
}
