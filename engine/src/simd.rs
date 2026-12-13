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

/// Generate AVX2 and AVX2+VNNI versions of each kernel from one body.
macro_rules! kernels {
    ($isa:tt, $features:literal, $q8_0:ident, $q4_0:ident, $q4_k:ident, $q6_k:ident, $q8_0_n:ident, $q4_k_n:ident, $q6_k_n:ident) => {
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
    };
}

kernels!(avx2, "avx2,fma,f16c", dot_q8_0_avx2, dot_q4_0_avx2, dot_q4_k_avx2, dot_q6_k_avx2, dot_q8_0_avx2_n, dot_q4_k_avx2_n, dot_q6_k_avx2_n);
kernels!(vnni, "avx2,fma,f16c,avxvnni", dot_q8_0_vnni, dot_q4_0_vnni, dot_q4_k_vnni, dot_q6_k_vnni, dot_q8_0_vnni_n, dot_q4_k_vnni_n, dot_q6_k_vnni_n);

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
}
