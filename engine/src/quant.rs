//! Quantized formats and *integer* dot products: the reference (scalar) kernels.
//!
//! Version 1 of the engine (ops::dot_row) converted every int8 weight to f32 before multiplying.
//! Here we also quantize the *activation* vector to int8 (once per matmul), so the inner loop is
//! int8 x int8 -> int32: 4x more values per SIMD register than f32, and no conversions.
//! Formats follow llama.cpp's ggml-quants.c exactly, because the bytes come from GGUF files.

use crate::ops::f16_to_f32;

/// Block size of Q8_0 / Q4_0, and of our quantized activations.
pub const QK: usize = 32;
/// Super-block size of the K-quants (Q4_K, Q6_K).
pub const QK_K: usize = 256;

#[inline]
pub fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

// ANCHOR: qvec
/// An activation vector quantized to int8 in blocks of 32: x_i ~= d[b] * qs[i].
/// `sum[b]` = sum of the block's qs, precomputed because formats with an offset or a "min"
/// (Q4_0, Q4_K, Q6_K) need sum(x) to correct the integer dot product.
#[derive(Default)]
pub struct QVec {
    pub d: Vec<f32>,
    pub sum: Vec<i32>,
    pub qs: Vec<i8>,
}

impl QVec {
    pub fn quantize(&mut self, x: &[f32]) {
        assert!(x.len() % QK == 0, "activation length must be a multiple of {QK}");
        let _t = crate::ops::prof::time(crate::ops::prof::QUANTIZE);
        let nb = x.len() / QK;
        self.d.resize(nb, 0.0);
        self.sum.resize(nb, 0);
        self.qs.resize(x.len(), 0);
        for (b, (xs, qs)) in x.chunks_exact(QK).zip(self.qs.chunks_exact_mut(QK)).enumerate() {
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut s = 0;
            for (q, &v) in qs.iter_mut().zip(xs) {
                *q = (v * id).round() as i8;
                s += *q as i32;
            }
            self.d[b] = d;
            self.sum[b] = s;
        }
    }

    /// The blocks covering elements `start..start + len` (both multiples of 32).
    pub fn slice(&self, start: usize, len: usize) -> QRef<'_> {
        let (b, n) = (start / QK, len / QK);
        QRef { d: &self.d[b..b + n], sum: &self.sum[b..b + n], qs: &self.qs[start..start + len] }
    }
}
// ANCHOR_END: qvec

#[derive(Clone, Copy)]
pub struct QRef<'a> {
    pub d: &'a [f32],
    pub sum: &'a [i32],
    pub qs: &'a [i8],
}

// ANCHOR: dot_q8_0
/// Q8_0 weights . Q8 activations. Per block: (d_w * d_x) * sum(w_i * x_i), with the sum in i32.
pub fn dot_q8_0(row: &[u8], x: QRef) -> f32 {
    let mut acc = 0f32;
    for (b, blk) in row.chunks_exact(34).enumerate() {
        let w = &blk[2..34];
        let xs = &x.qs[b * QK..][..QK];
        let mut s = 0i32;
        for j in 0..QK {
            s += (w[j] as i8 as i32) * (xs[j] as i32);
        }
        acc += f16_to_f32(le16(blk)) * x.d[b] * s as f32;
    }
    acc
}
// ANCHOR_END: dot_q8_0

/// Q4_0: weight = d * (nibble - 8). sum((q - 8) * x) = sum(q * x) - 8 * sum(x), so the unsigned
/// nibbles can be multiplied directly and the offset fixed once per block with the precomputed sum.
pub fn dot_q4_0(row: &[u8], x: QRef) -> f32 {
    let mut acc = 0f32;
    for (b, blk) in row.chunks_exact(18).enumerate() {
        let q = &blk[2..18];
        let xs = &x.qs[b * QK..][..QK];
        let mut s = 0i32;
        for j in 0..16 {
            s += (q[j] & 0x0f) as i32 * xs[j] as i32 + (q[j] >> 4) as i32 * xs[j + 16] as i32;
        }
        acc += f16_to_f32(le16(blk)) * x.d[b] * (s - 8 * x.sum[b]) as f32;
    }
    acc
}

// ANCHOR: q4_k_scales
/// Q4_K packs 8 six-bit scales and 8 six-bit mins into 12 bytes. Unpack sub-block j's (scale, min).
/// (llama.cpp: get_scale_min_k4.) Bit-packing like this is how K-quants reach ~4.5 bits per weight.
#[inline]
pub fn q4_k_scale_min(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}
// ANCHOR_END: q4_k_scales

// ANCHOR: dot_q4_k
/// Q4_K super-block (144 bytes, 256 weights): d: f16, dmin: f16, scales: [u8; 12], qs: [u8; 128].
/// Sub-block j (32 weights): weight = d * scale_j * q - dmin * min_j, with q a 4-bit value.
/// Bytes qs[32c..32c+32] hold sub-block 2c in their low nibbles and 2c+1 in their high nibbles.
pub fn dot_q4_k(row: &[u8], x: QRef) -> f32 {
    let mut acc = 0f32;
    for (sb, blk) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (f16_to_f32(le16(blk)), f16_to_f32(le16(&blk[2..])));
        let (scales, qs) = (&blk[4..16], &blk[16..144]);
        for c in 0..4 {
            let q = &qs[32 * c..32 * c + 32];
            for (half, shift) in [(0, 0), (1, 4)] {
                let j = 2 * c + half; // sub-block index 0..8
                let b = sb * 8 + j; // activation block index
                let (sc, m) = q4_k_scale_min(j, scales);
                let xs = &x.qs[b * QK..][..QK];
                let s: i32 = (0..QK).map(|l| ((q[l] >> shift) & 0x0f) as i32 * xs[l] as i32).sum();
                acc += x.d[b] * (d * sc as f32 * s as f32 - dmin * m as f32 * x.sum[b] as f32);
            }
        }
    }
    acc
}
// ANCHOR_END: dot_q4_k

/// Unpack one Q6_K super-block into 256 signed 6-bit values (q - 32), in weight order.
/// Layout (210 bytes): ql: [u8; 128] low 4 bits, qh: [u8; 64] high 2 bits, scales: [i8; 16], d: f16.
pub fn q6_k_unpack(blk: &[u8], out: &mut [i8; QK_K]) {
    let (ql, qh) = (&blk[0..128], &blk[128..192]);
    for n in 0..2 {
        let (ql, qh) = (&ql[64 * n..], &qh[32 * n..]);
        let o = &mut out[128 * n..];
        for l in 0..32 {
            o[l] = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
            o[l + 32] = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            o[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            o[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
        }
    }
}

/// Q6_K: weight = d * scale[i / 16] * q, with 16 sub-blocks of 16 and 8-bit signed scales.
pub fn dot_q6_k(row: &[u8], x: QRef) -> f32 {
    let mut acc = 0f32;
    let mut q = [0i8; QK_K];
    for (sb, blk) in row.chunks_exact(210).enumerate() {
        q6_k_unpack(blk, &mut q);
        let d = f16_to_f32(le16(&blk[208..]));
        let scales = &blk[192..208];
        for b in 0..8 {
            // One activation block (32) spans two 16-wide scale groups.
            let xs = &x.qs[(sb * 8 + b) * QK..][..QK];
            let mut s = 0i32;
            for g in 0..2 {
                let k = b * 32 + g * 16;
                let p: i32 = (0..16).map(|l| q[k + l] as i32 * xs[g * 16 + l] as i32).sum();
                s += p * scales[k / 16] as i8 as i32;
            }
            acc += d * x.d[sb * 8 + b] * s as f32;
        }
    }
    acc
}

/// Dequantize one K-quant super-block to f32 (embedding lookups, float kernels, tests).
pub fn dequant_q4_k(blk: &[u8], out: &mut [f32]) {
    let (d, dmin) = (f16_to_f32(le16(blk)), f16_to_f32(le16(&blk[2..])));
    for c in 0..4 {
        let q = &blk[16 + 32 * c..16 + 32 * c + 32];
        for (half, shift) in [(0, 0), (1, 4)] {
            let (sc, m) = q4_k_scale_min(2 * c + half, &blk[4..16]);
            let o = &mut out[64 * c + 32 * half..][..32];
            for l in 0..32 {
                o[l] = d * sc as f32 * ((q[l] >> shift) & 0x0f) as f32 - dmin * m as f32;
            }
        }
    }
}

pub fn dequant_q6_k(blk: &[u8], out: &mut [f32]) {
    let mut q = [0i8; QK_K];
    q6_k_unpack(blk, &mut q);
    let d = f16_to_f32(le16(&blk[208..]));
    for (i, o) in out[..QK_K].iter_mut().enumerate() {
        *o = d * blk[192 + i / 16] as i8 as f32 * q[i] as f32;
    }
}
