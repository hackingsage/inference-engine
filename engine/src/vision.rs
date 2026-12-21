//! Pictures as input: a vision transformer turns an image into a few dozen vectors that the language
//! model reads as if they were tokens. Book: "Teaching It to See".
//!
//! The weights come in a second GGUF file ("mmproj"). Supported: SigLIP encoders with the Idefics3
//! projector, which is what SmolVLM uses.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::batch::Embeds;
use crate::gguf::{DType, Gguf, Result, Value};
use crate::ops::{self, Weight, matmul_batch, matmul_batch_fused, softmax};
use crate::quant::{QVec, to_q8_0};
use crate::tokenizer::Tokenizer;

struct Linear {
    w: Weight<'static>,
    b: Vec<f32>,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Layer {
    norm1: Norm,
    qkv: [Linear; 3],
    out: Linear,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
}

pub struct Vision {
    /// Pictures are `size` x `size` pixels, cut into `patch` x `patch` squares.
    pub size: usize,
    patch: usize,
    dim: usize,
    heads: usize,
    eps: f32,
    /// `merge` x `merge` neighbouring patches become one token.
    merge: usize,
    /// Width of the vectors we produce: the language model's `dim`.
    pub out_dim: usize,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    pos: Vec<f32>,
    layers: Vec<Layer>,
    post: Norm,
    project: Weight<'static>,
    /// The last few pictures by hash: a follow-up question sends its picture again.
    seen: Mutex<VecDeque<(u64, Arc<Vec<f32>>)>>,
}

/// How many pictures `Vision::seen` keeps (about 250 KB each for SmolVLM).
const REMEMBER: usize = 16;

fn floats(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if !t.dims.iter().map(|&d| d as usize).eq(dims.iter().copied()) {
        return Err(format!("{name}: shape {:?}, expected {dims:?}", t.dims).into());
    }
    let mut v = vec![0f32; dims.iter().product()];
    ops::dequant_row(DType::from_ggml(t.ggml_type)?, g.tensor_bytes(t)?, &mut v);
    Ok(v)
}

impl Norm {
    fn load(g: &Gguf, name: &str, dim: usize) -> Result<Norm> {
        Ok(Norm { w: floats(g, &format!("{name}.weight"), &[dim])?, b: floats(g, &format!("{name}.bias"), &[dim])? })
    }

    /// LayerNorm: subtract the mean, divide by the standard deviation, then scale and shift.
    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        let n = self.w.len();
        out.par_chunks_exact_mut(n).zip(x.par_chunks_exact(n)).for_each(|(o, x)| {
            let mean = x.iter().sum::<f32>() / n as f32;
            let inv = 1.0 / (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32 + eps).sqrt();
            for (((o, x), w), b) in o.iter_mut().zip(x).zip(&self.w).zip(&self.b) {
                *o = (x - mean) * inv * w + b;
            }
        });
        out
    }
}

/// `x` is rows of `cols` numbers. Zeros at the end of each row make it `wide`: Q8_0 packs 32 numbers per block.
fn widen(x: &[f32], cols: usize, wide: usize) -> Cow<'_, [f32]> {
    if cols == wide {
        return Cow::Borrowed(x);
    }
    let mut out = vec![0f32; x.len() / cols * wide];
    out.chunks_exact_mut(wide).zip(x.chunks_exact(cols)).for_each(|(o, x)| o[..cols].copy_from_slice(x));
    Cow::Owned(out)
}

impl Linear {
    fn load(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        let wide = cols.next_multiple_of(32);
        let w = to_q8_0(&widen(&floats(g, &format!("{name}.weight"), &[cols, rows])?, cols, wide), wide);
        Ok(Linear { w, b: floats(g, &format!("{name}.bias"), &[rows])? })
    }

    fn add_bias(&self, rows: &mut [f32]) {
        rows.chunks_exact_mut(self.b.len()).for_each(|r| r.iter_mut().zip(&self.b).for_each(|(x, b)| *x += b));
    }

    fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        let (mut xq, mut out) = (QVec::default(), vec![0f32; n * self.w.rows]);
        let x = widen(x, x.len() / n, self.w.cols);
        xq.quantize(&x);
        matmul_batch(&mut out, &self.w, &x, &xq, n);
        self.add_bias(&mut out);
        out
    }
}

impl Vision {
    pub fn load(g: &Gguf) -> Result<Vision> {
        let kind = g.get("clip.projector_type").and_then(Value::as_str).unwrap_or("?");
        if kind != "idefics3" {
            return Err(format!("image projector '{kind}' not supported (only 'idefics3', used by SmolVLM)").into());
        }
        let u = |k: &str| g.get_u64(&format!("clip.vision.{k}")).map(|v| v as usize);
        let (size, patch, dim) = (u("image_size")?, u("patch_size")?, u("embedding_length")?);
        let (heads, hidden, merge) = (u("attention.head_count")?, u("feed_forward_length")?, u("projector.scale_factor")?);
        // Pixels left over at the edge (384 = 27 x 14 + 6) are ignored, as in training.
        if patch == 0 || merge == 0 || heads == 0 || size < patch * merge || (size / patch) % merge != 0 || dim % heads != 0 || dim % 32 != 0 {
            return Err("bad vision configuration".into());
        }
        let out_dim = u("projection_dim")?;
        let merged = dim * merge * merge;
        let layers = (0..u("block_count")?).map(|l| {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            let square = |s: &str| Linear::load(g, &n(s), dim, dim);
            Ok(Layer {
                norm1: Norm::load(g, &n("ln1"), dim)?,
                qkv: [square("attn_q")?, square("attn_k")?, square("attn_v")?],
                out: square("attn_out")?,
                norm2: Norm::load(g, &n("ln2"), dim)?,
                // This file calls the first of the two layers "down" and the second "up".
                fc1: Linear::load(g, &n("ffn_down"), hidden, dim)?,
                fc2: Linear::load(g, &n("ffn_up"), dim, hidden)?,
            })
        });
        Ok(Vision {
            patch_w: floats(g, "v.patch_embd.weight", &[patch, patch, 3, dim])?,
            patch_b: floats(g, "v.patch_embd.bias", &[dim])?,
            pos: floats(g, "v.position_embd.weight", &[dim, (size / patch).pow(2)])?,
            layers: layers.collect::<Result<_>>()?,
            post: Norm::load(g, "v.post_ln", dim)?,
            project: to_q8_0(&floats(g, "mm.model.fc.weight", &[merged, out_dim])?, merged),
            eps: g.get("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f32).unwrap_or(1e-6),
            size,
            patch,
            dim,
            heads,
            merge,
            out_dim,
            seen: Mutex::default(),
        })
    }

    /// Vectors per picture.
    pub fn tokens(&self) -> usize {
        (self.size / self.patch / self.merge).pow(2)
    }

    // ANCHOR: encode_image
    /// `rgb`: size x size pixels, 3 bytes each, row by row. Returns `tokens()` rows of `out_dim`.
    pub fn encode(&self, rgb: &[u8]) -> Result<Vec<f32>> {
        if rgb.len() != self.size * self.size * 3 {
            return Err(format!("image must be {0}x{0} RGB ({1} bytes), got {2}", self.size, self.size * self.size * 3, rgb.len()).into());
        }
        let pixels: Vec<f32> = rgb.iter().map(|&b| b as f32 / 127.5 - 1.0).collect(); // 0..255 -> -1..1
        Ok(self.encode_pixels(&pixels))
    }

    /// `encode`, unless this picture was here recently. `hash` identifies its pixels.
    fn encode_once(&self, rgb: &[u8], hash: u64) -> Result<Arc<Vec<f32>>> {
        let find = |seen: &VecDeque<(u64, Arc<Vec<f32>>)>| seen.iter().find(|(h, _)| *h == hash).map(|(_, r)| r.clone());
        if let Some(rows) = find(&self.seen.lock().unwrap()) {
            return Ok(rows);
        }
        let rows = Arc::new(self.encode(rgb)?); // not under the lock: it takes a second
        let mut seen = self.seen.lock().unwrap();
        seen.push_back((hash, rows.clone()));
        if seen.len() > REMEMBER {
            seen.pop_front();
        }
        Ok(rows)
    }

    fn encode_pixels(&self, pixels: &[f32]) -> Vec<f32> {
        let (p, dim, side) = (self.patch, self.dim, self.size / self.patch);
        let n = side * side;
        // 1. Each patch's 16 x 16 x 3 numbers become one vector, plus a learned vector for its place.
        let mut x = vec![0f32; n * dim];
        x.par_chunks_exact_mut(dim).enumerate().for_each(|(t, out)| {
            let (row, col) = (t / side * p, t % side * p);
            let mut flat = Vec::with_capacity(3 * p * p);
            for c in 0..3 {
                for y in row..row + p {
                    flat.extend((col..col + p).map(|x| pixels[(y * self.size + x) * 3 + c]));
                }
            }
            for (d, o) in out.iter_mut().enumerate() {
                *o = ops::dot(&self.patch_w[d * flat.len()..][..flat.len()], &flat) + self.patch_b[d] + self.pos[t * dim + d];
            }
        });
        // 2. Transformer layers, like the language model's, except that every patch sees every other one.
        for l in &self.layers {
            let att = l.out.apply(&self.attention(l, &l.norm1.apply(&x, self.eps), n), n);
            x.iter_mut().zip(&att).for_each(|(x, d)| *x += d);
            let mut h = l.fc1.apply(&l.norm2.apply(&x, self.eps), n);
            h.par_iter_mut().with_min_len(4096).for_each(|v| *v = ops::gelu(*v));
            let h = l.fc2.apply(&h, n);
            x.iter_mut().zip(&h).for_each(|(x, d)| *x += d);
        }
        let x = self.post.apply(&x, self.eps);
        // 3. "Pixel shuffle": 4 x 4 neighbouring patches side by side make one long vector, and one
        //    matrix turns that into a vector the language model understands.
        let (m, out_side) = (self.merge, side / self.merge);
        let mut merged = Vec::with_capacity(x.len());
        for t in 0..out_side * out_side {
            let (row, col) = (t / out_side * m, t % out_side * m);
            for y in row..row + m {
                merged.extend_from_slice(&x[(y * side + col) * dim..][..m * dim]);
            }
        }
        let (mut xq, mut out) = (QVec::default(), vec![0f32; self.tokens() * self.out_dim]);
        xq.quantize(&merged);
        matmul_batch(&mut out, &self.project, &merged, &xq, self.tokens());
        out
    }
    // ANCHOR_END: encode_image

    fn attention(&self, l: &Layer, x: &[f32], n: usize) -> Vec<f32> {
        let (dim, hd) = (self.dim, self.dim / self.heads);
        let mut xq = QVec::default();
        xq.quantize(x);
        let [mut q, mut k, mut v] = [(); 3].map(|_| vec![0f32; n * dim]);
        let [wq, wk, wv] = &l.qkv;
        matmul_batch_fused(&mut [(&mut q, &wq.w), (&mut k, &wk.w), (&mut v, &wv.w)], x, &xq, n);
        wq.add_bias(&mut q);
        wk.add_bias(&mut k);
        wv.add_bias(&mut v);
        // All of a head's keys next to each other: every query reads all of them.
        let by_head = |m: &[f32]| -> Vec<f32> {
            (0..self.heads).flat_map(|h| (0..n).flat_map(move |t| &m[t * dim + h * hd..][..hd])).copied().collect()
        };
        let (k, v) = (by_head(&k), by_head(&v));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; n * dim];
        out.par_chunks_exact_mut(hd).enumerate().for_each(|(i, o)| {
            let (t, h) = (i / self.heads, i % self.heads);
            let qh = &q[t * dim + h * hd..][..hd];
            let (k, v) = (&k[h * n * hd..][..n * hd], &v[h * n * hd..][..n * hd]);
            let mut att: Vec<f32> = k.chunks_exact(hd).map(|k| ops::dot(qh, k) * scale).collect();
            softmax(&mut att);
            for (a, v) in att.iter().zip(v.chunks_exact(hd)) {
                o.iter_mut().zip(v).for_each(|(o, v)| *o += a * v);
            }
        });
        out
    }
}

// ANCHOR: splice
/// Token ids for a prompt with an `<image>` marker per picture, plus the pictures' vectors and places.
/// A picture's positions get ids no real token has, made from a hash of its pixels. So the prefix cache,
/// which compares ids, reuses a picture it has seen and never confuses two different ones.
pub fn splice(v: &Vision, tok: &Tokenizer, prompt: &str, pictures: &[Vec<u8>]) -> Result<(Vec<u32>, Vec<Embeds>)> {
    let id = |s: &str| tok.special_id(s).ok_or_else(|| format!("this model has no {s} token: is it a vision model?"));
    let (marker, edge, global) = (id("<image>")?, id("<fake_token_around_image>")?, id("<global-img>")?);
    let plain = tok.encode(prompt);
    let markers = plain.iter().filter(|&&t| t == marker).count();
    if markers != pictures.len() {
        return Err(format!("the prompt has {markers} <image> markers for {} pictures", pictures.len()).into());
    }
    let (mut ids, mut images) = (Vec::new(), Vec::new());
    let mut next = pictures.iter();
    for t in plain {
        if t != marker {
            ids.push(t);
            continue;
        }
        let rgb = next.next().expect("counted above");
        // shortcut: one view of the whole picture, squeezed to `size`. The original also adds up to 16 zoomed-in
        // tiles, which small print needs; each tile costs another run of the encoder.
        ids.extend([edge, global]);
        let mut h = crate::kv::chain_hash(0, &rgb.chunks(4).map(|c| c.iter().fold(0, |a, &b| a << 8 | b as u32)).collect::<Vec<_>>());
        images.push(Embeds { at: ids.len(), rows: v.encode_once(rgb, h)? });
        for _ in 0..v.tokens() {
            h = crate::kv::chain_hash(h, &[]);
            ids.push(h as u32 | IMAGE_ID);
        }
        ids.push(edge);
    }
    Ok((ids, images))
}

/// Set in the ids of picture positions. No vocabulary is this large.
pub const IMAGE_ID: u32 = 1 << 31;
// ANCHOR_END: splice

/// Reads a binary PPM ("P6") file, the simplest image format there is. The gateway sends raw pixels
/// instead, after decoding PNG and JPEG with Go's standard library.
pub fn read_ppm(bytes: &[u8]) -> Result<Vec<u8>> {
    let bad = "not a binary PPM (P6) with 8-bit colours and no comments";
    let mut at = 0;
    let mut word = || {
        while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        let start = at;
        while bytes.get(at).is_some_and(|b| !b.is_ascii_whitespace()) {
            at += 1;
        }
        std::str::from_utf8(&bytes[start..at]).unwrap_or("").to_string()
    };
    let (magic, w, h, max) = (word(), word().parse::<usize>(), word().parse::<usize>(), word());
    let (Ok(w), Ok(h), "P6", "255") = (w, h, magic.as_str(), max.as_str()) else { return Err(bad.into()) };
    let data = bytes.get(at + 1..).unwrap_or_default(); // exactly one whitespace byte before the pixels
    if w != h || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(data.len()) {
        return Err(format!("the PPM must be square and complete (it says {w}x{h})").into());
    }
    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SmolVLM2 2.2B has layers 4304 wide, which is not a multiple of 32.
    #[test]
    fn linear_takes_any_width() {
        let (rows, cols, n) = (16, 4304, 3);
        let num = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 50.0;
        let w: Vec<f32> = (0..rows * cols).map(num).collect();
        let x: Vec<f32> = (0..n * cols).map(|i| num(i * 7 + 3)).collect();
        let wide = cols.next_multiple_of(32);
        let l = Linear { w: to_q8_0(&widen(&w, cols, wide), wide), b: vec![0.5; rows] };
        let out = l.apply(&x, n);
        for t in 0..n {
            for r in 0..rows {
                let want = 0.5 + w[r * cols..][..cols].iter().zip(&x[t * cols..]).map(|(a, b)| a * b).sum::<f32>();
                assert!((out[t * rows + r] - want).abs() < 2.0, "{} vs {want}", out[t * rows + r]);
            }
        }
    }

    #[test]
    fn ppm_reader_checks_the_size() {
        let mut f = b"P6\n2 2\n255\n".to_vec();
        f.extend(1..=12u8);
        assert_eq!(read_ppm(&f).unwrap(), (1..=12u8).collect::<Vec<_>>());
        assert!(read_ppm(&f[..f.len() - 1]).is_err());
        assert!(read_ppm(b"P6 2 2").is_err());
        assert!(read_ppm(b"").is_err());
    }

    /// The same picture must get the same ids (so the prefix cache can reuse it), another one other ids.
    #[test]
    fn splice_gives_pictures_their_own_ids() {
        let dir = std::path::Path::new("../models");
        let (text, eyes) = (dir.join("SmolVLM-500M-Instruct-Q8_0.gguf"), dir.join("mmproj-SmolVLM-500M-Instruct-f16.gguf"));
        if !text.exists() || !eyes.exists() {
            return eprintln!("skipping: SmolVLM not found");
        }
        let tok = Tokenizer::from_gguf(&Gguf::open(&text).unwrap()).unwrap();
        let v = Vision::load(&Gguf::open(&eyes).unwrap()).unwrap();
        let (white, black) = (vec![255u8; v.size * v.size * 3], vec![0u8; v.size * v.size * 3]);
        let one = |p: &[u8]| splice(&v, &tok, "User:<image>Hi", &[p.to_vec()]).unwrap();
        let ((a, ia), (b, ib), (c, _)) = (one(&white), one(&white), one(&black));
        assert_eq!(a, b);
        assert!(Arc::ptr_eq(&ia[0].rows, &ib[0].rows), "the second time must not run the encoder");
        let at = ia[0].at;
        assert_eq!(a.len(), c.len());
        assert!((at..at + v.tokens()).all(|i| a[i] & IMAGE_ID != 0 && a[i] != c[i]));
        assert!(a[..at].iter().chain(&a[at + v.tokens()..]).all(|t| t & IMAGE_ID == 0));
        assert!(splice(&v, &tok, "User: no marker", &[white]).is_err());
    }

    // ANCHOR: vision_test
    /// A colour wheel through our encoder, against the numbers llama.cpp's `llama-mtmd-debug` prints for
    /// the same picture (`-p encode -n 512 --image rainbow`). It looks different everywhere, so mixed-up
    /// axes, colours or patches can't go unnoticed.
    #[test]
    fn encoder_matches_llamacpp() {
        // First and last three values of rows 0, 1, 2, 61, 62, 63, then the sum of everything.
        let want = [
            (0, [4.4142, 2.7471, -1.3334, 7.7013, -0.7292, 1.4693]),
            (1, [0.9281, -1.4524, 4.4193, 4.4545, -0.1066, 2.3377]),
            (2, [-1.2438, 2.8951, 3.0214, 8.5659, 1.2789, 1.1754]),
            (61, [0.8030, -0.8164, 1.9880, 4.8849, -1.5886, 3.4593]),
            (62, [1.4115, 1.5262, 1.0845, 3.6948, -2.4786, -0.8782]),
            (63, [-5.8799, 6.3952, -1.2594, 12.1967, -9.7891, 2.2402]),
        ];
        colour_wheel("mmproj-SmolVLM-500M-Instruct-f16.gguf", want, -9626.4);
    }

    /// The same for the bigger model's sizes: 384 pixels, 27 patches a side with 6 pixels left over, layers
    /// 4304 wide, 81 tokens. Reference: `-n 384`.
    #[test]
    fn big_encoder_matches_llamacpp() {
        let want = [
            (0, [-0.8872, -1.5146, -2.2823, 1.6220, -0.0266, -1.3017]),
            (1, [-2.2409, -1.3551, -3.2376, 3.3524, 0.0533, 0.9783]),
            (2, [-3.5876, -3.4781, -0.9782, 1.2896, 1.8132, 0.5525]),
            (78, [-0.7351, -0.4517, -0.5326, 0.3603, -0.1845, -0.3325]),
            (79, [-0.6867, -0.5668, -0.3945, 0.1168, -0.1812, -0.0351]),
            (80, [2.1244, -1.1454, -3.2826, -5.5625, 0.1057, -1.1642]),
        ];
        colour_wheel("mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf", want, 2197.4);
    }

    fn colour_wheel(file: &str, want: [(usize, [f32; 6]); 6], want_sum: f32) {
        let path = std::path::Path::new("../models").join(file);
        if !path.exists() {
            return eprintln!("skipping: {} not found", path.display());
        }
        let v = Vision::load(&Gguf::open(&path).unwrap()).unwrap();
        let (n, c) = (v.size, v.size as f32 / 2.0);
        let mut pixels = Vec::with_capacity(n * n * 3);
        for i in 0..n * n {
            let (dx, dy) = ((i % n) as f32 - c, (i / n) as f32 - c);
            let hue = (dy.atan2(dx) / (2.0 * std::f32::consts::PI)).rem_euclid(1.0) * 6.0;
            let sat = (dx.hypot(dy) / c.hypot(c)).min(1.0);
            let f = hue.fract();
            let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
            pixels.extend(match hue as usize % 6 {
                0 => [1.0, t, p],
                1 => [q, 1.0, p],
                2 => [p, 1.0, t],
                3 => [p, q, 1.0],
                4 => [t, p, 1.0],
                _ => [1.0, p, q],
            });
        }
        let out = v.encode_pixels(&pixels);
        assert_eq!(out.len(), v.tokens() * v.out_dim);
        let mut worst = 0f32;
        for (row, w) in want {
            let r = &out[row * v.out_dim..][..v.out_dim];
            for (a, b) in r[..3].iter().chain(&r[v.out_dim - 3..]).zip(w) {
                worst = worst.max((a - b).abs());
            }
        }
        let sum: f32 = out.iter().sum();
        eprintln!("{file}: largest difference {worst:.3}, sum {sum:.0} (llama.cpp: {want_sum:.0})");
        // Ours rounds weights and activations to int8, the reference uses f16.
        assert!(worst < 0.5 && (sum - want_sum).abs() < 200.0);
    }
    // ANCHOR_END: vision_test
}
