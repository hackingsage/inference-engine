//! The Llama transformer forward pass, one token at a time.
//!
//! Same architecture family as Llama 2/3, SmolLM2, TinyLlama, Mistral (without sliding window):
//!   x = embed(token)
//!   per layer:  x += Attention(RMSNorm(x))      (grouped-query attention, RoPE positions, KV cache)
//!               x += FFN(RMSNorm(x))            (SwiGLU: down(silu(gate(x)) * up(x)))
//!   logits = Output(RMSNorm(x))
//!
//! Read alongside Karpathy's llama2.c `forward()`; this is the same algorithm reading GGUF weights.

use crate::gguf::{DType, Gguf, Result, Value};
use crate::ops::{self, Weight, dequant_row, matmul, matmul_batch, matmul_fused, rmsnorm, softmax};
use crate::quant::QVec;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    /// The model's trained context length (we may allocate less: see `State::new`).
    pub max_ctx: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    /// RoPE rotates dimension i with i + head_dim/2 ("NeoX" style, Qwen2) instead of adjacent pairs.
    pub neox: bool,
}

pub(crate) struct Layer<'a> {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) wq: Weight<'a>,
    pub(crate) wk: Weight<'a>,
    pub(crate) wv: Weight<'a>,
    pub(crate) wo: Weight<'a>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) w_gate: Weight<'a>,
    pub(crate) w_up: Weight<'a>,
    pub(crate) w_down: Weight<'a>,
    /// Qwen2 adds a bias vector after the Q, K and V projections; Llama has none.
    pub(crate) qkv_bias: Option<[Vec<f32>; 3]>,
}

impl Layer<'_> {
    /// Add the Q/K/V biases (if any) to a batch of token rows.
    pub(crate) fn add_qkv_bias(&self, q: &mut [f32], k: &mut [f32], v: &mut [f32]) {
        let Some([bq, bk, bv]) = &self.qkv_bias else { return };
        for (rows, b) in [(q, bq), (k, bk), (v, bv)] {
            rows.chunks_exact_mut(b.len()).for_each(|r| r.iter_mut().zip(b).for_each(|(x, b)| *x += b));
        }
    }
}

pub struct Model<'a> {
    pub cfg: Config,
    pub(crate) tok_embd: Weight<'a>,
    pub(crate) layers: Vec<Layer<'a>>,
    pub(crate) out_norm: Vec<f32>,
    pub(crate) output: Weight<'a>,
    /// RoPE inverse frequency per dimension pair: theta^(-2i/head_dim) / freq_factor[i].
    pub(crate) rope_inv_freq: Vec<f32>,
}

/// Look up a 2-D weight and check its shape. GGUF dims are [cols, rows] (row length first).
fn weight<'a>(g: &'a Gguf, name: &str, rows: usize, cols: usize) -> Result<Weight<'a>> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if dims != [cols, rows] {
        return Err(format!("{name}: shape {dims:?}, expected [{cols}, {rows}]").into());
    }
    let dtype = DType::from_ggml(t.ggml_type).map_err(|e| format!("{name}: {e}"))?;
    Ok(Weight { dtype, rows, cols, row_bytes: dtype.bytes_for(cols)?, data: g.tensor_bytes(t)? })
}

/// Load a 1-D tensor (norm weights) fully into f32. They're tiny and read every token.
fn vector(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if t.dims != [len as u64] {
        return Err(format!("{name}: shape {:?}, expected [{len}]", t.dims).into());
    }
    let mut v = vec![0f32; len];
    dequant_row(DType::from_ggml(t.ggml_type)?, g.tensor_bytes(t)?, &mut v);
    Ok(v)
}

impl<'a> Model<'a> {
    pub fn load(g: &'a Gguf) -> Result<Model<'a>> {
        let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
        // Qwen2 is Llama plus Q/K/V biases and NeoX-style RoPE; the metadata keys use the arch name.
        if arch != "llama" && arch != "qwen2" {
            return Err(format!("architecture '{arch}' not supported (only 'llama' and 'qwen2')").into());
        }
        let u = |k: &str| g.get_u64(&format!("{arch}.{k}")).map(|v| v as usize);
        let f = |k: &str, default: f32| g.get(&format!("{arch}.{k}")).and_then(Value::as_f32).unwrap_or(default);

        // ANCHOR: load_shapes
        let dim = u("embedding_length")?;
        let n_heads = u("attention.head_count")?;
        let n_kv_heads = u("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = u("attention.key_length").unwrap_or(dim / n_heads);
        let vocab_size =
            g.tensor("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or("missing token_embd.weight")?
                as usize;
        if n_heads % n_kv_heads != 0 || head_dim % 2 != 0 {
            return Err("bad head configuration".into());
        }
        // ANCHOR_END: load_shapes
        let cfg = Config {
            dim,
            hidden_dim: u("feed_forward_length")?,
            n_layers: u("block_count")?,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_ctx: u("context_length")?,
            rope_theta: f("rope.freq_base", 10000.0),
            norm_eps: f("attention.layer_norm_rms_epsilon", 1e-5),
            neox: arch == "qwen2",
        };

        let (q_dim, kv_dim) = (n_heads * head_dim, n_kv_heads * head_dim);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            layers.push(Layer {
                attn_norm: vector(g, &n("attn_norm"), dim)?,
                wq: weight(g, &n("attn_q"), q_dim, dim)?,
                wk: weight(g, &n("attn_k"), kv_dim, dim)?,
                wv: weight(g, &n("attn_v"), kv_dim, dim)?,
                wo: weight(g, &n("attn_output"), dim, q_dim)?,
                ffn_norm: vector(g, &n("ffn_norm"), dim)?,
                w_gate: weight(g, &n("ffn_gate"), cfg.hidden_dim, dim)?,
                w_up: weight(g, &n("ffn_up"), cfg.hidden_dim, dim)?,
                w_down: weight(g, &n("ffn_down"), dim, cfg.hidden_dim)?,
                qkv_bias: match g.tensor(&format!("blk.{l}.attn_q.bias")) {
                    Some(_) => Some([
                        vector(g, &format!("blk.{l}.attn_q.bias"), q_dim)?,
                        vector(g, &format!("blk.{l}.attn_k.bias"), kv_dim)?,
                        vector(g, &format!("blk.{l}.attn_v.bias"), kv_dim)?,
                    ]),
                    None => None,
                },
            });
        }

        // ANCHOR: tied
        let tok_embd = weight(g, "token_embd.weight", vocab_size, dim)?;
        // Small models often "tie" input and output embeddings: no output.weight, reuse token_embd.
        let output = match g.tensor("output.weight") {
            Some(_) => weight(g, "output.weight", vocab_size, dim)?,
            None => tok_embd,
        };
        // ANCHOR_END: tied

        // Llama 3.x stores per-frequency scaling factors ("rope_freqs") for long-context RoPE.
        let factors = match g.tensor("rope_freqs.weight") {
            Some(_) => vector(g, "rope_freqs.weight", head_dim / 2)?,
            None => vec![1.0; head_dim / 2],
        };
        let rope_inv_freq =
            (0..head_dim / 2).map(|i| cfg.rope_theta.powf(-((2 * i) as f32) / head_dim as f32) / factors[i]).collect();

        Ok(Model { out_norm: vector(g, "output_norm.weight", dim)?, cfg, tok_embd, layers, output, rope_inv_freq })
    }

    /// Bytes of weights streamed from memory for one decode step (every matrix once, plus one
    /// embedding row). Divide memory bandwidth by this to get the decode-speed ceiling.
    pub fn bytes_per_token(&self) -> usize {
        let layer: usize = self
            .layers
            .iter()
            .map(|l| [l.wq, l.wk, l.wv, l.wo, l.w_gate, l.w_up, l.w_down].iter().map(|w| w.data.len()).sum::<usize>())
            .sum();
        layer + self.output.data.len() + self.tok_embd.row_bytes
    }

    /// Run one token at position `pos` through the network; returns logits (one score per vocab entry).
    /// Assumes positions 0..pos are already in the KV cache.
    // ANCHOR: forward
    pub fn forward<'s>(&self, s: &'s mut State, token: u32, pos: usize) -> &'s mut [f32] {
        let c = &self.cfg;
        let (hd, kv_dim) = (c.head_dim, c.n_kv_heads * c.head_dim);
        let kv_mul = c.n_heads / c.n_kv_heads; // query heads sharing one KV head (GQA)
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(pos < s.ctx, "position {pos} beyond allocated context {}", s.ctx);

        dequant_row(self.tok_embd.dtype, self.tok_embd.row(token as usize), &mut s.x);

        for (l, layer) in self.layers.iter().enumerate() {
            // ---- attention ----
            rmsnorm(&mut s.xb, &s.x, &layer.attn_norm, c.norm_eps);
            s.xq.quantize(&s.xb); // int8 copy of the input, shared by the next three matmuls (Part II)
            let cache_off = l * s.ctx * kv_dim + pos * kv_dim;
            // Q, K, V in one parallel region; K and V go straight into the cache.
            matmul_fused(
                &mut [
                    (&mut s.q, &layer.wq),
                    (&mut s.key_cache[cache_off..cache_off + kv_dim], &layer.wk),
                    (&mut s.value_cache[cache_off..cache_off + kv_dim], &layer.wv),
                ],
                &s.xb,
                &s.xq,
            );
            layer.add_qkv_bias(
                &mut s.q,
                &mut s.key_cache[cache_off..cache_off + kv_dim],
                &mut s.value_cache[cache_off..cache_off + kv_dim],
            );
            self.rope(&mut s.q, pos);
            self.rope(&mut s.key_cache[cache_off..cache_off + kv_dim], pos);

            // Each head attends over all cached positions 0..=pos. Heads are independent -> parallel.
            let t_att = ops::prof::time(ops::prof::ATTENTION);
            let layer_k = &s.key_cache[l * s.ctx * kv_dim..];
            let layer_v = &s.value_cache[l * s.ctx * kv_dim..];
            let q = &s.q;
            crate::threadpool::for_each_chunk2(&mut s.xb2, hd, &mut s.att, s.ctx, |h, out, att| {
                let qh = &q[h * hd..(h + 1) * hd];
                let kv_off = (h / kv_mul) * hd;
                for t in 0..=pos {
                    let k = &layer_k[t * kv_dim + kv_off..][..hd];
                    att[t] = ops::dot(qh, k) * scale;
                }
                softmax(&mut att[..=pos]);
                out.fill(0.0);
                for t in 0..=pos {
                    let v = &layer_v[t * kv_dim + kv_off..][..hd];
                    let a = att[t];
                    out.iter_mut().zip(v).for_each(|(o, vv)| *o += a * vv);
                }
            });
            drop(t_att);
            s.xq.quantize(&s.xb2);
            matmul(&mut s.xb, &layer.wo, &s.xb2, &s.xq);
            s.x.iter_mut().zip(&s.xb).for_each(|(x, d)| *x += d); // residual connection

            // ---- feed-forward (SwiGLU) ----
            rmsnorm(&mut s.xb, &s.x, &layer.ffn_norm, c.norm_eps);
            s.xq.quantize(&s.xb);
            matmul_fused(&mut [(&mut s.hb, &layer.w_gate), (&mut s.hb2, &layer.w_up)], &s.xb, &s.xq);
            ops::swiglu(&mut s.hb, &s.hb2);
            s.xq.quantize(&s.hb);
            matmul(&mut s.xb, &layer.w_down, &s.hb, &s.xq);
            s.x.iter_mut().zip(&s.xb).for_each(|(x, d)| *x += d);
        }

        rmsnorm(&mut s.xb, &s.x, &self.out_norm, c.norm_eps);
        s.xq.quantize(&s.xb);
        matmul(&mut s.logits, &self.output, &s.xb, &s.xq);
        &mut s.logits
    }
    // ANCHOR_END: forward

    // ANCHOR: prefill
    /// Batched prefill: run `tokens` (at positions start..start+len) through the network together,
    /// PREFILL_CHUNK tokens at a time. Same math as `forward`, but every matmul sees a whole chunk,
    /// so each weight is read once per chunk instead of once per token. Returns the logits of the
    /// last token only: earlier positions predict tokens we already know.
    pub fn forward_prefill<'s>(&self, s: &'s mut State, tokens: &[u32], start: usize) -> &'s mut [f32] {
        let c = &self.cfg;
        let (hd, q_dim, kv_dim) = (c.head_dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        let kv_mul = c.n_heads / c.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(!tokens.is_empty() && start + tokens.len() <= s.ctx, "prefill beyond allocated context");

        for (ci, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let n = chunk.len();
            let p0 = start + ci * PREFILL_CHUNK; // position of the chunk's first token
            // Chunk-sized scratch. Allocated per chunk: prefill is throughput-bound, and these
            // allocations are microseconds next to milliseconds of matmuls.
            let mut x = vec![0f32; n * c.dim];
            let mut xb = vec![0f32; n * c.dim];
            let (mut q, mut k, mut v) = (vec![0f32; n * q_dim], vec![0f32; n * kv_dim], vec![0f32; n * kv_dim]);
            let mut att_out = vec![0f32; n * q_dim];
            let (mut hb, mut hb2) = (vec![0f32; n * c.hidden_dim], vec![0f32; n * c.hidden_dim]);
            let mut xq = QVec::default();

            for (t, &tok) in chunk.iter().enumerate() {
                dequant_row(self.tok_embd.dtype, self.tok_embd.row(tok as usize), &mut x[t * c.dim..(t + 1) * c.dim]);
            }

            for (l, layer) in self.layers.iter().enumerate() {
                // ---- attention ----
                rmsnorm_rows(&mut xb, &x, &layer.attn_norm, c.norm_eps, c.dim);
                xq.quantize(&xb);
                matmul_batch(&mut q, &layer.wq, &xb, &xq, n);
                matmul_batch(&mut k, &layer.wk, &xb, &xq, n);
                matmul_batch(&mut v, &layer.wv, &xb, &xq, n);
                layer.add_qkv_bias(&mut q, &mut k, &mut v);
                let layer_off = l * s.ctx * kv_dim;
                for t in 0..n {
                    let pos = p0 + t;
                    self.rope(&mut q[t * q_dim..(t + 1) * q_dim], pos);
                    self.rope(&mut k[t * kv_dim..(t + 1) * kv_dim], pos);
                }
                // (biases were added right after the matmuls, before RoPE)
                // Write the whole chunk's K and V into the cache before anyone attends.
                let dst = layer_off + p0 * kv_dim..layer_off + (p0 + n) * kv_dim;
                s.key_cache[dst.clone()].copy_from_slice(&k);
                s.value_cache[dst].copy_from_slice(&v);

                // One task per (token, head). Token t may only see positions <= p0 + t: this
                // bound IS the causal mask, written as a loop limit instead of a -inf matrix.
                let (layer_k, layer_v) = (&s.key_cache[layer_off..], &s.value_cache[layer_off..]);
                let q = &q;
                att_out.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
                    let (t, h) = (i / c.n_heads, i % c.n_heads);
                    let last = p0 + t;
                    let qh = &q[t * q_dim + h * hd..][..hd];
                    let kv_off = (h / kv_mul) * hd;
                    let mut att: Vec<f32> =
                        (0..=last).map(|p| ops::dot(qh, &layer_k[p * kv_dim + kv_off..][..hd]) * scale).collect();
                    softmax(&mut att);
                    out.fill(0.0);
                    for (p, a) in att.iter().enumerate() {
                        let vv = &layer_v[p * kv_dim + kv_off..][..hd];
                        out.iter_mut().zip(vv).for_each(|(o, vv)| *o += a * vv);
                    }
                });
                xq.quantize(&att_out);
                matmul_batch(&mut xb, &layer.wo, &att_out, &xq, n);
                x.iter_mut().zip(&xb).for_each(|(x, d)| *x += d);

                // ---- feed-forward ----
                rmsnorm_rows(&mut xb, &x, &layer.ffn_norm, c.norm_eps, c.dim);
                xq.quantize(&xb);
                matmul_batch(&mut hb, &layer.w_gate, &xb, &xq, n);
                matmul_batch(&mut hb2, &layer.w_up, &xb, &xq, n);
                ops::swiglu(&mut hb, &hb2);
                xq.quantize(&hb);
                matmul_batch(&mut xb, &layer.w_down, &hb, &xq, n);
                x.iter_mut().zip(&xb).for_each(|(x, d)| *x += d);
            }
            // Keep the last token's residual stream for the output head.
            s.x.copy_from_slice(&x[(n - 1) * c.dim..]);
        }

        rmsnorm(&mut s.xb, &s.x, &self.out_norm, c.norm_eps);
        s.xq.quantize(&s.xb);
        matmul(&mut s.logits, &self.output, &s.xb, &s.xq);
        &mut s.logits
    }
    // ANCHOR_END: prefill

    /// Rotary position embedding: rotate each (even, odd) pair of a head's dimensions by an angle
    /// proportional to the position. The dot product q.k then depends only on the *relative* distance.
    /// GGUF's Llama converter permutes Q/K weights so adjacent pairs are rotated (llama.cpp "NORM" mode).
    // ANCHOR: rope
    pub(crate) fn rope(&self, v: &mut [f32], pos: usize) {
        if self.cfg.neox {
            // NeoX style: dimension i pairs with i + half (Qwen2's weights aren't permuted on conversion).
            let half = self.cfg.head_dim / 2;
            for head in v.chunks_exact_mut(self.cfg.head_dim) {
                for (i, &inv) in self.rope_inv_freq.iter().enumerate() {
                    let (sin, cos) = (pos as f32 * inv).sin_cos();
                    let (a, b) = (head[i], head[i + half]);
                    head[i] = a * cos - b * sin;
                    head[i + half] = a * sin + b * cos;
                }
            }
            return;
        }
        for head in v.chunks_exact_mut(self.cfg.head_dim) {
            for (pair, &inv) in head.chunks_exact_mut(2).zip(&self.rope_inv_freq) {
                let (sin, cos) = (pos as f32 * inv).sin_cos();
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * cos - b * sin;
                pair[1] = a * sin + b * cos;
            }
        }
    }
    // ANCHOR_END: rope
}

/// Activations and KV cache for one sequence. Allocated once and reused for every token.
// ANCHOR: state
/// Tokens per prefill chunk: bounds scratch memory (n x hidden_dim floats) and keeps the chunk's
/// int8 activations (n x dim bytes) inside the L2 cache while each weight row is reused.
pub const PREFILL_CHUNK: usize = 64;

/// RMSNorm applied to each `dim`-wide row of a token-major batch.
pub(crate) fn rmsnorm_rows(out: &mut [f32], x: &[f32], w: &[f32], eps: f32, dim: usize) {
    out.chunks_exact_mut(dim).zip(x.chunks_exact(dim)).for_each(|(o, xr)| rmsnorm(o, xr, w, eps));
}

pub struct State {
    pub ctx: usize,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>,
    logits: Vec<f32>,
    /// [layer][position][kv_dim]. The KV cache is why generation is O(n) per token instead of O(n^2).
    key_cache: Vec<f32>,
    value_cache: Vec<f32>,
    /// Which tokens are currently in the cache, so a new prompt can reuse a shared prefix.
    pub tokens: Vec<u32>,
    /// Scratch: the current matmul input quantized to int8 (see quant.rs).
    xq: QVec,
}
// ANCHOR_END: state

impl State {
    pub fn new(c: &Config, ctx: usize) -> State {
        let ctx = ctx.min(c.max_ctx);
        let kv = c.n_layers * ctx * c.n_kv_heads * c.head_dim;
        State {
            ctx,
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.n_heads * c.head_dim],
            q: vec![0.0; c.n_heads * c.head_dim],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            att: vec![0.0; c.n_heads * ctx],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; kv],
            value_cache: vec![0.0; kv],
            tokens: Vec::new(),
            xq: QVec::default(),
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        (self.key_cache.len() + self.value_cache.len()) * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    /// Batched prefill must compute the same logits as feeding tokens one by one.
    /// Uses the real model if it has been downloaded (see the book's setup chapter); skips otherwise.
    #[test]
    fn prefill_matches_token_by_token() {
        let path = std::path::Path::new("../models/smollm2-360m-instruct-q8_0.gguf");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        // 150 tokens: spans 3 chunks, so chunk boundaries and cross-chunk attention are exercised.
        let ids = tok.encode(&"Batched prefill must agree with the slow path. ".repeat(15));
        assert!(ids.len() > 2 * PREFILL_CHUNK, "{} tokens", ids.len());

        let mut a = State::new(&model.cfg, 512);
        let mut slow = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            slow = model.forward(&mut a, id, pos).to_vec();
        }
        let mut b = State::new(&model.cfg, 512);
        let fast = model.forward_prefill(&mut b, &ids, 0).to_vec();

        let max_diff = slow.iter().zip(&fast).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(argmax(&slow), argmax(&fast));
        assert!(max_diff < 1e-2, "max |logit diff| = {max_diff}");
        // Also check prefill can resume mid-sequence (prefix reuse path).
        let mut c = State::new(&model.cfg, 512);
        model.forward_prefill(&mut c, &ids[..100], 0);
        let resumed = model.forward_prefill(&mut c, &ids[100..], 100).to_vec();
        let d2 = slow.iter().zip(&resumed).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(d2 < 1e-2, "resumed max |logit diff| = {d2}");
        eprintln!("prefill vs token-by-token: max |logit diff| = {max_diff:.2e}, resumed = {d2:.2e}");
    }
}
