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
use crate::ops::{self, Weight, dequant_row, matmul, rmsnorm, silu, softmax};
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
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Weight<'a>,
    wk: Weight<'a>,
    wv: Weight<'a>,
    wo: Weight<'a>,
    ffn_norm: Vec<f32>,
    w_gate: Weight<'a>,
    w_up: Weight<'a>,
    w_down: Weight<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    tok_embd: Weight<'a>,
    layers: Vec<Layer<'a>>,
    out_norm: Vec<f32>,
    output: Weight<'a>,
    /// RoPE inverse frequency per dimension pair: theta^(-2i/head_dim) / freq_factor[i].
    rope_inv_freq: Vec<f32>,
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
        if arch != "llama" {
            return Err(format!("architecture '{arch}' not supported (only 'llama')").into());
        }
        let u = |k: &str| g.get_u64(&format!("llama.{k}")).map(|v| v as usize);
        let f = |k: &str, default: f32| g.get(&format!("llama.{k}")).and_then(Value::as_f32).unwrap_or(default);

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
            matmul(&mut s.q, &layer.wq, &s.xb, &s.xq);
            let cache_off = l * s.ctx * kv_dim + pos * kv_dim;
            // Write K and V for this position straight into the cache.
            matmul(&mut s.key_cache[cache_off..cache_off + kv_dim], &layer.wk, &s.xb, &s.xq);
            matmul(&mut s.value_cache[cache_off..cache_off + kv_dim], &layer.wv, &s.xb, &s.xq);
            self.rope(&mut s.q, pos);
            self.rope(&mut s.key_cache[cache_off..cache_off + kv_dim], pos);

            // Each head attends over all cached positions 0..=pos. Heads are independent -> parallel.
            let layer_k = &s.key_cache[l * s.ctx * kv_dim..];
            let layer_v = &s.value_cache[l * s.ctx * kv_dim..];
            let q = &s.q;
            s.xb2.par_chunks_mut(hd).zip(s.att.par_chunks_mut(s.ctx)).enumerate().for_each(|(h, (out, att))| {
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
            s.xq.quantize(&s.xb2);
            matmul(&mut s.xb, &layer.wo, &s.xb2, &s.xq);
            s.x.iter_mut().zip(&s.xb).for_each(|(x, d)| *x += d); // residual connection

            // ---- feed-forward (SwiGLU) ----
            rmsnorm(&mut s.xb, &s.x, &layer.ffn_norm, c.norm_eps);
            s.xq.quantize(&s.xb);
            matmul(&mut s.hb, &layer.w_gate, &s.xb, &s.xq);
            matmul(&mut s.hb2, &layer.w_up, &s.xb, &s.xq);
            s.hb.iter_mut().zip(&s.hb2).for_each(|(g, u)| *g = silu(*g) * u);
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

    /// Rotary position embedding: rotate each (even, odd) pair of a head's dimensions by an angle
    /// proportional to the position. The dot product q.k then depends only on the *relative* distance.
    /// GGUF's Llama converter permutes Q/K weights so adjacent pairs are rotated (llama.cpp "NORM" mode).
    // ANCHOR: rope
    fn rope(&self, v: &mut [f32], pos: usize) {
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
