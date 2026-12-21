//! The Llama transformer forward pass, one token at a time.
//!
//! Same architecture family as Llama 2/3, SmolLM2, TinyLlama, Mistral (without sliding window).:
//!   x = embed(token)
//!   per layer:  x += Attention(RMSNorm(x))      (grouped-query attention, RoPE positions, KV cache)
//!               x += FFN(RMSNorm(x))            (SwiGLU: down(silu(gate(x)) * up(x)))
//!   logits = Output(RMSNorm(x))
//!
//! Models that differ more (Gemma 3, Granite MoE, MiniCPM3) are loaded here too, but run in batch.rs.
//!
//! Read alongside Karpathy's llama2.c `forward()`; this is the same algorithm reading GGUF weights.

use crate::gguf::{DType, Gguf, Result, Value};
use crate::ops::{self, Weight, dequant_row, matmul, matmul_batch, matmul_fused, rmsnorm, softmax};
use crate::kv::{BLOCK, PagedKv};
use crate::mla::Mla;
use crate::quant::{QVec, q5_0_to_q8_0};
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
    // The rest is for architectures beyond Llama and Qwen2. `batch_only`: one of them is in use, and
    // only `forward_batch` knows how; `forward` and `forward_prefill` pass the work on to it.
    pub batch_only: bool,
    /// Fixed multipliers on the embeddings, each residual addition, attention scores and logits.
    pub embd_scale: f32,
    pub residual_scale: f32,
    pub att_scale: f32,
    pub logit_scale: f32,
    /// Mixture of experts: how many there are, and how many each token uses (0 = ordinary layers).
    pub n_experts: usize,
    pub n_experts_used: usize,
    /// Sliding-window attention: most layers see only this many recent positions (0 = all of them).
    pub window: usize,
    /// Gemma's feed-forward uses GELU where Llama's uses SiLU.
    pub gelu: bool,
    /// Floats per position in the K and V caches. Equal, except for MLA: the latent and the RoPE key.
    pub kv_k_dim: usize,
    pub kv_v_dim: usize,
    /// Dimensions of a head's output. Only MiniCPM3's differ from `head_dim`.
    pub value_dim: usize,
}

impl Config {
    /// Gemma 3's pattern: five layers with a window, then one that sees everything.
    pub(crate) fn windowed(&self, layer: usize) -> bool {
        self.window > 0 && layer % 6 != 5
    }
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
    /// Scores the experts for a token. Then w_gate, w_up and w_down stack every expert's rows.
    pub(crate) router: Option<Weight<'a>>,
    /// Gemma 3: RMSNorm on each head's Q and K, and on the attention and feed-forward outputs.
    pub(crate) qk_norm: Option<[Vec<f32>; 2]>,
    pub(crate) post_norm: Option<[Vec<f32>; 2]>,
    pub(crate) mla: Option<Mla<'a>>,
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
    /// Windowed layers may use their own, faster-turning frequencies.
    pub(crate) rope_inv_freq_window: Vec<f32>,
}

/// Look up a 2-D weight and check its shape. GGUF dims are [cols, rows] (row length first).
fn weight<'a>(g: &'a Gguf, name: &str, rows: usize, cols: usize) -> Result<Weight<'a>> {
    weight_stack(g, name, rows, cols, 0)
}

/// Like `weight`. With `stack > 0`: a 3-D tensor of that many matrices, returned as one tall matrix.
fn weight_stack<'a>(g: &'a Gguf, name: &str, rows: usize, cols: usize, stack: usize) -> Result<Weight<'a>> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    let want = if stack > 0 { vec![cols, rows, stack] } else { vec![cols, rows] };
    if dims != want {
        return Err(format!("{name}: shape {dims:?}, expected {want:?}").into());
    }
    let rows = rows * stack.max(1);
    let dtype = DType::from_ggml(t.ggml_type).map_err(|e| format!("{name}: {e}"))?;
    let w = Weight { dtype, rows, cols, row_bytes: dtype.bytes_for(cols)?, data: g.tensor_bytes(t)? };
    Ok(if dtype == DType::Q5_0 { q5_0_to_q8_0(&w) } else { w })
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
        const SUPPORTED: [&str; 5] = ["llama", "qwen2", "granitemoe", "gemma3", "minicpm3"];
        if !SUPPORTED.contains(&arch) {
            return Err(format!("architecture '{arch}' not supported (only {SUPPORTED:?})").into());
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
        let n_layers = u("block_count")?;
        // MLA caches a latent vector and a short RoPE key; `rot` = how many head dimensions are rotated.
        let mla = u("attention.kv_lora_rank").ok().filter(|&r| r > 0);
        let rot = if mla.is_some() { u("rope.dimension_count")? } else { head_dim };
        if rot == 0 || rot % 2 != 0 || rot > head_dim {
            return Err(format!("bad rope.dimension_count {rot}").into());
        }
        // MiniCPM3's constants aren't in its file; they are part of the architecture.
        let mini = arch == "minicpm3";
        let cfg = Config {
            dim,
            hidden_dim: u("feed_forward_length")?,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            // Past its original context, a LongRoPE model needs other factors than the ones we load.
            max_ctx: u("context_length")?.min(u("rope.scaling.original_context_length").unwrap_or(usize::MAX)),
            rope_theta: f("rope.freq_base", 10000.0),
            norm_eps: f("attention.layer_norm_rms_epsilon", 1e-5),
            neox: matches!(arch, "qwen2" | "gemma3" | "minicpm3"),
            batch_only: !matches!(arch, "llama" | "qwen2"),
            embd_scale: match arch {
                "gemma3" => (dim as f32).sqrt(),
                "minicpm3" => 12.0,
                _ => f("embedding_scale", 1.0),
            },
            residual_scale: if mini { 1.4 / (n_layers as f32).sqrt() } else { f("residual_scale", 1.0) },
            att_scale: f("attention.scale", 1.0 / (head_dim as f32).sqrt()),
            logit_scale: if mini { 256.0 / dim as f32 } else { 1.0 / f("logit_scale", 1.0) },
            n_experts: u("expert_count").unwrap_or(0),
            n_experts_used: u("expert_used_count").unwrap_or(0),
            window: u("attention.sliding_window").unwrap_or(0),
            gelu: arch == "gemma3",
            kv_k_dim: mla.unwrap_or(n_kv_heads * head_dim),
            kv_v_dim: if mla.is_some() { rot } else { n_kv_heads * head_dim },
            value_dim: if mla.is_some() { u("attention.value_length").unwrap_or(dim / n_heads) } else { head_dim },
        };
        if cfg.n_experts_used > cfg.n_experts || (cfg.n_experts > 0 && cfg.n_experts_used == 0) {
            return Err(format!("bad expert counts: {} of {}", cfg.n_experts_used, cfg.n_experts).into());
        }
        if !cfg.batch_only && (cfg.n_experts > 0 || mla.is_some()) {
            return Err(format!("architecture '{arch}' with experts or latent attention is not supported").into());
        }

        let (q_dim, kv_dim) = (n_heads * head_dim, n_kv_heads * head_dim);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let experts = cfg.n_experts;
            let stacked = if experts > 0 { "_exps" } else { "" };
            let ffn = |s: &str, rows, cols| weight_stack(g, &n(&format!("{s}{stacked}")), rows, cols, experts);
            let pair = |a: &str, b: &str, len| -> Result<_> { Ok(Some([vector(g, &n(a), len)?, vector(g, &n(b), len)?])) };
            let (wq, wk, wv, latent) = match mla {
                None => (
                    weight(g, &n("attn_q"), q_dim, dim)?,
                    weight(g, &n("attn_k"), kv_dim, dim)?,
                    weight(g, &n("attn_v"), kv_dim, dim)?,
                    None,
                ),
                Some(rank) => {
                    let q_rank = u("attention.q_lora_rank")?;
                    let wv = weight(g, &n("attn_kv_b"), n_heads * (head_dim - rot + cfg.value_dim), rank)?;
                    let mut up = vec![0f32; wv.rows * rank];
                    up.par_chunks_exact_mut(rank).enumerate().for_each(|(i, r)| dequant_row(wv.dtype, wv.row(i), r));
                    let m = Mla {
                        q_down: weight(g, &n("attn_q_a"), q_rank, dim)?,
                        q_norm: vector(g, &n("attn_q_a_norm"), q_rank)?,
                        latent_norm: vector(g, &n("attn_kv_a_norm"), rank)?,
                        up,
                    };
                    (weight(g, &n("attn_q_b"), q_dim, q_rank)?, weight(g, &n("attn_kv_a_mqa"), rank + rot, dim)?, wv, Some(m))
                }
            };
            layers.push(Layer {
                attn_norm: vector(g, &n("attn_norm"), dim)?,
                wq,
                wk,
                wv,
                wo: weight(g, &n("attn_output"), dim, n_heads * cfg.value_dim)?,
                ffn_norm: vector(g, &n("ffn_norm"), dim)?,
                w_gate: ffn("ffn_gate", cfg.hidden_dim, dim)?,
                w_up: ffn("ffn_up", cfg.hidden_dim, dim)?,
                w_down: ffn("ffn_down", dim, cfg.hidden_dim)?,
                qkv_bias: match g.tensor(&format!("blk.{l}.attn_q.bias")) {
                    Some(_) => Some([
                        vector(g, &format!("blk.{l}.attn_q.bias"), q_dim)?,
                        vector(g, &format!("blk.{l}.attn_k.bias"), kv_dim)?,
                        vector(g, &format!("blk.{l}.attn_v.bias"), kv_dim)?,
                    ]),
                    None => None,
                },
                router: if experts > 0 { Some(weight(g, &n("ffn_gate_inp"), experts, dim)?) } else { None },
                qk_norm: if arch == "gemma3" { pair("attn_q_norm", "attn_k_norm", head_dim)? } else { None },
                post_norm: if arch == "gemma3" { pair("post_attention_norm", "post_ffw_norm", dim)? } else { None },
                mla: latent,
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
        // LongRoPE models (MiniCPM3) have two sets; the short one is for contexts up to `max_ctx`.
        let factors = match ["rope_freqs.weight", "rope_factors_short.weight"].into_iter().find(|n| g.tensor(n).is_some()) {
            Some(name) => vector(g, name, rot / 2)?,
            None => vec![1.0; rot / 2],
        };
        let freqs = |theta: f32, slower: f32| -> Vec<f32> {
            (0..rot / 2).map(|i| theta.powf(-((2 * i) as f32) / rot as f32) / (factors[i] * slower)).collect()
        };
        // "Linear" scaling turns every angle this many times slower, to fit a longer context. Gemma 3 (4B
        // and up) does it on the layers that see everything, not on the windowed ones.
        let linear = g.get(&format!("{arch}.rope.scaling.type")).and_then(Value::as_str) == Some("linear");
        let slower = if linear { f("rope.scaling.factor", 1.0) } else { 1.0 };
        Ok(Model {
            out_norm: vector(g, "output_norm.weight", dim)?,
            rope_inv_freq: freqs(cfg.rope_theta, slower),
            rope_inv_freq_window: freqs(f("rope.freq_base_swa", if arch == "gemma3" { 10000.0 } else { cfg.rope_theta }), 1.0),
            cfg,
            tok_embd,
            layers,
            output,
        })
    }

    /// Bytes of weights streamed from memory for one decode step (every matrix once, plus one
    /// embedding row). Divide memory bandwidth by this to get the decode-speed ceiling.
    pub fn bytes_per_token(&self) -> usize {
        let layer: usize = self
            .layers
            .iter()
            .map(|l| {
                let size = |ws: &[Weight]| ws.iter().map(|w| w.data.len()).sum::<usize>();
                let ffn = size(&[l.w_gate, l.w_up, l.w_down]); // of all experts; a token reads only some
                let ffn = if self.cfg.n_experts > 0 { ffn / self.cfg.n_experts * self.cfg.n_experts_used } else { ffn };
                size(&[l.wq, l.wk, l.wv, l.wo]) + ffn
            })
            .sum();
        layer + self.output.data.len() + self.tok_embd.row_bytes
    }

    /// Run one token at position `pos` through the network; returns logits (one score per vocab entry).
    /// Assumes positions 0..pos are already in the KV cache.
    // ANCHOR: forward
    pub fn forward<'s>(&self, s: &'s mut State, token: u32, pos: usize) -> &'s mut [f32] {
        let c = &self.cfg;
        if c.batch_only {
            return self.forward_paged(s, &[token], pos);
        }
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
        if c.batch_only {
            return self.forward_paged(s, tokens, start);
        }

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

    /// `forward_prefill` for the architectures only `forward_batch` knows: same contract, paged cache.
    fn forward_paged<'s>(&self, s: &'s mut State, tokens: &[u32], start: usize) -> &'s mut [f32] {
        assert!(start + tokens.len() <= s.ctx, "position beyond allocated context {}", s.ctx);
        let (kv, blocks) = s.paged.as_mut().expect("State::new makes one for batch_only models");
        for (i, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let start = start + i * PREFILL_CHUNK;
            let last = (i + 1) * PREFILL_CHUNK >= tokens.len();
            let out = self.forward_batch(kv, &[crate::batch::Item { tokens: chunk, start, blocks, logits: last, images: &[] }]);
            if last {
                s.logits = out;
            }
        }
        &mut s.logits
    }

    /// Rotary position embedding: rotate each (even, odd) pair of a head's dimensions by an angle
    /// proportional to the position. The dot product q.k then depends only on the *relative* distance.
    /// GGUF's Llama converter permutes Q/K weights so adjacent pairs are rotated (llama.cpp "NORM" mode).
    // ANCHOR: rope
    pub(crate) fn rope(&self, v: &mut [f32], pos: usize) {
        self.rope_with(&self.rope_inv_freq, v, pos);
    }

    /// `rope` with these frequencies. `v`: one or more vectors of 2 x `inv_freq.len()` dimensions each.
    pub(crate) fn rope_with(&self, inv_freq: &[f32], v: &mut [f32], pos: usize) {
        let half = inv_freq.len();
        if self.cfg.neox {
            // NeoX style: dimension i pairs with i + half (Qwen2's weights aren't permuted on conversion).
            for head in v.chunks_exact_mut(2 * half) {
                for (i, &inv) in inv_freq.iter().enumerate() {
                    let (sin, cos) = (pos as f32 * inv).sin_cos();
                    let (a, b) = (head[i], head[i + half]);
                    head[i] = a * cos - b * sin;
                    head[i + half] = a * sin + b * cos;
                }
            }
            return;
        }
        for head in v.chunks_exact_mut(2 * half) {
            for (pair, &inv) in head.chunks_exact_mut(2).zip(inv_freq) {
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
    /// `batch_only` models use this instead of `key_cache` and `value_cache`: a paged cache, one sequence.
    paged: Option<(PagedKv, Vec<u32>)>,
}
// ANCHOR_END: state

impl State {
    pub fn new(c: &Config, ctx: usize) -> State {
        let ctx = ctx.min(c.max_ctx);
        let kv = if c.batch_only { 0 } else { c.n_layers * ctx * c.n_kv_heads * c.head_dim };
        let paged = c.batch_only.then(|| {
            let n = ctx.div_ceil(BLOCK);
            let mut kv = PagedKv::for_model(n, c);
            let blocks = (0..n).map(|_| kv.alloc().expect("sized just above")).collect();
            (kv, blocks)
        });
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
            paged,
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        (self.key_cache.len() + self.value_cache.len()) * 4 + self.paged.as_ref().map_or(0, |(kv, _)| kv.bytes())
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

    /// Gemma 3 4B turns its full layers' angles 8 times slower, and only those.
    #[test]
    fn gemma_4b_scales_only_its_full_layers() {
        let path = std::path::Path::new("../models/gemma-3-4b-it-Q4_K_M.gguf");
        if !path.exists() {
            return eprintln!("skipping: {} not found", path.display());
        }
        let g = Gguf::open(path).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!((m.rope_inv_freq[0], m.rope_inv_freq_window[0]), (1.0 / 8.0, 1.0));
    }
}
