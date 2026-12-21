//! One forward pass over tokens from *many* sequences at once: the engine of continuous batching.
//!
//! `forward_prefill` (Part II) batched the tokens of one prompt. Here the batch is a mix: one new
//! token from each of eight chatting users, plus a 100-token chunk of someone's fresh prompt. Every
//! token sits at its own position in its own sequence, with its own block table into the paged cache.
//! The matmuls don't care: they see n token vectors and reuse each weight row n times. Only RoPE,
//! the KV-cache writes and attention need to know which sequence a token belongs to.

use crate::kv::{BLOCK, PagedKv};
use crate::mla::Mla;
use crate::model::{Layer, Model, rmsnorm_rows};
use crate::ops::{self, dequant_row, matmul_batch, matmul_batch_fused, softmax};
use crate::quant::QVec;

// ANCHOR: item
/// One sequence's share of a batch step: `tokens` go at positions `start..start + tokens.len()`.
pub struct Item<'a> {
    pub tokens: &'a [u32],
    pub start: usize,
    /// Physical cache block for each 16 positions of this sequence (must cover every new position).
    pub blocks: &'a [u32],
    /// Return logits for the last token? Only when these tokens reach the end of what we know:
    /// a middle chunk of a long prompt predicts nothing we need.
    pub logits: bool,
    /// Pictures in this sequence. Their positions take these vectors instead of a token's embedding.
    pub images: &'a [Embeds],
}
// ANCHOR_END: item

/// Ready-made input vectors for positions `at..`, one `dim`-wide row each.
#[derive(Clone)]
pub struct Embeds {
    pub at: usize,
    pub rows: std::sync::Arc<Vec<f32>>,
}

impl<'a> Model<'a> {
    // ANCHOR: forward_batch
    /// Run every item's tokens through the network together. Returns one row of `vocab_size` logits
    /// per item with `logits == true`, in item order.
    pub fn forward_batch(&self, kv: &mut PagedKv, items: &[Item]) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, q_dim) = (c.head_dim, c.n_heads * c.head_dim);
        let kv_mul = c.n_heads / c.n_kv_heads;

        // Flatten: token t of the batch belongs to item who[t].0, at position who[t].1.
        let who: Vec<(usize, usize)> =
            items.iter().enumerate().flat_map(|(i, it)| (0..it.tokens.len()).map(move |j| (i, it.start + j))).collect();
        let n = who.len();
        for it in items {
            assert!((it.start + it.tokens.len()).div_ceil(BLOCK) <= it.blocks.len(), "block table too short");
        }

        let mut x = vec![0f32; n * c.dim];
        let mut xb = vec![0f32; n * c.dim];
        let (kd, vd) = (c.kv_k_dim, c.kv_v_dim);
        let (mut q, mut k, mut v) = (vec![0f32; n * q_dim], vec![0f32; n * kd], vec![0f32; n * vd]);
        let mut att_out = vec![0f32; n * c.n_heads * c.value_dim];
        let (mut hb, mut hb2) = (vec![0f32; n * c.hidden_dim], vec![0f32; n * c.hidden_dim]);
        let mut xq = QVec::default();
        for ((row, &tok), &(i, pos)) in x.chunks_exact_mut(c.dim).zip(items.iter().flat_map(|it| it.tokens)).zip(&who) {
            match items[i].images.iter().find(|e| (e.at..e.at + e.rows.len() / c.dim).contains(&pos)) {
                Some(e) => row.copy_from_slice(&e.rows[(pos - e.at) * c.dim..][..c.dim]),
                None => {
                    dequant_row(self.tok_embd.dtype, self.tok_embd.row(tok as usize), row);
                    if c.embd_scale != 1.0 {
                        row.iter_mut().for_each(|v| *v *= c.embd_scale);
                    }
                }
            }
        }
        // Where a layer's output joins the residual stream.
        let add = |x: &mut [f32], d: &mut [f32], norm: Option<&Vec<f32>>| {
            if let Some(w) = norm {
                let raw = d.to_vec();
                rmsnorm_rows(d, &raw, w, c.norm_eps, c.dim);
            }
            x.iter_mut().zip(&*d).for_each(|(x, d)| *x += c.residual_scale * d);
        };

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&mut xb, &x, &layer.attn_norm, c.norm_eps, c.dim);
            xq.quantize(&xb);
            if let Some(m) = &layer.mla {
                self.latent_qkv(m, layer, &xb, &xq, &mut q, &mut k, &mut v, n);
            } else {
                matmul_batch_fused(&mut [(&mut q, &layer.wq), (&mut k, &layer.wk), (&mut v, &layer.wv)], &xb, &xq, n);
                layer.add_qkv_bias(&mut q, &mut k, &mut v);
            }
            if let Some([q_norm, k_norm]) = &layer.qk_norm {
                for (rows, w) in [(&mut q, q_norm), (&mut k, k_norm)] {
                    let raw = rows.clone();
                    rmsnorm_rows(rows, &raw, w, c.norm_eps, hd);
                }
            }
            // RoPE at each token's own position, then write K/V into its sequence's block.
            let window = if c.windowed(l) { c.window } else { usize::MAX };
            let freqs = if c.windowed(l) { &self.rope_inv_freq_window } else { &self.rope_inv_freq };
            for (t, &(i, pos)) in who.iter().enumerate() {
                let (q, k) = (&mut q[t * q_dim..][..q_dim], &mut k[t * kd..][..kd]);
                let v = &mut v[t * vd..][..vd];
                if layer.mla.is_some() {
                    // Only the last `vd` dimensions of a head carry the position; its key is stored as "v".
                    q.chunks_exact_mut(hd).for_each(|head| self.rope_with(freqs, &mut head[hd - vd..], pos));
                    self.rope_with(freqs, v, pos);
                } else {
                    self.rope_with(freqs, q, pos);
                    self.rope_with(freqs, k, pos);
                }
                kv.write(l, items[i].blocks[pos / BLOCK], pos % BLOCK, k, v);
            }

            // Attention, one task per (token, head). A token sees its *own* sequence up to itself (at most
            // `window` positions), found through its block table. Other sequences are invisible.
            let t_att = ops::prof::time(ops::prof::ATTENTION);
            let (kv_ro, q) = (&*kv, &q);
            crate::threadpool::for_each_chunk(&mut att_out, c.value_dim, |idx, out| {
                let (t, h) = (idx / c.n_heads, idx % c.n_heads);
                let (i, pos) = who[t];
                let blocks = items[i].blocks;
                let qh = &q[t * q_dim + h * hd..][..hd];
                if let Some(m) = &layer.mla {
                    return crate::mla::attend(c, m, kv_ro, l, blocks, pos, h, qh, out);
                }
                let kv_off = (h / kv_mul) * hd;
                let first = (pos + 1).saturating_sub(window);
                let mut att: Vec<f32> = (first..=pos)
                    .map(|p| ops::dot(qh, &kv_ro.k(l, blocks[p / BLOCK], p % BLOCK)[kv_off..kv_off + hd]) * c.att_scale)
                    .collect();
                softmax(&mut att);
                out.fill(0.0);
                for (p, a) in (first..).zip(&att) {
                    let vv = &kv_ro.v(l, blocks[p / BLOCK], p % BLOCK)[kv_off..kv_off + hd];
                    out.iter_mut().zip(vv).for_each(|(o, vv)| *o += a * vv);
                }
            });
            drop(t_att);
            let [att_norm, ffn_norm] = layer.post_norm.as_ref().map_or([None, None], |[a, f]| [Some(a), Some(f)]);
            xq.quantize(&att_out);
            matmul_batch(&mut xb, &layer.wo, &att_out, &xq, n);
            add(&mut x, &mut xb, att_norm);

            rmsnorm_rows(&mut xb, &x, &layer.ffn_norm, c.norm_eps, c.dim);
            if let Some(router) = &layer.router {
                let input = xb.clone();
                crate::moe::moe_ffn(c, layer, router, &input, &mut xb, n);
            } else {
                xq.quantize(&xb);
                matmul_batch_fused(&mut [(&mut hb, &layer.w_gate), (&mut hb2, &layer.w_up)], &xb, &xq, n);
                if c.gelu { ops::geglu(&mut hb, &hb2) } else { ops::swiglu(&mut hb, &hb2) }
                xq.quantize(&hb);
                matmul_batch(&mut xb, &layer.w_down, &hb, &xq, n);
            }
            add(&mut x, &mut xb, ffn_norm);
        }

        // Output head only for the tokens whose prediction we'll actually sample.
        let mut last = 0;
        let mut rows = Vec::new();
        for it in items {
            last += it.tokens.len();
            if it.logits {
                rows.extend_from_slice(&x[(last - 1) * c.dim..last * c.dim]);
            }
        }
        let m = rows.len() / c.dim;
        if m == 0 {
            return Vec::new();
        }
        let mut normed = vec![0f32; rows.len()];
        rmsnorm_rows(&mut normed, &rows, &self.out_norm, c.norm_eps, c.dim);
        xq.quantize(&normed);
        let mut logits = vec![0f32; m * c.vocab_size];
        matmul_batch(&mut logits, &self.output, &normed, &xq, m);
        if c.logit_scale != 1.0 {
            logits.iter_mut().for_each(|v| *v *= c.logit_scale);
        }
        logits
    }
    // ANCHOR_END: forward_batch

    /// MLA's version of "compute Q, K and V": `k` gets each token's normalized latent vector, `v` its
    /// RoPE key. Both are what the cache stores; `mla::attend` takes them from there.
    #[allow(clippy::too_many_arguments)]
    fn latent_qkv(&self, m: &Mla, layer: &Layer, x: &[f32], xq: &QVec, q: &mut [f32], k: &mut [f32], v: &mut [f32], n: usize) {
        let c = &self.cfg;
        let (latent, rot, rank) = (c.kv_k_dim, c.kv_v_dim, m.q_norm.len());
        let (mut small, mut packed) = (vec![0f32; n * rank], vec![0f32; n * (latent + rot)]);
        matmul_batch_fused(&mut [(&mut small, &m.q_down), (&mut packed, &layer.wk)], x, xq, n);
        let mut normed = vec![0f32; small.len()];
        rmsnorm_rows(&mut normed, &small, &m.q_norm, c.norm_eps, rank);
        let mut sq = QVec::default();
        sq.quantize(&normed);
        matmul_batch(q, &layer.wq, &normed, &sq, n);
        for (t, row) in packed.chunks_exact(latent + rot).enumerate() {
            crate::ops::rmsnorm(&mut k[t * latent..][..latent], &row[..latent], &m.latent_norm, c.norm_eps);
            v[t * rot..][..rot].copy_from_slice(&row[latent..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::model::State;
    use crate::tokenizer::Tokenizer;

    /// Batching sequences together must not change any sequence's logits: compare two prompts run
    /// in ONE batch against each run alone through Part II's forward_prefill.
    #[test]
    fn mixed_batch_matches_separate_runs() {
        // Each of these exercises different code: Llama, Qwen2 (biases + NeoX RoPE), mixture of experts,
        // sliding window, latent attention.
        for name in [
            "smollm2-360m-instruct-q8_0.gguf",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf",
            "gemma-3-1b-it-Q4_K_M.gguf",
            "gemma-3-4b-it-Q4_K_M.gguf",
            "minicpm3-4b-q4_k_m.gguf",
        ] {
            // How many tokens an expert gets depends on the whole batch, and the tile kernels (2 or more
            // tokens) round their last digit differently from the single-token ones. Off for the experts,
            // so that this compares the logic and nothing else.
            crate::ops::set_blocked(!name.starts_with("granite"));
            mixed_batch_case(name);
            crate::ops::set_blocked(true);
        }
    }

    fn mixed_batch_case(name: &str) {
        let path = std::path::Path::new("../models").join(name);
        let path = path.as_path();
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let a = tok.encode("The quick brown fox jumps over the lazy dog.");
        let b = tok.encode(&"A much longer prompt that spans more than one cache block. ".repeat(3));

        let alone = |ids: &[u32]| {
            let mut s = State::new(&model.cfg, 256);
            model.forward_prefill(&mut s, ids, 0).to_vec()
        };
        let (la, lb) = (alone(&a), alone(&b));

        let mut kv = PagedKv::for_model(32, &model.cfg);
        let blocks = |kv: &mut PagedKv, len: usize| (0..len.div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect::<Vec<_>>();
        let (ba, bb) = (blocks(&mut kv, a.len()), blocks(&mut kv, b.len()));
        // Split b in two steps to exercise resuming from the paged cache, like chunked prefill does.
        let split = 20;
        let step1 = model.forward_batch(
            &mut kv,
            &[
                Item { tokens: &a, start: 0, blocks: &ba, logits: true, images: &[] },
                Item { tokens: &b[..split], start: 0, blocks: &bb, logits: false, images: &[] },
            ],
        );
        let step2 = model.forward_batch(&mut kv, &[Item { tokens: &b[split..], start: split, blocks: &bb, logits: true, images: &[] }]);

        let vocab = model.cfg.vocab_size;
        assert_eq!(step1.len(), vocab, "only item a asked for logits in step 1");
        let max_diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        let (da, db) = (max_diff(&step1, &la), max_diff(&step2, &lb));
        eprintln!("{name}: mixed batch vs alone: max |logit diff| a = {da:.2e}, b = {db:.2e}");
        assert!(da < 1e-3 && db < 1e-3, "a {da}, b {db}");
    }
}
