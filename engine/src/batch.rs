//! One forward pass over tokens from *many* sequences at once: the engine of continuous batching.
//!
//! `forward_prefill` (Part II) batched the tokens of one prompt. Here the batch is a mix: one new
//! token from each of eight chatting users, plus a 100-token chunk of someone's fresh prompt. Every
//! token sits at its own position in its own sequence, with its own block table into the paged cache.
//! The matmuls don't care: they see n token vectors and reuse each weight row n times. Only RoPE,
//! the KV-cache writes and attention need to know which sequence a token belongs to.

use crate::kv::{BLOCK, PagedKv};
use crate::model::{Model, rmsnorm_rows};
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
}
// ANCHOR_END: item

impl<'a> Model<'a> {
    // ANCHOR: forward_batch
    /// Run every item's tokens through the network together. Returns one row of `vocab_size` logits
    /// per item with `logits == true`, in item order.
    pub fn forward_batch(&self, kv: &mut PagedKv, items: &[Item]) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, q_dim, kv_dim) = (c.head_dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        let kv_mul = c.n_heads / c.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // Flatten: token t of the batch belongs to item who[t].0, at position who[t].1.
        let who: Vec<(usize, usize)> =
            items.iter().enumerate().flat_map(|(i, it)| (0..it.tokens.len()).map(move |j| (i, it.start + j))).collect();
        let n = who.len();
        for it in items {
            assert!((it.start + it.tokens.len()).div_ceil(BLOCK) <= it.blocks.len(), "block table too short");
        }

        let mut x = vec![0f32; n * c.dim];
        let mut xb = vec![0f32; n * c.dim];
        let (mut q, mut k, mut v) = (vec![0f32; n * q_dim], vec![0f32; n * kv_dim], vec![0f32; n * kv_dim]);
        let mut att_out = vec![0f32; n * q_dim];
        let (mut hb, mut hb2) = (vec![0f32; n * c.hidden_dim], vec![0f32; n * c.hidden_dim]);
        let mut xq = QVec::default();
        for (t, &tok) in items.iter().flat_map(|it| it.tokens).enumerate() {
            dequant_row(self.tok_embd.dtype, self.tok_embd.row(tok as usize), &mut x[t * c.dim..(t + 1) * c.dim]);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&mut xb, &x, &layer.attn_norm, c.norm_eps, c.dim);
            xq.quantize(&xb);
            matmul_batch_fused(&mut [(&mut q, &layer.wq), (&mut k, &layer.wk), (&mut v, &layer.wv)], &xb, &xq, n);
            layer.add_qkv_bias(&mut q, &mut k, &mut v);
            // RoPE at each token's own position, then write K/V into its sequence's block.
            for (t, &(i, pos)) in who.iter().enumerate() {
                self.rope(&mut q[t * q_dim..(t + 1) * q_dim], pos);
                self.rope(&mut k[t * kv_dim..(t + 1) * kv_dim], pos);
                let block = items[i].blocks[pos / BLOCK];
                kv.write(l, block, pos % BLOCK, &k[t * kv_dim..(t + 1) * kv_dim], &v[t * kv_dim..(t + 1) * kv_dim]);
            }

            // Attention, one task per (token, head). A token sees positions 0..=pos of *its own*
            // sequence, found through its block table. Other sequences in the batch are invisible.
            let t_att = ops::prof::time(ops::prof::ATTENTION);
            let (kv_ro, q) = (&*kv, &q);
            crate::threadpool::for_each_chunk(&mut att_out, hd, |idx, out| {
                let (t, h) = (idx / c.n_heads, idx % c.n_heads);
                let (i, pos) = who[t];
                let blocks = items[i].blocks;
                let qh = &q[t * q_dim + h * hd..][..hd];
                let kv_off = (h / kv_mul) * hd;
                let mut att: Vec<f32> = (0..=pos)
                    .map(|p| ops::dot(qh, &kv_ro.k(l, blocks[p / BLOCK], p % BLOCK)[kv_off..kv_off + hd]) * scale)
                    .collect();
                softmax(&mut att);
                out.fill(0.0);
                for (p, a) in att.iter().enumerate() {
                    let vv = &kv_ro.v(l, blocks[p / BLOCK], p % BLOCK)[kv_off..kv_off + hd];
                    out.iter_mut().zip(vv).for_each(|(o, vv)| *o += a * vv);
                }
            });
            drop(t_att);
            xq.quantize(&att_out);
            matmul_batch(&mut xb, &layer.wo, &att_out, &xq, n);
            x.iter_mut().zip(&xb).for_each(|(x, d)| *x += d);

            rmsnorm_rows(&mut xb, &x, &layer.ffn_norm, c.norm_eps, c.dim);
            xq.quantize(&xb);
            matmul_batch_fused(&mut [(&mut hb, &layer.w_gate), (&mut hb2, &layer.w_up)], &xb, &xq, n);
            ops::swiglu(&mut hb, &hb2);
            xq.quantize(&hb);
            matmul_batch(&mut xb, &layer.w_down, &hb, &xq, n);
            x.iter_mut().zip(&xb).for_each(|(x, d)| *x += d);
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
        logits
    }
    // ANCHOR_END: forward_batch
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
        // Llama (adjacent-pair RoPE) and Qwen2 (Q/K/V biases + NeoX RoPE) exercise different code.
        for name in ["smollm2-360m-instruct-q8_0.gguf", "qwen2.5-1.5b-instruct-q4_k_m.gguf"] {
            mixed_batch_case(name);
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

        let kv_dim = model.cfg.n_kv_heads * model.cfg.head_dim;
        let mut kv = PagedKv::new(32, model.cfg.n_layers, kv_dim);
        let blocks = |kv: &mut PagedKv, len: usize| (0..len.div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect::<Vec<_>>();
        let (ba, bb) = (blocks(&mut kv, a.len()), blocks(&mut kv, b.len()));
        // Split b in two steps to exercise resuming from the paged cache, like chunked prefill does.
        let split = 20;
        let step1 = model.forward_batch(
            &mut kv,
            &[
                Item { tokens: &a, start: 0, blocks: &ba, logits: true },
                Item { tokens: &b[..split], start: 0, blocks: &bb, logits: false },
            ],
        );
        let step2 = model.forward_batch(&mut kv, &[Item { tokens: &b[split..], start: split, blocks: &bb, logits: true }]);

        let vocab = model.cfg.vocab_size;
        assert_eq!(step1.len(), vocab, "only item a asked for logits in step 1");
        let max_diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        let (da, db) = (max_diff(&step1, &la), max_diff(&step2, &lb));
        eprintln!("mixed batch vs alone: max |logit diff| a = {da:.2e}, b = {db:.2e}");
        assert!(da < 1e-3 && db < 1e-3, "a {da}, b {db}");
    }
}
