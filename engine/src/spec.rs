//! Speculative decoding (Leviathan et al. 2023, "Fast Inference from Transformers via Speculative
//! Decoding"): a small *draft* model guesses the next k tokens one by one, then the big *target* model
//! checks all k in ONE batched forward pass. Every guess the target agrees with is a token we got
//! for the price of a draft step plus a share of one batched step.
//!
//! The acceptance rule guarantees the output has exactly the target's distribution: with temperature 0
//! the text is identical to plain greedy decoding (tested), and with sampling each kept token is drawn
//! from the target's distribution (tested statistically). The draft only changes the *speed*.

use std::time::Instant;

use crate::batch::Item;
use crate::generate::{GenParams, Stats};
use crate::gguf::Result;
use crate::kv::{BLOCK, PagedKv};
use crate::model::Model;
use crate::ops::softmax;
use crate::tokenizer::{Tokenizer, Utf8Stream};

#[derive(Debug, Default)]
pub struct SpecStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
}

/// One model with its own KV cache: the draft and the target each keep their own.
struct Runner<'m, 'a> {
    model: &'m Model<'a>,
    kv: PagedKv,
    blocks: Vec<u32>,
    /// tokens[..computed] have K/V in this model's cache.
    computed: usize,
}

impl<'m, 'a> Runner<'m, 'a> {
    fn new(model: &'m Model<'a>, ctx: usize) -> Runner<'m, 'a> {
        let c = &model.cfg;
        let n_blocks = ctx.div_ceil(BLOCK);
        let mut kv = PagedKv::new(n_blocks, c.n_layers, c.n_kv_heads * c.head_dim);
        let blocks = (0..n_blocks).map(|_| kv.alloc().expect("sized above")).collect();
        Runner { model, kv, blocks, computed: 0 }
    }

    /// Run `tokens[from..]` through the model (positions continue from `from`), returning logits for
    /// the last `want` positions, one row each. Rows for earlier positions are skipped (not computed).
    fn run(&mut self, tokens: &[u32], from: usize, want: usize) -> Vec<f32> {
        let new = &tokens[from..];
        let split = new.len() - want; // everything before `split` needs no logits
        let mut items = Vec::new();
        if split > 0 {
            items.push(Item { tokens: &new[..split], start: from, blocks: &self.blocks, logits: false });
        }
        // One single-token item per position we want logits for: forward_batch returns one row per item.
        for (i, t) in new[split..].chunks(1).enumerate() {
            items.push(Item { tokens: t, start: from + split + i, blocks: &self.blocks, logits: true });
        }
        let out = self.model.forward_batch(&mut self.kv, &items);
        self.computed = tokens.len();
        out
    }
}

/// Probabilities at temperature T (greedy callers just use argmax on the logits instead).
fn probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    let mut p: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
    softmax(&mut p);
    p
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

fn sample(p: &[f32], u: f32) -> u32 {
    let mut cum = 0.0;
    for (i, &x) in p.iter().enumerate() {
        cum += x;
        if u < cum {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}

// ANCHOR: accept
/// The speculative-sampling rule. The draft proposed `x` with probability q[x]; the target says p[x].
/// Keep x with probability min(1, p[x] / q[x]). Otherwise draw a replacement from the leftover mass
/// max(0, p - q), renormalized. Kept + replaced tokens together are distributed exactly as p.
/// Returns (accepted, token).
pub fn accept_or_resample(p: &[f32], q: &[f32], x: u32, u_accept: f32, u_resample: f32) -> (bool, u32) {
    let (px, qx) = (p[x as usize], q[x as usize]);
    if qx > 0.0 && u_accept < (px / qx).min(1.0) {
        return (true, x);
    }
    let residual: Vec<f32> = p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)).collect();
    let total: f32 = residual.iter().sum();
    if total <= 0.0 {
        return (false, sample(p, u_resample)); // p == q up to rounding: any draw from p is correct
    }
    (false, sample(&residual, u_resample * total))
}
// ANCHOR_END: accept

/// xorshift64*, as in the main sampler.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }
}

// ANCHOR: generate
/// Generate with `draft` proposing `k` tokens per round and `target` verifying them in one pass.
/// Temperature 0 = greedy (identical output to plain greedy); top_p is ignored in this mode.
pub fn generate_speculative(
    target: &Model,
    draft: &Model,
    tok: &Tokenizer,
    prompt: &str,
    params: &GenParams,
    k: usize,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<(Stats, SpecStats)> {
    let mut tokens = tok.encode(prompt);
    let n_prompt = tokens.len();
    let ctx = (n_prompt + params.max_tokens + k + 1).min(target.cfg.max_ctx).min(draft.cfg.max_ctx);
    if n_prompt + 1 >= ctx {
        return Err("prompt too long for the context".into());
    }
    let (mut tgt, mut dft) = (Runner::new(target, ctx), Runner::new(draft, ctx));
    let greedy = params.temperature <= 0.0;
    let mut rng = Rng(params.seed.max(1));
    let (mut stats, mut spec) = (Stats { prompt_tokens: n_prompt, ..Default::default() }, SpecStats::default());
    let mut utf8 = Utf8Stream::default();

    let t0 = Instant::now();
    // Prefill both models; the target's last-position logits give the first new token.
    let first = tgt.run(&tokens, 0, 1);
    dft.run(&tokens[..n_prompt - 1], 0, 0);
    let mut next = if greedy { argmax(&first) } else { sample(&probs(&first, params.temperature), rng.next()) };
    stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    stats.finish_reason = "length";
    'outer: loop {
        // `next` is decided (by the target) but not yet emitted or in either cache.
        for t in [next] {
            if tok.eog.contains(&t) {
                stats.finish_reason = "stop";
                break 'outer;
            }
            tokens.push(t);
            stats.completion_tokens += 1;
            let text = utf8.push(&tok.decode_bytes(t));
            if !text.is_empty() && !on_text(&text) {
                stats.finish_reason = "stop";
                break 'outer;
            }
        }
        let budget = params.max_tokens.saturating_sub(stats.completion_tokens).min(ctx - tokens.len() - 1);
        if budget == 0 {
            break;
        }
        let k = k.min(budget);

        // 1. Draft k tokens, one at a time (catching the draft's cache up first).
        let base = tokens.len();
        let mut proposals = Vec::with_capacity(k);
        let mut q = Vec::with_capacity(k);
        let mut seq = tokens.clone();
        for _ in 0..k {
            let from = dft.computed;
            let logits = dft.run(&seq, from, 1);
            let x = if greedy {
                argmax(&logits)
            } else {
                let p = probs(&logits, params.temperature);
                let x = sample(&p, rng.next());
                q.push(p);
                x
            };
            proposals.push(x);
            seq.push(x);
        }

        // 2. Verify: one target pass over the unseen context plus all k proposals, logits for k+1 positions.
        let from = tgt.computed;
        let rows = tgt.run(&seq, from, k + 1);
        let vocab = target.cfg.vocab_size;
        let row = |j: usize| &rows[j * vocab..(j + 1) * vocab];

        // 3. Accept the longest agreeing prefix; the first disagreement is replaced by the target's choice.
        spec.rounds += 1;
        spec.proposed += k;
        let mut accepted = 0;
        let mut replacement = None;
        for (j, &x) in proposals.iter().enumerate() {
            let (ok, t) = if greedy {
                let best = argmax(row(j));
                (best == x, best)
            } else {
                accept_or_resample(&probs(row(j), params.temperature), &q[j], x, rng.next(), rng.next())
            };
            if !ok {
                replacement = Some(t);
                break;
            }
            accepted += 1;
        }
        spec.accepted += accepted;
        // Emit accepted proposals (all but the last go straight out; `next` carries the final one).
        for &t in &proposals[..accepted] {
            if tok.eog.contains(&t) {
                stats.finish_reason = "stop";
                break 'outer;
            }
            tokens.push(t);
            stats.completion_tokens += 1;
            let text = utf8.push(&tok.decode_bytes(t));
            if (!text.is_empty() && !on_text(&text)) || stats.completion_tokens >= params.max_tokens {
                if stats.completion_tokens < params.max_tokens {
                    stats.finish_reason = "stop";
                }
                break 'outer;
            }
        }
        next = match replacement {
            Some(t) => t,
            // All k accepted: the target's row k is a free extra ("bonus") token.
            None if greedy => argmax(row(k)),
            None => sample(&probs(row(k), params.temperature), rng.next()),
        };
        // Rejected positions' K/V are simply overwritten later: rewind the "computed" marks.
        tgt.computed = base + accepted;
        dft.computed = dft.computed.min(base + accepted);
    }
    stats.decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
    Ok((stats, spec))
}
// ANCHOR_END: generate

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{GenParams, generate};
    use crate::gguf::Gguf;
    use crate::model::State;

    /// Speculative sampling must reproduce the target distribution exactly, whatever the draft says.
    #[test]
    fn accept_rule_preserves_target_distribution() {
        let p = [0.5f32, 0.3, 0.2, 0.0];
        let q = [0.1f32, 0.1, 0.4, 0.4]; // a bad draft: likes tokens the target dislikes
        let mut rng = Rng(7);
        let mut counts = [0usize; 4];
        let n = 200_000;
        for _ in 0..n {
            let x = sample(&q, rng.next());
            let (_, t) = accept_or_resample(&p, &q, x, rng.next(), rng.next());
            counts[t as usize] += 1;
        }
        for (i, &c) in counts.iter().enumerate() {
            let f = c as f32 / n as f32;
            assert!((f - p[i]).abs() < 0.01, "token {i}: {f} vs {}", p[i]);
        }
    }

    /// With temperature 0, speculative decoding must produce exactly the same text as plain greedy.
    #[test]
    fn greedy_speculative_matches_plain_greedy() {
        let (tp, dp) = ("../models/smollm2-360m-instruct-q8_0.gguf", "../models/SmolLM2-135M-Instruct-Q8_0.gguf");
        if !std::path::Path::new(tp).exists() || !std::path::Path::new(dp).exists() {
            eprintln!("skipping: models not found");
            return;
        }
        let (tg, dg) = (Gguf::open(tp.as_ref()).unwrap(), Gguf::open(dp.as_ref()).unwrap());
        let (target, draft) = (Model::load(&tg).unwrap(), Model::load(&dg).unwrap());
        let tok = Tokenizer::from_gguf(&tg).unwrap();
        let prompt = "<|im_start|>user\nList three facts about the Moon.<|im_end|>\n<|im_start|>assistant\n";
        let params = GenParams { max_tokens: 48, temperature: 0.0, top_p: 1.0, seed: 1, json: false };

        let mut plain = String::new();
        let mut s = State::new(&target.cfg, 512);
        generate(&target, &tok, &mut s, prompt, &params, |t| {
            plain.push_str(t);
            true
        })
        .unwrap();
        for k in [1, 3, 5] {
            let mut fast = String::new();
            let (_, spec) = generate_speculative(&target, &draft, &tok, prompt, &params, k, |t| {
                fast.push_str(t);
                true
            })
            .unwrap();
            assert_eq!(fast, plain, "k = {k}");
            eprintln!("k = {k}: accepted {}/{} proposals", spec.accepted, spec.proposed);
        }
    }
}
