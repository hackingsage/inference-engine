//! Sampling and the generation loop (prefill the prompt, then decode token by token).

use std::time::Instant;

use crate::gguf::Result;
use crate::json::{JsonState, TokenTable};
use crate::model::{Model, State};
use crate::ops::softmax;
use crate::tokenizer::{Tokenizer, Utf8Stream};

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    /// 0 = greedy (always the most likely token). Higher = flatter distribution = more random.
    pub temperature: f32,
    /// Nucleus sampling: sample only from the smallest set of tokens whose probabilities sum to top_p.
    pub top_p: f32,
    pub seed: u64,
    /// Constrain the output to one JSON object (Part IV, "Constrained Decoding").
    pub json: bool,
}

/// xorshift64*: tiny, fast, deterministic for a given seed. Not cryptographic, and doesn't need to be.
pub struct Sampler {
    temperature: f32,
    top_p: f32,
    state: u64,
    /// Where we are in the JSON grammar, if this request is JSON-constrained.
    json: Option<JsonState>,
}

// ANCHOR: sampler
impl Sampler {
    pub fn new(p: &GenParams) -> Sampler {
        Sampler { temperature: p.temperature, top_p: p.top_p, state: p.seed.max(1), json: p.json.then(JsonState::default) }
    }

    // ANCHOR: sample_constrained
    /// Sample, honouring the JSON constraint if there is one: mask tokens that would break the
    /// grammar, sample from what's left, then advance the grammar state by the chosen token.
    pub fn sample_constrained(&mut self, logits: &mut [f32], table: Option<&TokenTable>, eog: &[u32]) -> u32 {
        let (Some(state), Some(table)) = (self.json, table) else { return self.sample(logits) };
        table.mask(state, eog, logits);
        let next = self.sample(logits);
        if !eog.contains(&next) {
            // (End-of-generation ends the request; its bytes are the marker's text, not JSON.)
            self.json = Some(state.after(table.bytes(next)).expect("the mask only allows valid tokens"));
        }
        next
    }
    // ANCHOR_END: sample_constrained

    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let r = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 40) as f32 / (1u64 << 24) as f32 // 24 random bits -> [0, 1)
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        logits.iter_mut().for_each(|l| *l /= self.temperature);
        softmax(logits);
        let r = self.next_f32();
        if self.top_p <= 0.0 || self.top_p >= 1.0 {
            return sample_cdf(logits.iter().copied().enumerate(), r);
        }
        // Top-p: sort by probability, keep the head until it covers top_p, renormalize, sample.
        let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().filter(|&(_, p)| p > 1e-8).collect();
        idx.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0;
        let mut cut = idx.len();
        for (i, &(_, p)) in idx.iter().enumerate() {
            cum += p;
            if cum >= self.top_p {
                cut = i + 1;
                break;
            }
        }
        sample_cdf(idx[..cut].iter().copied(), r * cum)
    }
}
// ANCHOR_END: sampler

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// Walk the cumulative distribution until it passes `r`.
fn sample_cdf(probs: impl Iterator<Item = (usize, f32)>, r: f32) -> u32 {
    let mut cum = 0.0;
    let mut last = 0;
    for (i, p) in probs {
        cum += p;
        last = i;
        if r < cum {
            return i as u32;
        }
    }
    last as u32 // rounding: r landed past the final cumulative sum
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// Prompt tokens skipped because their KV entries were already cached from the last request.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: &'static str,
}

impl Stats {
    pub fn decode_tok_per_s(&self) -> f64 {
        if self.decode_ms > 0.0 { self.completion_tokens as f64 * 1000.0 / self.decode_ms } else { 0.0 }
    }
}

/// Generate a completion. `on_text` gets each new piece of text; return false to stop early
/// (e.g. the client disconnected).
// ANCHOR: generate
pub fn generate(
    model: &Model,
    tok: &Tokenizer,
    state: &mut State,
    prompt: &str,
    params: &GenParams,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<Stats> {
    let prompt_ids = tok.encode(prompt);
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    if prompt_ids.len() >= state.ctx {
        return Err(format!("prompt is {} tokens, context is {}", prompt_ids.len(), state.ctx).into());
    }

    // Prefix reuse: if the previous request's tokens share a prefix with this prompt, their K/V
    // entries are still valid. Agents resend the whole growing conversation every step, so this
    // turns O(conversation) prefill into O(new message). Keep >= 1 token to run so we get logits.
    let mut reuse = state.tokens.iter().zip(&prompt_ids).take_while(|(a, b)| a == b).count();
    reuse = reuse.min(prompt_ids.len() - 1);
    state.tokens.truncate(reuse);

    let mut stats = Stats { prompt_tokens: prompt_ids.len(), cached_tokens: reuse, ..Default::default() };
    let mut sampler = Sampler::new(params);
    let mut utf8 = Utf8Stream::default();
    let table = params.json.then(|| TokenTable::new(tok));

    // Prefill: all new prompt tokens in batched chunks (Part II). The token-at-a-time version
    // this replaced was `for pos in reuse..len { model.forward(state, prompt_ids[pos], pos) }`.
    let t0 = Instant::now();
    let logits = model.forward_prefill(state, &prompt_ids[reuse..], reuse);
    let mut next = sampler.sample_constrained(logits, table.as_ref(), &tok.eog);
    state.tokens.extend_from_slice(&prompt_ids[reuse..]);
    stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    stats.finish_reason = "length";
    loop {
        if tok.eog.contains(&next) {
            stats.finish_reason = "stop";
            break;
        }
        stats.completion_tokens += 1;
        let text = utf8.push(&tok.decode_bytes(next));
        if !text.is_empty() && !on_text(&text) {
            stats.finish_reason = "stop";
            break;
        }
        let pos = state.tokens.len();
        if stats.completion_tokens >= params.max_tokens || pos >= state.ctx {
            break;
        }
        let logits = model.forward(state, next, pos);
        let sampled = sampler.sample_constrained(logits, table.as_ref(), &tok.eog);
        state.tokens.push(next);
        next = sampled;
    }
    stats.decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}
// ANCHOR_END: generate

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32, top_p: f32, seed: u64) -> GenParams {
        GenParams { max_tokens: 1, temperature, top_p, seed, json: false }
    }

    #[test]
    fn greedy_picks_max() {
        let mut s = Sampler::new(&params(0.0, 1.0, 1));
        assert_eq!(s.sample(&mut [0.1, 3.0, -1.0, 2.9]), 1);
    }

    #[test]
    fn tiny_top_p_is_greedy() {
        let mut s = Sampler::new(&params(1.0, 0.01, 7));
        for _ in 0..50 {
            assert_eq!(s.sample(&mut [0.0, 5.0, 1.0, 4.0]), 1);
        }
    }

    #[test]
    fn same_seed_same_samples_and_distribution_is_sane() {
        let draw = |seed| {
            let mut s = Sampler::new(&params(1.0, 1.0, seed));
            (0..2000).map(|_| s.sample(&mut [0.0, (3f32).ln()])).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        // P(token 1) = 3/4.
        let ones = draw(42).iter().filter(|&&t| t == 1).count() as f32 / 2000.0;
        assert!((ones - 0.75).abs() < 0.05, "{ones}");
    }
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::model::State;

    /// With the JSON constraint, every output is a valid JSON prefix and every finished output parses.
    /// What the constraint does NOT promise is sense or termination: at temperature 1.5 most runs ramble
    /// inside strings until max_tokens. (Uses the real model if downloaded; skips otherwise.)
    #[test]
    fn constrained_output_always_parses() {
        let path = std::path::Path::new("../models/smollm2-360m-instruct-q8_0.gguf");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let prompt = "<|im_start|>user\nWhat is 6 times 7? Reply as JSON.<|im_end|>\n<|im_start|>assistant\n";
        let mut finished = 0;
        for seed in 1..=8 {
            let params = GenParams { max_tokens: 80, temperature: 1.0, top_p: 1.0, seed, json: true };
            let mut state = State::new(&model.cfg, 256);
            let mut out = String::new();
            let stats = generate(&model, &tok, &mut state, prompt, &params, |t| {
                out.push_str(t);
                true
            })
            .unwrap();
            // Every output, finished or cut off by max_tokens, is a valid JSON prefix by construction.
            assert!(crate::json::JsonState::default().after(out.as_bytes()).is_some(), "seed {seed}: {out:?}");
            if stats.finish_reason == "stop" {
                finished += 1;
                serde_json::from_str::<serde_json::Value>(&out).unwrap_or_else(|e| panic!("seed {seed}: {e}: {out:?}"));
            }
        }
        assert!(finished >= 1, "no run finished within 80 tokens: the test checked nothing");
    }
}
