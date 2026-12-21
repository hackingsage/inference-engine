//! Continuous batching: one loop that owns the model and the KV cache and, at *every* step, runs one
//! forward pass for all active sequences together, admitting new requests and retiring finished ones
//! between steps (Orca's "iteration-level scheduling"; vLLM's scheduler is the same idea grown up).
//!
//! A sequence is just a token list plus how many of them already have K/V in the cache. Each step
//! computes the rest: one token for a sequence that's generating, up to the token budget for a
//! fresh prompt. Prefill and decode are the same operation at different lengths.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

use crate::batch::{Embeds, Item};
use crate::generate::{GenParams, Sampler, Stats};
use crate::gguf::Result;
use crate::json::TokenTable;
use crate::kv::{BLOCK, PagedKv, chain_hash};
use crate::model::Model;
use crate::tokenizer::{Tokenizer, Utf8Stream};

pub struct Request {
    pub prompt: Vec<u32>,
    pub params: GenParams,
    pub images: Vec<Embeds>,
    /// Where this request's output goes. If the receiver is gone, the client left: cancel.
    pub events: Sender<Event>,
}

pub enum Event {
    Text(String),
    Done(Stats),
    Error(String),
}

pub struct Config {
    /// Sequences generating at once. More = more throughput per step, but each step takes longer.
    pub max_seqs: usize,
    /// Tokens per forward pass. Long prompts are cut into chunks of at most this (chunked prefill),
    /// so one 2,000-token prompt can't freeze every other user's next token for seconds.
    pub max_batch_tokens: usize,
    /// Fewer waiting prompt tokens than this stay on the CPU. Low = quicker short messages for one user;
    /// high = fewer pauses for everyone else, because the CPU waits while the GPU reads.
    pub min_prefill: usize,
}

// ANCHOR: prefill_hook
/// Something that reads prompts faster than `forward_batch`: the GPU (gpu/serve.rs).
pub trait Prefill {
    /// Positions it has room for. Anything beyond is the CPU's job.
    fn ctx(&self) -> usize;
    /// Compute K/V for some of `tokens[start..]`, given that `tokens[..start]` are in `kv`, and store
    /// them in `kv`. Returns how many tokens it did (at least one).
    fn prefill(&mut self, kv: &mut PagedKv, tokens: &[u32], start: usize, blocks: &[u32]) -> Result<usize>;
}
// ANCHOR_END: prefill_hook

struct Seq {
    events: Sender<Event>,
    /// Prompt + generated tokens. tokens[..computed] have K/V in the cache.
    tokens: Vec<u32>,
    images: Vec<Embeds>,
    computed: usize,
    n_prompt: usize,
    /// Physical KV block for every 16 positions, reserved up front for the whole request.
    blocks: Vec<u32>,
    /// Prefix hashes of the full blocks registered so far (block i covers tokens[16i..16i+16]).
    hashes: Vec<u64>,
    max_total: usize,
    /// `Config::min_prefill`.
    min_prefill: usize,
    sampler: Sampler,
    utf8: Utf8Stream,
    generated: usize,
    cached: usize,
    t_admit: Instant,
    t_first: Option<Instant>,
}

enum Admit {
    Run(Seq),
    /// Not enough free KV blocks right now: try again after someone finishes.
    Wait(Request),
    Rejected,
}

// ANCHOR: admit
/// Reserve KV blocks for the whole request (prompt + max_tokens) before it runs. Reserving up front
/// means a running sequence can never run out of memory halfway; the cost is memory held for tokens
/// that may never be generated. (vLLM allocates lazily and preempts instead: more throughput, more
/// complexity.) Full blocks of the prompt that are already cached are shared, not recomputed.
fn admit(model: &Model, kv: &mut PagedKv, min_prefill: usize, r: Request) -> Admit {
    let max_ctx = model.cfg.max_ctx;
    let reject = |r: Request, msg: String| {
        let _ = r.events.send(Event::Error(msg));
        Admit::Rejected
    };
    if r.prompt.is_empty() || r.prompt.len() >= max_ctx {
        let msg = format!("prompt is {} tokens; must be 1..{max_ctx}", r.prompt.len());
        return reject(r, msg);
    }
    let total = (r.prompt.len() + r.params.max_tokens).min(max_ctx);
    let need = total.div_ceil(BLOCK);
    if need > kv.n_blocks {
        let msg = format!("request needs {} tokens of KV cache; the pool holds {}", total, kv.n_blocks * BLOCK);
        return reject(r, msg);
    }
    let (mut shared, mut hashes) = kv.match_prefix(&r.prompt);
    while !shared.is_empty() && shared.len() * BLOCK >= r.prompt.len() {
        shared.pop(); // always compute at least the last prompt token: we need its logits
        hashes.pop();
    }
    if kv.available() - kv.evictable_among(&shared) < need - shared.len() {
        return Admit::Wait(r);
    }
    kv.acquire(&shared);
    let cached = shared.len() * BLOCK;
    let mut blocks = shared;
    blocks.extend((cached / BLOCK..need).map(|_| kv.alloc().expect("checked available() above")));
    Admit::Run(Seq {
        sampler: Sampler::new(&r.params),
        events: r.events,
        n_prompt: r.prompt.len(),
        tokens: r.prompt,
        images: r.images,
        computed: cached,
        cached,
        blocks,
        hashes,
        max_total: total,
        min_prefill,
        utf8: Utf8Stream::default(),
        generated: 0,
        t_admit: Instant::now(),
        t_first: None,
    })
}
// ANCHOR_END: admit

impl Seq {
    /// How many tokens to hand to a `Prefill` with room for `ctx` positions (0 = none). The prompt's last
    /// token always stays here: `forward_batch` turns it into the logits we sample from.
    fn offload(&self, ctx: usize) -> usize {
        self.offload_from(self.computed, ctx)
    }

    fn offload_from(&self, at: usize, ctx: usize) -> usize {
        // A `Prefill` gets token ids only, so it stops where the next picture starts.
        let text = self.tokens[at..].iter().take_while(|&&t| t & crate::vision::IMAGE_ID == 0).count();
        let n = (self.tokens.len() - 1).min(ctx).min(at + text).saturating_sub(at);
        if n < self.min_prefill { 0 } else { n }
    }

    /// Where the CPU's share ends: after the next picture, if a `Prefill` can take over from there.
    fn cpu_end(&self, ctx: usize) -> usize {
        let picture = |i: usize| self.tokens[i] & crate::vision::IMAGE_ID != 0;
        let mut ends = (self.computed + 1..self.tokens.len()).filter(|&i| picture(i - 1) && !picture(i));
        ends.find(|&i| self.offload_from(i, ctx) > 0).unwrap_or(self.tokens.len())
    }

    /// A block that just became full gets a prefix hash, so later requests can share it.
    fn register_full_blocks(&mut self, kv: &mut PagedKv) {
        while (self.hashes.len() + 1) * BLOCK <= self.computed {
            let i = self.hashes.len();
            let h = chain_hash(self.hashes.last().copied().unwrap_or(0), &self.tokens[i * BLOCK..(i + 1) * BLOCK]);
            kv.register(self.blocks[i], h);
            self.hashes.push(h);
        }
    }

    /// Take a freshly sampled token. Returns why the sequence is finished, if it is.
    fn accept(&mut self, next: u32, tok: &Tokenizer) -> Option<&'static str> {
        self.t_first.get_or_insert_with(Instant::now);
        if tok.eog.contains(&next) {
            return Some("stop");
        }
        self.generated += 1;
        let text = self.utf8.push(&tok.decode_bytes(next));
        if !text.is_empty() && self.events.send(Event::Text(text)).is_err() {
            return Some("cancelled");
        }
        self.tokens.push(next);
        (self.tokens.len() >= self.max_total).then_some("length")
    }

    fn finish(self, kv: &mut PagedKv, reason: &'static str) {
        kv.release(&self.blocks);
        let first = self.t_first.unwrap_or_else(Instant::now);
        let stats = Stats {
            prompt_tokens: self.n_prompt,
            cached_tokens: self.cached,
            completion_tokens: self.generated,
            prefill_ms: (first - self.t_admit).as_secs_f64() * 1000.0,
            decode_ms: first.elapsed().as_secs_f64() * 1000.0,
            finish_reason: reason,
        };
        eprintln!(
            "prompt {} (cached {}) | ttft {:.0} ms | {} tokens at {:.1} tok/s | {}",
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_ms,
            stats.completion_tokens,
            stats.decode_tok_per_s(),
            reason
        );
        if reason != "cancelled" {
            let _ = self.events.send(Event::Done(stats));
        }
    }
}

// ANCHOR: run
/// The scheduler loop. Runs until every sender of `rx` is gone. `gpu`: reads long prompts, if present.
pub fn run(model: &Model, tok: &Tokenizer, kv: &mut PagedKv, rx: Receiver<Request>, cfg: &Config, mut gpu: Option<&mut dyn Prefill>) {
    let vocab = model.cfg.vocab_size;
    let table = TokenTable::new(tok); // token bytes for JSON-constrained requests, decoded once
    let mut waiting: VecDeque<Request> = VecDeque::new();
    let mut running: Vec<Seq> = Vec::new();
    let _alive = crate::telemetry::SchedulerAlive::new(); // for the engine's /healthz
    loop {
        // 1. Intake. Block only when there's nothing at all to do.
        if running.is_empty() && waiting.is_empty() {
            match rx.recv() {
                Ok(r) => waiting.push_back(r),
                Err(_) => return,
            }
        }
        waiting.extend(rx.try_iter());

        // 2. Admission, first come first served, while there are slots and KV blocks.
        while running.len() < cfg.max_seqs {
            let Some(r) = waiting.pop_front() else { break };
            match admit(model, kv, cfg.min_prefill, r) {
                Admit::Run(s) => running.push(s),
                Admit::Wait(r) => {
                    waiting.push_front(r);
                    break;
                }
                Admit::Rejected => {}
            }
        }
        if running.is_empty() {
            continue;
        }

        // 3. With a GPU: it reads one chunk of one prompt (the one closest to done) per step. The
        //    sequences it still has work for sit out the CPU's part of the step.
        let t_step = Instant::now();
        let mut step_tokens = 0;
        let mut failed = false;
        if let Some(g) = gpu.as_deref_mut() {
            let ctx = g.ctx();
            if let Some(s) = running.iter_mut().filter(|s| s.offload(ctx) > 0).min_by_key(|s| s.offload(ctx)) {
                let end = s.computed + s.offload(ctx);
                match g.prefill(kv, &s.tokens[..end], s.computed, &s.blocks) {
                    Ok(n) => {
                        s.computed += n;
                        s.register_full_blocks(kv);
                        step_tokens += n;
                    }
                    Err(e) => {
                        eprintln!("GPU prefill failed, continuing on the CPU: {e}");
                        failed = true;
                    }
                }
            }
        }
        if failed {
            gpu = None;
        }
        let gpu_ctx = gpu.as_ref().map_or(0, |g| g.ctx());

        // 4. Plan the CPU's step: generating sequences first (one token each, so nobody's output
        //    stalls), then prompt chunks fill whatever is left of the token budget.
        let mut order: Vec<usize> = (0..running.len()).filter(|&i| running[i].offload(gpu_ctx) == 0).collect();
        order.sort_by_key(|&i| running[i].tokens.len() - running[i].computed);
        let mut budget = cfg.max_batch_tokens;
        let mut plan = Vec::new();
        for i in order {
            let k = (running[i].cpu_end(gpu_ctx) - running[i].computed).min(budget);
            if k == 0 {
                break;
            }
            budget -= k;
            plan.push((i, k));
        }

        // 5. One forward pass for everyone.
        let items: Vec<Item> = plan
            .iter()
            .map(|&(i, k)| {
                let s = &running[i];
                Item {
                    tokens: &s.tokens[s.computed..s.computed + k],
                    start: s.computed,
                    blocks: &s.blocks,
                    logits: s.computed + k == s.tokens.len(),
                    images: &s.images,
                }
            })
            .collect();
        let mut logits = if items.is_empty() { Vec::new() } else { model.forward_batch(kv, &items) };

        // 6. Sample, stream, retire.
        let mut rows = logits.chunks_exact_mut(vocab);
        let mut finished = Vec::new();
        for &(i, k) in &plan {
            let s = &mut running[i];
            s.computed += k;
            s.register_full_blocks(kv);
            if s.computed == s.tokens.len() {
                let row = rows.next().expect("one logits row per finished item");
                let next = s.sampler.sample_constrained(row, Some(&table), &tok.eog);
                if let Some(reason) = s.accept(next, tok) {
                    finished.push((i, reason));
                }
            }
        }
        finished.sort_by(|a, b| b.0.cmp(&a.0)); // remove from the back so indices stay valid
        for (i, reason) in finished {
            running.swap_remove(i).finish(kv, reason);
        }
        step_tokens += plan.iter().map(|&(_, k)| k).sum::<usize>();
        crate::telemetry::record_step(running.len(), waiting.len(), kv.n_blocks, kv.available(), step_tokens, t_step.elapsed());
    }
}
// ANCHOR_END: run

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::generate;
    use crate::gguf::Gguf;
    use crate::model::State;
    use std::sync::mpsc;

    /// The GPU reads the text before and after a picture, never the picture itself.
    #[test]
    fn offload_stops_at_pictures() {
        let picture = crate::vision::IMAGE_ID | 7;
        let mut tokens = vec![1u32; 40];
        tokens.extend([picture; 81]);
        tokens.extend([2u32; 50]);
        let params = GenParams { max_tokens: 1, temperature: 0.0, top_p: 1.0, seed: 1, json: false };
        let mut s = Seq {
            sampler: Sampler::new(&params),
            events: mpsc::channel().0,
            n_prompt: tokens.len(),
            tokens,
            images: Vec::new(),
            computed: 0,
            cached: 0,
            blocks: Vec::new(),
            hashes: Vec::new(),
            max_total: 172,
            min_prefill: 32,
            utf8: Utf8Stream::default(),
            generated: 0,
            t_admit: Instant::now(),
            t_first: None,
        };
        let mut at = |computed| {
            s.computed = computed;
            s.offload(4096)
        };
        // Before the picture, inside it, after it (the last token stays on the CPU), and at the end.
        assert_eq!([at(0), at(40), at(100), at(121), at(170)], [40, 0, 0, 49, 0]);
        // The CPU stops after the picture, so that the GPU gets the text behind it...
        s.computed = 40;
        assert_eq!((s.cpu_end(4096), s.cpu_end(0)), (121, 171)); // ...unless there is no GPU (room for 0)
        s.tokens.truncate(121 + 20);
        assert_eq!(s.cpu_end(4096), 141); // ...or too little text to be worth it
    }

    /// A `Prefill` that works on the CPU, 48 tokens at a time, and breaks down after `left` calls:
    /// tests the scheduler's side of `--gpu 1` without a GPU.
    struct FakeGpu<'m, 'a> {
        model: &'m Model<'a>,
        left: usize,
        tokens: usize,
    }
    impl Prefill for FakeGpu<'_, '_> {
        fn ctx(&self) -> usize {
            64
        }
        fn prefill(&mut self, kv: &mut PagedKv, tokens: &[u32], start: usize, blocks: &[u32]) -> Result<usize> {
            assert!(tokens.len() <= 64);
            if self.left == 0 {
                return Err("out of order".into());
            }
            self.left -= 1;
            let n = (tokens.len() - start).min(48);
            self.model.forward_batch(kv, &[Item { tokens: &tokens[start..start + n], start, blocks, logits: false, images: &[] }]);
            self.tokens += n;
            Ok(n)
        }
    }

    /// Greedy outputs of 4 concurrent requests (sharing every forward pass) must equal running each
    /// alone through Part I's generate(). Also checks prefix sharing between identical prompts, and that
    /// nothing changes when a `Prefill` reads the long prompts, or fails halfway.
    #[test]
    fn concurrent_greedy_matches_sequential() {
        let path = std::path::Path::new("../models/smollm2-360m-instruct-q8_0.gguf");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let chat = |q: &str| format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n");
        let prompts = [chat("Name a color."), chat("What is 2+2?"), chat(&"Tell me about the sea. ".repeat(8)), chat("Name a color.")];
        let params = GenParams { max_tokens: 24, temperature: 0.0, top_p: 1.0, seed: 1, json: false };

        let want: Vec<String> = prompts
            .iter()
            .map(|p| {
                let mut s = State::new(&model.cfg, 512);
                let mut out = String::new();
                generate(&model, &tok, &mut s, p, &params, |t| {
                    out.push_str(t);
                    true
                })
                .unwrap();
                out
            })
            .collect();

        let kv_dim = model.cfg.n_kv_heads * model.cfg.head_dim;
        for left in [None, Some(99), Some(1)] {
            let mut fake = FakeGpu { model: &model, left: left.unwrap_or(0), tokens: 0 };
            let mut kv = PagedKv::new(64, model.cfg.n_layers, kv_dim);
            let (tx, rx) = mpsc::channel();
            let outs: Vec<_> = prompts
                .iter()
                .map(|p| {
                    let (etx, erx) = mpsc::channel();
                    tx.send(Request { prompt: tok.encode(p), params: params.clone(), images: Vec::new(), events: etx }).unwrap();
                    erx
                })
                .collect();
            drop(tx);
            run(&model, &tok, &mut kv, rx, &Config { max_seqs: 4, max_batch_tokens: 64, min_prefill: 32 }, left.map(|_| &mut fake as &mut dyn Prefill));
            assert_eq!(fake.tokens > 0, left.is_some());

            for (i, erx) in outs.into_iter().enumerate() {
                let (mut text, mut cached) = (String::new(), 0);
                for ev in erx.try_iter() {
                    match ev {
                        Event::Text(t) => text.push_str(&t),
                        Event::Done(s) => cached = s.cached_tokens,
                        Event::Error(e) => panic!("{e}"),
                    }
                }
                assert_eq!(text, want[i], "request {i}");
                eprintln!("request {i}: cached {cached} | {text:?}");
            }
        }
    }
}
