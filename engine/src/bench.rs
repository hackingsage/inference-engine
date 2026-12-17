//! `engine bench`: measure the machine's memory bandwidth (the roofline) and the engine's speed
//! against it. Optimizing without these two numbers is guessing.

use std::time::Instant;

use rayon::prelude::*;

use crate::batch::Item;
use crate::generate::{GenParams, generate};
use crate::kv::{BLOCK, PagedKv};
use crate::gguf::Result;
use crate::model::{Model, State};
use crate::ops;
use crate::threadpool::{self, Backend};
use crate::tokenizer::Tokenizer;
use std::sync::atomic::Ordering::Relaxed;

// ANCHOR: membw
/// Read-bandwidth test (like STREAM's "sum" kernel): every thread sums its slice of a 1 GiB buffer.
/// 1 GiB is far larger than any cache, so every pass streams from DRAM. Best of `passes` is reported.
pub fn memory_bandwidth_gbs(passes: usize) -> f64 {
    // Every logical CPU, whatever --threads says: the roofline is a property of the machine.
    let all = rayon::ThreadPoolBuilder::new().build().expect("thread pool");
    all.install(|| bandwidth(passes))
}

fn bandwidth(passes: usize) -> f64 {
    let n = (1usize << 30) / 4;
    let buf: Vec<f32> = (0..n).into_par_iter().map(|i| (i % 7) as f32).collect(); // touch every page first
    let mut best = 0f64;
    for _ in 0..passes {
        let t = Instant::now();
        let s: f32 = buf.par_chunks(1 << 16).map(|c| c.iter().sum::<f32>()).sum();
        let secs = t.elapsed().as_secs_f64();
        std::hint::black_box(s); // stop the compiler from deleting the "unused" sum
        best = best.max((n * 4) as f64 / secs / 1e9);
    }
    best
}
// ANCHOR_END: membw

pub fn run(model: &Model, tok: &Tokenizer, state: &mut State, n_decode: usize, profile: bool, ab: Option<&str>) -> Result<()> {
    let bw = memory_bandwidth_gbs(5);
    let bytes = model.bytes_per_token() as f64;
    println!("memory bandwidth (read, all CPUs):    {bw:.1} GB/s");
    println!("weights read per token:              {:.0} MB", bytes / 1e6);
    println!("roofline for decode:                 {:.1} tok/s  (bandwidth / bytes per token)\n", bw * 1e9 / bytes);

    // A ~200-token prompt so prefill has something to chew on.
    let prompt = "The history of computing is a story of abstraction. ".repeat(20);
    let params = GenParams { max_tokens: n_decode, temperature: 0.0, top_p: 1.0, seed: 1, json: false };
    state.tokens.clear(); // no prefix reuse: measure real prefill
    let s = generate(model, tok, state, &prompt, &params, |_| true)?;
    let decode = s.decode_tok_per_s();
    println!(
        "prefill: {} tokens in {:.0} ms = {:.1} tok/s ({:.1} ms/token)",
        s.prompt_tokens,
        s.prefill_ms,
        s.prompt_tokens as f64 * 1000.0 / s.prefill_ms,
        s.prefill_ms / s.prompt_tokens as f64
    );
    println!(
        "decode:  {} tokens at {decode:.1} tok/s = {:.1} GB/s effective ({:.0}% of roofline)",
        s.completion_tokens,
        decode * bytes / 1e9,
        100.0 * decode * bytes / (bw * 1e9)
    );
    let mut sw = Sweep::new(model);
    sw.print(profile);
    if let Some(what) = ab {
        sw.ab(what, bw * 1e9 / bytes)?;
    }
    Ok(())
}

const SIZES: [usize; 6] = [0, 1, 2, 4, 8, 16]; // 0 = the single-sequence forward()

fn label(n: usize) -> String {
    if n == 0 { "forward()".into() } else { format!("batch {n:2}") }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

// ANCHOR: batch_sweep
/// Time one pure decode step (one new token for each of n sequences) for several n. This is the
/// number continuous batching lives on: if a step of 8 costs about the same as a step of 1, we get
/// 8x the throughput for free.
struct Sweep<'m, 'a> {
    model: &'m Model<'a>,
    kv: PagedKv,
    seqs: Vec<Vec<u32>>,
    /// Part I/II's single-sequence path, for reference.
    st: State,
}

impl<'m, 'a> Sweep<'m, 'a> {
    fn new(model: &'m Model<'a>) -> Self {
        let c = &model.cfg;
        let ctx: usize = 128; // each sequence: 100 cached positions, then the measured step at position 100
        let mut kv = PagedKv::new(16 * ctx.div_ceil(BLOCK), c.n_layers, c.n_kv_heads * c.head_dim);
        let seqs: Vec<Vec<u32>> = (0..16).map(|_| (0..ctx.div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect()).collect();
        let prompt: Vec<u32> = (0..100).map(|i| 1000 + i).collect();
        for b in &seqs {
            model.forward_batch(&mut kv, &[Item { tokens: &prompt, start: 0, blocks: b, logits: false }]);
        }
        let mut st = State::new(c, ctx);
        for (pos, &t) in prompt.iter().enumerate() {
            model.forward(&mut st, t, pos);
        }
        Sweep { model, kv, seqs, st }
    }

    /// Wall time of each of `reps` decode steps with n sequences (n = 0: `forward()`), after a warm-up.
    fn step_ms(&mut self, n: usize, reps: usize) -> Vec<f64> {
        let next = [42u32];
        let items: Vec<Item> = self.seqs[..n].iter().map(|b| Item { tokens: &next, start: 100, blocks: b, logits: true }).collect();
        (0..=reps)
            .map(|_| {
                let t = Instant::now();
                if n == 0 {
                    self.model.forward(&mut self.st, 42, 100);
                } else {
                    self.model.forward_batch(&mut self.kv, &items);
                }
                t.elapsed().as_secs_f64() * 1000.0
            })
            .skip(1)
            .collect()
    }

    fn print(&mut self, profile: bool) {
        println!("\ndecode step time vs batch size (100 cached positions each, median of 7 steps):");
        for n in SIZES {
            ops::prof::ON.store(profile, Relaxed);
            ops::prof::take();
            let mut t = self.step_ms(n, 7);
            ops::prof::ON.store(false, Relaxed);
            let ns = ops::prof::take();
            let ms = median(&mut t);
            let total: f64 = t.iter().sum::<f64>() + ms; // the warm-up step was timed too; approximate it by the median
            let extra = if n == 0 { "   (single-sequence path, for reference)" } else { " total" };
            println!("  {}: {ms:7.1} ms/step  ->  {:6.1} tok/s{extra}", label(n), n.max(1) as f64 * 1000.0 / ms);
            if profile {
                let mut line = String::from("      ");
                let mut rest = total;
                for (name, v) in ops::prof::NAMES.iter().zip(ns) {
                    let v = v as f64 / 1e6;
                    rest -= v;
                    line += &format!("{name} {:4.1}%  ", 100.0 * v / total);
                }
                println!("{line}other {:4.1}%", 100.0 * rest / total);
            }
        }
    }
}
// ANCHOR_END: batch_sweep

impl Sweep<'_, '_> {
    // ANCHOR: ab
    /// Same-run A/B: alternate two variants step by step, so laptop throttling and background noise
    /// hit both equally. Comparing two separate runs on a laptop compares two thermal states.
    fn ab(&mut self, what: &str, roofline: f64) -> Result<()> {
        let (names, set): ([&str; 2], Box<dyn Fn(bool)>) = match what {
            "pool" => (["rayon", "spin"], Box::new(|b| threadpool::set_backend(if b { Backend::Spin } else { Backend::Rayon }))),
            "pin" => (["spin", "pinned"], Box::new(|b| threadpool::set_backend(if b { Backend::SpinPinned } else { Backend::Spin }))),
            "kernels" => (["per-row", "blocked"], Box::new(ops::set_blocked)),
            other => return Err(format!("--ab {other}: expected pool, pin or kernels").into()),
        };
        let before = (threadpool::backend(), ops::blocked());
        let (rounds, reps) = (5, 5);
        let mut samples = vec![[Vec::new(), Vec::new()]; SIZES.len()];
        for _ in 0..rounds {
            for (i, &n) in SIZES.iter().enumerate() {
                for side in [false, true] {
                    set(side);
                    samples[i][side as usize].extend(self.step_ms(n, reps));
                }
            }
        }
        threadpool::set_backend(before.0);
        ops::set_blocked(before.1);
        println!("\nA/B {what}: {} vs {}, interleaved in one run, median of {} steps each", names[0], names[1], rounds * reps);
        println!("  {:10} {:>16} {:>16} {:>8}", "", names[0], names[1], "speedup");
        for (i, &n) in SIZES.iter().enumerate() {
            let [a, b] = &mut samples[i];
            let (a, b) = (median(a), median(b));
            let tps = |ms: f64| n.max(1) as f64 * 1000.0 / ms;
            let roof = if n <= 1 { format!("  ({:.0}% vs {:.0}% of roofline)", 100.0 * tps(a) / roofline, 100.0 * tps(b) / roofline) } else { String::new() };
            println!("  {:10} {a:6.1} ms {:5.1}/s {b:6.1} ms {:5.1}/s {:7.2}x{roof}", label(n), tps(a), tps(b), a / b);
        }
        Ok(())
    }
    // ANCHOR_END: ab
}
