//! `engine bench`: measure the machine's memory bandwidth (the roofline) and the engine's speed
//! against it. Optimizing without these two numbers is guessing.

use std::time::Instant;

use rayon::prelude::*;

use crate::batch::Item;
use crate::generate::{GenParams, generate};
use crate::kv::{BLOCK, PagedKv};
use crate::gguf::Result;
use crate::model::{Model, State};
use crate::tokenizer::Tokenizer;

// ANCHOR: membw
/// Read-bandwidth test (like STREAM's "sum" kernel): every thread sums its slice of a 1 GiB buffer.
/// 1 GiB is far larger than any cache, so every pass streams from DRAM. Best of `passes` is reported.
pub fn memory_bandwidth_gbs(passes: usize) -> f64 {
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

pub fn run(model: &Model, tok: &Tokenizer, state: &mut State, n_decode: usize) -> Result<()> {
    let bw = memory_bandwidth_gbs(5);
    let bytes = model.bytes_per_token() as f64;
    println!("memory bandwidth (read, all threads): {bw:.1} GB/s");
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
    batch_sweep(model);
    Ok(())
}

// ANCHOR: batch_sweep
/// Time one pure decode step (one new token for each of n sequences) for several n. This is the
/// number continuous batching lives on: if a step of 8 costs about the same as a step of 1, we get
/// 8x the throughput for free.
fn batch_sweep(model: &Model) {
    let c = &model.cfg;
    let ctx: usize = 128; // each sequence: 100 cached positions, then the measured step at position 100
    let mut kv = PagedKv::new(16 * ctx.div_ceil(BLOCK), c.n_layers, c.n_kv_heads * c.head_dim);
    let seqs: Vec<Vec<u32>> = (0..16).map(|_| (0..ctx.div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect()).collect();
    let prompt: Vec<u32> = (0..100).map(|i| 1000 + i).collect();
    for b in &seqs {
        model.forward_batch(&mut kv, &[Item { tokens: &prompt, start: 0, blocks: b, logits: false }]);
    }
    // Reference: Part I/II's single-sequence forward() at the same position, timed in the same run.
    let mut st = crate::model::State::new(c, ctx);
    for (pos, &t) in prompt.iter().enumerate() {
        model.forward(&mut st, t, pos);
    }
    let t = Instant::now();
    for _ in 0..5 {
        model.forward(&mut st, 42, 100);
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0 / 5.0;
    println!("\ndecode step time vs batch size (100 cached positions each):");
    println!("  forward():  {ms:7.1} ms/step  ->  {:6.1} tok/s   (single-sequence path, for reference)", 1000.0 / ms);
    let next = [42u32];
    for n in [1, 2, 4, 8, 16] {
        let items: Vec<Item> = seqs[..n].iter().map(|b| Item { tokens: &next, start: 100, blocks: b, logits: true }).collect();
        model.forward_batch(&mut kv, &items); // warm-up
        let reps = 5;
        let t = Instant::now();
        for _ in 0..reps {
            model.forward_batch(&mut kv, &items);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        println!("  batch {n:2}: {ms:7.1} ms/step  ->  {:6.1} tok/s total", n as f64 * 1000.0 / ms);
    }
}
// ANCHOR_END: batch_sweep
