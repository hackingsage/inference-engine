//! `engine bench`: measure the machine's memory bandwidth (the roofline) and the engine's speed
//! against it. Optimizing without these two numbers is guessing.

use std::time::Instant;

use rayon::prelude::*;

use crate::generate::{GenParams, generate};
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
    let params = GenParams { max_tokens: n_decode, temperature: 0.0, top_p: 1.0, seed: 1 };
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
    Ok(())
}
