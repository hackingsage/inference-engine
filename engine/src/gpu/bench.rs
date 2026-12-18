//! `engine gpu-bench --model m.gguf [--prompt-tokens 500]`: the CPU and several GPU configurations,
//! prefill and decode at short and long context, back to back in ONE process. This laptop throttles
//! and shares its RAM between CPU and GPU, so numbers from different runs are not comparable.
//! Book: "Making the GPU Win: Batched Prefill and Tiled Attention".

use std::path::Path;
use std::time::{Duration, Instant};

use super::Gpu;
use super::forward::{GpuModel, Opts, argmax, rel_err};
use crate::gguf::{Gguf, Result};
use crate::model::{Model, State};
use crate::tokenizer::Tokenizer;

/// Decode steps timed at each context length.
const STEPS: usize = 16;
const LONG: usize = 1500;

/// Logits of the STEPS decode steps at one context length, and how long they took.
struct Decode {
    tok_s: f64,
    gpu_ms: Option<f64>, // median GPU time per step (timestamps)
    logits: Vec<Vec<f32>>,
}

fn tok_s(n: usize, t: Duration) -> f64 {
    n as f64 / t.as_secs_f64().max(1e-9)
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

// ANCHOR: bench_cpu
/// The CPU: batched prefill of `p` tokens (best of 2), then decode at each context in `at`.
fn cpu(model: &Model, toks: &[u32], p: usize, at: &[usize], ctx: usize) -> (f64, Vec<Decode>) {
    let mut st = State::new(&model.cfg, ctx);
    let prefill = (0..2)
        .map(|_| {
            let t = Instant::now();
            model.forward_prefill(&mut st, &toks[..p], 0);
            t.elapsed()
        })
        .min()
        .unwrap_or_default();
    let decode = at
        .iter()
        .map(|&n| {
            model.forward_prefill(&mut st, &toks[..n], 0); // fill the cache (not timed)
            let t = Instant::now();
            let logits: Vec<Vec<f32>> = (n..n + STEPS).map(|pos| model.forward(&mut st, toks[pos], pos).to_vec()).collect();
            Decode { tok_s: tok_s(STEPS, t.elapsed()), gpu_ms: None, logits }
        })
        .collect();
    (tok_s(p, prefill), decode)
}
// ANCHOR_END: bench_cpu

/// One GPU configuration: batched prefill of `p` tokens (best of 2), then decode at each context.
fn gpu_run(gm: &mut GpuModel, toks: &[u32], p: usize, at: &[usize]) -> Result<(f64, Vec<Decode>)> {
    let mut best = Duration::MAX;
    for _ in 0..2 {
        let t = Instant::now();
        gm.prefill(&toks[..p], 0)?;
        best = best.min(t.elapsed());
    }
    let mut out = Vec::new();
    for &n in at {
        gm.prefill(&toks[..n], 0)?;
        let mut gpu_ms = Vec::new();
        let mut logits = Vec::new();
        let t = Instant::now();
        for pos in n..n + STEPS {
            let (l, tm) = gm.forward(toks[pos], pos)?;
            gpu_ms.extend(tm.gpu.map(|g| g.as_secs_f64() * 1e3));
            logits.push(l);
        }
        out.push(Decode { tok_s: tok_s(STEPS, t.elapsed()), gpu_ms: median(gpu_ms), logits });
    }
    Ok((tok_s(p, best), out))
}

/// (max relative error over the steps, steps whose argmax agrees) between two decode runs.
fn agree(a: &Decode, b: &Decode) -> (f32, usize) {
    let err = a.logits.iter().zip(&b.logits).map(|(x, y)| rel_err(x, y)).fold(0f32, f32::max);
    let same = a.logits.iter().zip(&b.logits).filter(|(x, y)| argmax(x) == argmax(y)).count();
    (err, same)
}

/// `fast`: splits and chunk for the new configurations (`--splits`, `--chunk`; default `Opts::FAST`).
pub fn bench(path: &Path, p: usize, fast: Opts) -> Result<()> {
    let gpu = Gpu::new()?;
    let g = Gguf::open(path)?;
    let model = Model::load(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    // Ordinary English, repeated until it's long enough. Decode steps feed the text's own next
    // tokens (not the argmax), so every configuration sees exactly the same inputs.
    let para = "The history of computing is a story of abstraction. Early machines were programmed by \
                rewiring them; then came stored programs, assemblers, compilers and operating systems, \
                each hiding the layer below so that people could think about bigger problems. ";
    let mut toks = Vec::new();
    while toks.len() < LONG + STEPS + 1 {
        toks = tok.encode(&para.repeat(toks.len() / 40 + 8));
    }
    let ctx = (LONG + STEPS + 1).next_power_of_two().min(model.cfg.max_ctx);
    let at = [16, p, LONG];
    if p + STEPS > ctx || LONG + STEPS > ctx {
        return Err(format!("model context {} is too short for this benchmark", model.cfg.max_ctx).into());
    }
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    println!("{name} on {} vs {} CPU threads | prompt {p} tokens | decode {STEPS} steps at {at:?} cached positions", gpu.name(), rayon::current_num_threads());

    // ANCHOR: bench_order
    // Back to back: CPU, then the GPU configurations, then the CPU again to see if the machine
    // changed speed (heat, other programs) while we measured.
    let t = Instant::now();
    let (cpu_prefill, cpu_dec) = cpu(&model, &toks, p, &at, ctx);
    eprintln!("  cpu done ({:.0} s)", t.elapsed().as_secs_f64());

    let (s, chunk) = (fast.splits, fast.chunk);
    let configs = [
        ("GPU, previous chapter (1 workgroup/head, f32 KV)", Opts { chunk, ..Opts::CLASSIC }),
        ("GPU, split attention, f32 KV", Opts { splits: s, kv_f16: false, chunk, int8: false, cpu_reads_kv: false }),
        ("GPU, split attention, f16 KV", Opts { splits: s, kv_f16: true, chunk, int8: false, cpu_reads_kv: false }),
        ("GPU, split attention, f16 KV, int8 prefill", Opts { splits: s, kv_f16: true, chunk, int8: true, cpu_reads_kv: false }),
    ];
    let mut rows = Vec::new();
    let mut by_token = 0.0;
    let mut prefill_check = 0.0;
    for (label, opts) in configs {
        let t = Instant::now();
        let mut gm = GpuModel::new(&gpu, &model, ctx, opts)?;
        if opts.splits == 0 {
            // The previous chapter's prefill: one decode step per prompt token. Its last logits
            // must match a batched prefill followed by one decode step.
            let start = Instant::now();
            let mut last = Vec::new();
            for (pos, &id) in toks[..p + 1].iter().enumerate() {
                if pos == p {
                    by_token = tok_s(p, start.elapsed());
                }
                last = gm.forward(id, pos)?.0;
            }
            gm.prefill(&toks[..p], 0)?;
            prefill_check = rel_err(&gm.forward(toks[p], p)?.0, &last);
        }
        rows.push((label, gpu_run(&mut gm, &toks, p, &at)?));
        eprintln!("  {label} done ({:.0} s)", t.elapsed().as_secs_f64());
    }
    let (cpu_prefill2, cpu_dec2) = cpu(&model, &toks, p, &at[1..2], ctx);
    // ANCHOR_END: bench_order

    println!("\nprefill, {p}-token prompt:");
    println!("| | tok/s |\n|---|---|");
    println!("| CPU batched prefill (`forward_prefill`) | {cpu_prefill:.1} |");
    println!("| GPU, one decode step per token (previous chapter) | {by_token:.1} |");
    for (label, (pf, _)) in &rows[1..] {
        println!("| {label}, batched prefill (chunk {chunk}) | {pf:.1} |");
    }
    println!("| CPU again, at the end | {cpu_prefill2:.1} |");
    println!("batched vs token-by-token prefill, next-token logits: max rel diff {prefill_check:.2e}");

    println!("\ndecode tok/s (median GPU time per token) at cached positions {at:?}:");
    println!("| | {} |\n|---|---|---|---|", at.map(|n| format!("~{n}")).join(" | "));
    println!("| CPU (`forward`) | {} |", cpu_dec.iter().map(|d| format!("{:.1}", d.tok_s)).collect::<Vec<_>>().join(" | "));
    for (label, (_, dec)) in &rows {
        let cells: Vec<String> =
            dec.iter().map(|d| format!("{:.1} ({})", d.tok_s, d.gpu_ms.map_or("n/a".into(), |m| format!("{m:.1} ms")))).collect();
        println!("| {label} | {} |", cells.join(" | "));
    }
    println!("| CPU again, at the end | - | {:.1} | - |", cpu_dec2[0].tok_s);

    println!("\nagreement over the {STEPS} decode steps (max rel logit diff, argmax agrees):");
    let f32_split = &rows[1].1.1;
    for (label, (_, dec)) in &rows {
        let cells: Vec<String> = dec
            .iter()
            .zip(&cpu_dec)
            .map(|(d, c)| {
                let (e, a) = agree(d, c);
                format!("vs CPU {e:.2e}, {a}/{STEPS}")
            })
            .collect();
        println!("| {label} | {} |", cells.join(" | "));
    }
    let cells: Vec<String> = rows[2]
        .1
        .1
        .iter()
        .zip(f32_split)
        .map(|(h, f)| {
            let (e, a) = agree(h, f);
            format!("{e:.2e}, {a}/{STEPS}")
        })
        .collect();
    println!("| f16 KV vs f32 KV (both split, GPU) | {} |", cells.join(" | "));
    Ok(())
}
