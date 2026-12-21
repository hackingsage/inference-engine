//! engine: a small CPU inference engine for Llama-family GGUF models.
//!
//!   engine info     --model m.gguf                 print metadata + tensor table (start here!)
//!   engine tokenize --model m.gguf --prompt "..."  show token ids and their text
//!   engine tensor   --model m.gguf --name blk.0.attn_q.weight --row 0   print one dequantized row
//!   engine generate --model m.gguf --prompt "..."  generate text to stdout
//!   engine logits   --model m.gguf --prompt "..." [--top 10]   most likely next tokens: id, log-probability
//!   engine bench    --model m.gguf [--profile 1 --ab pool|pin|kernels]  bandwidth, prefill + decode vs. the roofline
//!   engine gpu-generate --model m.gguf --prompt "..."  (--features vulkan) whole forward pass on the GPU; gpu-bench: GPU vs CPU
//!   engine serve    --model m.gguf [--addr 127.0.0.1:7070 --max-seqs 8 --kv-mb 2048 --batch-tokens 256 --metrics-addr 127.0.0.1:9090 --gpu 1 (GPU reads prompts) --gpu-min 32 --mmproj vision.gguf]
//!   engine gpu-info / gpu-test --model m.gguf      Vulkan prototype (build with --features vulkan)
//!
//! Common options: --json true (constrain output to one JSON object)  --draft small.gguf --spec-k 4 (speculative)  --mmproj vision.gguf --image square.ppm (with <image> in the prompt)  --ctx 2048  --threads N  --max-tokens 256  --temperature 0.7  --top-p 0.9  --seed 1

mod batch;
mod bench;
mod generate;
mod kv;
mod gguf;
mod json;
#[cfg(feature = "vulkan")]
mod gpu;
mod mla;
mod model;
mod moe;
mod ops;
mod quant;
mod scheduler;
mod server;
#[cfg(target_arch = "x86_64")]
mod simd;
mod spec;
mod telemetry;
mod threadpool;
mod tokenizer;
mod vision;

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use generate::GenParams;
use gguf::{Gguf, Result, Value, ggml_type_name};
use model::{Model, State};
use tokenizer::Tokenizer;

/// `--key value` pairs. A hand-rolled parser keeps dependencies at zero (clap is the usual choice).
struct Args {
    cmd: String,
    opts: HashMap<String, String>,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_else(|| "help".into());
        let mut opts = HashMap::new();
        while let Some(k) = it.next() {
            let key = k.strip_prefix("--").ok_or_else(|| format!("expected --option, got '{k}'"))?;
            let val = it.next().ok_or_else(|| format!("--{key} needs a value"))?;
            opts.insert(key.to_string(), val);
        }
        Ok(Args { cmd, opts })
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.opts.get(key).map(String::as_str)
    }
    fn req(&self, key: &str) -> Result<&str> {
        self.get(key).ok_or_else(|| format!("missing --{key}").into())
    }
    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T> {
        match self.get(key) {
            Some(v) => v.parse().map_err(|_| format!("--{key}: can't parse '{v}'").into()),
            None => Ok(default),
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse()?;
    if args.cmd == "help" || args.cmd == "--help" {
        println!(
            "{}",
            include_str!("main.rs").lines().take(13).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n")
        );
        return Ok(());
    }
    if let Some(n) = args.get("threads") {
        let n: usize = n.parse().map_err(|_| "--threads must be a number")?;
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global()?;
        threadpool::set_threads(n);
    }

    #[cfg(feature = "vulkan")]
    match args.cmd.as_str() {
        "gpu-info" => return gpu::info(),
        "gpu-test" => return gpu::test(Path::new(args.req("model")?)),
        "gpu-generate" => {
            let d = gpu::Opts::FAST;
            let opts = gpu::Opts {
                splits: args.num("splits", d.splits)?,
                kv_f16: args.num("kv-f16", d.kv_f16 as u8)? != 0,
                chunk: args.num("chunk", d.chunk)?,
                int8: args.num("int8", d.int8 as u8)? != 0,
                ..d
            };
            return gpu::generate(
                Path::new(args.req("model")?),
                args.req("prompt")?,
                args.num("max-tokens", 64)?,
                args.num("ctx", 1024)?,
                args.get("check").is_some_and(|v| v != "0"),
                opts,
            );
        }
        "gpu-bench" => {
            let d = gpu::Opts::FAST;
            let fast = gpu::Opts { splits: args.num("splits", d.splits)?, kv_f16: true, chunk: args.num("chunk", d.chunk)?, ..d };
            return gpu::bench(Path::new(args.req("model")?), args.num("prompt-tokens", 500)?, fast);
        }
        _ => {}
    }

    let t0 = Instant::now();
    let g = Gguf::open(Path::new(args.req("model")?))?;
    if args.cmd == "info" {
        return info(&g);
    }
    if args.cmd == "tensor" {
        return tensor_row(&g, args.req("name")?, args.num("row", 0)?);
    }
    let tok = Tokenizer::from_gguf(&g)?;
    if args.cmd == "tokenize" {
        for id in tok.encode(args.req("prompt")?) {
            println!("{id:>7}  {:?}", tok.token_text(id));
        }
        return Ok(());
    }

    let model = Model::load(&g)?;
    // serve uses the paged KV pool instead, so don't allocate a single-sequence cache for it.
    let ctx = if args.cmd == "serve" { 1 } else { args.num("ctx", 2048)? };
    if args.cmd == "serve" && std::env::var("IE_POOL").is_err() {
        // In the server the spin pool shares the CPU with connection threads, the scheduler and
        // usually the gateway, and measured erratic (43-175 tok/s, median below rayon's) under an
        // 8-client load test. Rayon's sleeping workers are the safer default there.
        threadpool::set_backend(threadpool::Backend::Rayon);
    }
    let mut state = State::new(&model.cfg, ctx);
    eprintln!(
        "loaded {} layers, dim {}, vocab {} in {:.0} ms | ctx {} | KV cache {:.0} MiB | {} threads ({:?}) | {} kernels",
        model.cfg.n_layers,
        model.cfg.dim,
        model.cfg.vocab_size,
        t0.elapsed().as_secs_f64() * 1000.0,
        state.ctx,
        state.kv_cache_bytes() as f64 / (1 << 20) as f64,
        if threadpool::spinning() { threadpool::pool(threadpool::backend() == threadpool::Backend::SpinPinned).threads() } else { rayon::current_num_threads() },
        threadpool::backend(),
        ops::kernels().name
    );

    let mmproj = args.get("mmproj").map(|p| Gguf::open(Path::new(p))).transpose()?;
    let vision = mmproj.as_ref().map(vision::Vision::load).transpose()?;
    if let Some(v) = vision.as_ref().filter(|v| v.out_dim != model.cfg.dim) {
        return Err(format!("--mmproj is for a model of dim {}, this one has {}", v.out_dim, model.cfg.dim).into());
    }

    match args.cmd.as_str() {
        "generate" if args.get("image").is_some() => {
            let v = vision.as_ref().ok_or("--image needs --mmproj, the model's vision file")?;
            let rgb = vision::read_ppm(&std::fs::read(args.req("image")?)?)?;
            let t = std::time::Instant::now();
            let (prompt, images) = vision::splice(v, &tok, args.req("prompt")?, &[rgb])?;
            eprintln!("[picture read in {:.0} ms: {} tokens]", t.elapsed().as_secs_f64() * 1e3, v.tokens());
            let params = GenParams {
                max_tokens: args.num("max-tokens", 256)?,
                temperature: args.num("temperature", 0.7)?,
                top_p: args.num("top-p", 0.9)?,
                seed: args.num("seed", 42)?,
                json: args.get("json") == Some("true"),
            };
            // The server's scheduler already runs prompts with pictures; give it this one request.
            let ctx: usize = args.num("ctx", 2048)?;
            let mut kv = kv::PagedKv::for_model(ctx.div_ceil(kv::BLOCK), &model.cfg);
            let (tx, rx) = std::sync::mpsc::channel();
            let (events, out) = std::sync::mpsc::channel();
            let max_tokens = params.max_tokens.min(ctx.saturating_sub(prompt.len()));
            tx.send(scheduler::Request { prompt, params: GenParams { max_tokens, ..params }, images, events })?;
            drop(tx);
            scheduler::run(&model, &tok, &mut kv, rx, &scheduler::Config { max_seqs: 1, max_batch_tokens: 256, min_prefill: 32 }, None);
            for e in out {
                match e {
                    scheduler::Event::Text(t) => print!("{t}"),
                    scheduler::Event::Error(e) => return Err(e.into()),
                    scheduler::Event::Done(_) => println!(),
                }
            }
            Ok(())
        }
        "generate" => {
            let params = GenParams {
                max_tokens: args.num("max-tokens", 256)?,
                temperature: args.num("temperature", 0.7)?,
                top_p: args.num("top-p", 0.9)?,
                seed: args.num("seed", 42)?,
                json: args.get("json") == Some("true"),
            };
            let print = |t: &str| {
                print!("{t}");
                std::io::stdout().flush().is_ok()
            };
            let stats = match args.get("draft") {
                // Speculative decoding: a small draft model proposes, this model verifies (spec.rs).
                Some(path) => {
                    let dg = Gguf::open(Path::new(path))?;
                    let draft = Model::load(&dg)?;
                    let dtok = Tokenizer::from_gguf(&dg)?;
                    // A draft with a different vocabulary would propose meaningless token ids.
                    if dtok.vocab_len() != tok.vocab_len()
                        || (0..tok.vocab_len() as u32).step_by(997).any(|i| dtok.token_text(i) != tok.token_text(i))
                    {
                        return Err("the draft model must use the same tokenizer as the target".into());
                    }
                    let k = args.num("spec-k", 4)?;
                    let (stats, spec) =
                        spec::generate_speculative(&model, &draft, &tok, args.req("prompt")?, &params, k, print)?;
                    eprintln!(
                        "\n[speculative k={k}: {} rounds, accepted {}/{} proposals ({:.0}%), {:.2} tokens per target pass]",
                        spec.rounds,
                        spec.accepted,
                        spec.proposed,
                        100.0 * spec.accepted as f64 / spec.proposed.max(1) as f64,
                        stats.completion_tokens as f64 / spec.rounds.max(1) as f64
                    );
                    stats
                }
                None => generate::generate(&model, &tok, &mut state, args.req("prompt")?, &params, print)?,
            };
            eprintln!(
                "\n[prompt {} tokens in {:.0} ms | {} tokens at {:.2} tok/s | {}]",
                stats.prompt_tokens,
                stats.prefill_ms,
                stats.completion_tokens,
                stats.decode_tok_per_s(),
                stats.finish_reason
            );
            Ok(())
        }
        "logits" => {
            let ids = tok.encode(args.req("prompt")?);
            if ids.is_empty() || ids.len() > state.ctx {
                return Err(format!("prompt is {} tokens; must be 1..={}", ids.len(), state.ctx).into());
            }
            let p = model.forward_prefill(&mut state, &ids, 0);
            ops::softmax(p);
            let mut top: Vec<usize> = (0..p.len()).collect();
            top.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
            for &id in top.iter().take(args.num("top", 10)?) {
                println!("{id} {:.6} {:?}", p[id].ln(), tok.token_text(id as u32));
            }
            Ok(())
        }
        "bench" => bench::run(
            &model,
            &tok,
            &mut state,
            args.num("max-tokens", 64)?,
            args.get("profile").is_some_and(|v| v != "0"),
            args.get("ab"),
        ),
        "serve" => {
            let per_block = model.cfg.n_layers * kv::BLOCK * (model.cfg.kv_k_dim + model.cfg.kv_v_dim) * 4; // f32
            let n_blocks = (args.num("kv-mb", 2048usize)? << 20) / per_block;
            let mut kv = kv::PagedKv::for_model(n_blocks, &model.cfg);
            let cfg = scheduler::Config {
                max_seqs: args.num("max-seqs", 8)?,
                max_batch_tokens: args.num("batch-tokens", 256)?,
                min_prefill: args.num("gpu-min", 32)?,
            };
            // Prometheus /metrics + /healthz on a side port; spans go to OTEL_EXPORTER_OTLP_ENDPOINT if set.
            if let Some(a) = args.get("metrics-addr") {
                telemetry::serve_http(a)?;
            }
            telemetry::init_exporter("engine");
            let use_gpu = args.get("gpu").is_some_and(|v| v != "0");
            #[cfg(not(feature = "vulkan"))]
            if use_gpu {
                return Err("--gpu needs an engine built with: cargo build --release --features vulkan".into());
            }
            #[cfg(feature = "vulkan")]
            let device = if use_gpu { Some(gpu::Gpu::new()?) } else { None };
            #[cfg(feature = "vulkan")]
            let mut prefill = match &device {
                Some(d) => Some(gpu::GpuPrefill::new(d, &model, args.num("gpu-ctx", 4096)?)?),
                None => None,
            };
            #[cfg(feature = "vulkan")]
            let gpu = prefill.as_mut().map(|p| p as &mut dyn scheduler::Prefill);
            #[cfg(not(feature = "vulkan"))]
            let gpu = None;
            server::serve(args.get("addr").unwrap_or("127.0.0.1:7070"), &model, &tok, &mut kv, &cfg, gpu, vision.as_ref())
        }
        other => Err(format!("unknown command '{other}' (try: engine help)").into()),
    }
}

fn info(g: &Gguf) -> Result<()> {
    println!("GGUF v{}  |  {} metadata keys  |  {} tensors\n", g.version, g.meta.len(), g.tensors.len());
    let mut keys: Vec<_> = g.meta.keys().collect();
    keys.sort();
    for k in keys {
        let v = match &g.meta[k] {
            Value::Arr(a) => format!("[array of {}]", a.len()),
            Value::Str(s) if s.len() > 80 => format!("{:?}...", &s[..s.floor_char_boundary(80)]),
            other => format!("{other:?}"),
        };
        println!("{k:45} {v}");
    }
    println!();
    let mut total = 0u64;
    for t in &g.tensors {
        let n: u64 = t.dims.iter().product();
        total += n;
        println!("{:32} {:8} {:?}", t.name, ggml_type_name(t.ggml_type), t.dims);
    }
    println!("\n{:.1} M parameters", total as f64 / 1e6);
    Ok(())
}

/// Print one row of a tensor as f32, one value per line (used by tests/check_quants.py).
fn tensor_row(g: &Gguf, name: &str, row: usize) -> Result<()> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    let dtype = gguf::DType::from_ggml(t.ggml_type)?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.iter().skip(1).product::<u64>() as usize;
    if row >= rows.max(1) {
        return Err(format!("row {row} out of range ({rows} rows)").into());
    }
    let rb = dtype.bytes_for(cols)?;
    let mut out = vec![0f32; cols];
    ops::dequant_row(dtype, &g.tensor_bytes(t)?[row * rb..(row + 1) * rb], &mut out);
    let mut s = String::with_capacity(cols * 12);
    for v in out {
        s.push_str(&format!("{v:e}\n"));
    }
    print!("{s}");
    Ok(())
}
