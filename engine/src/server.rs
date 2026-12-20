//! The engine's wire protocol: newline-delimited JSON over TCP. Deliberately tiny so the Go
//! gateway owns everything HTTP (auth, queueing, OpenAI compatibility, SSE). See the book, appendix "Decision Log" (4).
//!
//!   -> {"prompt": "...", "max_tokens": 128, "temperature": 0.7, "top_p": 0.9, "seed": 1}\n
//!      (optional: "json": true, "images": [base64 RGB pixels, ...], "traceparent": "...")
//!   <- {"token": "Hel"}\n
//!   <- {"token": "lo"}\n
//!   <- {"done": true, "finish_reason": "stop", "prompt_tokens": 12, ...}\n
//!   (or {"error": "..."}\n)
//!
//! One request per connection, many connections at once: each connection gets a thread that parses,
//! tokenizes and streams, while ONE scheduler thread owns the model and the KV cache and batches
//! every active request into each forward pass (scheduler.rs). See the book, Part III.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Sender};

use serde::Deserialize;
use serde_json::json;

use crate::batch::Embeds;
use crate::generate::GenParams;
use crate::gguf::Result;
use crate::kv::PagedKv;
use crate::model::Model;
use crate::scheduler::{self, Event, Prefill};
use crate::tokenizer::Tokenizer;
use crate::vision::Vision;

#[derive(Deserialize)]
struct Request {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    seed: Option<u64>,
    /// Constrain the output to a single JSON object (constrained decoding).
    #[serde(default)]
    json: bool,
    /// One per `<image>` in the prompt: base64 of raw RGB pixels, in the size the vision model wants.
    #[serde(default)]
    images: Vec<String>,
    /// W3C trace context from the gateway ("00-<trace id>-<span id>-01"), for distributed tracing.
    #[serde(default)]
    traceparent: Option<String>,
}
fn default_max_tokens() -> usize {
    256
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.9
}

const MAX_REQUEST_BYTES: u64 = 4 << 20;

// ANCHOR: serve
pub fn serve(addr: &str, model: &Model, tok: &Tokenizer, kv: &mut PagedKv, cfg: &scheduler::Config, gpu: Option<&mut dyn Prefill>, vision: Option<&Vision>) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "engine listening on {addr} | up to {} sequences per batch, {} tokens per step | KV pool {} tokens ({:.0} MiB)",
        cfg.max_seqs,
        cfg.max_batch_tokens,
        kv.n_blocks * crate::kv::BLOCK,
        kv.bytes() as f64 / (1 << 20) as f64
    );
    let (tx, rx) = mpsc::channel();
    // Scoped threads may borrow `model` and `tok` from this stack frame: the scope guarantees they
    // finish before serve() returns, so no Arc or 'static lifetimes are needed.
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for conn in listener.incoming() {
                match conn {
                    Ok(c) => {
                        let tx = tx.clone();
                        scope.spawn(move || {
                            if let Err(e) = handle(c, tok, model.cfg.max_ctx, tx, vision) {
                                eprintln!("request failed: {e}");
                            }
                        });
                    }
                    Err(e) => eprintln!("accept: {e}"),
                }
            }
        });
        // The scheduler stays on this thread: a GPU's mapped memory can't move to another one.
        scheduler::run(model, tok, kv, rx, cfg, gpu);
    });
    Ok(())
}
// ANCHOR_END: serve

fn handle(conn: TcpStream, tok: &Tokenizer, max_ctx: usize, sched: Sender<scheduler::Request>, vision: Option<&Vision>) -> Result<()> {
    let received = std::time::SystemTime::now();
    conn.set_nodelay(true)?; // send each token immediately instead of batching small packets (Nagle)
    let mut writer = conn.try_clone()?;
    let mut line = String::new();
    // `take` caps how much a client can make us buffer: the request is untrusted input.
    BufReader::new(conn).take(MAX_REQUEST_BYTES).read_line(&mut line)?;

    let req: Request = match serde_json::from_str(&line) {
        Ok(r) => r,
        Err(e) => return send(&mut writer, &json!({"error": format!("bad request: {e}")})),
    };
    let params = GenParams {
        max_tokens: req.max_tokens.clamp(1, max_ctx),
        temperature: req.temperature.clamp(0.0, 5.0),
        top_p: req.top_p.clamp(0.0, 1.0),
        seed: req.seed.unwrap_or_else(|| std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64)),
        json: req.json,
    };
    let (events, rx) = mpsc::channel();
    // Tokenizing (and looking at pictures) here, on the connection's thread, keeps that work off the
    // scheduler's critical path.
    let (prompt, images) = match read_prompt(&req, tok, vision) {
        Ok(p) => p,
        Err(e) => return send(&mut writer, &json!({"error": e.to_string()})),
    };
    sched.send(scheduler::Request { prompt, params, images, events })?;
    drop(sched);

    for ev in rx {
        match ev {
            // A failed write means the client left: returning drops `rx`, the scheduler's next send
            // fails, and it cancels the sequence and frees its KV blocks.
            Event::Text(t) => send(&mut writer, &json!({"token": t}))?,
            Event::Error(e) => return send(&mut writer, &json!({"error": e})),
            Event::Done(s) => {
                crate::telemetry::finish_request(req.traceparent.as_deref(), received, &s);
                return send(
                    &mut writer,
                    &json!({
                        "done": true,
                        "finish_reason": s.finish_reason,
                        "prompt_tokens": s.prompt_tokens,
                        "cached_tokens": s.cached_tokens,
                        "completion_tokens": s.completion_tokens,
                        "prefill_ms": s.prefill_ms,
                        "decode_tok_per_s": s.decode_tok_per_s(),
                    }),
                );
            }
        }
    }
    send(&mut writer, &json!({"error": "engine stopped"}))
}

fn read_prompt(req: &Request, tok: &Tokenizer, vision: Option<&Vision>) -> Result<(Vec<u32>, Vec<Embeds>)> {
    if req.images.is_empty() {
        return Ok((tok.encode(&req.prompt), Vec::new()));
    }
    let v = vision.ok_or("this engine can't read images: start it with --mmproj")?;
    let pictures = req.images.iter().map(|s| base64(s)).collect::<Result<Vec<_>>>()?;
    crate::vision::splice(v, tok, &req.prompt, &pictures)
}

/// Standard base64, with or without padding.
fn base64(s: &str) -> Result<Vec<u8>> {
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for group in s.chunks(4) {
        let mut bits = 0u32;
        for &c in group {
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return Err("image is not valid base64".into()),
            };
            bits = bits << 6 | v as u32;
        }
        if group.len() == 1 {
            return Err("image is not valid base64".into());
        }
        bits <<= 6 * (4 - group.len());
        out.extend_from_slice(&bits.to_be_bytes()[1..group.len()]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_values() {
        for (text, want) in [("", ""), ("Zg==", "f"), ("Zm8=", "fo"), ("Zm8", "fo"), ("Zm9v", "foo"), ("Zm9vYmFy", "foobar")] {
            assert_eq!(base64(text).unwrap(), want.as_bytes(), "{text}");
        }
        assert_eq!(base64("+/8A").unwrap(), [0xfb, 0xff, 0x00]);
        assert!(base64("Zm9v!").is_err() && base64("Z").is_err());
    }
}

fn send(w: &mut TcpStream, v: &serde_json::Value) -> Result<()> {
    let mut buf = serde_json::to_vec(v)?;
    buf.push(b'\n');
    w.write_all(&buf)?;
    Ok(())
}
