//! The engine's wire protocol: newline-delimited JSON over TCP. Deliberately tiny so the Go
//! gateway owns everything HTTP (auth, queueing, OpenAI compatibility, SSE). See the book, appendix "Decision Log" (4).
//!
//!   -> {"prompt": "...", "max_tokens": 128, "temperature": 0.7, "top_p": 0.9, "seed": 1}\n
//!   <- {"token": "Hel"}\n
//!   <- {"token": "lo"}\n
//!   <- {"done": true, "finish_reason": "stop", "prompt_tokens": 12, ...}\n
//!   (or {"error": "..."}\n)
//!
//! One request per connection, one connection at a time: the engine has one KV cache, so requests
//! are serialized. The gateway queues in front of it. (Continuous batching is a journey milestone.)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

use serde::Deserialize;
use serde_json::json;

use crate::generate::{GenParams, generate};
use crate::gguf::Result;
use crate::model::{Model, State};
use crate::tokenizer::Tokenizer;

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

pub fn serve(addr: &str, model: &Model, tok: &Tokenizer, state: &mut State) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("engine listening on {addr} (one request at a time)");
    for conn in listener.incoming() {
        let conn = match conn {
            Ok(c) => c,
            Err(e) => {
                eprintln!("accept: {e}");
                continue;
            }
        };
        if let Err(e) = handle(conn, model, tok, state) {
            eprintln!("request failed: {e}");
        }
    }
    Ok(())
}

fn handle(conn: TcpStream, model: &Model, tok: &Tokenizer, state: &mut State) -> Result<()> {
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
        max_tokens: req.max_tokens.clamp(1, state.ctx),
        temperature: req.temperature.clamp(0.0, 5.0),
        top_p: req.top_p.clamp(0.0, 1.0),
        seed: req.seed.unwrap_or_else(|| std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64)),
    };

    // A failed write means the client went away: returning false stops generation early.
    let result =
        generate(model, tok, state, &req.prompt, &params, |text| send(&mut writer, &json!({"token": text})).is_ok());
    match result {
        Ok(s) => {
            eprintln!(
                "prompt {} (cached {}) | prefill {:.0} ms | {} tokens at {:.1} tok/s | {}",
                s.prompt_tokens,
                s.cached_tokens,
                s.prefill_ms,
                s.completion_tokens,
                s.decode_tok_per_s(),
                s.finish_reason
            );
            send(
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
            )
        }
        Err(e) => send(&mut writer, &json!({"error": e.to_string()})),
    }
}

fn send(w: &mut TcpStream, v: &serde_json::Value) -> Result<()> {
    let mut buf = serde_json::to_vec(v)?;
    buf.push(b'\n');
    w.write_all(&buf)?;
    Ok(())
}
