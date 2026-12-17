//! Observability for the engine, standard library + serde_json only:
//!
//! - W3C Trace Context: the gateway sends `"traceparent": "00-<trace>-<span>-01"` in the request;
//!   we record a span per request (with queued / prefill / decode children) and log it.
//! - OTLP/HTTP JSON export of those spans when OTEL_EXPORTER_OTLP_ENDPOINT is set (else a no-op).
//! - Prometheus metrics and a health check on a small HTTP listener (`engine serve --metrics-addr`).
//!
//! See the book, "Observability: Traces Through Three Languages".

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::generate::Stats;
use crate::gguf::Result;

// ---------------------------------------------------------------------------------------------
// Trace context and spans

// ANCHOR: traceparent
/// Parse a W3C `traceparent` ("00-<32 hex trace id>-<16 hex parent span id>-<2 hex flags>").
/// Returns (trace id, parent span id). Anything malformed is ignored, as the spec asks: we then
/// start a fresh trace instead of failing the request.
pub fn parse_traceparent(s: &str) -> Option<(String, String)> {
    let p: Vec<&str> = s.trim().split('-').collect();
    let lower_hex = |x: &str| x.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let nonzero = |x: &str| x.bytes().any(|b| b != b'0');
    match p[..] {
        [v, t, s, f] if v.len() == 2 && v != "ff" && t.len() == 32 && s.len() == 16 && f.len() == 2 => {
            (p.iter().all(|x| lower_hex(x)) && nonzero(t) && nonzero(s)).then(|| (t.to_string(), s.to_string()))
        }
        _ => None,
    }
}
// ANCHOR_END: traceparent

/// A random id of `bytes` bytes as lowercase hex. Trace ids need to be unique, not secret, so std's
/// randomly seeded hasher (fresh keys per RandomState) is enough: no `rand` crate.
pub fn new_id(bytes: usize) -> String {
    use std::hash::{BuildHasher, Hasher};
    static N: AtomicU64 = AtomicU64::new(0);
    (0..bytes.div_ceil(8))
        .map(|_| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(N.fetch_add(1, Relaxed));
            h.write_u128(unix_nanos(SystemTime::now()));
            format!("{:016x}", h.finish())
        })
        .collect::<String>()[..bytes * 2]
        .to_string()
}

fn unix_nanos(t: SystemTime) -> u128 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos())
}

pub struct Span {
    pub name: &'static str,
    pub trace_id: String,
    pub span_id: String,
    pub parent: Option<String>,
    pub start: SystemTime,
    pub end: SystemTime,
    pub attrs: Vec<(&'static str, Value)>,
}

// ANCHOR: otlp_span
/// One span in OTLP/JSON. Ids are hex strings, times are nanoseconds since the Unix epoch written as
/// decimal strings (64-bit integers don't survive a trip through JavaScript numbers).
fn otlp_span(s: &Span) -> Value {
    let attrs: Vec<Value> = s
        .attrs
        .iter()
        .map(|(k, v)| {
            let value = match v {
                Value::Number(n) if n.is_i64() || n.is_u64() => json!({"intValue": n.to_string()}),
                Value::Number(n) => json!({"doubleValue": n.as_f64()}),
                Value::Bool(b) => json!({"boolValue": b}),
                Value::String(x) => json!({"stringValue": x}),
                other => json!({"stringValue": other.to_string()}),
            };
            json!({"key": k, "value": value})
        })
        .collect();
    json!({
        "traceId": s.trace_id,
        "spanId": s.span_id,
        "parentSpanId": s.parent.as_deref().unwrap_or(""),
        "name": s.name,
        "kind": if s.parent.is_some() { 1 } else { 2 }, // INTERNAL, or SERVER for a trace's root
        "startTimeUnixNano": unix_nanos(s.start).to_string(),
        "endTimeUnixNano": unix_nanos(s.end).to_string(),
        "attributes": attrs,
    })
}
// ANCHOR_END: otlp_span

fn otlp_payload(service: &str, spans: &[Value]) -> Value {
    json!({"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": service}}]},
        "scopeSpans": [{"scope": {"name": "inference-engine"}, "spans": spans}],
    }]})
}

// ---------------------------------------------------------------------------------------------
// OTLP/HTTP exporter: a background thread that batches spans and POSTs them. No-op when unset.

static EXPORTER: OnceLock<Sender<Value>> = OnceLock::new();

/// Start the exporter if OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. http://localhost:4318).
pub fn init_exporter(service: &'static str) {
    let Ok(base) = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT") else { return };
    let Some(rest) = base.trim().trim_end_matches('/').strip_prefix("http://").map(str::to_string) else {
        eprintln!("OTEL_EXPORTER_OTLP_ENDPOINT must start with http:// (no TLS here); tracing export off");
        return;
    };
    let (host, path) = match rest.split_once('/') {
        Some((h, p)) => (h.to_string(), format!("/{p}/v1/traces")),
        None => (rest, "/v1/traces".to_string()),
    };
    let (tx, rx) = mpsc::channel::<Value>();
    if EXPORTER.set(tx).is_err() {
        return;
    }
    eprintln!("exporting spans to http://{host}{path}");
    std::thread::spawn(move || {
        // Batch: wait for one span, then take whatever else arrives within a second.
        while let Ok(first) = rx.recv() {
            let mut batch = vec![first];
            let deadline = Instant::now() + Duration::from_secs(1);
            while let Ok(s) = rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                batch.push(s);
            }
            if let Err(e) = post(&host, &path, &otlp_payload(service, &batch)) {
                eprintln!("otlp export failed ({} spans dropped): {e}", batch.len());
            }
        }
    });
}

/// A minimal HTTP/1.1 POST over a raw socket: enough for an OTLP collector on the local network.
fn post(host: &str, path: &str, body: &Value) -> Result<()> {
    let body = serde_json::to_vec(body)?;
    let addr = host.to_socket_addrs()?.next().ok_or("cannot resolve collector")?;
    let mut c = TcpStream::connect_timeout(&addr, Duration::from_secs(3))?;
    c.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(
        c,
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    c.write_all(&body)?;
    let mut status = String::new();
    BufReader::new(c).read_line(&mut status)?;
    match status.split(' ').nth(1) {
        Some(code) if code.starts_with('2') => Ok(()),
        _ => Err(format!("collector answered {:?}", status.trim()).into()),
    }
}

fn export(spans: &[Span]) {
    if let Some(tx) = EXPORTER.get() {
        for s in spans {
            let _ = tx.send(otlp_span(s));
        }
    }
}

// ANCHOR: request_spans
/// Called once a request is done. The scheduler measured prefill (admission -> first token) and
/// decode (first token -> done); the connection thread knows when the request arrived. Working
/// backwards from "now" gives the three phases without threading clocks through the scheduler.
pub fn finish_request(traceparent: Option<&str>, received: SystemTime, s: &Stats) {
    let done = SystemTime::now();
    let ms = |x: f64| Duration::from_secs_f64(x.max(0.0) / 1000.0);
    let first = done.checked_sub(ms(s.decode_ms)).unwrap_or(done).max(received);
    let admitted = first.checked_sub(ms(s.prefill_ms)).unwrap_or(first).max(received);

    let (trace_id, parent) = match traceparent.and_then(parse_traceparent) {
        Some((t, p)) => (t, Some(p)),
        None => (new_id(16), None),
    };
    let root = new_id(8);
    let child = |name, start, end, attrs| Span {
        name,
        trace_id: trace_id.clone(),
        span_id: new_id(8),
        parent: Some(root.clone()),
        start,
        end,
        attrs,
    };
    let spans = [
        Span {
            name: "engine.request",
            trace_id: trace_id.clone(),
            span_id: root.clone(),
            parent,
            start: received,
            end: done,
            attrs: vec![
                ("prompt_tokens", json!(s.prompt_tokens)),
                ("cached_tokens", json!(s.cached_tokens)),
                ("completion_tokens", json!(s.completion_tokens)),
                ("finish_reason", json!(s.finish_reason)),
            ],
        },
        child("engine.queued", received, admitted, vec![]),
        child("engine.prefill", admitted, first, vec![("tokens", json!(s.prompt_tokens.saturating_sub(s.cached_tokens)))]),
        child("engine.decode", first, done, vec![("tokens", json!(s.completion_tokens))]),
    ];
    let dur = |a: SystemTime, b: SystemTime| b.duration_since(a).unwrap_or_default().as_secs_f64() * 1000.0;
    eprintln!(
        "trace {trace_id} span {root} | queued {:.0} ms | prefill {:.0} ms | decode {:.0} ms",
        dur(received, admitted),
        dur(admitted, first),
        dur(first, done)
    );
    export(&spans);

    METRICS.requests.fetch_add(1, Relaxed);
    METRICS.prompt_tokens.fetch_add(s.prompt_tokens as u64, Relaxed);
    METRICS.cached_tokens.fetch_add(s.cached_tokens as u64, Relaxed);
    METRICS.completion_tokens.fetch_add(s.completion_tokens as u64, Relaxed);
    METRICS.queue_wait.observe(dur(received, admitted) / 1000.0);
    if s.completion_tokens > 1 {
        METRICS.itl.observe(s.decode_ms / 1000.0 / (s.completion_tokens - 1) as f64); // mean gap of this request
    }
}
// ANCHOR_END: request_spans

// ---------------------------------------------------------------------------------------------
// Prometheus metrics

const BUCKETS: [f64; 12] = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0];

/// A lock-free Prometheus histogram: one counter per bucket plus a sum in microseconds.
pub struct Histogram {
    counts: [AtomicU64; BUCKETS.len() + 1],
    sum_us: AtomicU64,
}

impl Histogram {
    const fn new() -> Self {
        Histogram { counts: [const { AtomicU64::new(0) }; BUCKETS.len() + 1], sum_us: AtomicU64::new(0) }
    }
    pub fn observe(&self, secs: f64) {
        let i = BUCKETS.iter().position(|&b| secs <= b).unwrap_or(BUCKETS.len());
        self.counts[i].fetch_add(1, Relaxed);
        self.sum_us.fetch_add((secs * 1e6) as u64, Relaxed);
    }
    fn write(&self, out: &mut String, name: &str, help: &str) {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
        let mut cum = 0;
        for (i, c) in self.counts.iter().enumerate() {
            cum += c.load(Relaxed);
            let le = BUCKETS.get(i).map_or("+Inf".to_string(), |b| b.to_string());
            out.push_str(&format!("{name}_bucket{{le=\"{le}\"}} {cum}\n"));
        }
        let sum = self.sum_us.load(Relaxed) as f64 / 1e6;
        out.push_str(&format!("{name}_sum {sum}\n{name}_count {cum}\n"));
    }
}

pub struct Metrics {
    scheduler_up: AtomicBool,
    kv_blocks_total: AtomicU64,
    kv_blocks_free: AtomicU64,
    running: AtomicU64,
    waiting: AtomicU64,
    steps: AtomicU64,
    step_tokens: AtomicU64,
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    step_time: Histogram,
    itl: Histogram,
    queue_wait: Histogram,
}

pub static METRICS: Metrics = Metrics {
    scheduler_up: AtomicBool::new(false),
    kv_blocks_total: AtomicU64::new(0),
    kv_blocks_free: AtomicU64::new(0),
    running: AtomicU64::new(0),
    waiting: AtomicU64::new(0),
    steps: AtomicU64::new(0),
    step_tokens: AtomicU64::new(0),
    requests: AtomicU64::new(0),
    prompt_tokens: AtomicU64::new(0),
    cached_tokens: AtomicU64::new(0),
    completion_tokens: AtomicU64::new(0),
    step_time: Histogram::new(),
    itl: Histogram::new(),
    queue_wait: Histogram::new(),
};

// ANCHOR: record_step
/// The scheduler calls this after every forward pass. Atomics, not a lock: the hot loop never waits
/// for a scrape.
pub fn record_step(running: usize, waiting: usize, kv_total: usize, kv_free: usize, tokens: usize, took: Duration) {
    let m = &METRICS;
    m.running.store(running as u64, Relaxed);
    m.waiting.store(waiting as u64, Relaxed);
    m.kv_blocks_total.store(kv_total as u64, Relaxed);
    m.kv_blocks_free.store(kv_free as u64, Relaxed);
    m.steps.fetch_add(1, Relaxed);
    m.step_tokens.fetch_add(tokens as u64, Relaxed);
    m.step_time.observe(took.as_secs_f64());
}
// ANCHOR_END: record_step

/// Marks the scheduler thread alive for /healthz while it exists (also if it panics: Drop runs).
pub struct SchedulerAlive;
impl SchedulerAlive {
    pub fn new() -> Self {
        METRICS.scheduler_up.store(true, Relaxed);
        SchedulerAlive
    }
}
impl Drop for SchedulerAlive {
    fn drop(&mut self) {
        METRICS.scheduler_up.store(false, Relaxed);
    }
}

pub fn render_metrics() -> String {
    let m = &METRICS;
    let mut out = String::new();
    let used = m.kv_blocks_total.load(Relaxed).saturating_sub(m.kv_blocks_free.load(Relaxed));
    for (name, kind, help, v) in [
        ("engine_up", "gauge", "1 while the scheduler thread is running.", m.scheduler_up.load(Relaxed) as u64),
        ("engine_kv_blocks_total", "gauge", "KV cache blocks in the pool (16 tokens each).", m.kv_blocks_total.load(Relaxed)),
        ("engine_kv_blocks_free", "gauge", "Blocks free or evictable (cached prefix, unused).", m.kv_blocks_free.load(Relaxed)),
        ("engine_kv_blocks_used", "gauge", "Blocks held by running sequences.", used),
        ("engine_running_sequences", "gauge", "Sequences in the current batch.", m.running.load(Relaxed)),
        ("engine_waiting_sequences", "gauge", "Requests queued for admission.", m.waiting.load(Relaxed)),
        ("engine_steps_total", "counter", "Forward passes run.", m.steps.load(Relaxed)),
        ("engine_step_tokens_total", "counter", "Tokens processed by forward passes (prefill + decode).", m.step_tokens.load(Relaxed)),
        ("engine_requests_total", "counter", "Requests completed.", m.requests.load(Relaxed)),
        ("engine_prompt_tokens_total", "counter", "Prompt tokens of completed requests.", m.prompt_tokens.load(Relaxed)),
        ("engine_cached_prompt_tokens_total", "counter", "Prompt tokens served from the prefix cache.", m.cached_tokens.load(Relaxed)),
        ("engine_completion_tokens_total", "counter", "Tokens generated.", m.completion_tokens.load(Relaxed)),
    ] {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n"));
    }
    m.step_time.write(&mut out, "engine_step_seconds", "Time of one scheduler step (one batched forward pass).");
    m.itl.write(&mut out, "engine_inter_token_seconds", "Mean gap between generated tokens, one sample per request.");
    m.queue_wait.write(&mut out, "engine_queue_seconds", "Arrival to admission into the batch.");
    out
}

// ANCHOR: http
/// GET /metrics (Prometheus text format) and GET /healthz, on their own port so a slow scrape can
/// never sit in the inference protocol's way. One thread, one request per connection: scrapes are
/// tiny and rare. The read timeout stops a silent client from blocking the probes behind it.
pub fn serve_http(addr: &str) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("metrics on http://{addr}/metrics, health on /healthz");
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let _ = answer(conn);
        }
    });
    Ok(())
}

fn answer(mut c: TcpStream) -> Result<()> {
    c.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut line = String::new();
    BufReader::new((&c).take(8192)).read_line(&mut line)?;
    let (status, body) = match line.split(' ').take(2).collect::<Vec<_>>()[..] {
        ["GET", "/metrics"] => ("200 OK", render_metrics()),
        ["GET", "/healthz"] if METRICS.scheduler_up.load(Relaxed) => ("200 OK", "ok\n".into()),
        ["GET", "/healthz"] => ("503 Service Unavailable", "scheduler not running\n".into()),
        _ => ("404 Not Found", "not found\n".into()),
    };
    write!(
        c,
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}
// ANCHOR_END: http

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traceparent_parsing() {
        let ok = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        assert_eq!(
            parse_traceparent(ok),
            Some(("4bf92f3577b34da6a3ce929d0e0e4736".into(), "00f067aa0ba902b7".into()))
        );
        for bad in [
            "",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",       // missing flags
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",    // all-zero trace id
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",    // uppercase
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",    // forbidden version
        ] {
            assert_eq!(parse_traceparent(bad), None, "{bad:?}");
        }
        let id = new_id(16);
        assert_eq!(id.len(), 32);
        assert_ne!(id, new_id(16));
        assert_eq!(new_id(8).len(), 16);
    }

    #[test]
    fn otlp_json_shape_and_export_over_http() {
        // A one-shot fake collector: accept one POST, answer 200, hand the body back.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let host = l.local_addr().unwrap().to_string();
        let got = std::thread::spawn(move || {
            let (c, _) = l.accept().unwrap();
            let mut r = BufReader::new(c.try_clone().unwrap());
            let (mut line, mut len) = (String::new(), 0);
            r.read_line(&mut line).unwrap();
            assert!(line.starts_with("POST /v1/traces "), "{line}");
            loop {
                let mut h = String::new();
                r.read_line(&mut h).unwrap();
                if h == "\r\n" {
                    break;
                }
                if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            (&c).write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").unwrap();
            serde_json::from_slice::<Value>(&body).unwrap()
        });
        let t = SystemTime::now();
        let span = Span {
            name: "engine.request",
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4736".into(),
            span_id: "00f067aa0ba902b7".into(),
            parent: None,
            start: t,
            end: t + Duration::from_millis(5),
            attrs: vec![("prompt_tokens", json!(12)), ("finish_reason", json!("stop"))],
        };
        post(&host, "/v1/traces", &otlp_payload("engine", &[otlp_span(&span)])).unwrap();
        let v = got.join().unwrap();
        let s = &v["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
        assert_eq!(v["resourceSpans"][0]["resource"]["attributes"][0]["value"]["stringValue"], "engine");
        assert_eq!(s["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(s["kind"], 2);
        assert_eq!(s["attributes"][0]["value"]["intValue"], "12");
        let (a, b): (u128, u128) =
            (s["startTimeUnixNano"].as_str().unwrap().parse().unwrap(), s["endTimeUnixNano"].as_str().unwrap().parse().unwrap());
        assert_eq!(b - a, 5_000_000);
    }

    #[test]
    fn metrics_text_has_histograms() {
        let h = Histogram::new();
        h.observe(0.003);
        h.observe(20.0);
        let mut out = String::new();
        h.write(&mut out, "x", "help");
        assert!(out.contains("x_bucket{le=\"0.005\"} 1\n"), "{out}");
        assert!(out.contains("x_bucket{le=\"+Inf\"} 2\n"));
        assert!(out.contains("x_count 2\n"));
        assert!(render_metrics().contains("# TYPE engine_kv_blocks_used gauge"));
    }
}
