# Observability: Traces Through Three Languages

> **Source:** `engine/src/telemetry.rs`, `server/telemetry.go`, `server/engine.go`, `server/gate.go`,
> `agent/llm.py`, `deploy/compose/` ·
> **You'll learn:** what a distributed trace is and how W3C Trace Context stitches one together
> across Python, Go and Rust; how to write the OTLP/JSON wire format by hand; how to give the engine
> its own Prometheus endpoint without slowing the hot loop; and how to watch all of it in Jaeger
> and Grafana.

The agent from Part IV asks a question. Two seconds later it gets an answer. Where did those two
seconds go?

Up to now each program could only tell you about itself. The gateway's `/metrics` knows how long a
request waited for a slot. The engine prints a line with its time to first token. The agent's trace
file knows how long each LLM call took. Three programs, three clocks, three log formats, and no way
to say "*this* engine log line belongs to *that* agent step".

This chapter fixes that with one idea: **pass an id along with every request**, and have every
program record what it did under that id.

## Spans and traces

A **span** is one timed operation: a name, a start time, an end time, and some attributes. "The
engine prefilled 21 tokens from 12:00:00.100 to 12:00:00.229" is a span.

A **trace** is a tree of spans. Each span has a **trace id** (the same for the whole tree) and a
**parent span id** (the span that caused it). Here's the tree for one agent call, as our three
programs record it:

```text
agent.llm_call                        (Python)
└── HTTP POST /v1/chat/completions    (Go)
    ├── gateway.queue_wait            (Go)
    └── engine.generate               (Go)
        ├── engine.stream             (Go)
        └── engine.request            (Rust)
            ├── engine.queued         (Rust)
            ├── engine.prefill        (Rust)
            └── engine.decode         (Rust)
```

> [!IMPORTANT]
> **Pause and predict**
>
> The Rust engine creates `engine.request`. It needs to know two things to attach it in the right
> place: the trace id, and the id of its parent. Its parent is `engine.generate`, a span that lives
> in a different process, written in a different language. How does the engine find out that span's
> id?

The only connection between the gateway and the engine is the request itself, so the id has to
travel *inside the request*. That's all distributed tracing is: every hop forwards
`(trace id, my span id)` to the next hop, and the next hop records its spans with that span id as
their parent.

## W3C Trace Context: one header

The format of that pair is standardized as **W3C Trace Context**, a single header:

```text
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             │  │                                │                └ flags (01 = sampled)
             │  │                                └ parent span id, 8 bytes in hex
             │  └ trace id, 16 bytes in hex
             └ version
```

Every tracing system speaks it (Jaeger, Zipkin, Datadog, cloud vendors), which is why we use it even
though our three programs could have agreed on anything.

The agent starts the trace. One `ChatClient` is one agent run, so it gets one trace id; every call
gets a fresh span id:

```python
{{#include ../../../agent/llm.py:traceparent}}
```

`self.trace_id` is `secrets.token_hex(16)`, made once in `__init__`. `secrets` uses the operating
system's random source; ids only need to be unique, and 128 random bits are.

The gateway parses the header. The spec is strict about what to *do* with a bad one: ignore it and
start a new trace. A tracing header must never make a request fail.

```go
{{#include ../../../server/telemetry.go:parse}}
```

The engine does the same in Rust, without a regex crate:

```rust
{{#include ../../../engine/src/telemetry.rs:traceparent}}
```

> [!WARNING]
> **Common mistake: trusting the header**
>
> `traceparent` comes from the client, so it's untrusted input like any other. The regex anchors
> (`^...$`) and fixed lengths matter: without them, a client could send a 10 MB "trace id" and you'd
> copy it into every log line and span you write. Validate, then use.

## Spans in the gateway

In Go, the natural home for "the current span" is the request's `context.Context`, which already
flows through every function that handles the request:

```go
{{#include ../../../server/telemetry.go:span}}
```

`startSpan` looks for a parent in the context. If there is one, the new span joins its trace; if
not, it starts a new trace. That's the whole API.

The middleware creates the root span for every request. If the caller sent `traceparent`, it puts a
stand-in "remote parent" span in the context first, so the root becomes its child:

```go
{{#include ../../../server/telemetry.go:middleware}}
```

Two more spans come from two small hooks. `Gate.Acquire` opens `gateway.queue_wait`, so you can see
a request waiting for a slot. And the engine client wraps the old `Generate` (renamed `generate`):

```go
{{#include ../../../server/engine.go:traced}}
```

The interesting line is `req.Traceparent = span.Traceparent()`. That puts *our* span id into the JSON
line we send to the engine, as a new optional field:

```text
-> {"prompt": "...", "max_tokens": 24, ..., "traceparent": "00-74b5...-8f17...-01"}
```

Old engines ignore the field (serde skips unknown fields by default), and requests without it still
work, so nothing had to change in lockstep.

> [!NOTE]
> **What could be different**
>
> We could have used the OpenTelemetry SDKs: `go.opentelemetry.io/otel`, `opentelemetry-sdk` for
> Python, the `opentelemetry` crate for Rust. In a company codebase, you should: they handle
> sampling, batching, retries and dozens of exporters. Here they would add more code than the rest
> of the gateway, and hide the one idea this chapter is about. Ours is a few hundred lines in Go and Rust and 25 in Python,
> and speaks the same wire protocol, so you can swap the SDK in later without changing the
> collector or the dashboards.

## Spans in the engine

The engine's scheduler is the hot loop from Part III. We don't want to thread clocks and ids through
it. Do we have to?

> [!IMPORTANT]
> **Pause and predict**
>
> When a request finishes, the scheduler already reports `prefill_ms` (admission to first token) and
> `decode_ms` (first token to done) in its `Stats`. The connection thread knows when the request
> *arrived*. Can you get all three phases, queued, prefill and decode, from just these?

Yes: work backwards from "now". The first token came `decode_ms` ago; admission was `prefill_ms`
before that; everything between arrival and admission was queueing.

```rust
{{#include ../../../engine/src/telemetry.rs:request_spans}}
```

The only change to `server.rs` is one optional field on the request and one call when the `Done`
event arrives. The engine also prints the phases, so even without a collector you get a log line
that carries the trace id:

```text
prompt 36 (cached 16) | ttft 89 ms | 2 tokens at 58.8 tok/s | stop
trace 74b562c74d9dfe7c7d3b99ce933b9e8c span bd1f63e9011ccd7b | queued 0 ms | prefill 89 ms | decode 34 ms
```

Search all three programs' logs for `74b562c7...` and you have the request's whole story.

## Shipping spans: OTLP by hand

Spans are only useful in a place that can draw the tree. **OTLP** (the OpenTelemetry Protocol) is
how programs send spans to such a place. It has a gRPC flavor and an HTTP flavor; the HTTP flavor
accepts JSON, which every language can write with its standard library.

The request is `POST <endpoint>/v1/traces` with a body like this (trimmed; the ids and the 129 ms
duration are from the run below, the absolute timestamps are made up):

```json
{"resourceSpans": [{
  "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "engine"}}]},
  "scopeSpans": [{"scope": {"name": "inference-engine"}, "spans": [{
    "traceId": "74b562c74d9dfe7c7d3b99ce933b9e8c", "spanId": "bfbf7c8c9f11ab6b",
    "parentSpanId": "ece7961afcd3b148", "name": "engine.prefill", "kind": 1,
    "startTimeUnixNano": "1797541782312000000", "endTimeUnixNano": "1797541782441000000",
    "attributes": [{"key": "tokens", "value": {"intValue": "21"}}]
  }]}]
}]}
```

Two details trip people up. Ids are **hex strings** in OTLP/JSON (the protobuf form uses bytes). And
64-bit integers, nanosecond timestamps and `intValue`s, are written as **strings**, because a
JavaScript number can't hold every 64-bit integer exactly.

The Rust version:

```rust
{{#include ../../../engine/src/telemetry.rs:otlp_span}}
```

The Go version builds the same shape from maps:

```go
{{#include ../../../server/telemetry.go:otlp}}
```

The rule for all three exporters is the same: **observability must never hurt the thing it
observes.**

- **Off by default.** No `OTEL_EXPORTER_OTLP_ENDPOINT` (the standard variable name every SDK reads),
  no exporter: `exporter` is a nil pointer in Go, `EXPORTER` an empty `OnceLock` in Rust, and the
  Python function returns on its first line.
- **Never block a request.** Go and Rust hand spans to a background thread over a channel and batch
  them (once a second, or every 256 spans in Go). If Go's 4,096-span buffer is full, spans are
  dropped and counted in `ie_spans_dropped_total`, not waited for.
- **Never fail a request.** A dead collector produces a log line, not an error.

> [!CAUTION]
> The Python exporter is the exception to "never block": it posts each span synchronously with a
> 2-second timeout. An agent call takes seconds anyway, so this is fine while the collector is up,
> but a collector that is down-but-routable costs every LLM call up to 2 seconds. That trade-off is
> marked with a `shortcut:` comment in `agent/llm.py`.

## The whole trace, measured

Here is a real run on the author's laptop: engine (SmolLM2-360M Q8_0), gateway and a tiny collector
that prints what it receives, then two calls from the agent's `ChatClient`. The second call repeats
the first call's messages and adds two more, like an agent's next step. Spans for the first call:

| Process | Span | Duration |
|---|---|---|
| agent | `agent.llm_call` | 203.4 ms |
| gateway | `HTTP POST /v1/chat/completions` | 148.9 ms |
| gateway | `gateway.queue_wait` | 0.0 ms |
| gateway | `engine.generate` | 148.9 ms |
| gateway | `engine.stream` | 18.5 ms |
| engine | `engine.request` | 147.6 ms |
| engine | `engine.queued` | 0.3 ms |
| engine | `engine.prefill` | 129.0 ms |
| engine | `engine.decode` | 18.2 ms |

All 18 spans of both calls carried the same trace id, and every parent id pointed at a span that
exists: the gateway's root at the agent's span, the engine's root at `engine.generate`.

Read it top-down. Of 203 ms the agent waited, the gateway accounts for 149; the rest is outside the
gateway (Python building and sending the request, reading and parsing the reply). Inside, the
engine took 148, and 129 of those were prefill. Nobody waited in a queue. If this request felt slow,
the fix is in the prefill path, not in the gateway, not in queueing, and not in decoding.

The second call: 36 prompt tokens, 16 of them from the prefix cache, prefill 88.9 ms. That's the
prefix cache from Part III, visible per request.

> [!TIP]
> **Try it**
>
> No Docker needed. Start a collector that prints spans (any OTLP/HTTP receiver works; Jaeger's
> all-in-one is one binary), then:
>
> ```powershell
> $env:OTEL_EXPORTER_OTLP_ENDPOINT = "http://127.0.0.1:4318"
> .\engine\target\release\engine.exe serve --model models\smollm2-360m-instruct-q8_0.gguf --metrics-addr 127.0.0.1:9090
> cd server; go run . ; cd ..          # in a second terminal, same variable set
> python -m agent "What is 17 * 23?"   # in a third
> ```
>
> Open Jaeger at <http://localhost:16686>, pick service `agent`, and click the trace.

## Engine metrics: a side door

Traces answer "where did *this* request's time go?" Metrics answer "how is the system doing
*overall*?" The gateway has had `/metrics` since the load-testing chapter. The engine had nothing:
KV cache usage, queue depth inside the scheduler and step time were invisible from outside.

The engine's protocol port speaks newline-delimited JSON, not HTTP, so Prometheus can't scrape it.
We open a second port, `--metrics-addr`, with the smallest HTTP server that works:

```rust
{{#include ../../../engine/src/telemetry.rs:http}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> The scheduler updates the metrics after every forward pass, dozens of times a second. The HTTP
> thread reads them whenever Prometheus scrapes. What's the cheapest way to share them without the
> scheduler ever waiting for the scrape?

Atomics. Every gauge and counter is an `AtomicU64`; every histogram is an array of them. The
scheduler's cost per step is a handful of relaxed stores and adds, and there is no lock for a scrape
to hold:

```rust
{{#include ../../../engine/src/telemetry.rs:record_step}}
```

What the engine reports, from the same run:

```text
engine_up 1
engine_kv_blocks_total 409
engine_kv_blocks_used 0
engine_running_sequences 0
engine_waiting_sequences 0
engine_steps_total 17
engine_step_tokens_total 83
engine_prompt_tokens_total 87
engine_cached_prompt_tokens_total 16
engine_completion_tokens_total 15
engine_step_seconds_count 17
```

Prometheus turns counters into rates and ratios at query time. Two you'll use constantly:

- tokens per second: `rate(engine_completion_tokens_total[1m])`
- prefix-cache hit rate: `rate(engine_cached_prompt_tokens_total[5m]) / rate(engine_prompt_tokens_total[5m])`

That's why the engine exports raw counters and no "hit rate" gauge: a ratio of two counters can be
computed over any window; a pre-computed ratio can't be un-averaged.

The same port answers `GET /healthz`. It returns 200 only while the scheduler thread is alive: a
`SchedulerAlive` guard sets a flag when `scheduler::run` starts and clears it in `Drop`, which also
runs if the thread panics. That's the probe Kubernetes will use in the next chapter.

> [!NOTE]
> **What could be different**
>
> ITL (inter-token latency) is exported as one sample per request: that request's *mean* gap. A real
> ITL histogram would record every gap, which means timestamps per token per sequence inside the
> scheduler. The mean hides stutter within a request; `engine_step_seconds` (one sample per forward
> pass, and every running sequence gets one token per pass) is the better stutter detector.

## The stack: Prometheus, Grafana, Jaeger

`deploy/compose/docker-compose.yml` starts everything with one command: engine, gateway, Prometheus
scraping both every 5 seconds, Grafana with a provisioned dashboard, and Jaeger receiving OTLP from
all three programs.

```powershell
cd deploy\compose
docker compose up --build
```

The dashboard (`deploy/compose/grafana/dashboards/inference-engine.json`) has six panels, one per
question you'll ask during an incident:

| Panel | Query (abridged) | Question |
|---|---|---|
| TTFT p50/p95/p99 | `histogram_quantile(0.95, sum by (le) (rate(ie_time_to_first_token_seconds_bucket[1m])))` | Are users waiting for the first word? |
| ITL | `engine_inter_token_seconds`, `engine_step_seconds` p95 | Does the text stutter? |
| Throughput | `rate(ie_completion_tokens_total[1m])` | How much work are we doing? |
| Queue depth | `ie_queue_waiting`, `engine_waiting_sequences`, `engine_running_sequences` | Where are requests piling up? |
| KV cache | `engine_kv_blocks_used / engine_kv_blocks_total`, hit rate | Are we out of memory for sequences? |
| Errors | `ie_http_responses_total{code=~"4..\|5.."}`, `ie_rejected_total` | Are we turning people away? |

`ie_http_responses_total{code="..."}` is new in this chapter: the telemetry middleware counts every
response by status code, so 401s (bad key), 429s (queue full or rate limit) and 502s (engine
failure) each get their own line.

> [!WARNING]
> **Docker wasn't available on the machine this chapter was written on.** The compose file, the
> Prometheus config and the Grafana provisioning were checked for syntax (and the dashboard JSON
> parses), and every metric name in the dashboard was checked against real `/metrics` output; CI
> runs `docker compose config` and builds the images. But the containers themselves haven't been
> started here. If a panel shows "No data", check the metric name in Prometheus's own UI
> (<http://localhost:9091>) first.

## Exercises

1. **Sampling.** Exporting every span is fine for one laptop and too much for a busy cluster. Add
   head sampling to the gateway: keep a trace if the last two hex digits of its trace id are below a
   threshold. Why must the decision be made from the trace id rather than `rand()`, so the gateway
   and engine agree?
2. **Honor the flags.** The last field of `traceparent` is the "sampled" flag. Make the gateway
   forward `00` instead of `01` for unsampled traces, and make the engine skip exporting them.
3. **Error status in Rust.** The engine only records spans for requests that finish. Record an
   `engine.request` span with an error status for requests that get `Event::Error`.
4. **A real ITL histogram.** Record every inter-token gap in the scheduler (hint: `Seq` already has
   `t_first`). Compare its p99 against `engine_step_seconds` p99 under load. Should they match?
5. **Find the slow phase.** Run `loadgen` with 24 concurrent workers and look at one of the slowest
   traces. Which span grew: `gateway.queue_wait`, `engine.queued` or `engine.prefill`? Explain using
   the gateway's `-slots` and the engine's `--max-seqs`.

<details>
<summary><b>Solution hints</b></summary>

1. Parse the last byte: `id[30:]` as hex, keep if `< threshold`. Every process sees the same trace
   id, so they make the same decision with no coordination; with `rand()`, the gateway might keep a
   trace the engine dropped, leaving holes in the tree.
2. Store a `sampled bool` on `Span`, carry it from the parsed header, and format the flags from it in
   `Traceparent()`. In Rust, `parse_traceparent` would also return the flags, and `finish_request`
   would skip `export` (but keep the log line) when they're `00`.
3. `handle` in `server.rs` sees `Event::Error`; pass the message to a sibling of `finish_request`
   that writes one span with `"status": {"code": 2, "message": ...}` in its OTLP JSON.
4. Add `t_last: Option<Instant>` to `Seq`, observe `now - t_last` in `accept`. Under load they track
   each other, because every running sequence gets one token per step, but per-token ITL also
   includes steps where a long prefill chunk shared the batch, so its tail can be worse.
5. With `-slots 8` matching `--max-seqs 8`, extra requests wait in the gateway, so
   `gateway.queue_wait` grows and `engine.queued` stays near zero. That's by design: the gateway's
   queue is bounded and returns 429, the engine's isn't. If `engine.queued` grows instead, the
   engine is short of KV blocks (admission waits for memory, not for a slot).

</details>

**Next:** the stack can now explain itself. The next chapter packages it in containers, runs it on
Kubernetes, and puts a router in front that uses the prefix cache you just watched in the traces.
