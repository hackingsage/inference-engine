# Load Testing and Latency Percentiles

> **Source:** `server/loadgen/loadgen.go`, `server/cmd/loadgen/main.go`, `server/metrics.go` ·
> **You'll learn:** latency vs. throughput, why we report percentiles instead of averages, closed vs.
> open loop load and the trap called *coordinated omission*, Little's Law applied to our gateway's
> queue, and how backpressure (HTTP 429) keeps an overloaded server honest.

Up to now we've sent one request at a time and admired the tokens scrolling by. Real servers don't
get one request at a time. This chapter builds the tool that asks the only question that matters
before you ship: **what happens when lots of people show up at once?**

We'll write a load generator (`loadgen`), add latency histograms to the gateway's `/metrics`, and
learn enough queueing theory to predict the results *before* we run anything.

## Two numbers that pull against each other

Picture a coffee shop with one barista.

- **Latency** is how long *you* wait, from joining the line to holding your coffee.
- **Throughput** is how many coffees the shop sells per hour.

The barista makes one coffee per minute no matter what, so throughput tops out at 60 per hour. If
people arrive slowly, nobody waits and latency is one minute. If they arrive faster than one per
minute, a line forms. Throughput stays stuck at 60/hour, but latency keeps growing for as long as the
line does.

Our stack is that coffee shop. The Rust engine has one KV cache, so it serves **one** request at a
time (the "barista"). The Go gateway is the line in front of it.

For an LLM, "latency" splits into three numbers, because the answer arrives as a stream:

| Name | What it measures | What the user feels |
|---|---|---|
| **TTFT** (time to first token) | request sent → first text arrives | "is it thinking, or broken?" |
| **ITL** (inter-token latency) | gap between consecutive pieces of text | reading speed; stutter |
| **End-to-end** (e2e) | request sent → stream finished | how long until I can copy the answer |

> [!IMPORTANT]
> **Pause and predict**
>
> Five people send a request at the same moment to our one-at-a-time engine. Each answer takes 2
> seconds to generate. Roughly what TTFT does the *fifth* person see? And what does their ITL look
> like once their answer starts?

The fifth person waits behind four others: about 8 seconds of queueing plus their own prefill. But
once their turn comes, tokens flow at the engine's normal speed, so ITL looks perfectly healthy.
That's why we measure TTFT and ITL separately: **queueing hides in TTFT**, **slow decoding hides in
ITL**. One number would blur them together.

## Why percentiles, not averages

Suppose 99 requests take 100 ms and one takes 10 seconds. The average is about 200 ms. That number
describes *nobody*: not the 99 happy users, and certainly not the one who waited 10 seconds.

A **percentile** answers a sharper question. The **p99** is "the latency that 99% of requests beat."
Here, p50 (the median) is 100 ms and p99 is 100 ms too, but the **max** shows the 10-second outlier.
Push to 1,000 requests with ten slow ones and p99 jumps to 10 seconds.

Why care about the tail? Because users don't make one request. An agent from Part IV makes ten
calls per task. If each call has a 1% chance of being slow, the chance that *at least one* of ten is
slow is 1 − 0.99¹⁰ ≈ 10%. The p99 of a single call becomes the *typical* experience of a task.

Here's how `loadgen` computes a percentile:

```go
{{#include ../../../server/loadgen/loadgen.go:percentile}}
```

Take `[1, 2, 3, 4]` and ask for p50. The rank is ⌈0.5 × 4⌉ = 2, so the answer is the 2nd value: `2`.
Ask for p51 and the rank becomes ⌈2.04⌉ = 3, so the answer is `3`.

> [!NOTE]
> **What could be different**
>
> We use the **nearest-rank** method: the answer is always a latency that actually happened. NumPy's
> default *interpolates* between neighbours, so its p50 of `[1, 2, 3, 4]` is `2.5`. Both are
> legitimate definitions. With thousands of samples they agree closely; with ten samples, p99 is
> just "the maximum" under any definition. Report how many samples you had.

> [!WARNING]
> **Common mistake: averaging percentiles**
>
> Two gateways report p99 = 100 ms and p99 = 900 ms. The fleet's p99 is **not** 500 ms. Percentiles
> don't average: you need the raw samples, or histogram buckets you can *add* (that's exactly why the
> gateway exports buckets, below).

## Reading a stream: the SSE parser

Our load generator must see each piece of text the moment it arrives, so it speaks streaming.
Recall from the gateway that the stream is **Server-Sent Events**: lines like
`data: {...json...}`, with a blank line ending each event, and `data: [DONE]` at the end.

```go
{{#include ../../../server/loadgen/loadgen.go:sse}}
```

Three details make this a real SSE parser rather than a `strings.TrimPrefix` hack:

- An event can span several `data:` lines, joined with `\n`.
- Exactly **one** optional space after the colon is removed, so `data:  x` means ` x`.
- Lines starting with `:` are comments (servers send them as keep-alives), and other fields like
  `event:` or `id:` are skipped.

The callback returns an error to stop early. We use that when we see `[DONE]`.

## One request, measured

```go
{{#include ../../../server/loadgen/loadgen.go:one}}
```

Walk through what gets measured:

- `t0` is when the clock starts. In a moment you'll see why it's a *parameter* instead of
  `time.Now()`.
- A **429** is its own status, not an error. The server is telling us it's full; that's a normal,
  expected answer under overload.
- The first **non-empty** content delta sets TTFT. The very first chunk the gateway sends carries
  only `"role": "assistant"`; counting it would make TTFT look instant.
- Each later delta adds one ITL sample: the gap since the previous one.
- A stream that ends without `[DONE]` is an error. A server that crashes mid-answer has *not*
  succeeded, even though the status line said 200.

> [!IMPORTANT]
> **Pause and predict**
>
> The first version of the gateway's stop-string filter (from the streaming chapter) always held back 9 bytes, so
> it never sent half of `<|im_end|>`. What did that do to the TTFT that `loadgen` measures?

It *added* to it. The first content delta couldn't leave the gateway until the model had produced more
than 9 bytes of text, which is usually two or three tokens. So the TTFT a client saw was "prefill +
a couple of decode steps", not just prefill. (The numbers in this chapter were measured with that version. Today's
filter holds text back only if it could be the start of a stop string.) A delta can still carry more than one token,
which is why the report calls them *tokens* but the code comments admit they are content deltas.
Measurement tools see the system as a client does, quirks included. That's the point of them.

## Closed loop, open loop, and coordinated omission

This is the most important idea in the chapter, and the one most load tests get wrong.

A **closed-loop** generator has N workers. Each sends a request, waits for the whole answer, then
sends the next. It's how a fixed group of busy clients behaves.

An **open-loop** generator sends requests on a *schedule*: request *i* at `start + i / rate`,
whether or not earlier ones have finished. It's how independent users behave: a thousand people
deciding to ask a question don't wait for each other.

> [!IMPORTANT]
> **Pause and predict**
>
> You run a closed-loop test with 4 workers. Halfway through, the server freezes for 10 seconds.
> How many requests does your load test send during those 10 seconds? How many would 4 req/s of real
> users have sent? What happens to your p99?

During the freeze, the 4 workers are all stuck waiting, so the test sends **nothing**. Real users at
4 req/s would have sent 40 requests, each waiting up to 10 seconds. Your test recorded 4 slow
requests; reality had 44. With thousands of fast samples around them, 4 slow ones barely move the
p99. The load generator *coordinated* with the server to *omit* precisely the samples that would
have looked bad. Gil Tene named this **coordinated omission**.

The fix has two parts, and both are in `Run`:

```go
{{#include ../../../server/loadgen/loadgen.go:run}}
```

1. In open-loop mode, requests are released on the schedule (`due`), not when a worker frees up.
2. Each request's clock starts at `due`, its **scheduled** time, not when it was actually sent.
   If `-concurrency` caps the requests in flight and the generator falls behind schedule, that
   lateness is charged to the server, exactly as a real user would experience it.

> [!TIP]
> Neither mode is "the right one". Use **closed loop** to ask *"how much throughput can N busy
> clients get?"* Use **open loop** to ask *"what latency will users see when R requests per second
> arrive?"* The second question is usually the one your users care about.

## Little's Law: the one formula you need

Here's a law that holds for *any* stable system that things enter and leave: coffee shops,
highways, and our gateway alike:

<p style="text-align:center"><b>L = λ × W</b></p>

- **L**: the average number of requests *inside* the system (queued or being served).
- **λ** (lambda): the average arrival rate, which equals the departure rate if the system is stable.
- **W**: the average time each request spends inside.

No assumptions about distributions, no fancy maths. It's bookkeeping.

Now apply it to our gateway. The gate (from `gate.go`) admits **1** request to the engine and lets at
most `-max-queue` (default 16) wait. So at most **L = 17** requests are inside. The engine finishes
one request every **S** seconds, so at saturation λ = 1/S. Rearranging:

<p style="text-align:center"><b>W = L / λ = 17 × S</b></p>

> [!IMPORTANT]
> **Pause and predict**
>
> Using the README's ~16 tok/s decode speed and ~65 ms per prompt token, estimate S for a request with
> a 20-token prompt and `max_tokens` 128. Then estimate the worst-case wait for the 17th request in
> line. Would *you* wait that long for an answer?

Back-of-envelope (arithmetic from the README's figures, not a measurement): prefill ≈ 20 × 65 ms ≈
1.3 s, decode ≈ 128 / 16 ≈ 8 s, so S ≈ 9 s. The last request in a full queue waits about 16 × 9 ≈
144 s before its first token, and is done after about 17 × 9 ≈ 153 s. Most clients time out long
before that.

That's what the queue limit is *for*. Little's Law says: **if you cap L, you cap W.** Without a cap,
L grows as long as arrivals outpace service, and W grows with it, without bound. Every request
would eventually time out, and the server would spend all its time on answers nobody is waiting for
any more. That failure mode has a name: **congestion collapse**.

## Backpressure: saying no on purpose

When the queue is full, `gate.Acquire` returns `errQueueFull` and the gateway answers **429 Too Many
Requests** with a `Retry-After: 1` header. That's **backpressure**: pushing the overload back to the
clients, who can retry later, try another server, or show the user a message, instead of silently
piling up work.

A 429 is a *feature*. It costs the server almost nothing and tells the client the truth immediately.
The alternative, accepting everything, gives every user a worse experience.

> [!WARNING]
> **Common mistake: counting 429s as fast responses**
>
> A 429 answers in about a millisecond. Mix those into the latency percentiles and an overloaded
> server looks *faster* than a healthy one. `Summarize` computes latency over successful requests
> only and reports 429s as their own count. Always read the two together: "p99 TTFT 2 s **with 40% of
> requests rejected**" is a very different story from "p99 TTFT 2 s".

## The report

`Summarize` turns results into throughput, percentile tables and a histogram. The histogram is
there because percentiles hide *shape*: two runs with the same p50 and p99 can look completely
different, for example one smooth hill versus two separate clusters (some requests queued, some
didn't).

```go
{{#include ../../../server/loadgen/loadgen.go:histogram}}
```

The flags map one-to-one onto `Config`:

```go
{{#include ../../../server/cmd/loadgen/main.go:flags}}
```

Here's real output from the end-to-end test, which runs the gateway's actual HTTP handlers in front
of a **fake engine** (8 tokens, 2 ms per token; see `server/loadtest_test.go`). These numbers say
nothing about the real model's speed. They're here so you can learn to read the report:

```text
FAKE engine (8 tokens, 2 ms each), concurrency 3:
mode            closed loop
wall time       0.30 s
requests        12 sent, 12 ok, 0 rejected (429), 0 errors, 0 timeouts
throughput      39.45 req/s, 276.1 output tokens/s

latency (ms)        n      mean       p50       p90       p95       p99       max
TTFT               12      48.8      48.5      52.3     102.4     102.4     102.4
inter-token        72       2.9       2.5       2.7       3.1      35.9      35.9
end-to-end         12      66.3      61.8     115.5     116.2     116.2     116.2

TTFT histogram (ms)
      9.7 -      18.9 | #####                                    1
     18.9 -      28.2 |                                          0
     28.2 -      37.5 | #####                                    1
     37.5 -      46.7 |                                          0
     46.7 -      56.0 | ######################################## 9
     56.0 -      65.3 |                                          0
     65.3 -      74.6 |                                          0
     74.6 -      83.8 |                                          0
     83.8 -      93.1 |                                          0
     93.1 -     102.4 | #####                                    1
```

> [!IMPORTANT]
> **Pause and predict**
>
> Generating 8 tokens at 2 ms each takes about 16 ms. So why is the median TTFT around 48 ms? And why
> is there exactly one request near 10 ms? Check your answer with Little's Law: L = 3 (closed loop
> with 3 workers keeps 3 requests in the system), λ ≈ 39.45 req/s. What W does it predict?

In steady state, each request finds the other two ahead of it: two services (about 20 ms each,
including HTTP and the stop filter) plus its own first few tokens ≈ 45-50 ms. The one request near
10 ms was the very first, which found an empty queue. Little's Law predicts W = 3 / 39.45 ≈ 76 ms;
the measured mean end-to-end is 66 ms. The gap is time the workers spend *outside* the server
(building the request, reading the response), which the law counts but our e2e latency doesn't.
Notice that ten lines of arithmetic predicted a measurement within about 15%.

Now the overload test: 16 workers, `-max-queue 2`:

```text
FAKE engine (8 tokens, 2 ms each), concurrency 16:
mode            closed loop
wall time       0.07 s
requests        48 sent, 3 ok, 45 rejected (429), 0 errors, 0 timeouts
```

> [!IMPORTANT]
> **Pause and predict**
>
> Only 3 of 48 succeeded, and the whole run took 70 ms. What did the 13 workers that got a 429 do next?

They sent another request **immediately**, got another 429 a millisecond later, and so on, burning
through all 48 tickets while the engine served three. A closed-loop client that ignores
`Retry-After` turns backpressure into a busy loop. Real clients must back off (exercise 2).

### The real engine

Now the real thing: the Rust engine serving SmolLM2-1.7B (Q4_K_M, 16 threads), the gateway with
`-max-queue 8`, and `loadgen` with 4 closed-loop workers and 32-token answers:

```text
mode            closed loop
wall time       11.08 s
requests        12 sent, 12 ok, 0 rejected (429), 0 errors, 0 timeouts
throughput      1.08 req/s, 27.6 output tokens/s

latency (ms)        n      mean       p50       p90       p95       p99       max
TTFT               12    2381.5    2682.8    3011.6    3017.4    3017.4    3017.4
inter-token       294      32.3      30.8      38.9      39.5      42.5      43.8
end-to-end         12    3173.1    3354.1    3849.6    3942.7    3942.7    3942.7
```

> [!IMPORTANT]
> **Pause and predict**
>
> The inter-token latency says the engine produces a token every ~31 ms: about 32 tokens per second
> for *one* stream. With 4 clients, total throughput is 27.6 tokens per second, *less* than one
> stream on its own. And the median client waits 2.7 seconds for its first token. What is the
> engine doing with the other three clients while it serves one?

Nothing. Our engine has one KV cache and serves **one request at a time**; the gateway's gate
(`NewGate(1, ...)`) queues the rest. So every client waits for up to three others to finish:
that's the 2-3 second TTFT. Throughput is a bit *below* single-stream speed because each request
also pays its own prefill, during which no tokens come out. Little's Law agrees: L = 4 requests in
the system, λ = 1.08 req/s, so W = 4 / 1.08 ≈ 3.7 s per request including client time, against 3.2 s
measured end-to-end.

The TTFT histogram shows the queue directly: one request near 300 ms (it found the engine idle) and
the rest piled up at 2-3 s.

Push harder, with 16 workers against a queue limit of 8:

```text
requests        24 sent, 9 ok, 15 rejected (429), 0 errors, 0 timeouts
throughput      1.66 req/s, 24.3 output tokens/s
TTFT                9    2567.7    2600.9    4953.1    4953.1    4953.1    4953.1
```

Backpressure working as designed: the engine's throughput stays the same, the queue stays bounded, and
the excess load is refused quickly instead of waiting forever.

The lesson these two runs teach is the motivation for the next chapters: **more concurrency doesn't
make one-at-a-time serving faster, only slower to start.** The fix is to serve many requests in
*the same* forward pass: [continuous batching](continuous-batching.md).

## Metrics on the server side

`loadgen` sees what *one test client* experiences. In production there's no load generator, just
users, so the gateway must measure itself. It already exports counters on `/metrics`; we add three
**histograms**:

- `ie_time_to_first_token_seconds`: arrival → first streamed text (queue wait included).
- `ie_request_duration_seconds`: arrival → response finished, for admitted requests.
- `ie_queue_wait_seconds`: arrival → engine slot acquired (or the request was rejected).

A Prometheus histogram is a fixed set of buckets, each counting the observations **less than or equal
to** an upper bound `le`, plus a running `_sum` and `_count`. Written by hand:

```go
{{#include ../../../server/metrics.go:histogram}}
```

Internally we store per-bucket counts (cheap to update: one increment). Prometheus wants
**cumulative** counts (`le="0.5"` includes everything in `le="0.25"`), so `write` sums on the way
out. Here's the exact output for four made-up observations (5 ms, 10 ms, 200 ms and 10 minutes),
taken from the unit test `TestHistogramExposition`:

```text
# HELP x_seconds Help text.
# TYPE x_seconds histogram
x_seconds_bucket{le="0.01"} 2
x_seconds_bucket{le="0.025"} 2
x_seconds_bucket{le="0.05"} 2
x_seconds_bucket{le="0.1"} 2
x_seconds_bucket{le="0.25"} 3
x_seconds_bucket{le="0.5"} 3
...
x_seconds_bucket{le="300"} 3
x_seconds_bucket{le="+Inf"} 4
x_seconds_sum 600.215
x_seconds_count 4
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why does the `le="0.01"` bucket count **2**, when only one observation (5 ms) is below 10 ms?

Because `le` means *less than or equal*: 10 ms is exactly 0.01 s, so it belongs in that bucket.
That's why `Observe` moves on to the next bucket only while `v > bound`. The 10-minute observation
is larger than every bound, so it only shows up in `+Inf`, whose count always equals `_count`.

> [!IMPORTANT]
> **Pause and predict**
>
> Why buckets? Why not keep every latency and compute exact percentiles on request?

Memory and *aggregation*. A busy server sees millions of requests; keeping them all is a memory
leak with extra steps. Fixed buckets cost 15 counters forever. And buckets from ten gateways can
simply be **added**, which raw percentiles can't (remember the averaging mistake). The price is
precision: Prometheus estimates a percentile by assuming values are spread evenly inside a bucket,
so if p99 falls in the 10-30 s bucket, the estimate can be off by seconds. Choose bucket bounds
around the latencies you care about.

In Prometheus, the p95 TTFT over the last 5 minutes is:

```text
histogram_quantile(0.95, rate(ie_time_to_first_token_seconds_bucket[5m]))
```

And here's Little's Law hiding in your metrics: `rate(ie_request_duration_seconds_sum[1m])` is
"seconds of request time per second", which is the average number of requests in the system, **L**.

> [!CAUTION]
> `/metrics` tells anyone who can reach it how busy you are and how your latency behaves. The gateway
> listens on `127.0.0.1` for this reason. If you ever expose it, put `/metrics` behind authentication
> or on a separate internal port. And only point `loadgen` at servers you own: an open-loop load
> test against someone else's API is a denial-of-service attack with a progress bar.

> [!NOTE]
> **What could be different**
>
> - **wrk / wrk2**: C, very fast, HTTP benchmarking with Lua scripts. Plain wrk is closed loop;
>   wrk2 added a constant-throughput mode (`-R`) specifically to correct coordinated omission.
> - **vegeta**: Go, open loop by design (`-rate`): a great fit when your question is "latency at R req/s".
> - **k6**: JavaScript test scripts, with both closed-loop ("virtual users") and open-loop
>   ("arrival-rate") executors. Good for scripted multi-step scenarios and CI thresholds.
> - **Locust**: Python, users with think times: closed loop, very readable, easy to model user journeys.
> - None of these know what a "token" is. LLM-specific benchmarks (for example the serving benchmark
>   scripts shipped with vLLM) measure TTFT and ITL the way we do. Ours is a few hundred lines you
>   understand completely, which is the point here.
> - **Prometheus `client_golang`**: the official library. `prometheus.NewHistogram` gives you labels,
>   correct concurrent updates, `promhttp.Handler()` for exposition, and *native histograms* that
>   pick bucket boundaries automatically. We hand-wrote ours to see that the format is just text,
>   and to keep the gateway dependency-free.

## Try it

> [!TIP]
> **Try it: the fake engine, no model needed**
>
> ```powershell
> cd server
> go test -v -run TestLoad .
> ```
>
> Each test prints a full report. Run it twice: the numbers move. That run-to-run noise is itself a
> lesson: never trust one run.

> [!TIP]
> **Try it: the real stack**
>
> Start the engine and the gateway as in the Quick start (terminals 1 and 2), then:
>
> ```powershell
> cd server
> # closed loop: 1 worker, then 4 workers. Does throughput change? Does TTFT?
> go run ./cmd/loadgen -concurrency 1 -requests 5 -max-tokens 32
> go run ./cmd/loadgen -concurrency 4 -requests 12 -max-tokens 32
> # overload: more workers than the queue allows (default -max-queue 16)
> go run ./cmd/loadgen -concurrency 24 -requests 24 -max-tokens 16 -timeout 10m
> # open loop: one request every 4 s, results saved for later
> go run ./cmd/loadgen -rate 0.25 -duration 60s -concurrency 32 -max-tokens 32 -json run.json
> curl.exe -s http://127.0.0.1:8080/metrics
> ```
>
> Predict each result with Little's Law *before* you press Enter.

> [!WARNING]
> **Common mistake: the load generator is the bottleneck**
>
> Go's default HTTP client keeps only **2** idle connections per host. With 50 workers, the other 48
> open a fresh TCP connection for every request, and you end up measuring your own connection setup.
> `Run` sizes `MaxIdleConnsPerHost` to the concurrency for this reason. More generally: watch the
> load generator's CPU, and if it's busy, your numbers describe the generator, not the server.

## Exercises

1. **Poisson arrivals.** Real users don't arrive exactly `1/rate` apart. Change the open-loop schedule
   so the gaps between arrivals are random but average `1/rate`. Compare p99 TTFT against the
   evenly-spaced schedule at the same rate. Which is worse, and why?
2. **Respect `Retry-After`.** Make closed-loop workers sleep for the `Retry-After` seconds after a
   429 before taking the next ticket. Rerun the overload test. What happens to the ok/429 ratio?
3. **Split the queue histogram.** Today, `ie_queue_wait_seconds` mixes admitted and rejected requests.
   Add a second histogram (or a label) so you can see the wait time of *admitted* requests alone.
4. **Little's Law, from the outside.** Run an open-loop test at a rate the engine can sustain, scrape
   `/metrics` before and after, and compute L = Δ`ie_request_duration_seconds_sum` / Δtime. Compare
   it with λ × W from the `loadgen` report.
5. **Percentile from buckets.** Given the cumulative buckets `le=1: 50`, `le=2.5: 90`, `le=5: 100`,
   estimate the p95 the way Prometheus does. Then explain why the true p95 could be anywhere from
   2.5 s to 5 s.

<details>
<summary><b>Solution hints</b></summary>

1. Use `rand.ExpFloat64() / cfg.Rate` seconds for each gap and accumulate them into `due`
   (exponential gaps make a Poisson process). Random arrivals bunch up, and bunches queue, so p99 is
   worse than with even spacing at the same average rate, even though the average load is identical.
   This is why "we handle 10 req/s on average" is not a capacity plan.
2. Parse `resp.Header.Get("Retry-After")` with `strconv.Atoi` in `one`, return it in `Result`, and
   `time.Sleep` in the worker loop. The workers now spend most of their time sleeping, so far fewer
   tickets are wasted on 429s, and the run takes about as long as the engine needs to serve the
   requests that do get in.
3. The simplest version: in `handleChat`, observe into `s.queueWait` only when `Acquire` succeeds,
   and add `ie_queue_rejected_wait_seconds` for the rest. With labels you'd write
   `ie_queue_wait_seconds_bucket{outcome="admitted",le="..."}`, which means `write` needs a label
   parameter.
4. They should agree closely once the run is long compared with a single request. If L stays near 1
   while the queue limit is 16, the engine kept up; if L creeps toward 17, you're near saturation.
5. p95 is the 95th of 100 observations, which falls in the `(2.5, 5]` bucket holding observations 91
   to 100. Linear interpolation: 2.5 + (95 − 90) / (100 − 90) × (5 − 2.5) = 3.75 s. The bucket only
   tells you the 10 values are *somewhere* in (2.5, 5]; they might all be 2.6 or all 4.9.

</details>

**Next:** the gateway can now tell you, with numbers, how badly a one-at-a-time engine handles a
crowd. Continuous batching is how we fix it: run many requests through the engine *together*, so
the barista makes several coffees at once. Use this chapter's tools to measure the difference.
