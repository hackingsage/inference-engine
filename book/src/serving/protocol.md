# The Engine Protocol

> **Source:** `engine/src/server.rs`, `server/engine.go`, `server/gate.go` · **You'll learn:**
> designing a wire protocol, framing, newline-delimited JSON, cancellation by closing a socket,
> Nagle's algorithm, scoped threads in Rust, and counting semaphores in Go.

Two programs, written in two languages, have to talk: the Go gateway and the Rust engine. Before
any code, we have to decide *what they say to each other*. That's a protocol, and designing one is
a skill you'll use far beyond this project.

## What the conversation needs

The gateway sends: a prompt and some sampling settings. The engine sends back a *stream*: one
piece of text at a time as tokens are generated, then a summary (token counts, why it stopped), or
an error. The gateway must also be able to say "never mind" when its user disconnects.

## Framing: where does one message end?

TCP gives you a stream of bytes, not messages. If the engine writes `{"token":"Hel"}` and then
`{"token":"lo"}`, the gateway might receive `{"token":"He` in one read and `l"}{"token":"lo"}` in the
next. Every protocol on top of TCP needs **framing**: a rule for where messages end. The common choices:

| Framing | Example users | Trade-off |
|---|---|---|
| length prefix (4 bytes, then the message) | gRPC, Kafka, Postgres | binary-safe, needs a reader that counts bytes |
| delimiter (e.g. newline) | our engine, Redis's inline commands, NDJSON logs | trivial to read; the delimiter must never appear inside a message |
| HTTP chunked encoding | SSE, most web streaming | you get HTTP's ecosystem along with it |

We use **newline-delimited JSON** (NDJSON): one JSON object per line. JSON escapes newlines inside
strings as `\n`, so a raw newline byte can only mean "end of message". Both languages have a
line reader in their standard library (`BufReader::read_line`, `bufio.Scanner`).

```text
gateway -> {"prompt": "<|im_start|>user\nHi<|im_end|>\n...", "max_tokens": 64, "temperature": 0.7}
engine  -> {"token": "Hello"}
engine  -> {"token": "!"}
engine  -> {"done": true, "finish_reason": "stop", "prompt_tokens": 12, "completion_tokens": 2, ...}
```

> [!TIP]
> **Try it: speak the protocol by hand**
>
> With the engine running, open a raw TCP connection and type a request. On Windows, `ncat` comes
> with Nmap; on Linux/macOS, `nc` works.
>
> ```powershell
> ncat 127.0.0.1 7070
> {"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}
> ```
>
> Being able to debug a protocol with a text tool is worth a lot. That's the main argument for
> a text protocol over a binary one.

## One request per connection

The gateway opens a new TCP connection for every request, and the connection's lifetime *is* the
request's lifetime. That buys us cancellation for free: when a user closes their browser tab, the
gateway closes the engine connection, the engine's next write fails, and it stops generating.

> [!IMPORTANT]
> **Pause and predict**
>
> Opening a TCP connection costs a round trip (the handshake). Isn't that wasteful?

On localhost a connect takes tens of microseconds. A forward pass takes tens of *milliseconds*. It's
a rounding error, and in return we get simple code and simple cancellation. Measure before
optimizing: if the engine ran on another machine, connection pooling or a multiplexed protocol
(HTTP/2, gRPC) would start to matter.

## The engine side

```rust,ignore
{{#include ../../../engine/src/server.rs:serve}}
```

Each accepted connection gets its own thread. That's cheap to write and fine for a few hundred
concurrent requests. The thread reads one line (capped at 4 MiB with `take`, because the request is
untrusted input), tokenizes the prompt, and hands a `Request` to the **one** scheduler thread that
owns the model. Tokens come back over an `mpsc` channel and are written to the socket.

Two details are worth slowing down for.

**`std::thread::scope`.** Normally a spawned thread can only borrow data that lives forever
(`'static`), because Rust can't know when the thread finishes. A *scoped* thread is guaranteed to be
joined before `scope` returns, so it can borrow `model` and `tok` straight from the caller's stack.
No `Arc`, no clones of a 1 GB model.

**`set_nodelay(true)`.** By default TCP uses **Nagle's algorithm**: it holds back small writes,
hoping to combine them into one packet. For a token stream that's exactly wrong. Each token would
wait up to ~40 ms (on some systems, combined with delayed ACKs) for company. Disabling it sends each
token as soon as it's written.

## The gateway side

```go
{{#include ../../../server/engine.go:generate}}
```

Look at `context.AfterFunc(ctx, func() { conn.Close() })`. `ctx` is cancelled when the HTTP client
disconnects. Closing the socket makes the blocked `Scan()` return immediately, so the goroutine
doesn't leak, and the engine sees the close on its next write. It's two lines for cancellation that
works end to end.

> [!WARNING]
> **Common mistake: unbounded line reads**
>
> `bufio.Scanner` refuses lines longer than its buffer (64 KiB by default) and stops with an error.
> We raise the limit to 1 MiB with `sc.Buffer(...)`. Setting it *unlimited* would let a buggy or
> malicious peer make us allocate without limit. Every reader of untrusted input needs a cap.

## How many requests at once?

Before Part III, the engine could only serve one request at a time, so the gateway had to queue the
rest. Its **gate** is a counting semaphore made of a buffered channel:

```go
{{#include ../../../server/gate.go:gate}}
```

A buffered channel of capacity *n* holds at most *n* items, so "send to acquire, receive to release"
lets at most *n* goroutines through. The `waiting` counter bounds the queue *behind* the gate:
past `max-queue`, requests get an immediate 429 instead of a long wait (see
[Load Testing](load-testing.md)).

With continuous batching (next chapter) the engine runs many requests together, so the gateway now
lets `-slots` requests through (default 8), matching the engine's `--max-seqs`.

> [!NOTE]
> **What could be different**
>
> - **gRPC**: a typed schema (protobuf), generated client and server code, streaming, deadlines and
>   cancellation built in, all multiplexed over one HTTP/2 connection. It's the standard for
>   service-to-service calls (vLLM and NVIDIA Triton offer it). The price is a code-generation
>   toolchain and a binary format you can't type by hand.
> - **HTTP + SSE inside the engine**: then the gateway would be a plain proxy. llama.cpp's server does
>   this, which is simpler to deploy but mixes networking concerns into the engine.
> - **Shared memory / Unix sockets**: faster when both run on one machine. Our hop isn't the
>   bottleneck, so it isn't worth it.
> - **FFI (cgo)**: link the Rust engine into the Go binary as a C library. There's no protocol at all,
>   but every panic, allocation and thread crosses a language boundary.

## Exercises

1. Add a `"stop": ["..."]` field to the engine protocol and move stop-string handling from Go into
   Rust. What gets better and what gets worse?
2. Write a tiny Python client for the engine protocol using `socket` and `json` (about 15 lines),
   and use it to send three requests concurrently from threads.
3. Measure how long a localhost `connect()` takes in Go (time `net.Dial` 1,000 times). Compare it with
   one forward pass.
4. Turn `set_nodelay` off, stream 50 tokens, and look at the gaps between them (loadgen's
   inter-token latency). Does Nagle bite on your OS?

<details>
<summary><b>Solution hints</b></summary>

1. Better: generation stops a token earlier, with no wasted compute, and any client of the engine
   benefits. Worse: the engine now needs the same hold-back logic for partial matches, and
   detokenization must happen before matching.
2. `s = socket.create_connection(("127.0.0.1", 7070)); s.sendall((json.dumps(req) + "\n").encode())`,
   then read lines from `s.makefile()` until one has `"done"`.
3. Typically 20-100 µs on localhost, against 30-100 ms for a 1.7B forward pass on a CPU.
4. Often no visible effect on localhost, because loopback ACKs come back immediately. The effect shows
   up across a real network, which is why servers set it anyway.

</details>

**Next:** the engine side of "many requests at once": [Continuous Batching](continuous-batching.md).
