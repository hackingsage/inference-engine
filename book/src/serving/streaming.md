# Streaming, Stop Strings and Cancellation

> **Source:** `server/openai.go` (`run`, `streamChat`), `server/template.go` (`stopFilter`) ·
> **You'll learn:** Server-Sent Events, flushing, detecting a string that arrives in pieces, UTF-8 safe
> buffering, and propagating cancellation through three processes.

A 200-token answer takes about six seconds on our engine. Show nothing for six seconds and users assume
it's broken; show words as they're generated and it feels fast. Streaming doesn't make generation any
faster. It makes the wait *visible*, and that changes how fast the system feels.

## Server-Sent Events

The streaming format is **SSE**: a normal HTTP response with `Content-Type: text/event-stream`, made
of events like this:

```text
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo!"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Each event is `data: <payload>` followed by a blank line. That's the whole format. Browsers parse it
natively (`EventSource`), it passes through HTTP proxies, and it's one-directional, which is all we
need. (WebSockets are two-way and more complex; we'd gain nothing.)

```go
{{#include ../../../server/openai.go:stream}}
```

> [!WARNING]
> **Common mistake: forgetting to flush**
>
> `fmt.Fprintf(w, ...)` writes into a buffer. Go's HTTP server sends it when the buffer fills or the
> handler returns, so without `rc.Flush()` the "stream" arrives all at once at the end. Every
> streaming server bug report that starts with "it works but nothing appears until it's done" is
> this. Also watch for reverse proxies (nginx) that buffer responses; they need
> `X-Accel-Buffering: no` or similar.

## The generation driver

Both the streaming and the non-streaming paths go through one function:

```go
{{#include ../../../server/openai.go:run}}
```

The engine hands us text pieces; `run` passes each one through a **stop filter**, emits whatever is safe
to send, and counts tokens for the metrics. If the filter reports a stop string, returning `false`
tells the engine client to hang up, which ends generation in the engine (see
[The Engine Protocol](protocol.md)).

## Stop strings that arrive in pieces

The chat template's end marker `<|im_end|>` (and any `stop` strings the client sends) must never reach
the user. Sounds easy: check each piece for the string. But the engine sends text per token, and
tokens don't respect our strings:

```text
piece 1: "Hello! <|im"
piece 2: "_end|>"
```

> [!IMPORTANT]
> **Pause and predict**
>
> If we forward piece 1 as soon as it arrives, the user has already seen `<|im`. How can we avoid
> that without waiting for the whole answer?

Hold back just enough. A stop string of length L can only be *partially* present in the last L − 1
characters of what we've seen. The simple version always keeps the last L − 1 characters back, and that was our
first one. But most text doesn't end in anything like `<|im`. So we look: does the end of the text match the
*beginning* of a stop string? Only that part waits for the next piece, and everything else goes out at once:

```go
{{#include ../../../server/template.go:stop_filter}}
```

Two details:

- **UTF-8 boundaries.** Cutting "the last L − 1 *bytes*" could split a multi-byte character (an emoji is
  4 bytes), so the first version had to move its cut back to a character boundary. Now the cut is always where a
  stop string would begin, and that is a boundary already.
- **The cost.** Ordinary text isn't delayed at all. A `<` waits for one more piece, in case it's the start of
  `<|im_end|>`. That's the price of never leaking a partial stop string.

The test `TestBlockingChatStopsAtStopString` feeds exactly the split above, and checks that
`Hello` comes out and nothing after the stop string leaks.

## Cancellation, end to end

When a user closes the tab mid-answer, three processes have to notice:

```mermaid
sequenceDiagram
    participant U as browser
    participant G as gateway (Go)
    participant E as engine (Rust)
    U-xG: connection closed
    Note over G: r.Context() is cancelled
    G-xE: context.AfterFunc closes the TCP socket
    Note over E: next write of a token fails
    Note over E: connection thread exits, dropping its channel
    Note over E: scheduler's next send fails, so it finishes the sequence<br/>and frees its KV blocks
```

No message ever says "cancel". Each layer notices that the layer above is gone (a cancelled context,
a closed socket, a dropped channel) and cleans up. That's a robust pattern: it also works when the
client crashes or the network dies, cases where no "cancel" message could ever be sent.

> [!IMPORTANT]
> **Pause and predict**
>
> How long after the user leaves does the engine stop generating for them?

Up to one step: the engine only notices on its next write, i.e. after the next forward pass, at most a
few hundred milliseconds with a full batch. An out-of-band cancel message would be faster, but more
code and more states to get wrong. For us, one wasted step per abandoned request is fine.

> [!NOTE]
> **What could be different**
>
> - **Stop strings in the engine**: checking stops in Rust would end generation without the extra token
>   (exercise 1 in [The Engine Protocol](protocol.md)).
> - **WebSockets**: two-way, so the client could send "stop" mid-stream, but they're more complex and
>   don't pass through every proxy.
> - **HTTP/2 or gRPC streams**: cancellation is a protocol frame (`RST_STREAM`) rather than a closed
>   connection.

## Exercises

1. Stream a long answer with `curl -N` and with plain `curl` (no `-N`). What does `-N` change, and on
   which side?
2. Add a test where the stop string is split across *three* pieces, and one where two different
   stop strings overlap (`"END"` and `"ENDING"`). Does the filter return the earliest match?
3. Make the gateway send an SSE comment line (`: keep-alive`) every 15 seconds while a request waits in
   the queue. Why would a proxy or browser need that?
4. Kill the gateway with Ctrl-C while 4 streams are running. Watch the engine log: do all 4 sequences
   finish or get cancelled? Explain why.

<details>
<summary><b>Solution hints</b></summary>

1. `-N` turns off *curl's* output buffering. The server was already streaming; without `-N` curl
   collects the output before printing it.
2. The filter finds each stop string's first index and takes the minimum, so the earliest match wins,
   and the text held back is the longest tail that could begin either of them.
3. Many proxies and load balancers close connections that are silent for 30-60 s. Comment lines are
   ignored by SSE clients but keep the connection alive.
4. Graceful shutdown waits for in-flight handlers, so the 4 streams finish normally (up to the 30 s
   limit). A hard kill would cancel them instead, and the engine frees their blocks within a step.

</details>
