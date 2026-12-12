# Serving: from a function to a service

The engine is a function. Serving is everything that makes it usable by many clients safely.

## Chat templates
Instruct models are trained on a specific text format. SmolLM2 uses ChatML:
```
<|im_start|>system
You are helpful.<|im_end|>
<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
```
The model then writes the assistant turn and ends it with `<|im_end|>`. The wrong template gives a
silently worse model. The GGUF file includes the official template as Jinja (`tokenizer.chat_template`):
`engine info` shows it.

## Streaming with Server-Sent Events
`Content-Type: text/event-stream`, then `data: {json}\n\n` per chunk, ending with `data: [DONE]`.
It's plain HTTP, works through proxies, and browsers have `EventSource`. Note the `Flush()`: Go's
`ResponseWriter` buffers, and without the flush the "stream" arrives all at once.

## Stop strings across token boundaries
`<|im_end|>` may arrive as `<|im` + `_end|>`. The `stopFilter` holds back `len(longest stop) − 1`
bytes, so a partial stop string is never sent. Cost: a few characters of extra latency.

## Admission control (the gate)
The engine handles one sequence at a time. Without a bound, a burst of requests queues forever and
*everyone's* latency explodes. With a bounded queue, excess requests fail fast with `429 + Retry-After`,
so clients back off. Little's Law: `queue length = arrival rate × time in system`. When arrivals
exceed service rate, the queue grows without limit; bounding it is the only stable choice.

## Cancellation
Client disconnects → `r.Context()` is cancelled → `context.AfterFunc` closes the engine socket → the
engine's next write fails → generation stops. Without this, abandoned requests keep burning CPU.
Weak spot: the engine only notices on its next token. gRPC or an out-of-band cancel would be immediate.

## Prefix caching
Agents resend the entire conversation every step. The engine keeps the token ids of its KV cache and
reuses the longest common prefix: in our agent runs, ~90% of prompt tokens skipped. vLLM generalizes
this to a hash table of KV blocks shared across *all* requests ("automatic prefix caching").

## Metrics worth adding
TTFT (time to first token), inter-token latency, queue wait time, tokens/s, KV cache utilization, as
histograms, not averages: the p99 is what users feel.

## Continuous batching (M9)
Static batching waits for a batch to fill and for the slowest sequence to finish. Continuous
(iteration-level) batching adds and removes sequences at *every* forward step. Combined with paged KV
memory, this is the core of vLLM, TGI, and TensorRT-LLM.
