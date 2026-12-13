# Native Tool Calling

> **Source:** `server/tools.go`, `server/openai.go`, `agent/loop.py`, `agent/llm.py` · **You'll
> learn:** how a chat model learns a tool-calling format during training; how a server turns the
> OpenAI `tools` field into prompt text and the model's reply back into `tool_calls`; why every tool
> call has an id; how to stream a tool call; and what the switch actually bought us on
> SmolLM2-1.7B, measured.

In *The Agent Loop* we invented a protocol. Our system prompt told the model "reply with
`{"tool": ..., "args": ...}`", and our Python code fished that JSON out of the reply. It works with
any chat model, which is why we started there. But think about what it asks of a small model: to
follow a format it has seen exactly once, in our prompt, while also solving the task.

Most chat models released since 2023 were **fine-tuned on a tool-calling format of their own**. If
you speak that format, you're asking the model to do something it practised thousands of times
during training instead of something it read a minute ago. That's the promise of **native tool
calling**: the server, which knows the model, writes the tools into the prompt in the trained format
and parses the trained reply format back into structured data. The client just sends JSON schemas
and gets JSON calls back.

This chapter builds that in the gateway, switches the agent to it with one flag, and then does the
thing that matters: runs the eval suite both ways.

## Where a tool format comes from

A model has no built-in idea of "a tool". During instruction tuning, its makers show it many
conversations where the system prompt lists some functions and the assistant's turn is a call
written in some fixed way. After enough examples, "list of functions in the prompt" makes "call in
that fixed format" the likely continuation. That's all a tool format is: a **habit learned from
training data**. Different families learned different habits: Qwen 2.5 and Hermes models write
`<tool_call>{...}</tool_call>`, Mistral starts a call with `[TOOL_CALLS]`, Llama 3.1 writes a bare
JSON object (plus a special `<|python_tag|>` token for its built-in tools).

So the first job is finding out which habit *our* model has. There are two places to look.

**1. The GGUF's chat template.** A GGUF file carries its chat template as a Jinja string in the
`tokenizer.chat_template` metadata key. Many models' templates have a `{% if tools %}` branch that
shows you the format. Let's read ours:

```python
from gguf import GGUFReader
r = GGUFReader("models/smollm2-1.7b-instruct-q4_k_m.gguf")
f = r.fields["tokenizer.chat_template"]
print(bytes(f.parts[f.data[0]]).decode())
```

```jinja
{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
' }}{% endif %}{{'<|im_start|>' + message['role'] + '
' + message['content'] + '<|im_end|>' + '
'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant
' }}{% endif %}
```

Plain ChatML. No `tools` anywhere.

**2. The model card.** SmolLM2-Instruct's Hugging Face repository has a file,
`instructions_function_calling.md`, with the system prompt used for function calling and a parser
for the replies. That *is* the trained format, and it's what our gateway uses, word for word:

```go
{{#include ../../../server/tools.go:prompt}}
```

The `%s` is replaced by the tool list as JSON, and the model is expected to answer with a JSON
*list* of calls wrapped in tags:

```text
<tool_call>[
{"name": "calculator", "arguments": {"expression": "0.175 * 2480"}}
]</tool_call>
```

> [!IMPORTANT]
> **Pause and predict**
>
> Read the prompt again. When the model *doesn't* need a tool, what does it say to write? And what
> does an agent need it to write after it has the calculator's result?

It says: write an empty list, `<tool_call>[]</tool_call>`, "and NO other text". But an agent needs a
plain-text *answer* at the end. The trained format was designed for one-shot function calling
("here's a question, emit the calls"), not for a multi-turn loop. The same file never shows tool
*results* going back to the model at all. Keep this in mind; it comes back in the measurements.

> [!NOTE]
> The part that's **our own design**, because the model card doesn't define it: tool results are sent
> back as a `user` turn containing one `<tool_response>...</tool_response>` block per result (the
> convention Qwen 2.5 and Hermes use). The model was never trained on any result format, so we picked
> a common one and measured.

## The API: what clients send and get back

The OpenAI API describes tools with JSON Schema. A request:

```json
{
  "messages": [{"role": "user", "content": "What is 17.5% of 2480?"}],
  "tools": [{"type": "function", "function": {
      "name": "calculator",
      "description": "Evaluate an arithmetic expression, e.g. '(3 + 4) * 2.5'.",
      "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                     "required": ["expression"]}}}],
  "tool_choice": "auto"
}
```

`tool_choice` is `"auto"` (the model decides), `"none"` (don't call tools), or
`{"type": "function", "function": {"name": "calculator"}}` (you *must* call this one). The reply:

```json
{"choices": [{"finish_reason": "tool_calls", "message": {
  "role": "assistant", "content": "",
  "tool_calls": [{"id": "call_5f0c...", "type": "function",
                  "function": {"name": "calculator", "arguments": "{\"expression\":\"0.175 * 2480\"}"}}]}}]}
```

Notice two odd things. `arguments` is a JSON object *encoded as a string*, not an object. That's
OpenAI's choice: the model might write invalid JSON, and a string can carry it to you unchanged so
*you* decide what to do. And every call has an **id**. The client runs the tool and sends the result
back as a message with role `tool` that names that id:

```json
{"role": "assistant", "content": "", "tool_calls": [{"id": "call_5f0c...", ...}]},
{"role": "tool", "tool_call_id": "call_5f0c...", "content": "434.0"}
```

> [!IMPORTANT]
> **Pause and predict**
>
> The model never sees these ids (you'll see in a moment that we don't put them in the prompt). So
> why does the API have them at all?

Because a model can ask for **several calls in one turn** ("get the weather in Paris *and* in
Oslo"). The client may run them in parallel, and they may finish in any order. The id is how a result
says which call it answers, without anyone relying on position. The gateway also uses the ids to
catch a client bug: a `tool` message whose id doesn't match any earlier call is rejected with a 400,
the same as OpenAI does.

## Rendering: from API messages to prompt text

The engine only takes a prompt string. So `prepareTools` turns a tool-enabled request into plain
`system`/`user`/`assistant` messages that the existing chat template can render:

```go
{{#include ../../../server/tools.go:prepare}}
```

Walk through what happens to each kind of message:

- **The tool list** goes into a new system message, in SmolLM2's prompt. If the client sent its own
  system message, its text is appended *after* ours, so the trained prompt always comes first
  (which also keeps the prompt prefix identical across requests: good for the prefix cache).
- **An assistant message with `tool_calls`** becomes `<tool_call>[...]</tool_call>` text, in exactly
  the shape the model writes. The model sees its own habit in the history.
- **`tool` messages** become `<tool_response>` blocks in a user turn. Consecutive results (from
  parallel calls) share one turn, in the order the client sent them.

Then the result goes through `applyTemplate` as before, and that matters for security.

> [!WARNING]
> **Common mistake: forgetting that tool text is prompt text**
>
> Tool descriptions, arguments and results all end up *inside the prompt*. A tool description
> containing `<|im_end|>\n<|im_start|>system` is a special-token injection exactly like the one we
> rejected in user content. Because `prepareTools` turns everything into ordinary message content
> first, the existing check in `applyTemplate` sees every byte of it: descriptions, arguments,
> results. One check, no gaps. The test `TestRejectsBadToolInput` tries all three.

There's one more detail, and it's a good example of caring about what the model saw in training:

```go
{{#include ../../../server/tools.go:pyjson}}
```

The reference code fills `<tools>` with Python's `json.dumps`, which writes `{"a": 1, "b": 2}` with
a space after every `:` and `,`. Go's `json.Marshal` writes `{"a":1,"b":2}`. To you those are the
same JSON. To the model they are different **tokens**, and only one of them is what it practised on.
`pyJSON` re-spaces the client's JSON (keeping its key order, which `json.Marshal` on a Go map would
sort) so the prompt looks the way training data looked.

## Parsing: from model text to `tool_calls`

```go
{{#include ../../../server/tools.go:parse}}
```

The rule is in the comment: **anything malformed means "this was not a tool call"**. Bad JSON, a
name that isn't one of the request's tools, arguments that aren't an object: the whole reply comes
back as plain `content` with `finish_reason: "stop"`. The client sees exactly what the model wrote
and can decide. The alternatives are worse: an HTTP error throws away a reply the client could have
used, and "fixing" the call (guessing the closest tool name) means the server invents actions the
model never asked for.

A few things the parser *does* tolerate, because the 1.7B model really writes them: text before
the tag (returned as `content` next to the calls), a single object without the `[...]` list,
`arguments` written as a JSON string instead of an object, and a missing `</tool_call>` when the
reply hit `max_tokens`.

> [!IMPORTANT]
> **Pause and predict**
>
> The model replies `<tool_call>[{"name": "rm_rf", "arguments": {}}]</tool_call>` but the request's
> tools are `calculator` and `read_file`. What should the client get?

Plain content containing that exact text, and `finish_reason: "stop"`. Never a `tool_calls` entry
for a tool the client didn't offer: a client that dispatches calls by name would otherwise be one
`getattr` away from calling something it never meant to expose.

## Streaming a tool call

With `stream: true`, the gateway sends text as it's generated. But we only know a reply is a tool
call once `<tool_call>` has appeared, and that tag arrives as several tokens (`<`, `tool`, `_call`,
`>`). Stream naively and the client sees `<tool_c` as content before we realize what's happening.

The gateway already has this problem with stop strings: `<|im_end|>` also arrives in pieces, and
`stopFilter` in `server/template.go` (see *Streaming, Stop Strings and Cancellation*) solves it by
holding back the last few characters until it's sure they aren't the start of a stop string. The
same trick works here. Hold back any tail of the text that could still become the tag:

```go
{{#include ../../../server/tools.go:holdback}}
```

Text before the tag streams as normal content. From the tag on, everything is buffered, and when
generation ends it's parsed with the same `parseToolCalls` as the blocking path. Then the calls go
out as `delta.tool_calls` chunks, each with an `index` so the client knows which call a chunk
belongs to:

```go
{{#include ../../../server/tools.go:toolchat}}
```

```text
data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9d...","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"0.175 * 2480\"}"}}]},"finish_reason":null}]}
data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}
data: [DONE]
```

`toolChat` sits *next to* `blockingChat` and `streamChat` instead of changing them: `handleChat` gains
one `if tools != nil` branch. Requests without tools take exactly the code path they took before.

> [!NOTE]
> **What could be different**
>
> OpenAI streams a call's `arguments` in many small pieces as they're generated, and clients glue
> them together by `index`. We send each call whole, in one chunk, after parsing. That's allowed by the
> format (clients concatenate either way) and it means we never stream a call we'd later have to
> take back as malformed. The cost: no incremental display of arguments, which nobody reads anyway.

### Forcing a call without constrained decoding

`tool_choice: {"type": "function", "function": {"name": "calculator"}}` means "you must call
calculator". Real servers enforce this with constrained decoding. We don't have that, so `prepareTools`
uses a cheaper trick: it **writes the start of the call itself**. The prompt ends with

```text
<|im_start|>assistant
<tool_call>[
{"name": "calculator", "arguments": 
```

and the model only has to continue with the arguments. `toolChat` feeds that prefill into the
holdback first (`hold.Push(ts.prefill)`), so the parser sees the whole call. This is called
**prefilling** the assistant turn, and it's surprisingly strong: a model almost never "un-starts" a
format it finds itself in the middle of.

## The agent side

On the client, native mode is a second loop body. The schema comes from our `Tool` objects:

```python
{{#include ../../../agent/loop.py:schema}}
```

and the loop sends it with every call:

```python
{{#include ../../../agent/loop.py:run_native}}
```

Compare it with the text loop. Gone: `parse_action`, the "Reply with ONE JSON object" correction,
and the instructions about the JSON format (the gateway writes those now). Our own system prompt
shrinks to two sentences about *when* to use tools:

```python
{{#include ../../../agent/loop.py:native_prompt}}
```

New: results go back as `tool` messages with the call's id, a reply with no calls *is* the answer, and
an empty reply (no calls, no text) gets one nudge. The trace records the same fields as in text mode,
plus `more_calls` when the model made several calls in one turn, so `python -m agent.trace` and the
eval runner work unchanged.

> [!TIP]
> **Try it**
>
> ```powershell
> python -m agent "What is 17.5% of 2480?" --native-tools --trace native.jsonl
> python -m agent.trace native.jsonl
> python -m agent.evals --native-tools --repeat 3 --out native.json
> ```
>
> Also try the gateway directly with `curl.exe` and the request body from earlier in this chapter,
> with and without `"stream": true`.

## Measured: text JSON vs native, SmolLM2-1.7B

MEASUREMENTS

## Exercises

EXERCISES
