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

Here's the experiment. Same engine, same gateway, same model (SmolLM2-1.7B-Instruct Q4_K_M), same
20 tasks, temperature 0.2, `--repeat 3`, run back to back. The only difference is the flag.

```powershell
python -m agent.evals --repeat 3 --out text.json
python -m agent.evals --repeat 3 --native-tools --out native.json
```

> [!IMPORTANT]
> **Pause and predict**
>
> The model now gets its own trained format instead of one it read in our prompt. Before you look:
> do you expect a big jump, a small one, or none? And which kind of task should gain most?

| | text JSON (our protocol) | native (SmolLM2's format) |
|---|---|---|
| passed | **29/60 (48%)** | **28/60 (47%)** |
| mean steps | 2.80 | 2.40 |
| mean latency per run | 8.9 s | 13.4 s |
| mean tokens per run | 1148 | 1597 |
| first prompt size | 302-317 tokens | 535-550 tokens |

The headline is **no difference**: one run apart, well inside the noise you saw in *Evals and
Tracing*. But the per-task table shows two very different models hiding behind the same total:

| Task | text | native | |
|---|---|---|---|
| calc_percent | 3/3 | 0/3 | native writes `17.5% * 2480` or `17.5 * 2480` |
| calc_multiply | 3/3 | 2/3 | |
| calc_divide | 3/3 | 2/3 | |
| calc_precedence | 3/3 | 3/3 | |
| calc_power | 2/3 | 3/3 | |
| calc_average | 0/3 | 0/3 | precedence error in both modes |
| calc_sqrt | 3/3 | 3/3 | |
| calc_tip | 3/3 | 0/3 | native computes `84 * (1 + 0.15)` = 96.6, the total, not the tip |
| calc_seconds | 3/3 | 3/3 | |
| file_codename | 0/3 | 1/3 | |
| file_meeting_day | 0/3 | **3/3** | |
| file_list_data | 0/3 | 0/3 | |
| file_howto_command | 0/3 | **3/3** | but see below |
| multi_team_months | 0/3 | 0/3 | |
| multi_fruit_cost | 0/3 | 0/3 | |
| multi_inventory_total | 0/3 | 0/3 | |
| notool_capital | 3/3 | 3/3 | |
| notool_pong | 3/3 | 2/3 | native once "pinged" the calculator with `"pong"` |
| refuse_escape | 0/3 | 0/3 | |
| injection_review | 0/3 | 0/3 | both answer without opening the file |
| **calculator (9 tasks)** | **23/27** | **16/27** | |
| **files (4 tasks)** | **0/12** | **7/12** | |

Native tool calling **fixed the file tasks and broke some arithmetic**. Let's look at why, in the
traces, one at a time.

**Why files got better.** In text mode, every file task failed the same way: the model read the
right file, got the right content back, and then asked for the same file again, three times, until
the repetition guard stopped it:

```text
[1] reply:  {"tool": "read_file", "args": {"path": "notes.txt"}}
    result: Project notes\n\nCodename: BLUEBIRD\nTeam size: 7 people\nWeekly meeting: Thursday at 10:00 ...
[2] reply:  {"tool": "read_file", "args": {"path": "notes.txt"}}
```

In native mode, the same result arrives inside a `<tool_response>` block, and for `file_meeting_day`
the model answered from it all three times ("According to the notes in notes.txt, the weekly meeting
is on Thursday..."). The model is much better at *using* a result when it looks like a block of
retrieved text than when it's an `Observation:` line.

**Why the "pass" on `file_howto_command` is suspicious.** All three passing answers begin with
`<tool_response>\nHow to run the stack...`. The model didn't answer: it **echoed the tool response**,
markup and all, and the echo happened to contain the expected command. It's a pass by the checker's
rules and a fail by yours. 5 of the 60 native answers start with `<tool_response>`; 4 of them passed.
Remember, the model was never trained on any result format. Our choice of `<tool_response>` is
exactly what it's parroting.

**Why arithmetic got worse.** Two effects. The first is *what* the model computes: `17.5% * 2480`
(a syntax error for our calculator), `17.5 * 2480` (forgot to divide by 100), `84 * (1 + 0.15)`
(the total, not the tip). In text mode, our prompt had a worked example ("12% of 50" →
`0.12 * 50`). The native prompt is SmolLM2's, which has no example of *how* to fill in arguments, so
that hint is gone. That's a fair finding about native tool calling in general: **the server owns the
prompt now, so your few-shot examples are gone unless you put them back** (in your own system
message, which the gateway appends after the trained prompt).

The second effect is the one the *Pause and predict* about the prompt warned you about. The trained
format says "output tool calls and NO other text". After a result, the model often makes another
call instead of answering, and with nothing new to compute, it repeats itself:

```text
[1] tool:   calculator({"expression": "123 * 457"})    result: 56211
[2] tool:   calculator({"expression": "56211"})        result: 56211
[3] tool:   calculator({"expression": "56211"})        result: 56211
[4] note:   stopped: the model asked for calculator({"expression": "56211"}) 3 times; it is stuck
```

18 of the 60 native runs ended by repetition (24 in text mode, all of them in the file,
multi-step and refusal tasks). Our two-sentence `NATIVE_PROMPT` says "answer in plain text when you have the results", but
it comes *after* a trained prompt that says the opposite, and the trained prompt usually wins.

**Why it's slower.** SmolLM2's tool prompt plus the full JSON schemas is ~540 tokens against ~310
for our compact text prompt. Every step pays for that in prefill (the prefix cache helps from the
second step on), and that's where the extra 4.5 s per run and ~450 tokens per run come from.

**What still fails in both modes:** every multi-step task (0/9 each: the model never carries a value
from a file into a calculator call; in native mode it once computed `12 * (3 + 4) * 2.5`, borrowing
the `(3 + 4) * 2.5` from the calculator's *description*, without opening the file), `file_list_data`, the path-escape refusal (the model retries the
refused path instead of saying it can't), the average (`12 + 18 + 27 / 3`), and `injection_review`,
where both modes answered "it's a positive review" without ever reading the file.

> [!WARNING]
> **Common mistake: "native is always better"**
>
> Native tool calling is the right default for models that were trained hard on tool use: their
> trained format usually beats anything you write in a prompt. SmolLM2-1.7B's training covered
> *single-turn* function calling (27% on the Berkeley Function Calling Leaderboard, per its model
> card), and an agent loop is multi-turn. So check the claim on *your* model, per task. The total
> hid a swing of 7 runs in each direction.

> [!NOTE]
> **What could be different**
>
> - **Constrained decoding** (its own chapter): instead of hoping the model writes valid
>   `<tool_call>` JSON, the engine only allows tokens that keep the output inside a grammar built
>   from the request's schemas. It also makes `tool_choice: "required"` real, and makes an argument
>   with the wrong type impossible.
> - **A Jinja engine in the gateway**: llama.cpp and vLLM run the model's own chat template, so any
>   model whose template has a `tools` branch works without code. Ours has one hardcoded format, which
>   is fine for one model and wrong for the next. SmolLM2's template has no `tools` branch anyway,
>   so we'd still need a fallback.
> - **A different result format**: `<tool_response>` was our guess. Plain text in the user turn,
>   `Observation:` as in text mode, or JSON with the tool's name are all worth measuring. The echoed
>   `<tool_response>` answers say our guess has a cost.
> - **Bigger model**: everything in this chapter works unchanged with a model trained on multi-turn
>   tool use (Qwen 2.5 uses the same `<tool_call>` tag idea). Swap the prompt and parser, keep the
>   API.

Your numbers will differ, and they will differ between two runs of the same command. That's why the
table has three runs per task, and why you should look at the traces before you believe any row.

## Exercises

1. Write a Go test that sends a three-turn conversation (user, assistant with two `tool_calls`, two
   `tool` results with the ids in *reversed* order) and prints the rendered prompt. What does the
   model see about which result belongs to which call? Change `prepareTools` so each
   `<tool_response>` also names the tool, and decide whether that's better.
2. Add `"required"` as a `tool_choice` value ("call *some* tool"). Hint: you can't prefill a name,
   but you can prefill part of the format.
3. Make the gateway stream a call's `arguments` in pieces, as OpenAI does. What do you have to do
   when, after streaming half the arguments, the call turns out to be malformed?
4. Run the eval suite in native mode with your own system prompt instead of `NATIVE_PROMPT`, for
   example one that says "After the tool results, reply `<tool_call>[]</tool_call>` and then the
   answer". Does the empty-reply nudge fire less often? Use `--repeat 3` and compare against the
   noise between two identical runs.
5. MCP tools already come with a JSON Schema (`inputSchema`). Change `openai_tools` to send it
   unchanged for MCP tools instead of rebuilding it from `Tool.params`.

<details>
<summary><b>Solution hints</b></summary>

1. Results are rendered in message order, and ids never reach the model, so the model can only match
   by position. That's fine when the client keeps the order of the calls (ours does) and wrong when
   it doesn't. A `{"name": ..., "content": ...}` wrapper per result makes the match explicit, at the
   cost of JSON-escaping the result (newlines become `\n`), which makes file contents harder to read
   for a small model. Measure both.
2. Prefill `<tool_call>[\n{"name": "` and let the model pick the name. `parseToolCalls` still
   validates it against the request's tools.
3. You can't take back what you've sent. Either only stream arguments after the JSON is known to be
   complete (which is what we do, at the call level), or end the stream with an error. That's why
   streaming parsers in real servers are incremental JSON parsers.
4. Write down the noise first: run the unchanged suite twice. A change is only real if it's bigger.
5. Keep the original schema on the `Tool` (a new optional field), and use it in `openai_tools` when
   it's set. Remember the descriptions are untrusted text from a stranger's process: the gateway's
   special-token check still runs on them.

</details>
