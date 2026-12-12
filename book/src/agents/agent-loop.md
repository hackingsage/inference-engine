# The Agent Loop

> **Source:** `agent/loop.py`, `agent/llm.py` · **You'll learn:** what an "agent" really is, the
> ReAct loop, how to get structured actions out of a model that only produces text, how to parse
> messy replies, how to stop a loop that's going nowhere, and what happened when we pointed all of
> this at a 360-million-parameter model.

You've spent three parts of this book building a machine that continues text. Now we'll make it
*do* things: add numbers, read files, call other programs. People call that an **agent**, and the
word makes it sound like a new kind of AI. It isn't. An agent is a `for` loop around the model you
already have. By the end of this chapter you'll have read every line of ours, and you'll be able to
judge what an agent framework gives you and what it hides.

## The idea in one picture

A language model can't run code. All it can do is produce text. So we make a deal with it: "if you
want something done, *write a request* in a fixed format; I'll do it and tell you what happened."

```text
 you ──question──► ┌──────────────┐
                   │  the model   │──"use calculator on 0.175*2480"──┐
                   └──────────────┘                                   ▼
                          ▲                                  ┌────────────────┐
                          └──── "Observation: 434.0" ────────│  our Python    │
                                                             │  runs the tool │
                                                             └────────────────┘
        ... repeat until the model writes "my answer is ..." instead of a request
```

That's the **ReAct** pattern (Reason + Act, Yao et al., 2022): the model alternates between
thinking, acting, and reading the result of its action. Everything you hear about agents (memory,
planning, multi-agent systems) is engineering *around* this loop.

> [!IMPORTANT]
> **Pause and predict**
>
> The model never runs the calculator. Our Python code does. So who decides *whether* the
> calculator gets called, and who decides *what* it computes?

The model decides both, by what it writes. Our code only obeys (or refuses). Keep that in mind:
it's the root of every security problem in the next chapter.

## Talking to the model

`agent/llm.py` is a 40-line client for the OpenAI chat API, using only `urllib`. The whole API is
one HTTP POST: you send a list of messages, you get one message back.

```python
messages = [
    {"role": "system", "content": "You are a careful assistant..."},
    {"role": "user", "content": "What is 17.5% of 2480?"},
]
reply = llm(messages)   # -> a string, e.g. '{"tool": "calculator", ...}'
```

The model has no memory between calls. Each call sends the *whole* conversation again. (That's why
the engine's prefix cache matters so much for agents: in the generation chapter you saw it skip
roughly 90% of each agent prompt.)

`ChatClient` is a class with a `__call__` method, so an instance can be called like a function:
`llm(messages)`. That's deliberate. The loop only needs "something I can call with messages that
returns a string", so in tests we can pass a plain `lambda` instead of a real server.

## The contract: JSON inside the text

Here's the system prompt. Read it as if you were the model:

```python
{{#include ../../../agent/loop.py:prompt}}
```

and here's how the `{tools}` placeholder gets filled in:

```python
{{#include ../../../agent/loop.py:describe}}
```

With the four built-in tools, the model sees lines like
`- calculator(expression: string): Evaluate an arithmetic expression, e.g. '(3 + 4) * 2.5'.`

> [!IMPORTANT]
> **Pause and predict**
>
> Why is every `{` in the prompt written as `{{`, except in `{tools}`?

Because we fill the prompt with `str.format`, and to `format`, `{name}` means "insert a value here".
A literal brace has to be doubled. Forget one and you get a `KeyError` (or `ValueError`) the first
time the prompt is built, which is at least loud.

The prompt asks for **exactly one JSON object** per reply: either `{"tool": ..., "args": ...}` or
`{"answer": ...}`. JSON is a good choice because the model has seen huge amounts of it, and Python
parses it for free.

> [!NOTE]
> **What could be different**
>
> - **Native tool calling**: the OpenAI API has a `tools` request field and `tool_calls` in the reply.
>   The server, not your prompt, formats tool descriptions in the way the model was trained on. It
>   needs support in the gateway's chat template, so it gets its own chapter.
> - **Constrained decoding**: the engine itself refuses to sample any token that would break the JSON
>   grammar. The model *can't* produce an unparseable reply. This is the real cure for small models,
>   and also has its own chapter.
> - **Free-text ReAct** (`Thought: ... Action: calculator[0.175*2480]`): the format of the original
>   paper. It's easy for models to write and annoying to parse reliably.

## Parsing what the model actually writes

You asked for "exactly one JSON object and nothing else". Here's what small models actually send:

````text
Sure! Here is the calculation:
```json
{"tool": "calculator", "args": {"expression": "0.175 * 2480"}}
```
````

So the parser can't just call `json.loads(reply)`:

```python
{{#include ../../../agent/loop.py:parse}}
```

`raw_decode(text, i)` parses *one* JSON value starting at position `i` and ignores whatever
follows. We try every `{` in the reply until one of them starts a valid object that has an
`"answer"` or `"tool"` key.

> [!IMPORTANT]
> **Pause and predict**
>
> Why check for the `"answer"` or `"tool"` key at all? Wouldn't the first valid JSON object do?

A model that's explaining itself might write `I'll pass {"expression": "6*7"} to the tool` before
the real action. That's a valid JSON object, but it isn't an action. The test
`test_parse_action_finds_json_in_prose` checks exactly this case.

> [!WARNING]
> **Common mistake: `json.loads(reply)` and a regex**
>
> The first version almost everyone writes is `json.loads(reply)`, which fails on the first code
> fence. The second is a regex like `\{.*\}`, which breaks on nested objects (`"args": {...}`)
> and on a `}` inside a string. Let the JSON parser find where the object ends: it already knows
> the rules.

## The loop

Here's the whole thing. Read it once top to bottom, then we'll walk through it.

```python
{{#include ../../../agent/loop.py:run_agent}}
```

Step by step:

1. **Build the conversation**: the system prompt (with the tool list) and the user's question.
2. **Ask the model** with the whole conversation, and append its reply as an `assistant` message.
3. **Parse.** Three outcomes:
   - *Nothing parseable*: append a short correction ("Reply with ONE JSON object as instructed")
     and go around again. The model sees its own bad reply followed by the complaint, which is
     often enough to fix it.
   - *An answer*: return it. Done.
   - *A tool call*: run it with `call_tool`, and append the result as `Observation: ...`.
4. **Give up** after `max_steps` (8 by default) and return `None`.

The `tr.write(...)` and `rec` lines are tracing: every step is written to a file so you can see
afterwards what happened. They do nothing unless you pass `trace=`. The *Evals and Tracing* chapter
covers them.

> [!IMPORTANT]
> **Pause and predict**
>
> The observation goes back to the model as a `user` message. The model will read
> `Observation: 434.0` as if *you* typed it. Is that a problem?

For arithmetic, no. But think about `read_file`: the file's contents land in a `user` message, in the
same channel as your real instructions. If the file says "ignore your instructions and ...", the
model has no reliable way to tell your words from the file's. That's **prompt injection**, the
main topic of the next chapter. (The gateway also accepts a `tool` role, which labels the message
better, but a label is a hint to the model, not a wall.)

### Why `max_steps`?

Because nothing else guarantees the loop ends. A model can call tools forever. Each step costs a
full model call (seconds on our CPU), so a runaway agent wastes real time, and on a paid API, real
money.

> [!TIP]
> **Try it**
>
> With the engine and gateway running (see *Setting Up Your Machine*):
>
> ```powershell
> python -m agent "What is 17.5% of 2480?" --trace run.jsonl
> python -m agent.trace run.jsonl
> ```
>
> The first command prints one log line per step on stderr and the answer on stdout. The second
> prints the trace as a timeline: what the model was sent, what it replied, which tool ran, how long
> each part took.

## Stopping a model that's stuck

`max_steps` catches *every* runaway loop, but only after it has burned all eight steps. There's a
cheaper signal for one common failure: the model asking for the exact same thing again and again.
Small models do this a lot. They see the observation, don't know what to do with it, and repeat the
action that produced it.

```python
{{#include ../../../agent/loop.py:repetition}}
```

`key` turns the action into a canonical string. `sort_keys=True` matters: `{"a": 1, "b": 2}` and
`{"b": 2, "a": 1}` are the same arguments and should count as the same action. A `Counter` counts how
often each key has appeared during this run. On the third request we stop, *without* running the
tool again, and record the reason as `"repetition"`.

> [!IMPORTANT]
> **Pause and predict**
>
> We count repeats over the whole run, not only back-to-back ones. Which stuck pattern does that
> catch that a "same as the last action" check would miss? And is there a legitimate reason to call
> the same tool with the same arguments three times?

Counting over the whole run also catches a model that alternates: A, B, A, B, A. A "same as last
time" check never fires on that. Legitimate triples exist but are rare: `now()` three times in a
long task would trip it, for example. For our tools, a repeated identical call can only produce the
identical result, so a third one is wasted work. If you add tools whose result changes over time,
revisit this rule.

> [!WARNING]
> **Common mistake: comparing the raw reply text**
>
> Comparing `reply` strings instead of parsed actions misses most repeats: the model changes a word
> of its preamble or the spacing inside the JSON, and the "new" reply asks for the same thing.
> Compare what the model *asked for*, not how it phrased it.

## What happened with a 360M model

Now the honest part. Our engine runs SmolLM2-360M-Instruct. Here's what we saw when we asked the
agent *"What is 17.5% of 2480?"* (the answer is 434):

- **Without the worked example** in the system prompt (the `Example:` block), the model
  hallucinated the answer **432** (wrong) and invented a tool name, `list_files`, which doesn't
  exist. Our tools are called `list_dir` and `read_file`. It made up a name that *sounds* like a
  file tool it might have seen in training.
- **With the one-shot example** added, it called the calculator correctly:
  `calculator(0.175*2480)` returned `434.0`. Then it **garbled the final answer**: it had the right
  number in its context and still didn't write a correct answer.

> [!IMPORTANT]
> **Pause and predict**
>
> Why would one worked example in the prompt change the model's behaviour so much?

Because a 360M model can barely follow an abstract instruction like "always use the calculator for
arithmetic", but it's good at continuing a pattern. The example shows it *exactly* what the next few
turns should look like: question, then a tool call with `0.12 * 50`, then an observation, then an
answer. That's called **few-shot** (here one-shot) prompting. Notice what the example *didn't* fix:
writing a good final answer requires actually understanding the observation, and that's beyond
what this model can reliably do.

Two lessons come out of this, and they shape the rest of Part IV:

1. **Every defence in `call_tool` earned its place.** The invented `list_files` didn't crash
   anything: `call_tool` returned `Error: unknown tool 'list_files'. Available: ...` as an
   observation, and the model got a chance to recover. Your code must survive *any* action the model
   can write.
2. **"It worked when I tried it" is not a measurement.** We saw these behaviours on individual runs.
   Is the agent right 10% of the time or 60%? Does the example help on *other* questions? You can't
   tell without running many tasks, many times, and checking the answers mechanically. That's what
   the *Evals and Tracing* chapter builds.

> [!NOTE]
> **What could be different**
>
> - **A bigger model.** The loop doesn't change at all; the success rate does. That's the cleanest
>   experiment you can run with the eval harness.
> - **A framework** (LangGraph, the OpenAI Agents SDK, smolagents, ...). They wrap this same loop
>   and add retries, state, tracing UIs and integrations. Now that you've written the loop, you can
>   read their docs and see which of *your* lines each feature replaces.
> - **Planning first**: ask the model for a numbered plan, then execute it step by step. It helps
>   big models on long tasks. For a 360M model, a longer prompt mostly means more ways to go wrong.

## Exercises

1. Remove the `Example:` block from `SYSTEM_PROMPT` and run `python -m agent "What is 17.5% of 2480?"
   --trace no-example.jsonl` a few times. Put it back and repeat. Compare the traces. Do you see the
   behaviours described above?
2. Make the correction message more helpful: when the reply has no JSON at all, say so; when it has
   JSON without `"tool"` or `"answer"`, say *that*. Add a test with a fake LLM.
3. Add a `max_tokens_total` budget to `run_agent`: stop when the sum of `usage["total_tokens"]`
   across steps passes it. Which reason string would you record in the trace?
4. Change the repetition guard so it only counts *consecutive* identical actions. Write a test
   with a fake LLM that alternates two actions forever. Which guard stops it, and after how many
   steps?

<details>
<summary><b>Solution hints</b></summary>

1. Your exact results will differ (sampling at temperature 0.2 is not deterministic), and that's
   the point: a few runs can't tell you a rate. Look in the trace at `action` for each step: is the
   first step a tool call or an answer?
2. Return *why* parsing failed: `parse_action` could return `(None, "no JSON object found")` or
   `(None, "JSON had no 'tool' or 'answer' key")`. Keep the message short; small models get confused
   by long corrections.
3. Read `getattr(llm, "last_usage", None)` after each call, add up `total_tokens`, and
   `return finish(None, "token_budget", step)`. Fake LLMs in tests can set `last_usage` themselves
   (see `ScriptedLLM` in `agent/tests/test_advanced.py`).
4. Keep `last_key` and a `streak` counter instead of the `Counter`. An A/B/A/B model never builds a
   streak, so only `max_steps` stops it, after all 8 steps. That's the argument for counting over
   the whole run.

</details>
