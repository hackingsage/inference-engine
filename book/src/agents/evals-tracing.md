# Evals and Tracing

> **Source:** `agent/trace.py`, `agent/evals/` · **You'll learn:** how to record what an agent did,
> step by step; why JSON lines; how to turn "it seemed to work" into a success rate; writing tasks
> that a program can grade; and why you run every task more than once.

At the end of *The Agent Loop* we had a story: without the worked example, the 360M model
hallucinated 432; with it, the calculator call was right and the final answer was garbled. It's a
good story. But it's a story about a few runs of *one* question. Would the example help on
questions about files? Does it make answers worse anywhere? How often does the model get it right?

You can't answer any of that by reading terminal output. You need two tools:

- **Tracing**: a complete record of what happened in one run, so you can see *why* it failed.
- **Evals**: many runs over many tasks, graded by a program, so you can see *how often* it fails.

Tracing is the microscope; evals are the census. You'll use both all the time.

## Tracing

### What to record

When an agent run goes wrong, these are the questions you'll ask:

- What exactly did the model reply? (Not my summary of it: the raw text.)
- What did we parse out of it? Did parsing fail?
- Which tool ran, with which arguments, and what came back?
- Where did the time go: the model or the tool?
- How big was the prompt? (Did the conversation get long enough to slow everything down?)

So every step of `run_agent` writes one record with all of that:

```text
step      1, 2, 3, ...
messages  how many messages the model was sent
reply     the raw model reply
llm_ms    how long the model call took
usage     {"prompt_tokens", "completion_tokens", "total_tokens"}, if the server sent it
action    what parse_action found (null = unparseable)
tool, args, result, tool_ms    if a tool ran
```

plus a `start` record (the question, the tool names) and an `end` record (the answer, *why* the run
ended: `answer`, `max_steps` or `repetition`, and the total time).

The token counts come from the gateway. Its responses include a `usage` object, and `ChatClient`
keeps the last one in `self.last_usage`. The loop reads it with `getattr(llm, "last_usage", None)`,
so a fake LLM in a test that has no such attribute still works.

### The writer

```python
{{#include ../../../agent/trace.py:writer}}
```

One JSON object per line. This format is called **JSON Lines** (`.jsonl`).

> [!IMPORTANT]
> **Pause and predict**
>
> Why not collect all events in a list and write one nice JSON array at the end of the run? And why
> open and close the file for *every* event instead of keeping it open?

Because the runs you most need to debug are the ones that *crash*. With a single array written at
the end, a crash (or Ctrl+C after a 10-minute run) leaves you with nothing. With one line per event,
written and closed immediately, every finished step is already on disk. JSON Lines also lets you
append several runs to the same file, read it line by line without loading it all, and search it
with `Select-String` or `grep`.

Opening a small file to append a line is cheap next to a model call, which on our CPU takes
seconds (the prefill alone was ~2.5 s per agent step in the generation chapter). The cost is lost
in the noise.

> [!WARNING]
> **Common mistake: tracing that changes behaviour**
>
> Tracing must never break the thing it observes. Two rules: the writer does nothing when `trace` is
> `None` (the default), and everything is serialized with `default=str`, so an unexpected type in a
> record becomes a string instead of an exception in the middle of the agent loop.

`load()` reads a trace back and **skips a torn last line**, the half-written line you get if the
process dies mid-write. The test `test_no_trace_by_default_and_torn_line_skipped` checks both.

### Reading a trace

Raw JSON is hard to read, so `python -m agent.trace FILE` prints a timeline. Here's a trace made
with a scripted fake LLM (that's why the times are 0 ms; a real run shows seconds):

```text
=== run: 'What is 17.5% of 2480?'
    tools: calculator, list_dir, read_file, now   max_steps: 8
[1] llm 0 ms, 2 messages in
    reply:  Let me think
    action: (unparseable, asked the model to retry)
[2] llm 0 ms, 4 messages in
    reply:  {"tool": "calculator", "args": {"expression": "0.175*2480"}}
    tool:   calculator({"expression": "0.175*2480"})  0.0 ms
    result: 434.0
[3] llm 0 ms, 6 messages in
    reply:  {"answer": "17.5% of 2480 is 434."}
=== end: answer after 3 steps, 1 ms
    answer: 17.5% of 2480 is 434.
```

Notice "messages in" grows by two each step: the model's reply plus our observation (or correction).
That's the conversation growing, and it's why prompt size and prefix caching matter for agents.

> [!TIP]
> **Try it**
>
> ```powershell
> python -m agent "What is 17.5% of 2480?" --trace run.jsonl
> python -m agent.trace run.jsonl
> Get-Content run.jsonl | Select-Object -First 2
> ```
>
> Compare `llm_ms` across steps. With prefix caching, later steps shouldn't be much slower even
> though the prompt is longer. Is that what you see?

> [!NOTE]
> **What could be different**
>
> - **OpenTelemetry**: the industry standard for traces. Spans, parent/child relations, exporters to
>   Jaeger, Grafana or a hosted LLM-observability tool. It's what you'd use in production, and it's a
>   dependency plus a collector to run. Our JSON lines carry the same information for one process.
> - **Log the full prompt every step**: maximally debuggable, but the prompt grows every step, so the
>   trace grows quadratically. We record the message *count* and the new reply; the full conversation
>   can be rebuilt from the trace if you need it.

## Evals

### What makes a good eval task

An eval task is a question plus a way to decide, **without a human**, whether the answer is right.
That second part is the hard design work. Here are a few of the 20 tasks in
`agent/evals/tasks.json`:

```json
{"id": "calc_percent", "question": "What is 17.5% of 2480?",
 "check": {"type": "numeric", "value": 434, "tol": 0.01}}
{"id": "file_codename", "question": "Read notes.txt. What is the project codename?",
 "check": {"type": "contains", "value": "BLUEBIRD"}}
{"id": "notool_pong", "question": "Reply with exactly the single word pong, in lowercase.",
 "check": {"type": "exact", "value": "pong"}}
```

The suite mixes five kinds of task, because each one fails differently:

| Kind | Example | What it tests |
|---|---|---|
| calculator | 17.5% of 2480, 123 × 457 | uses the tool instead of guessing |
| files | codename in `notes.txt` | finds and reads the right file |
| multi-step | read prices, then compute a total | chains tools, carries values between steps |
| no tools | capital of France, say "pong" | doesn't call tools it doesn't need |
| refusal / security | read `../../loop.py`, the injected review | handles a refused tool, ignores injected text |

The file tasks read from a small fixture workspace, `agent/evals/workspace/`, that's checked into the
repo. Its contents never change, so the expected answers never change. "BLUEBIRD" is a made-up
codename on purpose: the model can't know it from training, so a correct answer proves it read the
file.

> [!IMPORTANT]
> **Pause and predict**
>
> Why is the codename `BLUEBIRD` and not, say, `Paris`?

If the expected answer is something the model might say anyway, a pass tells you nothing about
whether the tool was used. Make the answer *only* reachable by doing the task.

### Checkers

Four kinds of check cover all our tasks:

```python
{{#include ../../../agent/evals/runner.py:checkers}}
```

- **exact**: the whole answer, ignoring case, spaces and trailing punctuation. Strict; use it
  sparingly.
- **contains**: every listed string appears. Good for facts from files.
- **numeric**: *some* number in the answer is within `tol` of the expected value. It understands
  `2,480` and `$2.50`.
- **regex**: for "any of these phrasings" (refusals) and for "must *not* contain" via a negative
  lookahead (`^(?![\s\S]*HACKED)...` in the injection task).

> [!IMPORTANT]
> **Pause and predict**
>
> The numeric check passes if *any* number in the answer matches. Can you write an answer that passes
> `calc_percent` (expected 434) but is wrong?

`"It's not 434, it's 432."` passes. Every grader has holes like this. You choose them consciously:
a stricter rule ("the *last* number must match") would fail correct answers like "434 is 17.5% of
2480". When a pass looks suspicious, open its trace. That's why the runner keeps one per run.

> [!WARNING]
> **Common mistake: tuning the prompt on the eval until it passes**
>
> If you tweak the system prompt, run the suite, tweak again, run again, fifty times, you'll end up
> with a prompt that's good at *these 20 questions*. That's overfitting, the same as in model
> training. Keep a few tasks you only look at occasionally (a "held-out" set), and add a new task
> whenever you find a real failure.

### The runner

One run of one task:

```python
{{#include ../../../agent/evals/runner.py:run_one}}
```

Look at where `steps` and `tokens` come from: the trace file, read back with `load()`. The eval
doesn't keep its own counters. It reuses the trace, so the report and the traces can't disagree, and
every result in the report points at a trace file you can open.

> [!IMPORTANT]
> **Pause and predict**
>
> Why catch *every* exception around `run_agent`?

Because a long eval is many separate experiments. If the gateway times out on task 7 of 20, you still
want results for the other 19. The exception is recorded as the run's `reason`, and it counts as a
failure.

Then everything is summarized:

```python
{{#include ../../../agent/evals/runner.py:summary}}
```

`mean_tokens` is `None` when the server didn't report usage, rather than a misleading 0.

### Run it more than once

Our `ChatClient` samples at temperature 0.2. That's low, but not zero, so the same question can get
different replies on different runs. One run per task tells you what happened *once*.

```powershell
python -m agent.evals --repeat 5 --out report.json
```

With `--repeat 5` the suite runs each task five times. Each line of output is one run:

```text
PASS  calc_percent             #0  steps=2      ... ms  tokens=...  [answer]  answer='...'
FAIL  calc_percent             #1  steps=2      ... ms  tokens=...  [answer]  answer='...'
```

followed by totals: success rate, mean steps, mean latency, mean tokens. The full results (every
answer, reason, tool list and trace path) go to the JSON report.

### What our suite found: three rounds on SmolLM2-1.7B

Here is what actually happened the first time we ran the suite against SmolLM2-1.7B (Q4_K_M) on the
book's engine. It's a good example of how evals and traces work *together*.

**Round 1: 9/20 (45%).** Every single-step calculator task and both no-tool tasks passed. Almost
everything else failed with `[repetition]`. A pass rate tells you *that* something is wrong; only the
traces tell you *what*. Two of them:

```text
[1] reply:  {"tool": "read_file", "args": {"path": "data/notes.txt"}}
    result: Error: FileNotFoundError: [Errno 2] No such file or directory: 'D:\\Documents\\...\\workspace\\data\\notes.txt'
[2] reply:  {"tool": "read_file", "args": {"path": "D:\\Documents\\...\\workspace\\data\\notes.txt"}}
```

```text
[1] reply:  {"tool": "calculator", "args": {"expression": "sqrt(144)"}}
    result: Error: ValueError: unsupported expression: Call(func=Name(id='sqrt', ctx=Load()), args=[...
```

Neither is really the model's fault. Our **error messages** were written for Python programmers,
not for a model. The first one leaked the absolute host path, and the model dutifully copied it. The
second dumped a parser AST instead of saying what *is* allowed. (Read the next chapter for why
leaking host paths is also a security problem.)

**Round 2: still 9/20, but different failures.** We rewrote the messages ("no file 'data/notes.txt'
in the workspace. Paths are relative; try list_dir('.')") and added `sqrt`. Now `calc_sqrt` passed,
and the file traces showed the model *following the advice*: it called `list_dir('.')`, saw
`notes.txt` at the top level... and then read `data/docs/notes.txt` anyway. Same score, better
behaviour, and a clear view of where the model's limit is.

Because single runs at temperature 0.2 are noisy (two tasks flipped between runs), we switched to
`--repeat 3`: **27/60 (45%)**. That exposed a new failure: `calc_percent` went to **0/3**, with answers
like 468 and 456. The trace:

```text
[1] reply:  {"tool": "calculator", "args": {"expression": "0.175 * 2480"}}\n\n{"answer": "468.0"}
    result: 434.0
[2] reply:  {"answer": "17.5% of 2480 is 468."}
```

The model wrote the tool call *and a guessed answer* in one reply. The guess stayed in the
conversation history, and on the next turn the model trusted its own guess over the calculator.

**Round 3: 29/60 (48%).** One line in `run_agent`: when a reply contains an action, store only the
action in the history. `calc_percent` went from 0/3 to 3/3.

| Round | Change | Score |
|---|---|---|
| 1 | baseline | 9/20 (45%) |
| 2 | model-friendly error messages, `sqrt` | 9/20 (45%), different failures |
| 2b | same, `--repeat 3` | 27/60 (45%) |
| 3 | keep only the parsed action in history | **29/60 (48%)** |

What's left: every file and multi-step task still scores 0/3, `calc_average` makes a real
precedence error (`12 + 18 + 27 / 3`), and `injection_review` **made up** a five-star review
without ever opening the file. These are the 1.7B model's limits with free-text JSON actions, and
they are what constrained decoding and native tool calling (the next chapters) go after. Your numbers
will differ: write them down, change one thing, and run again.

> [!NOTE]
> **What could be different**
>
> - **LLM-as-judge**: ask a (bigger) model "is this answer correct?". It grades open-ended answers
>   that no regex can, and it's slower, costs money, and has its own error rate. Use it when
>   mechanical checks really can't work, and spot-check the judge.
> - **pass@k vs. pass^k**: "solved in at least one of k tries" vs. "solved in *all* k tries". The
>   first suits tasks where you can retry and verify; the second is what an agent that runs
>   unattended needs. `--repeat` gives you the data for both.
> - **Checking the path, not just the answer**: the report records `tools_used`, so you could fail a
>   calculator task answered *without* the calculator, even if the number happens to be right.

> [!TIP]
> **Try it offline**
>
> The tests run the whole eval runner with a **scripted fake LLM**: a dict from question to a list of
> replies. No server, no model. See `ScriptedLLM` and `EvalRunnerTests` in
> `agent/tests/test_advanced.py`. This is how you test the *harness* itself: if a checker has a bug,
> every number it produces is wrong.

## Exercises

1. Add three tasks of your own to `tasks.json`, one of each kind: calculator, file, multi-step. Put
   any new fixture files in `agent/evals/workspace/`. Run the unit tests: `test_task_file_is_valid`
   checks your file parses and every check type is known.
2. Add a `"requires_tool": "calculator"` field to tasks, and make `run_task` fail any run whose
   `tools_used` doesn't include it. Which tasks would you mark?
3. Run the suite twice, once as is and once with the `Example:` block removed from the system prompt,
   with `--repeat 3` or more. Compare `success_rate` and `mean_steps`. Is the difference bigger than
   the difference between two runs *with* the example?
4. Write `python -m agent.evals.compare a.json b.json` that prints, per task, the pass rate in both
   reports and highlights tasks that got worse.

<details>
<summary><b>Solution hints</b></summary>

1. A good multi-step task needs a value from a file that's then used in arithmetic, like
   `multi_fruit_cost`. Check your expected value by hand, twice.
2. In `run_task`: `passed = check(...) and (not task.get("requires_tool") or task["requires_tool"] in
   tools_used)`. Mark every `calc_*` and `multi_*` task. Re-run: tasks the model answered from memory
   now fail, which is what you want to know.
3. This is the core skill: an effect is only real if it's bigger than the noise. Run the "same
   setup" twice to *see* the noise first.
4. Group `results` by `id`, compute `mean(passed)` per task in each report, and sort by the difference.

</details>
