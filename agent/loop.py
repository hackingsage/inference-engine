"""The agent loop (a "ReAct"-style loop: Yao et al., 2022, https://arxiv.org/abs/2210.03629).

    messages = [system prompt with tool docs, user question]
    repeat:
        reply = LLM(messages)
        if reply is {"answer": ...}:  done
        if reply is {"tool": ..., "args": ...}:  run it, append "Observation: <result>"

That's the whole idea behind "agents". Everything else (memory, planning, multi-agent, eval) is
engineering around this loop. We use plain JSON in the text instead of a native tool-calling API,
so it works with any chat model, including the small ones our engine runs.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .tools import Tool, call_tool
from .trace import Trace

MAX_REPEATS = 3  # the same tool call with the same args this many times = the model is stuck

# ANCHOR: prompt
SYSTEM_PROMPT = """You are a careful assistant that can use tools.

Tools:
{tools}

Reply with exactly ONE JSON object and nothing else.
To use a tool:   {{"tool": "<name>", "args": {{...}}}}
To answer:       {{"answer": "<final answer>"}}
Use a tool whenever it helps (always use calculator for arithmetic). After each tool call you get an
"Observation:" message with the result. Only use the tool names listed above.

Example:
User: What is 12% of 50?
You: {{"tool": "calculator", "args": {{"expression": "0.12 * 50"}}}}
User: Observation: 6.0
You: {{"answer": "12% of 50 is 6."}}"""
# ANCHOR_END: prompt


# ANCHOR: describe
def describe(tools: dict[str, Tool]) -> str:
    return "\n".join(f"- {t.name}({', '.join(f'{k}: {v}' for k, v in t.params.items())}): {t.description}"
                     for t in tools.values())
# ANCHOR_END: describe


# ANCHOR: parse
def parse_action(text: str) -> dict[str, Any] | None:
    """Find the first JSON object in the reply. Small models often wrap it in prose or ```json fences."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and ("answer" in obj or "tool" in obj):
                return obj
    return None
# ANCHOR_END: parse


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


# ANCHOR: run_agent
def run_agent(question: str, llm: Callable[[list[dict[str, str]]], str], tools: dict[str, Tool],
              max_steps: int = 8, log: Callable[[str], None] = print,
              trace: str | Path | None = None) -> str | None:
    tr = Trace(trace)
    tr.write("start", question=question, tools=list(tools), max_steps=max_steps)
    started = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tools=describe(tools))},
        {"role": "user", "content": question},
    ]
    seen: Counter[str] = Counter()  # how often each exact (tool, args) pair was requested

    def finish(answer: str | None, reason: str, steps: int) -> str | None:
        tr.write("end", answer=answer, reason=reason, steps=steps, total_ms=_ms(started))
        return answer

    for step in range(1, max_steps + 1):
        t = time.perf_counter()
        reply = llm(messages)
        # ChatClient remembers the server's token counts; fake LLMs in tests may not have the attribute.
        rec: dict[str, Any] = {"step": step, "messages": len(messages), "reply": reply,
                               "llm_ms": _ms(t), "usage": getattr(llm, "last_usage", None)}
        action = rec["action"] = parse_action(reply)
        if action is None:
            log(f"[{step}] unparseable reply: {reply[:200]!r}")
            tr.write("step", **rec)
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "Reply with ONE JSON object as instructed."})
            continue
        # Keep only the action in the history, not text around it. Small models often append a
        # guessed answer or a fake "Observation:" after the JSON, then trust that guess over the real
        # tool result on the next turn (seen in our evals: "468" after the calculator said 434.0).
        messages.append({"role": "assistant", "content": json.dumps(action)})
        if "answer" in action:
            log(f"[{step}] answer")
            tr.write("step", **rec)
            return finish(str(action["answer"]), "answer", step)
        name, args = str(action["tool"]), action.get("args", {})
        # ANCHOR: repetition
        key = json.dumps([name, args], sort_keys=True)
        seen[key] += 1
        if seen[key] >= MAX_REPEATS:
            note = f"stopped: the model asked for {name}({json.dumps(args)}) {MAX_REPEATS} times; it is stuck"
            log(f"[{step}] {note}")
            tr.write("step", **rec, note=note)
            return finish(None, "repetition", step)
        # ANCHOR_END: repetition
        t = time.perf_counter()
        result = call_tool(tools, name, args)
        tr.write("step", **rec, tool=name, args=args, result=result, tool_ms=_ms(t))
        log(f"[{step}] {name}({json.dumps(args)}) -> {result[:200]!r}")
        messages.append({"role": "user", "content": f"Observation: {result}"})
    log(f"gave up after {max_steps} steps")
    return finish(None, "max_steps", max_steps)
# ANCHOR_END: run_agent
