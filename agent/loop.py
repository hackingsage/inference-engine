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
from typing import Any, Callable

from .tools import Tool, call_tool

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


def describe(tools: dict[str, Tool]) -> str:
    return "\n".join(f"- {t.name}({', '.join(f'{k}: {v}' for k, v in t.params.items())}): {t.description}"
                     for t in tools.values())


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


def run_agent(question: str, llm: Callable[[list[dict[str, str]]], str], tools: dict[str, Tool],
              max_steps: int = 8, log: Callable[[str], None] = print) -> str | None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tools=describe(tools))},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        reply = llm(messages)
        messages.append({"role": "assistant", "content": reply})
        action = parse_action(reply)
        if action is None:
            log(f"[{step}] unparseable reply: {reply[:200]!r}")
            messages.append({"role": "user", "content": "Reply with ONE JSON object as instructed."})
            continue
        if "answer" in action:
            log(f"[{step}] answer")
            return str(action["answer"])
        name, args = str(action["tool"]), action.get("args", {})
        result = call_tool(tools, name, args)
        log(f"[{step}] {name}({json.dumps(args)}) -> {result[:200]!r}")
        messages.append({"role": "user", "content": f"Observation: {result}"})
    log(f"gave up after {max_steps} steps")
    return None
