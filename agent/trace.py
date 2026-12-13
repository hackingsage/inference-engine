"""Agent traces: one JSON object per line, appended as the agent runs.

    python -m agent.trace run.jsonl      # pretty-print a trace as a step-by-step timeline

Events (every line also has "event" and "t", a Unix timestamp):
    start  question, tools, max_steps, native
    step   step, messages, reply, llm_ms, usage, action, tool, args, result, tool_ms
           (native mode: action is {"tool_calls": [...]}; calls after the first are in more_calls)
    end    answer, reason ("answer" | "max_steps" | "repetition"), steps, total_ms
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SHOW = 300  # shortcut: replies/results are cut to this many characters on screen; add a --full flag if you need more


# ANCHOR: writer
class Trace:
    """Appends events to a JSON-lines file. With path=None every call is a no-op."""

    def __init__(self, path: str | Path | None):
        self.path = path

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        line = json.dumps({"event": event, "t": round(time.time(), 3), **fields}, ensure_ascii=False, default=str)
        # Open, append, close on every event: a crash mid-run still leaves every finished step on disk.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
# ANCHOR_END: writer


def load(path: str | Path) -> list[dict[str, Any]]:
    """Read a trace file. A half-written last line (the process died mid-write) is skipped."""
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _cut(text: Any) -> str:
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    s = s.replace("\n", "\\n")
    return s if len(s) <= SHOW else s[:SHOW] + f"... (+{len(s) - SHOW} chars)"


def format_trace(events: list[dict[str, Any]]) -> str:
    out = []
    for e in events:
        kind = e.get("event")
        if kind == "start":
            out.append(f"=== run: {e.get('question')!r}")
            out.append(f"    tools: {', '.join(e.get('tools', []))}   max_steps: {e.get('max_steps')}")
        elif kind == "step":
            u = e.get("usage") or {}
            tokens = f", {u.get('prompt_tokens')}+{u.get('completion_tokens')} tokens" if u else ""
            out.append(f"[{e.get('step')}] llm {e.get('llm_ms', 0):.0f} ms, {e.get('messages')} messages in{tokens}")
            out.append(f"    reply:  {_cut(e.get('reply', ''))}")
            if e.get("action") is None:
                out.append("    action: (unparseable, asked the model to retry)")
            elif "tool" in e:
                out.append(f"    tool:   {e['tool']}({_cut(e.get('args'))})  {e.get('tool_ms', 0):.1f} ms")
                out.append(f"    result: {_cut(e.get('result', ''))}")
                for c in e.get("more_calls", []):
                    out.append(f"    tool:   {c['tool']}({_cut(c.get('args'))})  {c.get('tool_ms', 0):.1f} ms")
                    out.append(f"    result: {_cut(c.get('result', ''))}")
            if e.get("note"):
                out.append(f"    note:   {e['note']}")
        elif kind == "end":
            out.append(f"=== end: {e.get('reason')} after {e.get('steps')} steps, {e.get('total_ms', 0):.0f} ms")
            out.append(f"    answer: {_cut(e.get('answer'))}")
            out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m agent.trace TRACE.jsonl", file=sys.stderr)
        return 2
    print(format_trace(load(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
