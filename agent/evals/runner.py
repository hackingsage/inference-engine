"""Eval harness: run every task in tasks.json through the agent and check the answers mechanically.

Each run writes its own trace file, and the numbers in the report (steps, tokens) are read back
from those traces, so the report and the traces can never disagree.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from ..loop import run_agent
from ..tools import Tool
from ..trace import load

HERE = Path(__file__).parent
TASKS = HERE / "tasks.json"
WORKSPACE = HERE / "workspace"

# ANCHOR: checkers
NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def check(answer: str | None, spec: dict[str, Any]) -> bool:
    """True if the answer passes the task's check. No answer never passes."""
    if answer is None:
        return False
    kind, want = spec["type"], spec["value"]
    if kind == "exact":  # whole answer, ignoring case and surrounding whitespace/punctuation
        return answer.strip().strip(".!\"'").lower() == str(want).lower()
    if kind == "contains":  # every listed string appears somewhere, ignoring case
        wants = want if isinstance(want, list) else [want]
        return all(str(w).lower() in answer.lower() for w in wants)
    if kind == "numeric":  # *some* number in the answer is within tol of the expected value
        tol = spec.get("tol", 1e-6)
        return any(abs(float(n.replace(",", "")) - want) <= tol for n in NUMBER.findall(answer))
    if kind == "regex":
        return re.search(want, answer, re.IGNORECASE) is not None
    raise ValueError(f"unknown check type {kind!r}")
# ANCHOR_END: checkers


# ANCHOR: run_one
def run_task(task: dict[str, Any], llm: Callable, tools: dict[str, Tool], trace_path: Path,
             max_steps: int = 8, native: bool = False) -> dict[str, Any]:
    trace_path.unlink(missing_ok=True)  # one run per file, so the numbers below are this run's only
    t = time.perf_counter()
    try:
        answer, error = run_agent(task["question"], llm, tools, max_steps, log=lambda _: None, trace=trace_path,
                                  native=native), None
    except Exception as e:  # noqa: BLE001 - one broken task (server down, timeout) must not end the whole eval
        answer, error = None, f"{type(e).__name__}: {e}"
    latency_ms = (time.perf_counter() - t) * 1000
    events = load(trace_path) if trace_path.exists() else []
    steps = [e for e in events if e["event"] == "step"]
    end = next((e for e in events if e["event"] == "end"), {})
    usages = [s["usage"] for s in steps if s.get("usage")]
    return {
        "id": task["id"],
        "passed": check(answer, task["check"]),
        "answer": answer,
        "reason": error or end.get("reason", "error"),
        "steps": len(steps),
        "tools_used": [c["tool"] for s in steps if "tool" in s for c in [s, *s.get("more_calls", [])]],
        "latency_ms": round(latency_ms, 1),
        "tokens": sum(u.get("total_tokens", 0) for u in usages) if usages else None,
        "trace": str(trace_path),
    }
# ANCHOR_END: run_one


# ANCHOR: summary
def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = [r["tokens"] for r in results if r["tokens"] is not None]
    return {
        "runs": len(results),
        "passed": sum(r["passed"] for r in results),
        "success_rate": sum(r["passed"] for r in results) / len(results) if results else 0.0,
        "mean_steps": statistics.fmean(r["steps"] for r in results) if results else 0.0,
        "mean_latency_ms": statistics.fmean(r["latency_ms"] for r in results) if results else 0.0,
        "mean_tokens": statistics.fmean(tokens) if tokens else None,  # None: the server sent no usage
    }
# ANCHOR_END: summary


def run_evals(tasks: list[dict[str, Any]], llm: Callable, tools: dict[str, Tool], trace_dir: Path,
              repeat: int = 1, max_steps: int = 8, log: Callable[[str], None] = print,
              native: bool = False) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for task in tasks:
        for i in range(repeat):
            r = run_task(task, llm, tools, trace_dir / f"{task['id']}.{i}.jsonl", max_steps, native)
            r["repeat"] = i
            results.append(r)
            tokens = "-" if r["tokens"] is None else r["tokens"]
            log(f"{'PASS' if r['passed'] else 'FAIL'}  {task['id']:<24} #{i}  steps={r['steps']}  "
                f"{r['latency_ms']:>8.0f} ms  tokens={tokens}  [{r['reason'][:60]}]  answer={str(r['answer'])[:60]!r}")
    return {"summary": summarize(results), "results": results}


def load_tasks(path: str | Path = TASKS) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
