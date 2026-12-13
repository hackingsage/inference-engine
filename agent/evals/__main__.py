"""python -m agent.evals [--url URL] [--model NAME] [--repeat N] [--native-tools | --constrained] [--out report.json]"""

import argparse
import json
import sys
from pathlib import Path

from ..llm import ChatClient
from ..tools import default_tools
from .runner import TASKS, WORKSPACE, load_tasks, run_evals


def main() -> int:
    p = argparse.ArgumentParser(prog="agent.evals", description="Run the agent eval suite against an LLM server")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--repeat", type=int, default=1, help="runs per task (sampling makes single runs noisy)")
    p.add_argument("--tasks", default=str(TASKS))
    p.add_argument("--only", help="comma-separated task ids to run")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--constrained", action="store_true",
                   help="JSON-constrained decoding for the text-JSON agent (response_format json_object)")
    p.add_argument("--native-tools", action="store_true",
                   help="use the server's OpenAI tool calling instead of JSON actions in the text")
    p.add_argument("--out", default="eval-report.json")
    p.add_argument("--trace-dir", default="eval-traces", help="one trace file per run lands here")
    a = p.parse_args()

    tasks = load_tasks(a.tasks)
    if a.only:
        tasks = [t for t in tasks if t["id"] in a.only.split(",")]
    report = run_evals(tasks, ChatClient(a.url, model=a.model, json_mode=a.constrained), default_tools(WORKSPACE), Path(a.trace_dir),
                       a.repeat, a.max_steps, native=a.native_tools)
    s = report["summary"]
    tokens = "n/a" if s["mean_tokens"] is None else f"{s['mean_tokens']:.0f}"
    print(f"\n{s['passed']}/{s['runs']} passed ({s['success_rate']:.0%})  mean steps {s['mean_steps']:.2f}  "
          f"mean latency {s['mean_latency_ms']:.0f} ms  mean tokens {tokens}")
    Path(a.out).write_text(json.dumps({"url": a.url, "model": a.model, "native_tools": a.native_tools, "constrained": a.constrained, **report}, indent=2), encoding="utf-8")
    print(f"report: {a.out}   traces: {a.trace_dir}/")
    return 0 if s["passed"] == s["runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
