"""python -m agent "What is 17.5% of 2480?"  [--workspace DIR] [--url http://127.0.0.1:8080/v1]"""

import argparse
import sys

from .llm import ChatClient
from .loop import run_agent
from .tools import default_tools


def main() -> int:
    p = argparse.ArgumentParser(prog="agent", description="Tool-using agent on the local inference engine")
    p.add_argument("question")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--workspace", default=".", help="directory the file tools may read (default: cwd)")
    p.add_argument("--max-steps", type=int, default=8)
    a = p.parse_args()

    answer = run_agent(a.question, ChatClient(a.url), default_tools(a.workspace), a.max_steps,
                       log=lambda s: print(s, file=sys.stderr))
    print(answer if answer is not None else "(no answer)")
    return 0 if answer is not None else 1


if __name__ == "__main__":
    sys.exit(main())
