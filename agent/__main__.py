"""python -m agent "What is 17.5% of 2480?"  [--workspace DIR] [--url URL] [--trace FILE] [--mcp "command args"] [--native-tools | --constrained]"""

import argparse
import sys
from contextlib import ExitStack

from .llm import ChatClient
from .loop import run_agent
from .mcp import MCPClient
from .tools import default_tools


def main() -> int:
    p = argparse.ArgumentParser(prog="agent", description="Tool-using agent on the local inference engine")
    p.add_argument("question")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--workspace", default=".", help="directory the file tools may read (default: cwd)")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--trace", metavar="FILE", help="append every step as JSON lines (view: python -m agent.trace FILE)")
    p.add_argument("--mcp", action="append", default=[], metavar="COMMAND",
                   help='start an MCP server over stdio and use its tools, e.g. --mcp "python agent/examples/mcp_echo_server.py"')
    p.add_argument("--constrained", action="store_true",
                   help="ask the server for JSON-constrained output (response_format json_object)")
    p.add_argument("--native-tools", action="store_true",
                   help="use the server's OpenAI tool calling (tools / tool_calls) instead of JSON actions in the text")
    a = p.parse_args()

    with ExitStack() as stack:  # closes every MCP server on the way out, even after an error
        tools = {}
        for command in a.mcp:
            tools.update(stack.enter_context(MCPClient(command)).agent_tools())
        tools.update(default_tools(a.workspace))  # built-ins last: a server cannot replace "read_file"
        answer = run_agent(a.question, ChatClient(a.url, json_mode=a.constrained), tools, a.max_steps,
                           log=lambda s: print(s, file=sys.stderr), trace=a.trace, native=a.native_tools)
    print(answer if answer is not None else "(no answer)")
    return 0 if answer is not None else 1


if __name__ == "__main__":
    sys.exit(main())
