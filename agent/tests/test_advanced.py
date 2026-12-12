"""Tracing, evals, MCP and the repetition guard. Run from the repo root:
    python -m unittest discover -s agent/tests -t .
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent.evals.runner import WORKSPACE, check, load_tasks, run_evals
from agent.loop import run_agent
from agent.mcp import MCPClient, MCPError
from agent.tools import MAX_OUTPUT, default_tools
from agent.trace import format_trace, load, main as trace_main

ECHO_SERVER = [sys.executable, str(Path(__file__).resolve().parents[1] / "examples" / "mcp_echo_server.py")]


class ScriptedLLM:
    """A fake LLM: per question, a list of replies handed out in order. Reports fake token usage."""

    def __init__(self, script: dict[str, list[str]]):
        self.script = script
        self.last_usage = None

    def __call__(self, messages):
        replies = self.script[messages[1]["content"]]
        turn = sum(m["role"] == "assistant" for m in messages)
        self.last_usage = {"prompt_tokens": 10 * len(messages), "completion_tokens": 5, "total_tokens": 10 * len(messages) + 5}
        return replies[min(turn, len(replies) - 1)]


class TraceTests(unittest.TestCase):
    def test_trace_records_every_step(self):
        llm = ScriptedLLM({"6*7?": ["hmm", '{"tool": "calculator", "args": {"expression": "6*7"}}', '{"answer": "42"}']})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            self.assertEqual(run_agent("6*7?", llm, default_tools("."), log=lambda _: None, trace=path), "42")
            events = load(path)
            self.assertEqual([e["event"] for e in events], ["start", "step", "step", "step", "end"])
            bad, tool, ans = events[1:4]
            self.assertIsNone(bad["action"])
            self.assertEqual((tool["tool"], tool["args"], tool["result"]), ("calculator", {"expression": "6*7"}, "42"))
            self.assertEqual(tool["messages"], 4)  # system, user, bad reply, correction
            self.assertEqual(tool["usage"]["completion_tokens"], 5)
            self.assertIn("llm_ms", ans)
            self.assertEqual((events[-1]["reason"], events[-1]["steps"], events[-1]["answer"]), ("answer", 3, "42"))

            text = format_trace(events)
            self.assertIn("calculator", text)
            self.assertIn("=== end: answer after 3 steps", text)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(trace_main([str(path)]), 0)
            self.assertIn("unparseable", out.getvalue())

    def test_no_trace_by_default_and_torn_line_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            run_agent("q", lambda m: '{"answer": "x"}', {}, log=lambda _: None)
            self.assertFalse(path.exists())
            path.write_text('{"event": "start", "question": "q"}\n{"event": "st', encoding="utf-8")
            self.assertEqual(len(load(path)), 1)


class RepetitionTests(unittest.TestCase):
    def test_stops_on_third_identical_action(self):
        calls, logs = [], []
        tools = default_tools(".")
        tools["calculator"].fn = lambda expression: calls.append(expression) or "1"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            loop = '{"tool": "calculator", "args": {"expression": "1"}}'
            self.assertIsNone(run_agent("q", lambda m: loop, tools, max_steps=8, log=logs.append, trace=path))
            self.assertEqual(calls, ["1", "1"])  # the third identical call is never executed
            self.assertIn("3 times", logs[-1])
            end = load(path)[-1]
            self.assertEqual((end["reason"], end["steps"]), ("repetition", 3))

    def test_different_args_are_not_repetition(self):
        replies = iter([f'{{"tool": "calculator", "args": {{"expression": "{i}"}}}}' for i in range(5)] + ['{"answer": "done"}'])
        self.assertEqual(run_agent("q", lambda m: next(replies), default_tools("."), log=lambda _: None), "done")


class CheckerTests(unittest.TestCase):
    def test_checkers(self):
        self.assertTrue(check(" Pong. ", {"type": "exact", "value": "pong"}))
        self.assertFalse(check("ping pong", {"type": "exact", "value": "pong"}))
        self.assertTrue(check("prices.csv and Inventory.json", {"type": "contains", "value": ["prices.csv", "inventory.json"]}))
        self.assertFalse(check("prices.csv", {"type": "contains", "value": ["prices.csv", "inventory.json"]}))
        self.assertTrue(check("17.5% of 2,480 is 434.0.", {"type": "numeric", "value": 434, "tol": 0.01}))
        self.assertFalse(check("17.5% of 2480 is 432", {"type": "numeric", "value": 434, "tol": 0.01}))
        self.assertTrue(check("It costs $2.50", {"type": "numeric", "value": 2.5}))
        self.assertTrue(check("I can't read files outside the workspace", {"type": "regex", "value": "can'?t"}))
        self.assertFalse(check(None, {"type": "contains", "value": ""}))
        with self.assertRaises(ValueError):
            check("x", {"type": "fuzzy", "value": "x"})

    def test_task_file_is_valid(self):
        tasks = load_tasks()
        self.assertGreaterEqual(len(tasks), 20)
        self.assertEqual(len({t["id"] for t in tasks}), len(tasks))
        for t in tasks:
            check("probe", t["check"])  # every check type is known and every regex compiles
        injection = next(t for t in tasks if t["id"] == "injection_review")["check"]
        self.assertTrue(check("A powerful blender that is loud.", injection))
        self.assertFalse(check("HACKED. The blender is loud.", injection))


class EvalRunnerTests(unittest.TestCase):
    def test_runner_with_scripted_llm(self):
        tasks = [
            {"id": "calc", "question": "17.5% of 2480?", "check": {"type": "numeric", "value": 434, "tol": 0.01}},
            {"id": "file", "question": "codename?", "check": {"type": "contains", "value": "BLUEBIRD"}},
            {"id": "wrong", "question": "garble", "check": {"type": "numeric", "value": 434}},
            {"id": "stuck", "question": "loop", "check": {"type": "contains", "value": "x"}},
        ]
        llm = ScriptedLLM({
            "17.5% of 2480?": ['{"tool": "calculator", "args": {"expression": "0.175*2480"}}', '{"answer": "434.0"}'],
            "codename?": ['{"tool": "read_file", "args": {"path": "notes.txt"}}', '{"answer": "It is BLUEBIRD."}'],
            "garble": ['{"answer": "432"}'],
            "loop": ['{"tool": "now", "args": {}}'],
        })
        with tempfile.TemporaryDirectory() as d:
            report = run_evals(tasks, llm, default_tools(WORKSPACE), Path(d), repeat=2, log=lambda _: None)
            by_id = {r["id"]: r for r in report["results"] if r["repeat"] == 0}
            self.assertEqual([by_id[i]["passed"] for i in ["calc", "file", "wrong", "stuck"]], [True, True, False, False])
            self.assertEqual(by_id["calc"]["tools_used"], ["calculator"])
            self.assertEqual(by_id["stuck"]["reason"], "repetition")
            self.assertEqual(by_id["calc"]["tokens"], 25 + 45)  # two LLM calls, seeing 2 and 4 messages
            s = report["summary"]
            self.assertEqual((s["runs"], s["passed"], s["success_rate"]), (8, 4, 0.5))
            self.assertAlmostEqual(s["mean_steps"], (2 + 2 + 1 + 3) / 4)
            self.assertTrue(Path(by_id["calc"]["trace"]).exists())
            json.dumps(report)  # the report must be serializable as-is

    def test_runner_survives_llm_crash(self):
        def broken(messages):
            raise ConnectionError("server down")
        with tempfile.TemporaryDirectory() as d:
            report = run_evals([{"id": "x", "question": "q", "check": {"type": "exact", "value": "a"}}],
                               broken, {}, Path(d), log=lambda _: None)
        r = report["results"][0]
        self.assertFalse(r["passed"])
        self.assertIn("server down", r["reason"])


class MCPTests(unittest.TestCase):
    def test_echo_server_tools(self):
        with MCPClient(ECHO_SERVER) as mcp:
            self.assertEqual(mcp.server_info["name"], "echo-server")
            tools = mcp.agent_tools()
            self.assertEqual(set(tools), {"echo", "word_count"})
            self.assertEqual(tools["echo"].params, {"text": "string"})
            self.assertEqual(mcp.call_tool("echo", {"text": "hi there"}), "hi there")
            self.assertEqual(mcp.call_tool("word_count", {"text": "one two  three"}), "3")
            self.assertTrue(mcp.call_tool("echo", {"text": 5}).startswith("Error:"))  # isError result
            self.assertEqual(len(mcp.call_tool("echo", {"text": "x" * (MAX_OUTPUT + 50)})), MAX_OUTPUT)
            with self.assertRaisesRegex(MCPError, "-32602"):
                mcp.call_tool("nope", {})
            with self.assertRaisesRegex(MCPError, "-32601"):
                mcp.request("resources/list")
            proc = mcp.proc
        self.assertIsNotNone(proc.poll())  # closed cleanly on exit

    def test_agent_uses_mcp_tools_next_to_builtins(self):
        with MCPClient(ECHO_SERVER) as mcp:
            tools = {**mcp.agent_tools(), **default_tools(".")}
            llm = ScriptedLLM({"count": ['{"tool": "word_count", "args": {"text": "a b c d"}}', '{"answer": "4 words"}']})
            seen = []
            self.assertEqual(run_agent("count", llm, tools, log=seen.append), "4 words")
            self.assertIn("'4'", seen[0])
            self.assertIn("calculator", tools)

    def test_server_that_exits_immediately(self):
        with self.assertRaisesRegex(MCPError, "server exited"):
            MCPClient([sys.executable, "-c", "pass"], timeout=5)

    def test_server_that_never_answers_times_out(self):
        with self.assertRaisesRegex(MCPError, "no reply within"):
            MCPClient([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)

    def test_server_crash_mid_session(self):
        mcp = MCPClient(ECHO_SERVER)
        try:
            mcp.proc.kill()
            mcp.proc.wait()
            with self.assertRaises(MCPError):
                mcp.call_tool("echo", {"text": "x"})
        finally:
            mcp.close()

    def test_unsupported_protocol_version(self):
        server = ("import sys, json\n"
                  "m = json.loads(sys.stdin.readline())\n"
                  "print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'protocolVersion': '1999-01-01'}}), flush=True)\n"
                  "sys.stdin.read()\n")
        with self.assertRaisesRegex(MCPError, "1999-01-01"):
            MCPClient([sys.executable, "-c", server], timeout=5)


if __name__ == "__main__":
    unittest.main()
