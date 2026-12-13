"""Run from the repo root:  python -m unittest discover -s agent/tests -t ."""

import os
import tempfile
import unittest
from pathlib import Path

from agent.loop import parse_action, run_agent
from agent.tools import calculator, call_tool, default_tools


class ToolTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator("(3 + 4) * 2"), "14")
        self.assertEqual(calculator("-2 ** 2"), "-4")

    def test_calculator_functions_and_helpful_errors(self):
        self.assertEqual(calculator("sqrt(144)"), "12.0")
        self.assertEqual(calculator("max(3, round(2.6), abs(-7))"), "7")
        with self.assertRaises(ValueError) as e:
            calculator("factorial(5)")
        self.assertIn("sqrt()", str(e.exception))  # tells the model what IS allowed

    def test_file_errors_never_leak_host_paths(self):
        with tempfile.TemporaryDirectory() as d:
            tools = default_tools(d)
            for name in ("read_file", "list_dir"):
                msg = call_tool(tools, name, {"path": "missing/thing.txt"})
                self.assertIn("missing/thing.txt", msg)
                self.assertNotIn(str(Path(d).resolve()), msg)

    def test_calculator_refuses_code(self):
        for expr in ["__import__('os').system('echo hi')", "open('x')", "9 ** 9 ** 9", "[1]*10"]:
            with self.assertRaises((ValueError, SyntaxError)):
                calculator(expr)

    def test_workspace_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "notes.txt").write_text("hello")
            tools = default_tools(d)
            self.assertEqual(call_tool(tools, "read_file", {"path": "notes.txt"}), "hello")
            bad_paths = ["../secret", str(Path(d).parent / "x"), "/etc/passwd"]
            if os.name == "nt":  # on Linux/macOS "C:/..." is a legal *relative* name, not an escape
                bad_paths.append("C:/Windows/win.ini")
            for bad in bad_paths:
                self.assertIn("outside the workspace", call_tool(tools, "read_file", {"path": bad}))

    def test_tool_errors_become_text(self):
        tools = default_tools(".")
        self.assertIn("unknown tool", call_tool(tools, "rm_rf", {}))
        self.assertIn("bad arguments", call_tool(tools, "calculator", {"expr": "1"}))


class LoopTests(unittest.TestCase):
    def test_parse_action_finds_json_in_prose(self):
        self.assertEqual(parse_action('Sure!\n```json\n{"answer": "4"}\n```'), {"answer": "4"})
        self.assertEqual(parse_action('{"x": 1} then {"tool": "now", "args": {}}'), {"tool": "now", "args": {}})
        self.assertIsNone(parse_action("no json here {"))

    def test_loop_uses_tool_then_answers(self):
        replies = iter([
            "garbage first",
            '{"tool": "calculator", "args": {"expression": "6*7"}}',
            '{"answer": "42"}',
        ])
        seen = []

        def fake_llm(messages):
            seen.append(messages[-1]["content"])
            return next(replies)

        answer = run_agent("6 times 7?", fake_llm, default_tools("."), log=lambda _: None)
        self.assertEqual(answer, "42")
        self.assertIn("ONE JSON object", seen[1])  # the loop corrected the unparseable reply
        self.assertEqual(seen[2], "Observation: 42")

    def test_history_keeps_only_the_action(self):
        replies = iter(['{"tool": "calculator", "args": {"expression": "6*7"}} {"answer": "41"}', '{"answer": "42"}'])
        histories = []

        def fake_llm(messages):
            histories.append([m["content"] for m in messages])
            return next(replies)

        self.assertEqual(run_agent("6*7?", fake_llm, default_tools("."), log=lambda _: None), "42")
        # The guessed "41" after the tool call must not reach the model's next prompt.
        self.assertNotIn("41", " ".join(histories[1]))

    def test_loop_gives_up(self):
        self.assertIsNone(run_agent("?", lambda m: "nope", default_tools("."), max_steps=3, log=lambda _: None))


if __name__ == "__main__":
    unittest.main()


class ClientTests(unittest.TestCase):
    def test_json_mode_sends_response_format(self):
        import json as _json
        from unittest import mock
        from agent.llm import ChatClient

        sent = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"choices": [{"message": {"content": "{}"}}]}'

        def fake_urlopen(req, timeout):
            sent.append(_json.loads(req.data))
            return Resp()

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            ChatClient(json_mode=True)([{"role": "user", "content": "hi"}])
            ChatClient(json_mode=True)([{"role": "user", "content": "hi"}], tools=[])
        self.assertEqual(sent[0]["response_format"], {"type": "json_object"})
        self.assertNotIn("response_format", sent[1])  # native tools and JSON mode don't mix
