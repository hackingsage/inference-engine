"""Run from the repo root:  python -m unittest discover -s agent/tests -t ."""

import tempfile
import unittest
from pathlib import Path

from agent.loop import parse_action, run_agent
from agent.tools import calculator, call_tool, default_tools


class ToolTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator("(3 + 4) * 2"), "14")
        self.assertEqual(calculator("-2 ** 2"), "-4")

    def test_calculator_refuses_code(self):
        for expr in ["__import__('os').system('echo hi')", "open('x')", "9 ** 9 ** 9", "[1]*10"]:
            with self.assertRaises((ValueError, SyntaxError)):
                calculator(expr)

    def test_workspace_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "notes.txt").write_text("hello")
            tools = default_tools(d)
            self.assertEqual(call_tool(tools, "read_file", {"path": "notes.txt"}), "hello")
            for bad in ["../secret", str(Path(d).parent / "x"), "C:/Windows/win.ini", "/etc/passwd"]:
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

    def test_loop_gives_up(self):
        self.assertIsNone(run_agent("?", lambda m: "nope", default_tools("."), max_steps=3, log=lambda _: None))


if __name__ == "__main__":
    unittest.main()
