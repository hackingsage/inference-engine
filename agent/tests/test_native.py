"""Native tool calling (tools / tool_calls) with a scripted fake LLM. From the repo root:
    python -m unittest discover -s agent/tests -t .
"""

import json
import tempfile
import unittest
from pathlib import Path

from agent.evals.runner import WORKSPACE, run_evals
from agent.loop import openai_tools, run_agent
from agent.tools import default_tools
from agent.trace import format_trace, load


def call(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class NativeLLM:
    """Hands out scripted assistant messages in order and records what it was sent."""

    def __init__(self, replies):
        self.replies, self.seen, self.last_usage = list(replies), [], None

    def __call__(self, messages, tools=None):
        assert tools is not None, "native mode must send tools"
        self.seen.append(([dict(m) for m in messages], tools))
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class NativeLoopTests(unittest.TestCase):
    def test_schema(self):
        spec = {s["function"]["name"]: s for s in openai_tools(default_tools("."))}
        self.assertEqual(spec["calculator"]["type"], "function")
        self.assertEqual(spec["calculator"]["function"]["parameters"],
                         {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]})
        self.assertEqual(spec["now"]["function"]["parameters"]["required"], [])

    def test_parallel_calls_then_answer(self):
        llm = NativeLLM([
            {"content": "", "tool_calls": [call(1, "calculator", {"expression": "6*7"}), call(2, "calculator", {"expression": "1+1"})]},
            {"content": "42 and 2", "tool_calls": None},
        ])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            answer = run_agent("q", llm, default_tools("."), log=lambda _: None, trace=path, native=True)
            self.assertEqual(answer, "42 and 2")
            history = llm.seen[1][0]
            self.assertEqual([m["role"] for m in history], ["system", "user", "assistant", "tool", "tool"])
            self.assertEqual(len(history[2]["tool_calls"]), 2)
            self.assertEqual((history[3]["tool_call_id"], history[3]["content"]), ("call_1", "42"))
            self.assertEqual((history[4]["tool_call_id"], history[4]["content"]), ("call_2", "2"))
            events = load(path)
            self.assertTrue(events[0]["native"])
            step = events[1]
            self.assertEqual((step["tool"], step["result"]), ("calculator", "42"))
            self.assertEqual(step["more_calls"][0]["result"], "2")
            self.assertEqual(events[2]["action"], {"answer": "42 and 2"})
            self.assertIn("1+1", format_trace(events))

    def test_empty_reply_is_retried_and_bad_arguments_become_errors(self):
        bad = {"id": "c9", "type": "function", "function": {"name": "calculator", "arguments": "not json"}}
        llm = NativeLLM([{"content": "", "tool_calls": []}, {"content": None, "tool_calls": [bad]}, {"content": "done"}])
        self.assertEqual(run_agent("q", llm, default_tools("."), log=lambda _: None, native=True), "done")
        self.assertEqual(llm.seen[1][0][-1], {"role": "user", "content": "Answer the question in plain text."})
        self.assertIn("args must be a JSON object", llm.seen[2][0][-1]["content"])

    def test_repetition_guard(self):
        llm = NativeLLM([{"content": "", "tool_calls": [call(1, "now", {})]}])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            self.assertIsNone(run_agent("q", llm, default_tools("."), log=lambda _: None, trace=path, native=True))
            self.assertEqual(load(path)[-1]["reason"], "repetition")

    def test_eval_runner_native(self):
        tasks = [{"id": "file", "question": "codename?", "check": {"type": "contains", "value": "BLUEBIRD"}}]
        llm = NativeLLM([{"content": "", "tool_calls": [call(1, "read_file", {"path": "notes.txt"})]},
                         {"content": "It is BLUEBIRD."}])
        with tempfile.TemporaryDirectory() as d:
            report = run_evals(tasks, llm, default_tools(WORKSPACE), Path(d), log=lambda _: None, native=True)
        r = report["results"][0]
        self.assertTrue(r["passed"])
        self.assertEqual((r["tools_used"], r["steps"], r["tokens"]), (["read_file"], 2, 30))


if __name__ == "__main__":
    unittest.main()
