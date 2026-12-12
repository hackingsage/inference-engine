"""Tools the agent can call.

Rule of agent engineering: the model's output is untrusted input. A tool must be safe for *any*
arguments the model invents, because a prompt-injected document can make it invent anything.
So: no eval(), no shell, file access confined to one workspace directory, outputs truncated.
"""

from __future__ import annotations

import ast
import datetime
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAX_OUTPUT = 4000  # characters; small models have small context windows


# ANCHOR: tool
@dataclass
class Tool:
    name: str
    description: str  # the model only "sees" this text, so it is effectively the tool's API docs
    params: dict[str, str]
    fn: Callable[..., str]
# ANCHOR_END: tool


# ANCHOR: calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_SUPPORTED = "numbers, + - * / // % ** ( ), and sqrt() abs() round() min() max()"


def calculator(expression: str) -> str:
    """Arithmetic via a whitelisted AST walk: eval() would let the model run arbitrary Python."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")  # 9**9**9 would hang the process
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords and 1 <= len(node.args) <= 8):
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        # The model reads this message, so say what *is* allowed, not how the parser saw it.
        raise ValueError(f"unsupported expression. Use only {_SUPPORTED}")

    return str(ev(ast.parse(expression, mode="eval").body))
# ANCHOR_END: calculator


# ANCHOR: workspace
class Workspace:
    """File tools that cannot escape `root` (no ../, no absolute paths, no symlink tricks)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def _resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()  # resolve() follows symlinks and collapses ..
        if not p.is_relative_to(self.root):
            raise PermissionError(f"{path!r} is outside the workspace")
        return p

    def list_dir(self, path: str = ".") -> str:
        p = self._resolve(path)
        if not p.is_dir():
            raise FileNotFoundError(f"no directory {path!r} in the workspace. Try list_dir('.')")
        return "\n".join(sorted(c.name + ("/" if c.is_dir() else "") for c in p.iterdir())) or "(empty)"

    def read_file(self, path: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            # Never echo the absolute host path: it leaks where we run, and models copy it into
            # their next call (seen in our evals: SmolLM2-1.7B retried with "D:\\Documents\\...").
            raise FileNotFoundError(f"no file {path!r} in the workspace. Paths are relative; try list_dir('.')")
        text = p.read_text(encoding="utf-8", errors="replace")
        return text[:MAX_OUTPUT] + ("\n...(truncated)" if len(text) > MAX_OUTPUT else "")
# ANCHOR_END: workspace


def default_tools(workspace: str | Path) -> dict[str, Tool]:
    ws = Workspace(workspace)
    tools = [
        Tool("calculator", "Evaluate an arithmetic expression, e.g. '(3 + 4) * 2.5'.",
             {"expression": "string"}, calculator),
        # Small models guess absolute paths like "/workspace" unless told otherwise (seen with SmolLM2-1.7B).
        Tool("list_dir", "List files in a workspace directory. Paths are relative; use '.' for the top level.",
             {"path": "string"}, ws.list_dir),
        Tool("read_file", "Read a text file. Path is relative to the workspace, e.g. 'notes.txt' or 'data/a.csv'.",
             {"path": "string"}, ws.read_file),
        Tool("now", "Current local date and time.", {},
             lambda: datetime.datetime.now().isoformat(timespec="seconds")),
    ]
    return {t.name: t for t in tools}


# ANCHOR: call_tool
def call_tool(tools: dict[str, Tool], name: str, args: Any) -> str:
    """Run a tool and turn every failure into text the model can read and react to."""
    tool = tools.get(name)
    if tool is None:
        return f"Error: unknown tool {name!r}. Available: {', '.join(tools)}"
    if not isinstance(args, dict):
        return "Error: args must be a JSON object"
    try:
        return str(tool.fn(**args))[:MAX_OUTPUT]
    except TypeError as e:
        return f"Error: bad arguments for {name}: {e}"
    except Exception as e:  # noqa: BLE001 - the agent should see the error, not crash
        return f"Error: {type(e).__name__}: {e}"
# ANCHOR_END: call_tool
