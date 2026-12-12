"""A minimal Model Context Protocol (MCP) client over stdio.

MCP (https://modelcontextprotocol.io) is JSON-RPC 2.0 between a client (us) and a server that
offers tools. Over the stdio transport, the client starts the server as a subprocess and they
exchange one JSON object per line: requests go to the server's stdin, responses come back on its
stdout, and the server's stderr is only for logs.

    with MCPClient(["python", "agent/examples/mcp_echo_server.py"]) as mcp:
        tools = mcp.agent_tools()          # MCP tools as ordinary agent Tool objects
        run_agent("...", llm, {**tools, **default_tools(".")})

Everything an MCP server sends is untrusted: its tool descriptions go into our prompt and its
results go into the conversation, so both are truncated and only ever treated as text.
"""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
from typing import Any

from .tools import MAX_OUTPUT, Tool

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = {"2025-06-18", "2025-03-26", "2024-11-05"}
MAX_LINE = 1 << 20      # 1 MiB: a server cannot make us buffer an endless line
MAX_DESCRIPTION = 500   # characters of a tool description we let into the system prompt


class MCPError(RuntimeError):
    """Protocol failure: timeout, server exit, malformed reply, or a JSON-RPC error response."""


def split_command(command: str) -> list[str]:
    """'python server.py --flag' -> argv. Windows paths keep their backslashes."""
    return [t.strip('"') for t in shlex.split(command, posix=os.name != "nt")]


class MCPClient:
    # ANCHOR: spawn
    def __init__(self, command: str | list[str], timeout: float = 10.0):
        argv = split_command(command) if isinstance(command, str) else command
        self.timeout = timeout
        self._next_id = 0
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        # stderr is inherited: server logs show up in our terminal instead of filling a pipe nobody reads.
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        # A reader thread turns stdout into a queue, so every wait can have a timeout
        # (select() does not work on pipes on Windows).
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        try:
            self.server_info = self._initialize()
        except BaseException:
            self.close()
            raise

    def _read_stdout(self) -> None:
        for line in iter(lambda: self.proc.stdout.readline(MAX_LINE), b""):
            self._lines.put(line)
        self._lines.put(None)  # EOF: the server exited or closed stdout
        self.proc.stdout.close()  # closed here, by its only reader, never from another thread
    # ANCHOR_END: spawn

    # ANCHOR: rpc
    def _send(self, msg: dict[str, Any]) -> None:
        try:
            self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
            self.proc.stdin.flush()
        except OSError as e:  # BrokenPipe: the server is gone
            raise MCPError(f"server is not running (exit code {self.proc.poll()})") from e

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """A notification has no id, so the server never replies to it."""
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        rid = self._next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.notify("notifications/cancelled", {"requestId": rid, "reason": "timeout"})
                raise MCPError(f"{method}: no reply within {self.timeout}s") from None
            if line is None:
                self._lines.put(None)  # keep the EOF marker for any later call
                raise MCPError(f"{method}: server exited (exit code {self.proc.poll()})")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue  # not JSON: ignore it rather than crash on a noisy server
            if not isinstance(msg, dict):
                continue
            if "method" in msg:  # the server is talking to *us*: a notification or a request
                if "id" in msg:
                    self._answer_server_request(msg)
                continue
            if msg.get("id") != rid:
                continue  # a late reply to a request we already gave up on
            if "error" in msg:
                err = msg["error"] if isinstance(msg["error"], dict) else {}
                raise MCPError(f"{method}: JSON-RPC error {err.get('code')}: {err.get('message')}")
            return msg.get("result")

    def _answer_server_request(self, msg: dict[str, Any]) -> None:
        if msg["method"] == "ping":
            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
        else:  # we advertise no client capabilities (sampling, roots, ...), so refuse the rest
            self._send({"jsonrpc": "2.0", "id": msg["id"],
                        "error": {"code": -32601, "message": f"method not found: {msg['method']}"}})
    # ANCHOR_END: rpc

    # ANCHOR: initialize
    def _initialize(self) -> dict[str, Any]:
        result = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "inference-engine-agent", "version": "0.1"},
        })
        if not isinstance(result, dict):
            raise MCPError("initialize: malformed result")
        version = result.get("protocolVersion")
        if version not in SUPPORTED_VERSIONS:
            raise MCPError(f"server speaks MCP {version!r}; we support {sorted(SUPPORTED_VERSIONS)}")
        self.notify("notifications/initialized")
        return result.get("serverInfo", {})
    # ANCHOR_END: initialize

    # ANCHOR: tools
    def list_tools(self) -> list[dict[str, Any]]:
        tools, cursor = [], None
        while True:  # the list may come in pages
            result = self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools += result.get("tools", [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for item in result.get("content", []):
            # Text is passed on as text. Anything else is only named: we never run or open it.
            parts.append(item.get("text", "") if item.get("type") == "text" else f"[{item.get('type')} content omitted]")
        text = "\n".join(parts)[:MAX_OUTPUT]
        return f"Error: {text}" if result.get("isError") else text

    def agent_tools(self) -> dict[str, Tool]:
        """Wrap each MCP tool as an agent Tool. Server-written text is cut before it reaches the prompt."""
        out = {}
        for t in self.list_tools():
            name = str(t.get("name", ""))
            props = (t.get("inputSchema") or {}).get("properties") or {}
            params = {str(k): str(v.get("type", "any")) if isinstance(v, dict) else "any" for k, v in props.items()}
            out[name] = Tool(name, str(t.get("description", ""))[:MAX_DESCRIPTION], params, self._caller(name))
        return out

    def _caller(self, name: str):
        return lambda **arguments: self.call_tool(name, arguments)
    # ANCHOR_END: tools

    # ANCHOR: close
    def close(self) -> None:
        """Shutdown as the stdio transport describes it: close stdin, wait, then terminate, then kill."""
        try:
            self.proc.stdin.close()  # EOF on stdin is the polite "please exit"
        except OSError:
            pass
        if self.proc.poll() is None:
            for stop in (None, self.proc.terminate, self.proc.kill):
                if stop:
                    stop()
                try:
                    self.proc.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    continue
        self._reader.join(timeout=2)
    # ANCHOR_END: close

    def __enter__(self) -> MCPClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
