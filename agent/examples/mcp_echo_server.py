"""A tiny MCP server over stdio, for learning and for tests. Standard library only.

    python agent/examples/mcp_echo_server.py      # then type JSON-RPC lines into it by hand

Tools: echo(text) and word_count(text). Logs go to stderr: stdout belongs to the protocol.
"""

import json
import sys

SUPPORTED = ["2025-06-18", "2025-03-26", "2024-11-05"]

# ANCHOR: tools
TOOLS = [
    {"name": "echo", "description": "Return the text unchanged.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "word_count", "description": "Count the words in a text.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
]
# ANCHOR_END: tools


def call(name, args):
    text = args.get("text")
    if not isinstance(text, str):
        # A failure *inside* a tool is a normal result with isError: the model gets to read it.
        return {"content": [{"type": "text", "text": "argument 'text' must be a string"}], "isError": True}
    out = text if name == "echo" else str(len(text.split()))
    return {"content": [{"type": "text", "text": out}], "isError": False}


# ANCHOR: dispatch
def handle(msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in SUPPORTED else SUPPORTED[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "echo-server", "version": "0.1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        if params.get("name") not in {t["name"] for t in TOOLS}:
            raise LookupError(f"unknown tool: {params.get('name')}")
        return call(params["name"], params.get("arguments") or {})
    raise NotImplementedError(method)


def main():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            if "id" not in msg:
                continue  # a notification (e.g. notifications/initialized): never answered
            try:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(msg)}
            except LookupError as e:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32602, "message": str(e)}}
            except NotImplementedError as e:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"method not found: {e}"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()  # without this the reply sits in a buffer and the client times out
# ANCHOR_END: dispatch


if __name__ == "__main__":
    main()
