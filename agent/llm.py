"""OpenAI-compatible chat client using only urllib.

The official `openai` package would work too (point base_url at the gateway). Using urllib shows
that "the OpenAI API" is just JSON over HTTP, and keeps the project at zero dependencies.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

Message = dict[str, str]


class ChatClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1", model: str = "local",
                 temperature: float = 0.2, max_tokens: int = 512, timeout: float = 600,
                 json_mode: bool = False):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature  # low: agents need consistent formatting more than creativity
        self.max_tokens = max_tokens
        self.timeout = timeout  # CPU inference is slow; a long timeout is deliberate
        self.last_usage: dict | None = None
        # Constrained decoding: the server can only produce one JSON object (text-JSON agent mode).
        self.json_mode = json_mode

    def __call__(self, messages: list[dict], tools: list[dict] | None = None) -> str | dict:
        """Without tools: the reply text. With tools (native tool calling): the whole assistant
        message, {"content": ..., "tool_calls": [...]}, so the caller can see the calls."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools
        elif self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"LLM server returned {e.code}: {e.read().decode(errors='replace')}") from e
        self.last_usage = data.get("usage")  # {"prompt_tokens", "completion_tokens", "total_tokens"} if the server sends it
        message = data["choices"][0]["message"]
        return message if tools is not None else message["content"]
