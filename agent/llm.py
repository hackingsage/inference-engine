"""OpenAI-compatible chat client using only urllib.

The official `openai` package would work too (point base_url at the gateway). Using urllib shows
that "the OpenAI API" is just JSON over HTTP, and keeps the project at zero dependencies.
"""

from __future__ import annotations

import json
import os
import secrets
import time
import urllib.error
import urllib.request

Message = dict[str, str]


class ChatClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1", model: str = "local",
                 temperature: float = 0.2, max_tokens: int = 512, timeout: float = 600,
                 json_mode: bool = False, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature  # low: agents need consistent formatting more than creativity
        self.max_tokens = max_tokens
        self.timeout = timeout  # CPU inference is slow; a long timeout is deliberate
        self.last_usage: dict | None = None
        # Constrained decoding: the server can only produce one JSON object (text-JSON agent mode).
        self.json_mode = json_mode
        # Distributed tracing (W3C Trace Context): one trace per client, i.e. per agent run, and one
        # span per LLM call. The gateway and the engine hang their spans under ours.
        self.trace_id = secrets.token_hex(16)
        self.api_key = api_key or os.environ.get("IE_API_KEY")  # only if the gateway runs with -api-keys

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
        # ANCHOR: traceparent
        span_id, start = secrets.token_hex(8), time.time_ns()
        headers = {"Content-Type": "application/json", "traceparent": f"00-{self.trace_id}-{span_id}-01"}
        # ANCHOR_END: traceparent
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers)
        error = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            error = f"LLM server returned {e.code}: {e.read().decode(errors='replace')}"
            raise RuntimeError(error) from e
        finally:
            export_span("agent.llm_call", self.trace_id, span_id, start, time.time_ns(), error)
        self.last_usage = data.get("usage")  # {"prompt_tokens", "completion_tokens", "total_tokens"} if the server sends it
        message = data["choices"][0]["message"]
        return message if tools is not None else message["content"]


# ANCHOR: export_span
def export_span(name: str, trace_id: str, span_id: str, start_ns: int, end_ns: int, error: str | None = None) -> None:
    """Send one span as OTLP/HTTP JSON if OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise do nothing.
    Tracing must never break the agent, so every failure here is swallowed."""
    base = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").rstrip("/")
    if not base:
        return
    span = {"traceId": trace_id, "spanId": span_id, "parentSpanId": "", "name": name, "kind": 3,  # CLIENT
            "startTimeUnixNano": str(start_ns), "endTimeUnixNano": str(end_ns), "attributes": []}
    if error:
        span["status"] = {"code": 2, "message": error}
    payload = {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "agent"}}]},
        "scopeSpans": [{"scope": {"name": "inference-engine"}, "spans": [span]}],
    }]}
    req = urllib.request.Request(base + "/v1/traces", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=2).close()
    except Exception:  # shortcut: a down collector costs each call up to 2 s; batch in a thread if that hurts
        pass
# ANCHOR_END: export_span
