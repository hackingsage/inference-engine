"""The agent's half of distributed tracing: a traceparent header per call, OTLP export when asked."""

import json
import os
import re
import unittest
from unittest import mock

from agent.llm import ChatClient


class Resp:
    def __init__(self, body: bytes = b'{"choices": [{"message": {"content": "ok"}}]}'):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body

    def close(self):
        pass


class TracingTests(unittest.TestCase):
    def test_traceparent_one_trace_many_spans(self):
        headers = []

        def fake_urlopen(req, timeout):
            headers.append(req.get_header("Traceparent"))  # urllib capitalizes header names
            return Resp()

        client = ChatClient()
        with mock.patch.dict(os.environ, {"OTEL_EXPORTER_OTLP_ENDPOINT": ""}), \
                mock.patch("urllib.request.urlopen", fake_urlopen):
            client([{"role": "user", "content": "a"}])
            client([{"role": "user", "content": "b"}])
        pattern = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-01$")
        (t1, s1), (t2, s2) = (pattern.match(h).groups() for h in headers)
        self.assertEqual(t1, t2)  # same agent run, same trace
        self.assertNotEqual(s1, s2)  # a new span per call
        self.assertEqual(t1, client.trace_id)

    def test_exports_span_when_endpoint_set(self):
        sent = {}

        def fake_urlopen(req, timeout):
            if req.full_url.endswith("/v1/traces"):
                sent["span"] = json.loads(req.data)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            else:
                sent["traceparent"] = req.get_header("Traceparent")
            return Resp()

        with mock.patch.dict(os.environ, {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318/"}), \
                mock.patch("urllib.request.urlopen", fake_urlopen):
            ChatClient()([{"role": "user", "content": "a"}])
        span = sent["span"]
        self.assertEqual(sent["traceparent"], f"00-{span['traceId']}-{span['spanId']}-01")
        self.assertEqual(span["name"], "agent.llm_call")
        self.assertLessEqual(int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"]))


if __name__ == "__main__":
    unittest.main()
