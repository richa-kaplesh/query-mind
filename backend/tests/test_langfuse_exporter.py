import json

import httpx

from core.langfuse_exporter import LangfuseExporter
from core.tracer import TraceStore


class CapturingExporter:
    def __init__(self):
        self.traces = []

    def submit(self, trace):
        self.traces.append(trace)


def sample_trace(session_id="secret-session-id"):
    sink = CapturingExporter()
    store = TraceStore(exporter=sink)
    tid = store.start_trace("report.pdf", "Who signed? Contact a@b.com", session_id)
    store.add_step(tid, "guardrail_input", {"injection_flags": ["ignore_instructions"]})
    store.add_step(tid, "llm_call_1", {"iteration": 1, "messages": [{"role": "user", "content": "Who signed? a@b.com"}]})
    store.add_step(tid, "llm_response_1", {
        "content": None, "tool_calls": [{"name": "search_documents", "arguments": "{}"}],
        "model": "gpt-oss-20b", "usage": {"prompt_tokens": 120, "completion_tokens": 8},
        "latency_ms": 900, "finish_reason": "tool_calls",
    })
    store.add_step(tid, "tool_input", {"tool_name": "search_documents", "input": "signatory"})
    store.add_step(tid, "tool_output", {"tool_name": "search_documents", "result": "[1] signed by R. Rao", "duration_ms": 400})
    store.add_step(tid, "review_call_1", {"iteration": 1})
    store.add_step(tid, "review_response_1", {"model": "judge", "prompt_tokens": 50, "completion_tokens": 5, "latency_ms": 300})
    store.add_step(tid, "agent_error", {"error": "boom"})
    store.finish_trace(tid, "Signed by R. Rao [1]. Phone 9876543210", "search_documents")
    return sink.traces[0]


def exporter(capture=True, handler=None):
    client = httpx.Client(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(207, json={"successes": [], "errors": []}))))
    return LangfuseExporter("pk", "sk", "https://lf.example/", capture_content=capture, client=client)


def test_finish_trace_hands_a_copy_to_exporter():
    trace = sample_trace()
    assert trace["status"] == "success"
    assert trace["_session"] == "secret-session-id"
    assert len(trace["steps"]) == 8


def test_batch_maps_steps_to_langfuse_types():
    batch = exporter().build_batch(sample_trace())
    kinds = [(e["type"], e["body"].get("name")) for e in batch]
    assert kinds == [
        ("trace-create", "pdf_query"),
        ("event-create", "guardrail_input"),
        ("generation-create", "llm_response_1"),
        ("span-create", "tool:search_documents"),
        ("generation-create", "review_response_1"),
        ("event-create", "agent_error"),
    ]
    gen = batch[2]["body"]
    assert gen["usage"] == {"input": 120, "output": 8, "total": 128, "unit": "TOKENS"}
    assert gen["input"] == [{"role": "user", "content": "Who signed? [EMAIL]"}]
    assert gen["metadata"]["tokens_estimated"] is False
    assert batch[4]["body"]["metadata"]["tokens_estimated"] is True
    assert batch[1]["body"]["level"] == "WARNING"
    assert batch[5]["body"]["level"] == "ERROR"
    assert all(e["body"].get("traceId", e["body"]["id"]) == batch[0]["body"]["id"] for e in batch)


def test_pii_redacted_and_session_hashed():
    body = exporter().build_batch(sample_trace())[0]["body"]
    assert body["input"] == "Who signed? Contact [EMAIL]"
    assert body["output"] == "Signed by R. Rao [1]. Phone [PHONE]"
    assert body["sessionId"] != "secret-session-id"
    assert len(body["sessionId"]) == 16


def test_capture_off_sends_no_text():
    batch = exporter(capture=False).build_batch(sample_trace())
    dumped = json.dumps(batch)
    assert "Who signed" not in dumped
    assert "R. Rao" not in dumped
    assert "gpt-oss-20b" in dumped


def test_send_posts_with_basic_auth():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["batch"] = json.loads(request.content)["batch"]
        return httpx.Response(207, json={"successes": [], "errors": []})

    exp = LangfuseExporter("pk", "sk", "https://lf.example/", client=httpx.Client(
        auth=("pk", "sk"), transport=httpx.MockTransport(handler)))
    exp.submit(sample_trace())
    exp.close()
    assert seen["url"] == "https://lf.example/api/public/ingestion"
    assert seen["auth"].startswith("Basic ")
    assert seen["batch"][0]["type"] == "trace-create"


def test_send_failure_is_swallowed():
    def handler(request):
        raise httpx.ConnectError("down")

    exp = exporter(handler=handler)
    exp.submit(sample_trace())
    exp.close()


def test_disabled_without_keys(monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    assert LangfuseExporter.from_settings() is None
