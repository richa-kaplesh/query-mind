import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from querymind_client import QueryMindClient, QueryMindError, format_answer


def sse(*events) -> bytes:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


class FakeQueryMind:
    def __init__(self, statuses=("processing", "ready")):
        self.statuses = list(statuses)
        self.calls = []
        self.expired = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path, request.headers.get("X-Session-Id")))
        path = request.url.path
        if path == "/session":
            return httpx.Response(200, json={"session_id": "sid-1"})
        if self.expired:
            return httpx.Response(401, json={"detail": "Session not found or expired"})
        if path == "/upload":
            return httpx.Response(200, json={"file": "report.pdf", "status": "processing"})
        if path == "/documents/status":
            state = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return httpx.Response(200, json={"documents": {"report.pdf": state}})
        if path == "/query/stream":
            body = sse(
                {"type": "tool", "content": "search_documents"},
                {"type": "sources", "content": [{"filename": "report.pdf", "page": 3, "section": "Revenue", "snippet": "grew 12%"}]},
                {"type": "token", "content": "Revenue grew "},
                {"type": "token", "content": "12% [1]. "},
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if path == "/reset":
            return httpx.Response(200, json={"message": "Session reset", "cleared": 1})
        return httpx.Response(404)


def make_client(fake: FakeQueryMind) -> QueryMindClient:
    http = httpx.AsyncClient(base_url="http://qm", transport=httpx.MockTransport(fake.handler))
    return QueryMindClient("http://qm", http=http, poll_interval=0, ingest_timeout=5)


@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "report.pdf"
    p.write_bytes(b"%PDF-1.4 fake")
    return p


def test_upload_creates_session_and_waits_for_ready(pdf):
    fake = FakeQueryMind()
    client = make_client(fake)
    state = asyncio.run(client.upload(str(pdf)))
    assert state == {"filename": "report.pdf", "status": "ready"}
    assert fake.calls[0][1] == "/session"
    assert all(sid == "sid-1" for _, path, sid in fake.calls[1:])


def test_upload_rejects_other_file_types(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hi")
    client = make_client(FakeQueryMind())
    with pytest.raises(QueryMindError, match="Only .pdf and .csv"):
        asyncio.run(client.upload(str(bad)))


def test_upload_reports_timeout(pdf):
    fake = FakeQueryMind(statuses=("processing",))
    client = make_client(fake)
    client.ingest_timeout = 0
    state = asyncio.run(client.upload(str(pdf)))
    assert state["status"] == "timeout"


def test_ask_collects_stream_into_answer_and_sources(pdf):
    client = make_client(FakeQueryMind())

    async def run():
        await client.upload(str(pdf))
        return await client.ask("How much did revenue grow?")

    result = asyncio.run(run())
    assert result["answer"] == "Revenue grew 12% [1]."
    assert result["tools"] == ["search_documents"]
    text = format_answer(result)
    assert "[1] report.pdf, page 3, Revenue: grew 12%" in text


def test_ask_without_upload_is_refused():
    client = make_client(FakeQueryMind())
    with pytest.raises(QueryMindError, match="No document uploaded"):
        asyncio.run(client.ask("anything"))


def test_ask_surfaces_stream_error(pdf):
    fake = FakeQueryMind()
    original = fake.handler

    def failing(request):
        if request.url.path == "/query/stream":
            return httpx.Response(200, content=sse({"type": "error", "content": "rate limited"}))
        return original(request)

    fake.handler = failing
    client = make_client(fake)

    async def run():
        await client.upload(str(pdf))
        await client.ask("q")

    with pytest.raises(QueryMindError, match="rate limited"):
        asyncio.run(run())


def test_expired_session_is_forgotten(pdf):
    fake = FakeQueryMind()
    client = make_client(fake)
    asyncio.run(client.upload(str(pdf)))
    fake.expired = True
    with pytest.raises(QueryMindError, match="expired"):
        asyncio.run(client.ask("q"))
    assert client.session_id is None


def test_tools_are_registered():
    sys.modules.pop("server", None)
    import server
    names = {t.name for t in asyncio.run(server.server.list_tools())}
    assert names == {"upload_document", "ask_question", "document_status", "reset_session"}
