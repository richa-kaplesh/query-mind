import asyncio
import json
from pathlib import Path

import httpx

ALLOWED_SUFFIXES = {".pdf", ".csv"}


class QueryMindError(Exception):
    pass


class QueryMindClient:
    def __init__(self, base_url: str, http: httpx.AsyncClient | None = None,
                 poll_interval: float = 1.0, ingest_timeout: float = 300.0,
                 query_timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.http = http or httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        self.poll_interval = poll_interval
        self.ingest_timeout = ingest_timeout
        self.query_timeout = query_timeout
        self.session_id: str | None = None
        self.filename: str | None = None

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _new_session(self) -> str:
        resp = await self.http.post("/session")
        if resp.status_code == 503:
            raise QueryMindError("QueryMind server is full right now. Try again in a few minutes.")
        resp.raise_for_status()
        self.session_id = resp.json()["session_id"]
        self.filename = None
        return self.session_id

    async def _headers(self) -> dict:
        sid = self.session_id or await self._new_session()
        return {"X-Session-Id": sid}

    def _check(self, resp: httpx.Response) -> None:
        if resp.status_code == 401:
            self.session_id = None
            self.filename = None
            raise QueryMindError("The QueryMind session expired. Upload the document again.")
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise QueryMindError(f"QueryMind returned {resp.status_code}: {detail}")

    async def upload(self, file_path: str) -> dict:
        path = Path(file_path).expanduser()
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            raise QueryMindError("Only .pdf and .csv files are supported.")
        if not path.is_file():
            raise QueryMindError(f"File not found: {path}")
        headers = await self._headers()
        with path.open("rb") as f:
            resp = await self.http.post(
                "/upload", headers=headers, files={"files": (path.name, f)}, timeout=120.0,
            )
        self._check(resp)
        self.filename = resp.json().get("file", path.name)
        return await self._wait_until_ingested()

    async def _wait_until_ingested(self) -> dict:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.ingest_timeout
        while True:
            state = await self.status()
            if state["status"] in ("ready", "failed", "empty"):
                return state
            if loop.time() >= deadline:
                return {**state, "status": "timeout"}
            await asyncio.sleep(self.poll_interval)

    async def status(self) -> dict:
        if not self.session_id:
            return {"filename": None, "status": "empty"}
        resp = await self.http.get("/documents/status", headers=await self._headers())
        self._check(resp)
        docs = resp.json().get("documents", {})
        if not docs:
            return {"filename": None, "status": "empty"}
        filename, state = next(iter(docs.items()))
        return {"filename": filename, "status": state}

    async def ask(self, question: str) -> dict:
        if not question.strip():
            raise QueryMindError("The question is empty.")
        if not self.session_id:
            raise QueryMindError("No document uploaded yet. Call upload_document first.")
        answer_parts: list[str] = []
        sources: list[dict] = []
        tools: list[str] = []
        error: str | None = None
        async with self.http.stream(
            "POST", "/query/stream", headers=await self._headers(),
            json={"question": question}, timeout=self.query_timeout,
        ) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                self._check(resp)
            async for line in resp.aiter_lines():
                event = _parse_sse_line(line)
                if event is None:
                    continue
                kind = event.get("type")
                if kind == "token":
                    answer_parts.append(event.get("content", ""))
                elif kind == "sources":
                    sources = event.get("content") or []
                elif kind == "tool":
                    tools.append(event.get("content"))
                elif kind == "error":
                    error = event.get("content")
        if error:
            raise QueryMindError(f"QueryMind failed to answer: {error}")
        return {"answer": "".join(answer_parts).strip(), "sources": sources, "tools": tools}

    async def reset(self) -> dict:
        if not self.session_id:
            return {"cleared": 0}
        resp = await self.http.post("/reset", headers=await self._headers())
        self._check(resp)
        self.filename = None
        return resp.json()


def _parse_sse_line(line: str) -> dict | None:
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def format_answer(result: dict) -> str:
    lines = [result["answer"] or "(empty answer)"]
    if result["sources"]:
        lines.append("")
        lines.append("Sources:")
        for i, src in enumerate(result["sources"], start=1):
            where = src.get("filename") or "document"
            if src.get("page") is not None:
                where += f", page {src['page']}"
            if src.get("section"):
                where += f", {src['section']}"
            lines.append(f"[{i}] {where}: {src.get('snippet', '')}")
    return "\n".join(lines)
