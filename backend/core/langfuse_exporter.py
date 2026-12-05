import hashlib
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx

from config import settings
from core.guardrails import redact_obj

log = logging.getLogger("langfuse")

MAX_STRING_CHARS = 4000
_RESPONSE_STEP = re.compile(r"^(?P<prefix>.*?)(?P<kind>llm|review)_response_(?P<n>\d+)$")
_CALL_STEP = re.compile(r"^.*(llm|review)_call_\d+$")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def _truncate(obj):
    if isinstance(obj, str):
        return obj if len(obj) <= MAX_STRING_CHARS else obj[:MAX_STRING_CHARS] + f"... [{len(obj) - MAX_STRING_CHARS} chars cut]"
    if isinstance(obj, dict):
        return {k: _truncate(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate(v) for v in obj]
    return obj


def _hash_session(session_id: str | None) -> str | None:
    if not session_id:
        return None
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]


def _usage(data: dict) -> dict:
    real = data.get("usage") or {}
    prompt = real.get("prompt_tokens", data.get("prompt_tokens")) or 0
    completion = real.get("completion_tokens", data.get("completion_tokens")) or 0
    return {"input": int(prompt), "output": int(completion), "total": int(prompt) + int(completion), "unit": "TOKENS"}


class LangfuseExporter:
    def __init__(self, public_key: str, secret_key: str, host: str,
                 capture_content: bool = True, client: httpx.Client | None = None):
        self.url = host.rstrip("/") + "/api/public/ingestion"
        self.capture_content = capture_content
        self._client = client or httpx.Client(timeout=10.0, auth=(public_key, secret_key))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="langfuse")

    @classmethod
    def from_settings(cls) -> "LangfuseExporter | None":
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            return None
        log.info("Langfuse export enabled", extra={"fields": {"host": settings.langfuse_host}})
        return cls(
            settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host,
            capture_content=settings.langfuse_capture_content,
        )

    def submit(self, trace: dict) -> None:
        self._executor.submit(self._send, trace)

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._client.close()

    def _content(self, value):
        if not self.capture_content:
            return None
        return _truncate(redact_obj(value))

    def build_batch(self, trace: dict) -> list[dict]:
        start = trace["_start"]
        trace_id = f"qm-{trace['id']}"
        file_type = (trace.get("filename") or "").rsplit(".", 1)[-1].lower() or "unknown"
        events = [self._event("trace-create", start, {
            "id": trace_id,
            "name": f"{file_type}_query",
            "timestamp": _iso(start),
            "sessionId": _hash_session(trace.get("_session")),
            "input": self._content(trace.get("query")),
            "output": self._content(trace.get("final_answer")),
            "tags": ["querymind", file_type, trace.get("status") or "unknown"],
            "metadata": {
                "status": trace.get("status"),
                "tool_used": trace.get("tool_used"),
                "total_ms": round(trace.get("total_ms") or 0),
                "steps": len(trace.get("steps", [])),
            },
        })]

        steps = trace.get("steps", [])
        calls = {s["type"]: s for s in steps}
        for step in steps:
            name, data = step["type"], step.get("data") or {}
            at = start + step.get("elapsed_ms", 0) / 1000
            if _CALL_STEP.match(name) or name.endswith("tool_input"):
                continue
            if isinstance(data, dict) and "latency_ms" in data and "model" in data:
                events.append(self._generation(trace_id, name, data, at, calls))
            elif name.endswith("tool_output") and isinstance(data, dict):
                began = at - (data.get("duration_ms") or 0) / 1000
                events.append(self._event("span-create", began, {
                    "id": uuid.uuid4().hex, "traceId": trace_id,
                    "name": f"tool:{data.get('tool_name')}",
                    "startTime": _iso(began), "endTime": _iso(at),
                    "output": self._content(data.get("result")),
                    "metadata": {"step": name, "duration_ms": data.get("duration_ms")},
                }))
            else:
                body = {
                    "id": uuid.uuid4().hex, "traceId": trace_id, "name": name,
                    "startTime": _iso(at), "metadata": self._content(data) if self.capture_content else None,
                }
                if "error" in name:
                    body["level"] = "ERROR"
                elif name.startswith("guardrail"):
                    body["level"] = "WARNING"
                    body["metadata"] = _truncate(redact_obj(data))
                events.append(self._event("event-create", at, body))

        return events

    def _generation(self, trace_id: str, name: str, data: dict, at: float, calls: dict) -> dict:
        began = at - (data.get("latency_ms") or 0) / 1000
        match = _RESPONSE_STEP.match(name)
        call_input = None
        if match:
            call = calls.get(f"{match['prefix']}{match['kind']}_call_{match['n']}")
            call_input = (call or {}).get("data", {}).get("messages")
        output = data.get("content")
        if data.get("tool_calls"):
            output = {"content": data.get("content"), "tool_calls": data.get("tool_calls")}
        return self._event("generation-create", began, {
            "id": uuid.uuid4().hex, "traceId": trace_id, "name": name,
            "startTime": _iso(began), "endTime": _iso(at),
            "model": data.get("model") or "gateway",
            "input": self._content(call_input),
            "output": self._content(output),
            "usage": _usage(data),
            "metadata": {
                "latency_ms": data.get("latency_ms"),
                "finish_reason": data.get("finish_reason"),
                "deployment_id": data.get("deployment_id"),
                "tokens_estimated": not data.get("usage"),
            },
        })

    @staticmethod
    def _event(kind: str, ts: float, body: dict) -> dict:
        return {"id": uuid.uuid4().hex, "type": kind, "timestamp": _iso(ts), "body": body}

    def _send(self, trace: dict) -> None:
        try:
            batch = self.build_batch(trace)
            resp = self._client.post(self.url, json={"batch": batch})
            if resp.status_code >= 300 and resp.status_code != 207:
                log.warning("Langfuse export failed", extra={"fields": {"status": resp.status_code, "body": resp.text[:300]}})
                return
            errors = resp.json().get("errors", []) if resp.status_code == 207 else []
            if errors:
                log.warning("Langfuse rejected some events", extra={"fields": {"errors": errors[:3], "count": len(errors)}})
        except Exception as e:
            log.warning(f"Langfuse export error: {type(e).__name__}: {e}")
