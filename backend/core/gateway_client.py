import asyncio
import contextvars
import logging
import time
import uuid
import httpx
from config import settings
from core.exceptions import GatewayError
from core.logging_setup import request_id_var

log = logging.getLogger("gateway_client")


class _CallBudget:
    def __init__(self, limit: int, ceiling: int | None = None):
        self.limit = limit
        self.ceiling = max(limit, ceiling if ceiling is not None else limit)
        self.used = 0


# One budget per user question. The router calls start_call_budget() when a stream begins;
# every complete() call (agent loop, reviewer, revisions, forced answer) draws from it.
_budget_var: contextvars.ContextVar["_CallBudget | None"] = contextvars.ContextVar(
    "gateway_call_budget", default=None
)


_shared: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient, asyncio.Semaphore] | None = None


def _resources() -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
    global _shared
    loop = asyncio.get_running_loop()
    if _shared is None or _shared[0] is not loop:
        _shared = (
            loop,
            httpx.AsyncClient(timeout=60.0),
            asyncio.Semaphore(settings.gateway_max_concurrent_calls),
        )
    return _shared[1], _shared[2]


async def aclose() -> None:
    global _shared
    if _shared is not None:
        client = _shared[1]
        _shared = None
        await client.aclose()


def start_call_budget(limit: int | None = None) -> None:
    if limit is not None:
        _budget_var.set(_CallBudget(limit))
        return
    base = min(settings.gateway_base_calls_per_request, settings.gateway_max_calls_per_request)
    _budget_var.set(_CallBudget(base, settings.gateway_max_calls_per_request))


def earn_more_calls(reason: str) -> bool:
    budget = _budget_var.get()
    if budget is None or budget.limit >= budget.ceiling:
        return False
    log.info("call budget raised", extra={"fields": {
        "event": "budget_raised", "reason": reason, "from": budget.limit, "to": budget.ceiling, "used": budget.used,
    }})
    budget.limit = budget.ceiling
    return True

def calls_used() -> int:
    budget = _budget_var.get()
    return budget.used if budget else 0

def calls_left() -> int | None:
    budget = _budget_var.get()
    return max(budget.limit - budget.used, 0) if budget else None

async def complete(conversation_id: str, user_id: str, messages: list[dict],
                   tools: list[dict] | None = None, tool_choice: str | None = None,
                   is_tool_related: bool = False) -> dict:
    """POST to the gateway. Raises GatewayError (never a bare httpx error) on any failure."""
    budget = _budget_var.get()
    if budget is not None:
        if budget.used >= budget.limit:
            raise GatewayError(
                None, f"gateway call budget of {budget.limit} requests used up for this question",
                reason="budget",
            )
        budget.used += 1
    call_suffix = f"c{budget.used}" if budget is not None else uuid.uuid4().hex[:6]
    call_id = f"{request_id_var.get()}-{call_suffix}"

    client, limit = _resources()
    wait_start = time.perf_counter()
    try:
        async with limit:
            wait_ms = round((time.perf_counter() - wait_start) * 1000)
            if wait_ms >= 50:
                log.info("gateway slot wait", extra={"fields": {
                    "event": "gateway_wait", "wait_ms": wait_ms,
                    "max_concurrent": settings.gateway_max_concurrent_calls,
                }})
            response = await client.post(
                f"{settings.gateway_url.rstrip('/')}/query",
                headers={"X-Request-ID": call_id,
                         **({"X-API-Key": settings.gateway_api_key} if settings.gateway_api_key else {})},
                json={
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "is_tool_related": is_tool_related,
                },
            )
    except httpx.HTTPError as e:  # timeout, connection refused, DNS, ...
        log.error(f"gateway unreachable call_id={call_id}: {type(e).__name__}: {e}")
        raise GatewayError(None, f"gateway unreachable ({type(e).__name__}) call_id={call_id}",
                           reason="unreachable") from e

    if response.status_code >= 400:
        log.error(f"gateway error call_id={call_id} status={response.status_code} body={response.text}")
        raise GatewayError(response.status_code, f"gateway returned {response.status_code} call_id={call_id}")
    result = response.json()
    result["call_id"] = call_id
    return result