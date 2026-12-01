import asyncio

import pytest

from core import gateway_client
from core.exceptions import GatewayError
from core.generator import Generator, UNVERIFIED_NOTE
from core.reviewer import ReviewResult


def run(coro):
    return asyncio.run(coro)


def wants(n):
    return {
        "content": None,
        "tool_calls": [{"id": str(n), "function": {"name": "t", "arguments": f'{{"code": "step {n}"}}'}}],
        "model_used": "m",
    }


@pytest.fixture(autouse=True)
def _reset_budget():
    gateway_client._budget_var.set(None)
    yield
    gateway_client._budget_var.set(None)


@pytest.fixture
def script(monkeypatch):
    calls = []

    def install(*steps):
        steps = list(steps)

        async def fake_complete(**kwargs):
            budget = gateway_client._budget_var.get()
            if budget is not None:
                if budget.used >= budget.limit:
                    raise GatewayError(None, "budget used up", reason="budget")
                budget.used += 1
            calls.append(kwargs)
            return steps.pop(0)

        monkeypatch.setattr(gateway_client, "complete", fake_complete)
        return calls

    return install


@pytest.fixture
def gen():
    g = Generator.__new__(Generator)
    g.tools = []
    g._run_tool_safely = lambda name, raw: (raw, f"result of {raw}")
    return g


def loop(g, tool_log=None):
    tool_log = [] if tool_log is None else tool_log
    answer, reason = run(g._run_loop(
        [{"role": "user", "content": "q"}], [{"type": "function"}], "conv", "user",
        None, None, tool_log,
    ))
    return answer, reason, tool_log


def test_last_call_is_kept_for_the_final_answer(gen, script):
    gateway_client.start_call_budget(3)
    calls = script(wants(1), wants(2), {"content": "Forced: 42."})
    answer, reason, tool_log = loop(gen)
    assert answer == "Forced: 42."
    assert reason == "budget"
    assert len(tool_log) == 2
    assert len(calls) == 3
    assert calls[-1].get("tools") is None
    assert gateway_client.calls_left() == 0


def test_no_budget_error_reaches_the_user_after_tool_work(gen, script):
    gateway_client.start_call_budget(2)
    script(wants(1), {"content": "Forced: 42."})
    answer, reason, _ = loop(gen)
    assert (answer, reason) == ("Forced: 42.", "budget")


def test_zero_calls_left_answers_from_tool_results(gen, script):
    gateway_client.start_call_budget(1)
    calls = script(wants(1))
    answer, reason, tool_log = loop(gen)
    assert reason == "budget"
    assert "result of" in answer
    assert len(tool_log) == 1 and len(calls) == 1


def test_budget_on_first_call_still_raises(gen, script):
    gateway_client.start_call_budget(0)
    script()
    with pytest.raises(GatewayError) as exc:
        loop(gen)
    assert exc.value.reason == "budget"


def test_no_budget_set_runs_as_before(gen, script):
    calls = script(wants(1), wants(2), wants(3), wants(4), {"content": "Forced."})
    answer, reason, _ = loop(gen)
    assert (answer, reason) == ("Forced.", "max_iterations")
    assert len(calls) == 5


def test_big_budget_does_not_change_a_normal_question(gen, script):
    gateway_client.start_call_budget(14)
    calls = script(wants(1), {"content": "The answer is 42."})
    answer, reason, _ = loop(gen)
    assert (answer, reason) == ("The answer is 42.", "final_answer")
    assert len(calls) == 2


def review_args(review_fn, answer="draft"):
    return dict(
        reviewer=object(), review_fn=review_fn, messages=[{"role": "user", "content": "q"}],
        tool_schema=[], conversation_id="c", user_id="u", tracer=None, token_tracker=None,
        tool_log=[("t", "i", "r")], answer=answer, stop_reason="final_answer",
        system_prompt="s", purpose_prefix="csv", record=lambda *a, **k: None,
    )


def test_no_calls_left_skips_the_reviewer(gen):
    gateway_client.start_call_budget(1)
    gateway_client._budget_var.get().used = 1

    async def review_fn(ans, tlog):
        raise AssertionError("must not review")

    answer, revisions = run(gen._review_and_revise(**review_args(review_fn)))
    assert (answer, revisions) == ("draft" + UNVERIFIED_NOTE, 0)


def test_too_few_calls_left_keeps_the_draft_instead_of_revising(gen):
    gateway_client.start_call_budget(10)
    gateway_client._budget_var.get().used = 9

    async def review_fn(ans, tlog):
        return ReviewResult(passed=False, feedback="bad", iterations=1, tool_calls=0)

    async def never(*a, **k):
        raise AssertionError("must not revise")

    gen._run_loop = never
    answer, revisions = run(gen._review_and_revise(**review_args(review_fn)))
    assert (answer, revisions) == ("draft" + UNVERIFIED_NOTE, 0)


def test_enough_calls_left_still_revises(gen):
    gateway_client.start_call_budget(10)
    gateway_client._budget_var.get().used = 7
    verdicts = [False, True]

    async def review_fn(ans, tlog):
        return ReviewResult(passed=verdicts.pop(0), feedback="bad", iterations=1, tool_calls=0)

    async def fixed_loop(*a, **k):
        return "fixed", "final_answer"

    gen._run_loop = fixed_loop
    answer, revisions = run(gen._review_and_revise(**review_args(review_fn)))
    assert (answer, revisions) == ("fixed", 1)
