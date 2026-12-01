import asyncio

import pytest

from config import settings
from core import gateway_client
from core.answer_check import is_decline, numbers_from_schema
from core.generator import Generator, UNVERIFIED_NOTE
from core.reviewer import ReviewResult

SCHEMA = "Rows: 7797 | Cols: 618\nColumns: f1 (float64), f2 (float64), class (int64)"


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _reset_budget():
    gateway_client._budget_var.set(None)
    yield
    gateway_client._budget_var.set(None)


@pytest.fixture
def gen():
    g = Generator.__new__(Generator)
    g.tools = []
    g._run_tool_safely = lambda name, raw: (raw, f"result of {raw}")
    return g


def review(gen, answer, question, review_fn, tool_log=None, schema_text=SCHEMA, steps=None):
    record_steps = [] if steps is None else steps
    return run(gen._review_and_revise(
        reviewer=object(), review_fn=review_fn, messages=[{"role": "user", "content": question}],
        tool_schema=[], conversation_id="c", user_id="u", tracer=None, token_tracker=None,
        tool_log=[] if tool_log is None else tool_log, answer=answer, stop_reason="final_answer",
        system_prompt="s", purpose_prefix="csv", record=lambda step, data: record_steps.append((step, data)),
        question=question, schema_text=schema_text,
    ))


def counting_reviewer(verdicts):
    calls = []

    async def review_fn(ans, tlog):
        calls.append(ans)
        return verdicts.pop(0)

    return review_fn, calls


def passed(inconclusive=False):
    return ReviewResult(passed=True, feedback="", iterations=1, tool_calls=0, inconclusive=inconclusive)


def test_is_decline_spots_refusals():
    assert is_decline("I’m sorry, but the dataset doesn’t contain any information about followers.")
    assert is_decline("I can only answer questions about the uploaded dataset.")
    assert not is_decline("The average age is 29.7 years.")


def test_numbers_from_schema():
    assert numbers_from_schema("There are 7,797 samples.", "How many samples?", SCHEMA)
    assert not numbers_from_schema("There are 7,800 samples.", "How many samples?", SCHEMA)
    assert not numbers_from_schema("No numbers here.", "How many samples?", SCHEMA)


def test_decline_of_an_off_topic_question_skips_the_reviewer(gen):
    review_fn, calls = counting_reviewer([])
    answer = "I can only answer questions about the uploaded dataset."
    assert review(gen, answer, "What is the capital of Australia?", review_fn) == (answer, 0)
    assert calls == []


def test_decline_of_a_question_about_known_columns_is_still_reviewed(gen):
    review_fn, calls = counting_reviewer([passed()])
    review(gen, "The dataset does not contain that.", "What is the mean of f2?", review_fn)
    assert len(calls) == 1


def test_schema_answer_with_matching_numbers_skips_the_reviewer(gen):
    review_fn, calls = counting_reviewer([])
    answer = "There are **7,797 samples** in the dataset."
    assert review(gen, answer, "How many samples are in the dataset?", review_fn) == (answer, 0)
    assert calls == []


def test_schema_answer_with_an_invented_number_is_reviewed(gen):
    review_fn, calls = counting_reviewer([passed()])
    review(gen, "There are 8,000 samples.", "How many samples are in the dataset?", review_fn)
    assert len(calls) == 1


def test_answers_that_used_a_tool_are_not_affected(gen):
    review_fn, calls = counting_reviewer([passed()])
    review(gen, "The dataset does not contain that.", "What is the capital of Australia?",
           review_fn, tool_log=[("pandas_sandbox", "df.shape", "(7797, 618)")])
    assert len(calls) == 1


def test_pdf_path_without_schema_never_uses_the_new_skips(gen):
    review_fn, calls = counting_reviewer([passed()])
    review(gen, "The document does not contain that.", "What is the capital of Australia?",
           review_fn, schema_text=None)
    assert len(calls) == 1


def test_flags_off_bring_back_the_reviewer(gen, monkeypatch):
    monkeypatch.setattr(settings, "reviewer_skip_declines", False)
    monkeypatch.setattr(settings, "reviewer_skip_schema_answers", False)
    review_fn, calls = counting_reviewer([passed(), passed()])
    review(gen, "I can only answer questions about the uploaded dataset.", "What is the capital of Australia?", review_fn)
    review(gen, "There are 7,797 samples.", "How many samples are in the dataset?", review_fn)
    assert len(calls) == 2


def test_unverifiable_verdict_ships_with_the_note(gen):
    review_fn, _ = counting_reviewer([passed(inconclusive=True)])
    answer, _ = review(gen, "f2 rises with class.", "Does f2 rise with class?", review_fn,
                       tool_log=[("pandas_sandbox", "df.corr()", "0.4")])
    assert answer == "f2 rises with class." + UNVERIFIED_NOTE


def test_unverifiable_note_can_be_switched_off(gen, monkeypatch):
    monkeypatch.setattr(settings, "reviewer_flag_unverifiable", False)
    review_fn, _ = counting_reviewer([passed(inconclusive=True)])
    answer, _ = review(gen, "f2 rises with class.", "Does f2 rise with class?", review_fn,
                       tool_log=[("pandas_sandbox", "df.corr()", "0.4")])
    assert answer == "f2 rises with class."


def test_default_budget_starts_small_and_is_earned_once(monkeypatch):
    monkeypatch.setattr(settings, "gateway_base_calls_per_request", 5)
    monkeypatch.setattr(settings, "gateway_max_calls_per_request", 8)
    gateway_client.start_call_budget()
    assert gateway_client.calls_left() == 5
    assert gateway_client.earn_more_calls("test") is True
    assert gateway_client.calls_left() == 8
    assert gateway_client.earn_more_calls("test") is False


def test_explicit_budget_is_fixed():
    gateway_client.start_call_budget(3)
    assert gateway_client.earn_more_calls("test") is False
    assert gateway_client.calls_left() == 3


def test_failed_review_earns_the_calls_for_a_revision(gen, monkeypatch):
    monkeypatch.setattr(settings, "gateway_base_calls_per_request", 5)
    monkeypatch.setattr(settings, "gateway_max_calls_per_request", 8)
    gateway_client.start_call_budget()
    gateway_client._budget_var.get().used = 4
    review_fn, _ = counting_reviewer([
        ReviewResult(passed=False, feedback="wrong column", iterations=1, tool_calls=0), passed(),
    ])

    async def fixed_loop(*a, **k):
        return "fixed", "final_answer"

    gen._run_loop = fixed_loop
    steps = []
    answer, revisions = review(gen, "draft", "What is the mean of f2?", review_fn,
                               tool_log=[("t", "i", "r")], steps=steps)
    assert (answer, revisions) == ("fixed", 1)
    assert ("budget_raised", {"reason": "review_failed", "calls_left": 4}) in steps


def test_tool_error_earns_more_calls(gen, monkeypatch):
    monkeypatch.setattr(settings, "gateway_base_calls_per_request", 2)
    monkeypatch.setattr(settings, "gateway_max_calls_per_request", 4)
    gen._run_tool_safely = lambda name, raw: (raw, "Error executing Pandas code: KeyError 'x'")
    steps = [
        {"content": None, "tool_calls": [{"id": "1", "function": {"name": "t", "arguments": '{"code": "a"}'}}]},
        {"content": "Fixed answer."},
    ]

    async def fake_complete(**kwargs):
        gateway_client._budget_var.get().used += 1
        return steps.pop(0)

    monkeypatch.setattr(gateway_client, "complete", fake_complete)
    gateway_client.start_call_budget()
    answer, reason = run(gen._run_loop(
        [{"role": "user", "content": "q"}], [{"type": "function"}], "conv", "user", None, None, [],
    ))
    assert (answer, reason) == ("Fixed answer.", "final_answer")
    assert gateway_client._budget_var.get().limit == 4


def test_pdf_non_answer_is_sent_back_without_a_reviewer_call(gen):
    gen.tools = []
    drafts = [("Exit load", "final_answer"), ("The exit load is 2% before 1 year.", "final_answer")]

    async def fake_loop(*a, **k):
        return drafts.pop(0)

    class Reviewer:
        calls = []

        async def review(self, question, draft_answer, tool_log, **kwargs):
            self.calls.append(draft_answer)
            return passed()

    gen._run_loop = fake_loop
    reviewer = Reviewer()

    async def collect():
        return [t async for t in gen.generate_agentic_rag_stream(
            "What is the exit load?", "conv", reviewer=reviewer)]

    tokens = run(collect())
    assert "".join(t for t in tokens if not t.startswith("__")).strip() == "The exit load is 2% before 1 year."
    assert reviewer.calls == ["The exit load is 2% before 1 year."]
