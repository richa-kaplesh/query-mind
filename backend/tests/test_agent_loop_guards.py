import asyncio

import pytest

from core import gateway_client
from core.generator import Generator


def run(coro):
    return asyncio.run(coro)


def wants(call_id, raw_args):
    return {
        "content": None,
        "tool_calls": [{"id": call_id, "function": {"name": "t", "arguments": raw_args}}],
        "model_used": "m",
    }


@pytest.fixture
def script(monkeypatch):
    calls = []

    def install(*steps):
        steps = list(steps)

        async def fake_complete(**kwargs):
            calls.append(kwargs)
            return steps.pop(0)

        monkeypatch.setattr(gateway_client, "complete", fake_complete)
        return calls

    return install


@pytest.fixture
def gen():
    g = Generator.__new__(Generator)
    g.tools = []
    g.runs = []

    def fake_tool(name, raw):
        g.runs.append(raw)
        return ("input", "60000.0")

    g._run_tool_safely = fake_tool
    return g


def loop(g):
    tool_log = []
    answer, reason = run(g._run_loop(
        [{"role": "user", "content": "q"}], [{"type": "function"}], "conv", "user",
        None, None, tool_log,
    ))
    return answer, reason, tool_log


@pytest.mark.parametrize("second", [
    '{"code": "result = 1"}',
    '{"code":"result = 1"}',
    '{ "code" : "result = 1" }',
    '{"code": "result = 1\\n"}',
    '{"code": "  result = 1"}',
])
def test_same_call_with_different_spacing_is_a_repeat(gen, script, second):
    calls = script(wants("1", '{"code": "result = 1"}'), wants("2", second), {"content": "Forced: 60000."})
    answer, reason, tool_log = loop(gen)
    assert reason == "repeated_tool_call"
    assert answer == "Forced: 60000."
    assert len(gen.runs) == 1
    assert len(tool_log) == 1
    assert len(calls) == 3


def test_key_order_does_not_matter(gen, script):
    script(
        wants("1", '{"code": "result = 1", "note": "a"}'),
        wants("2", '{"note": "a", "code": "result = 1"}'),
        {"content": "Forced."},
    )
    _, reason, _ = loop(gen)
    assert reason == "repeated_tool_call"


def test_different_code_is_not_a_repeat(gen, script):
    script(
        wants("1", '{"code": "result = 1"}'),
        wants("2", '{"code": "result = 2"}'),
        {"content": "Done.", "tool_calls": None},
    )
    answer, reason, _ = loop(gen)
    assert reason == "final_answer"
    assert answer == "Done."
    assert len(gen.runs) == 2


def test_inner_spaces_in_code_still_count_as_different(gen, script):
    script(
        wants("1", '{"code": "result = df[\'a b\']"}'),
        wants("2", '{"code": "result = df[\'ab\']"}'),
        {"content": "Done.", "tool_calls": None},
    )
    _, reason, _ = loop(gen)
    assert reason == "final_answer"
    assert len(gen.runs) == 2


def test_broken_json_falls_back_to_the_raw_string(gen, script):
    script(
        wants("1", "{code: result = 1"),
        wants("2", "{code: result = 1"),
        {"content": "Forced."},
    )
    _, reason, _ = loop(gen)
    assert reason == "repeated_tool_call"
    assert len(gen.runs) == 1


@pytest.mark.parametrize("raw, expected", [
    ('{"code":"x"}', '{"code": "x"}'),
    ('{"b": 1, "a": " y "}', '{"a": "y", "b": 1}'),
    ("not json", "not json"),
    ("[1, 2]", "[1, 2]"),
])
def test_call_key(raw, expected):
    assert Generator._call_key(raw) == expected
