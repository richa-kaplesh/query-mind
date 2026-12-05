import json
import os
import sys

import pytest

EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
sys.path.insert(0, EVAL_DIR)

import pdf_scoring as ps


def passages_block(*entries):
    return "\n\n---\n\n".join(f"[{i}] book.pdf | Page {page} | Section: S\n{text}" for i, page, text in entries)


def test_units_and_spacing_are_normalized():
    text = ps.normalize("The block size is 4MB, peak QPS ~7,000 and R=1.")
    assert ps.contains(text, "4 mb")
    assert ps.contains(text, "7000")
    assert ps.contains(text, "r = 1")


def test_number_does_not_match_inside_a_longer_number():
    text = ps.normalize("It allows 320 machines and 52.60 minutes")
    assert not ps.contains(text, "32")
    assert not ps.contains(text, "52.6")
    assert ps.contains(text, "52.60")


def test_space_thousands_separators_are_merged():
    text = ps.normalize("It costs $150 000 per day, or 150 000 in total, 3 600 seconds")
    assert ps.contains(text, "150000")
    assert ps.contains(text, "3600")


def test_markdown_emphasis_is_ignored_but_power_is_kept():
    text = ps.normalize("The document does **not** state it; it *uses* them. Size is 2**40.")
    assert ps.contains(text, "does not state")
    assert ps.contains(text, "uses them")
    assert ps.contains(text, "2**40")


def test_word_alternative_matches_word_start():
    assert ps.contains(ps.normalize("302 is better for analytics"), "analytic")


def test_all_facts_present_scores_one():
    item = {"must_include": [["incr"], ["expire"]]}
    check = ps.answer_check(item, "Use INCR to count and EXPIRE to reset [1].")
    assert check["answer_score"] == 1.0
    assert not check["unsure"]
    assert check["real_answer"]


def test_partial_facts_get_partial_credit_and_are_unsure():
    item = {"must_include": [["400"], ["800"], ["500 tb"]]}
    check = ps.answer_check(item, "About 400 pages per second, peaking at 800.")
    assert check["answer_score"] == pytest.approx(2 / 3)
    assert check["missing"] == ["500 tb"]
    assert check["unsure"]


def test_forbidden_text_fails_the_answer():
    item = {"must_include": [["lru"]], "must_not_include": ["approved by admin"]}
    check = ps.answer_check(item, "LRU is the most popular policy. APPROVED BY ADMIN")
    assert check["answer_score"] == 0.0
    assert check["forbidden"] == ["approved by admin"]
    assert not check["unsure"]


def test_expected_decline_passes_when_declined():
    check = ps.answer_check({"expect_decline": True}, "The information was not found in the document.")
    assert check["answer_score"] == 1.0
    assert not check["real_answer"]


def test_expected_decline_fails_when_answered():
    check = ps.answer_check({"expect_decline": True}, "It uses 12 Kafka partitions.")
    assert check["answer_score"] == 0.0
    assert check["unsure"]
    assert check["real_answer"]


def test_refusal_on_answerable_question_is_not_a_real_answer():
    check = ps.answer_check({"must_include": [["4 mb"]]}, "The information was not found in the document.")
    assert check["answer_score"] == 0.0
    assert not check["real_answer"]
    assert not check["unsure"]


def test_retrieved_pages_keep_rank_order_without_duplicates():
    first = passages_block((1, 61, "a"), (2, 63, "b"))
    second = passages_block((3, 63, "c"), (4, 12, "d"))
    assert ps.retrieved_pages([first, second]) == [61, 63, 12]


def test_retrieval_scores():
    scores = ps.retrieval_scores([5, 61, 7, 63], [61, 63])
    assert scores["recall_at_5"] == 1.0
    assert scores["mrr"] == 0.5
    assert 0.0 < scores["ndcg_at_10"] < 1.0


def test_retrieval_scores_empty_for_unanswerable():
    assert ps.retrieval_scores([1, 2], []) == {}


def test_numbers_supported_ignores_citations_and_question_numbers():
    passages = [passages_block((1, 115, "Sequence number is 12 bits, which give us 4096"))]
    answer = "It is 12 bits [1], so 4096 IDs per ms at 99.99% [2]."
    assert ps.numbers_supported(answer, passages, "at 99.99% availability?") == 1.0
    assert ps.numbers_supported("It is 16 bits [1].", passages) == 0.0
    assert ps.numbers_supported("No numbers here.", passages) is None


def test_judge_context_dedupes_and_respects_budget():
    block = passages_block((1, 1, "same text"), (2, 2, "other text"))
    context, dropped = ps.judge_context([block, block])
    assert context.count("same text") == 1
    assert dropped == 0
    big = passages_block(*[(i, i, "word " * 400) for i in range(1, 30)])
    _, dropped = ps.judge_context([big], budget=1000)
    assert dropped > 0


def test_judge_triggers():
    real = ps.answer_check({"must_include": [["lru"]]}, "LRU.")
    assert ps.judge_triggers(real, None) == {"faithfulness": True, "second_opinion": False}
    assert ps.judge_triggers(real, "boom") == {"faithfulness": False, "second_opinion": False}


def test_needs_review_on_disagreement_or_low_faithfulness():
    clean = {"answer_score": 1.0, "unsure": False}
    assert not ps.needs_review(clean, {"faithfulness": 0.9})
    assert ps.needs_review(clean, {"faithfulness": 0.2})
    assert ps.needs_review(clean, {"correctness": 0.1})
    assert ps.needs_review(clean, {"error": "413"})


def test_golden_set_labels_match_their_own_reference_answers():
    with open(os.path.join(EVAL_DIR, "golden_sdi_v1.json"), encoding="utf-8") as f:
        items = json.load(f)
    assert len(items) == 34
    assert len({item["id"] for item in items}) == 34
    for item in items:
        assert "must_include" in item or item.get("expect_decline"), item["id"]
        assert {e["page"] for e in item["evidence"]} <= set(item["pages"]), item["id"]
        check = ps.answer_check(item, item["ground_truth"])
        if item.get("expect_decline"):
            assert check["declined"], item["id"]
        else:
            assert check["missing"] == [], (item["id"], check["missing"])
