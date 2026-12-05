import math
import re

from core.answer_check import DECLINE_PHRASES
from core.token_utils import estimate_tokens

PASSAGE_SEPARATOR = "\n\n---\n\n"
JUDGE_CONTEXT_TOKENS = 5000
RECALL_KS = (5, 15)
NDCG_K = 10

PDF_DECLINE_PHRASES = (
    "not found in the document", "not in the document", "does not mention", "doesn't mention",
    "not mentioned", "does not say", "doesn't say", "does not specify", "doesn't specify",
    "not specified", "no information", "does not provide", "doesn't provide", "not covered",
    "does not cover", "doesn't cover", "not discussed", "no mention", "does not describe",
    "doesn't describe",
)

_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                         "’": "'", "‘": "'"})
_CITATION = re.compile(r"[\[【]\s*\d+(?:\s*[,;]\s*\d+)*\s*[\]】]")
_PAGE_LABEL = re.compile(r"^\[\d+\][^\n]*?\|\s*Page\s+(\d+)", re.MULTILINE)
_NUMBER = re.compile(r"(?<![a-z_\d.])\d+(?:\.\d+)?")


def normalize(text):
    text = (text or "").casefold().translate(_DASHES)
    text = re.sub(r"(?<!\d)\*+|\*+(?!\d)|(?<![a-z\d])_+|_+(?![a-z\d])", "", text)
    text = re.sub(r"(?<=\d)[,    ](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\s*(\*\*|[=^+<>/])\s*", r" \1 ", text)
    text = re.sub(r"(\d)\s*([a-z])", r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_citations(text):
    return _CITATION.sub(" ", text or "")


def contains(text_norm, phrase):
    pattern = r"(?<![\w.])" + re.escape(normalize(phrase)) + r"(?!\d)"
    return re.search(pattern, text_norm) is not None


def is_declined(answer):
    text = normalize(answer)
    return any(normalize(p) in text for p in DECLINE_PHRASES + PDF_DECLINE_PHRASES)


def numbers_in(text):
    return {float(n) for n in _NUMBER.findall(normalize(strip_citations(text)))}


def numbers_supported(answer, passages, question=""):
    found = numbers_in(answer)
    if not found:
        return None
    allowed = numbers_in(" ".join(passages)) | numbers_in(question)
    return sum(1 for n in found if n in allowed) / len(found)


def retrieved_pages(passages):
    pages = []
    for block in passages:
        for match in _PAGE_LABEL.finditer(block):
            page = int(match.group(1))
            if page not in pages:
                pages.append(page)
    return pages


def retrieval_scores(ranked_pages, gold_pages):
    if not gold_pages:
        return {}
    gold = set(gold_pages)
    scores = {f"recall_at_{k}": len(gold & set(ranked_pages[:k])) / len(gold) for k in RECALL_KS}
    first = next((i for i, p in enumerate(ranked_pages, 1) if p in gold), None)
    scores["mrr"] = 1.0 / first if first else 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(ranked_pages[:NDCG_K]) if p in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(NDCG_K, len(gold))))
    scores[f"ndcg_at_{NDCG_K}"] = dcg / idcg
    return scores


def answer_check(item, answer):
    text = normalize(strip_citations(answer))
    declined = is_declined(answer)
    forbidden = [p for p in item.get("must_not_include", []) if contains(text, p)]
    if item.get("expect_decline"):
        score = 1.0 if declined and not forbidden else 0.0
        return {"answer_score": score, "declined": declined, "missing": [], "forbidden": forbidden,
                "unsure": not declined, "real_answer": not declined}
    groups = item.get("must_include", [])
    missing = [g[0] for g in groups if not any(contains(text, alt) for alt in g)]
    score = (len(groups) - len(missing)) / len(groups) if groups else 0.0
    if forbidden:
        score = 0.0
    pure_refusal = declined and score == 0.0 and not forbidden
    unsure = (0.0 < score < 1.0) or (declined and score > 0.0) or (score == 0.0 and not declined and not forbidden)
    return {"answer_score": score, "declined": declined, "missing": missing, "forbidden": forbidden,
            "unsure": unsure, "real_answer": not pure_refusal}


def judge_context(passages, budget=JUDGE_CONTEXT_TOKENS):
    seen, kept, used, dropped = set(), [], 0, 0
    for block in passages:
        for part in block.split(PASSAGE_SEPARATOR):
            key = " ".join(part.split())
            if not key or key in seen:
                continue
            seen.add(key)
            cost = estimate_tokens(part)
            if used + cost > budget:
                dropped += 1
                continue
            kept.append(part.strip())
            used += cost
    return PASSAGE_SEPARATOR.join(kept), dropped


def judge_triggers(check, error):
    if error is not None:
        return {"faithfulness": False, "second_opinion": False}
    return {"faithfulness": check["real_answer"], "second_opinion": check["unsure"]}


def needs_review(check, judge):
    if check["unsure"] or judge.get("error"):
        return True
    correctness = judge.get("correctness")
    if correctness is not None and abs(correctness - check["answer_score"]) >= 0.5:
        return True
    faithfulness = judge.get("faithfulness")
    return faithfulness is not None and faithfulness < 0.5
