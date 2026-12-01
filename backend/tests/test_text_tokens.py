import numpy as np
from core.indexer import Indexer
from core.retriever import HybridRetriever
from core.text_tokens import tokenize


def test_punctuation_does_not_stick_to_words():
    assert tokenize("Revenue, fund? load!") == ["revenue", "fund", "load"]


def test_ligatures_and_case_are_normalised():
    assert tokenize("Con\ufb01rm BENE\ufb01T") == ["confirm", "benefit"]


def test_decimals_and_thousands_stay_one_token():
    assert tokenize("11.5% and 1,200+ constituents") == ["11.5", "and", "1,200", "constituents"]


def test_keyword_search_matches_a_word_next_to_punctuation():
    indexer = Indexer(dimension=2)
    indexer.index([
        {"text": "The exit load is 2%, see notes.", "embedding": [1.0, 0.0]},
        {"text": "Disclaimer text about markets.", "embedding": [0.0, 1.0]},
        {"text": "Another unrelated passage here.", "embedding": [0.0, 1.0]},
    ])
    retriever = HybridRetriever(indexer=indexer, alpha=0.0)
    results = retriever.retrieve("load?", np.array([0.0, 1.0]), top_k=1)
    assert results[0]["text"].startswith("The exit load")


def test_keyword_search_matches_ligature_text():
    indexer = Indexer(dimension=2)
    indexer.index([
        {"text": "You may bene\ufb01t from global growth.", "embedding": [1.0, 0.0]},
        {"text": "Something else entirely.", "embedding": [0.0, 1.0]},
        {"text": "A third passage.", "embedding": [0.0, 1.0]},
    ])
    retriever = HybridRetriever(indexer=indexer, alpha=0.0)
    results = retriever.retrieve("benefit", np.array([0.0, 1.0]), top_k=1)
    assert "global growth" in results[0]["text"]
