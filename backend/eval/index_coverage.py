import argparse
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from rank_bm25 import BM25Okapi
from core.chunker import TextChunker
from core.extractors.pdf_extractor import PDFExtractor
from core.text_tokens import tokenize

PDF = BACKEND / "eval" / "Leaflet - HDFC International Funds - GIFT Outbound Retail - Class B.pdf"
GOLDEN = BACKEND / "eval" / "golden_dataset.json"
TOP_K = 5

FACTS = {
    0: ["USD 5000", "USD 500"],
    1: ["before 1 year", "2%"],
    2: ["after 2 years", "Nil"],
    3: ["United States Dollar"],
    4: ["Class B", "1.00%"],
    5: ["Developed Markets", "11.5"],
    6: ["Emerging Markets", "10.1"],
    7: ["Nifty 50", "-14.3"],
    8: ["23 Developed Markets", "1,200+"],
    9: ["24 Emerging Markets", "1,100+"],
    10: ["No Lock-in"],
    11: ["MSCI World Index"],
    12: ["IFSCA/FME/III/2023-24/073"],
    13: ["not guaranteeing"],
}


def has_fact(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return all(n.lower() in low for n in needles)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=str(PDF))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    questions = json.loads(GOLDEN.read_text(encoding="utf-8"))
    pages = PDFExtractor().extract(args.pdf).pages
    chunks = TextChunker().chunk_pages(pages)
    texts = [c["text"] for c in chunks]
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    indexed, found = 0, 0
    for qid, needles in FACTS.items():
        in_index = any(has_fact(t, needles) for t in texts)
        scores = bm25.get_scores(tokenize(questions[qid]["question"]))
        top = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:TOP_K]
        in_top = any(has_fact(texts[i], needles) for i in top)
        indexed += in_index
        found += in_top
        if args.verbose or not in_top:
            print(f"Q{qid:<2} indexed={'Y' if in_index else 'N'} bm25@{TOP_K}={'Y' if in_top else 'N'}  {questions[qid]['question']}")
    print(f"chunks={len(texts)}  facts indexed {indexed}/{len(FACTS)}  bm25 recall@{TOP_K} {found}/{len(FACTS)}")


if __name__ == "__main__":
    main()
