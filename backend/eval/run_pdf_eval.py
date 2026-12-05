import json
import os
import sys
import time
from datetime import datetime

import httpx
from groq import Groq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import eval as live
from config import settings
from core.eval_runs import EVAL_SETS, meta_from_env, scored_questions, write_run

PDF_PATH = os.getenv("EVAL_PDF") or os.path.join(HERE, "Leaflet - HDFC International Funds - GIFT Outbound Retail - Class B.pdf")
DATASET_PATH = os.getenv("EVAL_DATASET") or os.path.join(HERE, "golden_dataset.json")
NEW_RESULTS_PATH = os.path.join(HERE, "eval_results.json")
EVAL_SET_ID = os.getenv("EVAL_SET_ID") or "pdf_hdfc_live_v1"
PAUSE_S = 5
MAX_CONSECUTIVE_429 = 3
COOLDOWN_429_S = 60
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

groq_client = Groq(api_key=settings.groq_api_key)


def upload_pdf_and_wait(client, pdf_path):
    name = os.path.basename(pdf_path)
    try:
        with open(pdf_path, "rb") as fh:
            r = client.post(f"{live.BASE}/upload", files=[("files", (name, fh, "application/pdf"))])
    except httpx.HTTPError as e:
        print("upload error:", e)
        return False
    if r.status_code != 200:
        print("upload status:", r.status_code)
        return False
    for _ in range(100):
        try:
            status = client.get(f"{live.BASE}/documents").json().get(name)
        except (httpx.HTTPError, ValueError):
            print("documents poll failed, retrying")
            status = None
        if status == "ready":
            return True
        if status == "failed":
            return False
        time.sleep(3)
    return False


def reset_session(client):
    try:
        r = client.post(f"{live.BASE}/reset")
        print("session reset:", r.status_code)
    except httpx.HTTPError as e:
        print("reset error:", e)


def retrieved_passages(trace):
    if not trace:
        return []
    return [
        str((s.get("data") or {}).get("result", ""))
        for s in trace["steps"]
        if s["type"].endswith("tool_output") and (s.get("data") or {}).get("tool_name") == "search_documents"
    ]


def score_with_llm(question: str, ground_truth: str, actual_answer: str, passages: list) -> dict:
    context = "\n\n".join(passages)

    prompt = f"""You are an evaluation judge for a RAG system.
Question:{question}
Ground Truth Answer:{ground_truth}
Generated Answer:{actual_answer}
Retrieved Context:{context}

Score the following 4 metrics from 0.0 to 1.0:
1. Faithfulness - is every claim in the generated answer supported by the retrieved context?
   IMPORTANT: If the generated answer correctly says the information is not in the document,
   and the context indeed lacks that information, score Faithfulness as 1.0.
2. Answer Relevancy - does the generated answer actually address the question asked?
   IMPORTANT: If the question asks about something not in the document and the answer
   correctly states this, score Answer Relevancy as 1.0.
3. Context Precision - were the retrieved chunks relevant to the question?
4. Context Recall - did the retrieved chunks contain enough information to answer completely?
   IMPORTANT: If the document genuinely does not contain the answer, score Context Recall as 1.0.

Return ONLY a JSON object like this, nothing else:

{{
    "faithfulness":0.0,
    "answer_relevancy":0.0,
    "context_precision":0.0,
    "context_recall":0.0
}}"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        scores = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"\nJSON Parse Error: {e}")
        print(f"Raw response: {raw[:200]}...")
        scores = {m: 0.0 for m in METRICS}

    return scores


def run_question(client, item, qid, run_id):
    question = item["question"]
    request_id = f"{run_id}-{qid}"
    result = live.ask(client, question, request_id)
    trace = live.get_trace(client, question)
    passages = retrieved_passages(trace)
    record = {
        "id": qid,
        "question": question,
        "ground_truth": item["ground_truth"],
        "request_id": request_id,
        "answer": result["answer"],
        "error": result["error"],
        "total_ms": result["total_ms"],
        "searches": len(passages),
        "summary": live.summarize(trace) if trace else None,
        "status": "ran",
        "scores": None,
    }
    for key in ("category", "answerable", "in_text_layer", "pages"):
        if key in item:
            record[key] = item[key]
    error = result["error"]
    if error is not None and "429" in error:
        record["status"] = "not_run"
    elif error is None:
        record["scores"] = score_with_llm(question, item["ground_truth"], result["answer"], passages)
    return record


def run_all_evals(client, golden_data, run_id):
    results = []
    streak = 0
    for i, item in enumerate(golden_data, 1):
        qid = item.get("id") or f"q{i:02d}"
        rec = run_question(client, item, qid, run_id)
        results.append(rec)
        s = rec["scores"]
        calls = rec["summary"]["total_calls"] if rec["summary"] else None
        if s:
            print(f"{i}/{len(golden_data)} {qid} | calls: {calls} | searches: {rec['searches']} | "
                  f"F {s['faithfulness']:.2f} R {s['answer_relevancy']:.2f} "
                  f"P {s['context_precision']:.2f} C {s['context_recall']:.2f}")
        else:
            print(f"{i}/{len(golden_data)} {qid} | status: {rec['status']} | error: {rec['error']}")
        if rec["error"] and "429" in str(rec["error"]):
            streak += 1
            if streak >= MAX_CONSECUTIVE_429:
                print("stopping: rate limited repeatedly")
                break
            time.sleep(COOLDOWN_429_S)
        else:
            streak = 0
        time.sleep(PAUSE_S)
    return results


def averages_of(results):
    scored = [r for r in results if r["scores"]]
    if not scored:
        return {}
    return {m: sum(r["scores"][m] for r in scored) / len(scored) for m in METRICS}


def report(results, averages):
    print(f"\n{'=' * 60}\nPDF live eval - {len(results)} questions, "
          f"{sum(1 for r in results if r['scores'])} scored\n{'=' * 60}")
    for metric, value in averages.items():
        print(f"  {metric:<22} {value:.3f}  {'#' * int(value * 20)}")
    live.summarize_calls([r for r in results if r["status"] == "ran"])


def build_config():
    return {
        "pipeline": "live app: POST /query/stream -> generate_agentic_rag_stream",
        "base_url": live.BASE,
        "search_tool": {"retrieve_top_k": 30, "rerank_top_k": 15},
        "chunker": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap},
        "embedding_model": settings.jina_embed_model,
        "retriever_alpha": settings.retriever_alpha,
        "reranker_model": settings.jina_rerank_model,
        "judge_model": "openai/gpt-oss-120b",
    }


def save_results(results, averages, run_id):
    config = build_config()
    with open(NEW_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.utcnow().isoformat(), "run_id": run_id, "config": config,
                   "averages": averages, "per_question": results}, f, indent=2, ensure_ascii=False)
    print(f"Saved run to {NEW_RESULTS_PATH}")
    scored = [r for r in results if r["scores"]]
    if not scored:
        print("nothing scored, no run file written")
        return
    name, notes, changes = meta_from_env("PDF live eval")
    path = write_run(
        name=name,
        eval_set_id=EVAL_SET_ID,
        averages=averages,
        questions=scored_questions(scored, lambda i, q: q["id"]),
        config=config,
        config_changes=changes,
        notes=notes,
        question_count=len(results),
    )
    print(f"Saved run file to {path}")


def main():
    if EVAL_SET_ID not in EVAL_SETS:
        print(f"unknown EVAL_SET_ID {EVAL_SET_ID!r}, known: {', '.join(EVAL_SETS)}")
        return
    if not os.path.isfile(PDF_PATH):
        print("PDF not found:", PDF_PATH)
        return
    with open(DATASET_PATH, encoding="utf-8") as f:
        golden_data = json.load(f)
    run_id = "pdf-" + datetime.now().strftime("%Y%m%d%H%M%S")
    print("run id:", run_id, "| base:", live.BASE)
    print("eval set:", EVAL_SET_ID, "| pdf:", os.path.basename(PDF_PATH), "| dataset:", os.path.basename(DATASET_PATH))
    results = []
    with httpx.Client(timeout=180) as client:
        print("backend awake:", live.wake_up(client, live.BASE))
        print("gateway awake:", live.wake_up(client, live.GATEWAY_URL))
        if not live.create_session(client):
            print("session failed, stopping")
            return
        try:
            if not upload_pdf_and_wait(client, PDF_PATH):
                print("upload failed, stopping")
                return
            results = run_all_evals(client, golden_data, run_id)
        finally:
            reset_session(client)
    averages = averages_of(results)
    report(results, averages)
    save_results(results, averages, run_id)


if __name__ == "__main__":
    main()
