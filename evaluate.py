"""Calibrate the threshold and measure answer behaviour on your own documents.

python evaluate.py calibrate      # retrieval only, no Groq calls
python evaluate.py run            # full pipeline, paced for the Groq free tier
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import chatbot
from config import load_settings
from embeddings import get_embedder
from vector_store import VectorStore

CASES = Path(__file__).parent / "tests" / "eval_questions.json"


def calibrate() -> None:
    cfg = load_settings()
    store, model = VectorStore.load(cfg.index_dir, cfg.embedding_model), get_embedder(cfg.embedding_model)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    scored = []
    for case in cases:
        found = store.search(model.encode([case["question"]])[0], 1)
        scored.append((found[0][1] if found else 0.0, case["category"], case["question"]))
    for score, category, question in sorted(scored, reverse=True):
        print(f"{score:.3f}  {category:12} {question}")
    print("\nthreshold  relevant kept  irrelevant blocked")
    good = [s for s, c, _ in scored if c in ("relevant", "partial")]
    bad = [s for s, c, _ in scored if c == "irrelevant"]
    for t in [x / 100 for x in range(15, 66, 5)]:
        print(f"{t:8.2f}  {sum(s >= t for s in good):6}/{len(good):<6}  {sum(s < t for s in bad):8}/{len(bad)}")
    print("Choose the highest threshold that still keeps all relevant questions.")


def run(pause: float = 30.0) -> None:
    cfg = load_settings()
    store, model = VectorStore.load(cfg.index_dir, cfg.embedding_model), get_embedder(cfg.embedding_model)
    llm = chatbot.make_groq_llm(cfg)
    expected = {"relevant": {"answered"}, "irrelevant": {"not_found"}, "unsupported": {"not_found"},
                "ambiguous": {"clarify", "not_found"}, "partial": {"partial"}}
    results = []
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        answer = chatbot.answer_question(case["question"], store, model, lambda: llm, cfg)
        ok = answer.status in expected[case["category"]]
        results.append({**case, "got": answer.status, "passed": ok,
                        "answer": answer.text, "sources": answer.sources})
        print("PASS" if ok else "FAIL", case["category"], "->", answer.status, "|", case["question"])
        time.sleep(pause)
    Path("eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{sum(r['passed'] for r in results)}/{len(results)} behaved as expected. "
          "Now read eval_results.json and check each answer against the cited page.")


if __name__ == "__main__":
    {"calibrate": calibrate, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "calibrate"]()
