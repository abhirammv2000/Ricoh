"""Does the optional cross-encoder reranker help at 10,000 documents, and what does it cost in time?

    python -m eval.rerank_eval                      # writes eval/rerank_eval.json, about half an hour on a laptop CPU

Needs the index from eval/scale_corpus.py and requirements-reranker.txt. No language model is called, so it is free.
Every setting sees the same questions, so they are compared question by question.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from math import comb
from pathlib import Path
from typing import Any

from eval.scale_corpus import SCALE_DIR
from eval.scale_eval import DEPTHS, distinct_documents, load_questions, timings
from src.config import PROJECT_ROOT, RERANK_CANDIDATE_POOL, RETRIEVAL_FINAL_K, RETRIEVAL_TOP_K
from src.retriever import HybridRetriever, _get_reranker

OUT = PROJECT_ROOT / "eval" / "rerank_eval.json"
WIDE_TOP_K, WIDE_POOL = 30, 50


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact p-value for the questions on which two settings disagree."""
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2**n) if n else 1.0


def first_hit(question: dict, chunks: list[dict[str, Any]]) -> int | None:
    """The rank of the first accepted document, counting documents and not chunks."""
    names = distinct_documents(chunks)
    return next((rank for rank, name in enumerate(names, start=1) if name in question["expected_sources"]), None)


def measure(index_dir: Path, per_set: int) -> dict[str, Any]:
    retriever, reranker = HybridRetriever(persist_dir=index_dir), _get_reranker(True)
    out: dict[str, Any] = {"documents": len(retriever.document_names()), "sets": {}}

    def fused(text: str, top_k: int, final_k: int) -> list[dict[str, Any]]:
        return retriever.retrieve(text, top_k=top_k, final_k=final_k, rerank=False)

    def score(text: str, chunks: list[dict[str, Any]]) -> list[float]:
        return list(reranker.predict([(text, c["text"]) for c in chunks], show_progress_bar=False))

    for name, questions in load_questions(SCALE_DIR).items():
        sample = random.Random(7).sample(questions, min(per_set, len(questions)))
        ranks: dict[str, list[int | None]] = {}
        in_pool = {"narrow": 0, "wide": 0}
        for q in sample:
            text = q["question"]
            narrow = fused(text, RETRIEVAL_TOP_K, RERANK_CANDIDATE_POOL)
            wide = fused(text, WIDE_TOP_K, WIDE_POOL)
            chunks = {c["id"]: c for c in narrow + wide}
            scores = dict(zip(chunks, score(text, list(chunks.values())), strict=True))

            best_first = sorted(scores, key=scores.get, reverse=True)

            def reranked(pool: list[dict], order: list[str] = best_first) -> list[dict]:
                by_id = {c["id"]: c for c in pool}
                return [by_id[i] for i in order if i in by_id][:RETRIEVAL_FINAL_K]

            for setting, result in {
                "no reranker": fused(text, RETRIEVAL_TOP_K, RETRIEVAL_FINAL_K),
                f"reranker, best of {RERANK_CANDIDATE_POOL}": reranked(narrow),
                f"reranker, best of {WIDE_POOL}": reranked(wide),
            }.items():
                ranks.setdefault(setting, []).append(first_hit(q, result))
            in_pool["narrow"] += first_hit(q, narrow) is not None
            in_pool["wide"] += first_hit(q, wide) is not None

        base = ranks["no reranker"]
        rows = {}
        for setting, found in ranks.items():
            row: dict[str, Any] = {f"@{d}": round(sum(r is not None and r <= d for r in found) / len(sample), 3)
                                   for d in DEPTHS}
            for depth in (1, 5):
                hit = [r is not None and r <= depth for r in found]
                was = [r is not None and r <= depth for r in base]
                better = sum(h and not w for h, w in zip(hit, was, strict=True))
                worse = sum(w and not h for h, w in zip(hit, was, strict=True))
                row[f"vs none @{depth}"] = {"better": better, "worse": worse, "p": round(sign_test(better, worse), 4)}
            rows[setting] = row
        out["sets"][name] = {
            "questions": len(sample),
            "settings": rows,
            "right document in the pool": {k: round(v / len(sample), 3) for k, v in in_pool.items()},
        }
        print(name, json.dumps(out["sets"][name], indent=1), flush=True)

    texts = [q["question"] for q in random.Random(8).sample(load_questions(SCALE_DIR)["techqa"], 20)]
    pools = {t: fused(t, WIDE_TOP_K, WIDE_POOL) for t in texts}
    out["rerank_time"] = {
        str(n): timings(lambda t, n=n: score(t, pools[t][:n]), texts)
        for n in (RERANK_CANDIDATE_POOL, WIDE_POOL)
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=Path, default=SCALE_DIR / "index")
    parser.add_argument("--n", type=int, default=200, help="questions per set")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    started = time.time()
    result = measure(args.index, args.n)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["rerank_time"]), f"{time.time() - started:.0f} s")
