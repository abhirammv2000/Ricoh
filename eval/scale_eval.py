"""Measure retrieval on 10,000 documents: does it find the right one, how long does it take, and does anything leak?

Build the corpus and the index first (eval/scale_corpus.py). Nothing here calls a language model, so it is free.

    python -m eval.scale_eval                       # writes eval/scale_eval.{json,md}

Two question sets are used, each with known source documents:
  ricoh   the 100 questions Citera was measured on at 733 documents. The other 9,267 documents are now in the way
  techqa  610 questions real users asked on IBM forums, answered by one support note each. Nothing was tuned on them
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from eval.scale_corpus import NOTE_PREFIX, SCALE_DIR
from src import config
from src.access import Principal
from src.bm25 import top_rows
from src.config import CHROMA_DIR, PROJECT_ROOT, RETRIEVAL_FINAL_K, RETRIEVAL_TOP_K
from src.retriever import HybridRetriever

RICOH_QUESTIONS = PROJECT_ROOT / "eval" / "generated_questions.json"
OUT = PROJECT_ROOT / "eval" / "scale_eval"
DEPTHS = (1, 3, 5)
TIMED_QUERIES = 100


def load_questions(scale_dir: Path) -> dict[str, list[dict]]:
    ricoh = json.loads(RICOH_QUESTIONS.read_text(encoding="utf-8"))["questions"]
    techqa = json.loads((scale_dir / "questions.json").read_text(encoding="utf-8"))
    return {
        "ricoh": [q for q in ricoh if q["expected_sources"]],
        "techqa": [q for q in techqa if q["expected_sources"]],
    }


def distinct_documents(chunks: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(c["source_document"] for c in chunks))


def recall(questions: list[dict], search: Callable[[str], list[dict[str, Any]]]) -> dict[str, float]:
    """How often one of a question's accepted documents is among the first 1, 3 and 5 documents found.

    A Ricoh question can list two documents that each answer it, so finding either counts. This is the definition the
    published 0.94 uses (any_hit in src/eval_harness.py).
    """
    totals = dict.fromkeys(DEPTHS, 0.0)
    for q in questions:
        found = distinct_documents(search(q["question"]))
        for depth in DEPTHS:
            totals[depth] += any(s in found[:depth] for s in q["expected_sources"])
    return {f"@{d}": round(totals[d] / len(questions), 3) for d in DEPTHS}


class RememberedEmbeddings:
    """Embeds each question once. Only for the passes that are not timed, which ask the same questions many times."""

    def __init__(self, embed: Callable[[list[str]], Any]) -> None:
        self._embed, self._seen = embed, {}

    def __call__(self, texts: list[str]) -> list[Any]:
        for text in texts:
            if text not in self._seen:
                self._seen[text] = self._embed([text])[0]
        return [self._seen[text] for text in texts]


def timings(run: Callable[[Any], Any], inputs: list[Any]) -> dict[str, float]:
    run(inputs[0])  # the first call loads things
    taken = []
    for item in inputs:
        started = time.perf_counter()
        run(item)
        taken.append((time.perf_counter() - started) * 1000)
    taken.sort()
    return {"p50_ms": round(statistics.median(taken), 1), "p95_ms": round(taken[int(len(taken) * 0.95) - 1], 1)}


def policy_file(folder: Path, groups: dict[str, list[str]]) -> Path:
    """A policy in the simplest real form: each collection has its own readers."""
    rules = [
        {"documents": [f"{NOTE_PREFIX}*"], "groups": groups["ibm"]},
        {"documents": ["*"], "groups": groups["ricoh"]},
    ]
    path = folder / "policy.json"
    path.write_text(json.dumps({"version": 1, "rules": rules}), encoding="utf-8")
    return path


def measure(index_dir: Path, small_index: Path, scale_dir: Path) -> dict[str, Any]:
    questions = load_questions(scale_dir)
    big = HybridRetriever(persist_dir=index_dir)
    small = HybridRetriever(persist_dir=small_index)
    check = big.check_index()
    if not check.ok:
        raise SystemExit("the index is not usable: " + "; ".join(check.problems))
    embed = big._embed
    big._embed = small._embed = remembered = RememberedEmbeddings(embed)
    everything = [q["question"] for qs in questions.values() for q in qs]
    sample = random.Random(7).sample(everything, min(TIMED_QUERIES, len(everything)))

    def hybrid(r: HybridRetriever, **kw) -> Callable[[str], list[dict]]:
        return lambda text: r.retrieve(text, top_k=RETRIEVAL_TOP_K, final_k=RETRIEVAL_FINAL_K, **kw)

    out: dict[str, Any] = {
        "machine": f"{platform.processor()}, {platform.system()}",
        "documents": len(big.document_names()),
        "chunks": big.index_size,
        "vectors_mb": round(big._load_vectors().matrix.nbytes / 2**20, 1),
        "recall": {
            "ricoh, 733 documents": recall(questions["ricoh"], hybrid(small)),
            "ricoh, 10,000 documents": recall(questions["ricoh"], hybrid(big)),
            "techqa, 10,000 documents": recall(questions["techqa"], hybrid(big)),
            "techqa, vector only": recall(questions["techqa"], lambda t: big._vector_search(t, RETRIEVAL_FINAL_K)),
            "techqa, keyword only": recall(questions["techqa"], lambda t: big._bm25_search(t, RETRIEVAL_FINAL_K)),
        },
    }
    print(json.dumps(out, indent=1), flush=True)

    # the searches as they were, on the same index and queries
    big._embed = embed
    vectors = [np.asarray(big._embed([text])[0]) for text in sample]
    collection, matrix = big._collection, big._load_vectors()

    def approximate(vector: np.ndarray, **kw) -> list[str]:
        found = collection.query(query_embeddings=[vector.tolist()], n_results=RETRIEVAL_TOP_K, include=[], **kw)
        return found["ids"][0]

    def exact(vector: np.ndarray, allowed: np.ndarray | None = None) -> list[str]:
        scores = matrix.matrix @ (vector / np.linalg.norm(vector))
        return [matrix.ids[row] for row in top_rows(scores, RETRIEVAL_TOP_K, allowed)]

    def overlap(**kw) -> float:
        allowed = np.array([d in kw["names"] for d in matrix.documents]) if kw else None
        where = {"where": {"source_document": {"$in": sorted(kw["names"])}}} if kw else {}
        shared = [len(set(approximate(v, **where)) & set(exact(v, allowed))) / RETRIEVAL_TOP_K for v in vectors]
        return round(sum(shared) / len(shared), 3)

    ricoh_names = {d for d in matrix.documents if not d.startswith(NOTE_PREFIX)}
    old_bm25 = BM25Okapi([c["text"].lower().split() for c in big._bm25_chunks])

    def old_keyword(text: str) -> list[tuple[int, float]]:
        scores = old_bm25.get_scores(text.lower().split())
        return sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)[:RETRIEVAL_TOP_K]

    same = all(
        np.array_equal(old_bm25.get_scores(t.lower().split()), big._bm25.get_scores(t.lower().split()))
        for t in sample[:20]
    )
    out["search_time"] = {
        "whole retrieval, now": timings(hybrid(big), sample),
        "query embedding": timings(lambda t: big._embed([t]), sample),
        "keyword, before (rank_bm25)": timings(old_keyword, sample[:40]),
        "keyword, now (inverted index)": timings(lambda t: big._bm25_search(t), sample),
        "vector, before (Chroma HNSW)": timings(approximate, vectors),
        "vector, now (exact)": timings(exact, vectors),
        "filtered vector, Chroma where": timings(
            lambda v: approximate(v, where={"source_document": {"$in": sorted(ricoh_names)}}), vectors[:20]
        ),
    }
    out["keyword_scores_identical_to_rank_bm25"] = same
    out["share_of_true_top_10_found_by_hnsw"] = overlap()
    print(json.dumps(out["search_time"], indent=1), out["share_of_true_top_10_found_by_hnsw"], flush=True)

    # access control on the whole question set
    big._embed = remembered
    ricoh_reader = Principal("ricoh", frozenset({"ricoh"}))
    ibm_reader = Principal("ibm", frozenset({"ibm"}))
    nobody = Principal("nobody")
    with tempfile.TemporaryDirectory() as folder:
        config.ACCESS_POLICY_PATH = str(policy_file(Path(folder), {"ibm": ["ibm"], "ricoh": ["ricoh"]}))
        try:
            leaks = shown = 0
            for text in everything:
                for who, may in ((ricoh_reader, False), (ibm_reader, True)):
                    names = distinct_documents(hybrid(big, access=who)(text))
                    shown += len(names)
                    leaks += sum(n.startswith(NOTE_PREFIX) is not may for n in names)
                leaks += len(hybrid(big, access=nobody)(text))
            ricoh_recall = recall(questions["ricoh"], hybrid(big, access=ricoh_reader))
            big._embed = embed
            out["access"] = {
                "searches": len(everything) * 3,
                "documents_returned": shown,
                "documents_leaked": leaks,
                "ricoh recall for a caller who reads only ricoh": ricoh_recall,
                "whole retrieval with access control": timings(hybrid(big, access=ricoh_reader), sample),
            }
        finally:
            config.ACCESS_POLICY_PATH = ""
    return out


def markdown(r: dict[str, Any]) -> str:
    lines = [
        "# Retrieval at 10,000 documents",
        "",
        "Written by `python -m eval.scale_eval`. What it means is in [docs/SCALE.md](../docs/SCALE.md).",
        "",
        f"{r['documents']:,} documents, {r['chunks']:,} chunks, {r['vectors_mb']} MB of vectors. {r['machine']}.",
        "",
        "| Questions and index | recall@1 | recall@3 | recall@5 |",
        "|---|---|---|---|",
        *(f"| {name} | {v['@1']:.3f} | {v['@3']:.3f} | {v['@5']:.3f} |" for name, v in r["recall"].items()),
        "",
        "| Step | median | 95th percentile |",
        "|---|---|---|",
        *(f"| {name} | {v['p50_ms']} ms | {v['p95_ms']} ms |" for name, v in r["search_time"].items()),
        "",
        f"Keyword scores identical to rank_bm25: {r['keyword_scores_identical_to_rank_bm25']}. "
        f"Share of the true 10 nearest chunks that Chroma's HNSW index found: "
        f"{r['share_of_true_top_10_found_by_hnsw']:.1%}.",
        "",
        f"Access control: {r['access']['searches']:,} searches as three callers returned "
        f"{r['access']['documents_returned']:,} documents, {r['access']['documents_leaked']} of them not allowed.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=Path, default=SCALE_DIR / "index")
    parser.add_argument("--small-index", type=Path, default=CHROMA_DIR)
    args = parser.parse_args()
    result = measure(args.index, args.small_index, SCALE_DIR)
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    OUT.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
