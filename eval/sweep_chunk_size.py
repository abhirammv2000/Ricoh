"""Does the chunk size matter, and does the overlap?

Ingest cuts pages into 500-word windows with 50 words of overlap. That was a reasonable default, not a
measured choice. This rebuilds the index at several sizes and overlaps and measures retrieval on the 100
benchmark questions with no LLM, so it is free and exactly repeatable.

Two facts about the corpus shape the answer, and the report prints both:
- most pages are short, so a page under the chunk size is one chunk whatever the size is
- the default embedder (chroma's MiniLM) truncates its input at 256 tokens, so vector search only sees
  the start of a long chunk, while BM25 sees all of it

The scoring is document level, like every other retrieval number in this repo. One caveat: the 100
questions were generated from chunks of the current size, which could favour it slightly.

    python -m eval.sweep_chunk_size              # build what is missing, then measure
    python -m eval.sweep_chunk_size --measure    # measure the indexes already built

Indexes go to eval/indexes/chunk-<size>-<overlap>/ (gitignored). Writes eval/chunk_size_sweep.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from eval.sweep_embeddings import INDEX_ROOT, QUESTIONS_PATH, _agg, _distinct_ranked_docs, _score_one
from src.config import DATA_DIR, PROJECT_ROOT, SUPPORTED_EXTENSIONS
from src.ingest import chunk_pages, extract_pages

RESULT_JSON: Path = PROJECT_ROOT / "eval" / "chunk_size_sweep.json"
RESULT_MD: Path = PROJECT_ROOT / "eval" / "chunk_size_sweep.md"

TOP_K = 10
FINAL_K = 5
WHOLE_PAGE = 100_000  # bigger than any page, so every page is exactly one chunk
CURRENT = (500, 50)

# (size, overlap). Sizes at a 10% overlap like production, then the overlap varied at two sizes.
GRID: list[tuple[int, int]] = [
    (100, 10), (200, 20), (300, 30), (500, 50), (800, 80), (WHOLE_PAGE, 0),
    (200, 0), (200, 50),
    (500, 0), (500, 100),
]


def _label(size: int, overlap: int) -> str:
    return "chunk-page" if size == WHOLE_PAGE else f"chunk-{size}-{overlap}"


def _name(size: int, overlap: int) -> str:
    return "whole page" if size == WHOLE_PAGE else f"{size} / {overlap}"


def all_pages() -> list[dict[str, Any]]:
    pdfs = sorted(p for p in Path(DATA_DIR).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not pdfs:
        raise SystemExit("no PDFs in data/. add them and retry.")
    pages: list[dict[str, Any]] = []
    for pdf in pdfs:
        pages.extend(extract_pages(pdf))
    return pages


def _minilm_tokenizer():
    """The tokenizer chroma's default embedder uses, with its 256-token truncation turned off for counting."""
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    ef = ONNXMiniLM_L6_V2()
    tok = ef.tokenizer
    tok.no_truncation()
    tok.no_padding()
    return tok


def corpus_stats(pages: list[dict[str, Any]]) -> dict[str, Any]:
    words = sorted(len(p["text"].split()) for p in pages)
    n = len(words)
    tok = _minilm_tokenizer()
    tokens = [len(tok.encode(p["text"]).ids) for p in pages]

    def pct(q: float) -> int:
        return words[min(n - 1, int(q * n))]

    return {
        "pages": n,
        "documents": len({p["source_document"] for p in pages}),
        "words_median": int(statistics.median(words)),
        "words_p90": pct(0.90),
        "words_max": words[-1],
        "share_pages_at_most": {str(s): round(sum(w <= s for w in words) / n, 3) for s in (100, 200, 300, 500, 800)},
        "share_pages_over_256_tokens": round(sum(t > 256 for t in tokens) / n, 3),
    }


def build(size: int, overlap: int, pages: list[dict[str, Any]]) -> None:
    from src.retriever import HybridRetriever

    chunks = chunk_pages(pages, chunk_size=size, chunk_overlap=overlap)
    retriever = HybridRetriever(persist_dir=INDEX_ROOT / _label(size, overlap))
    if retriever.index_size >= len(chunks) and retriever.bm25_ready:
        print(f"{_name(size, overlap)}: already built ({retriever.index_size} chunks)")
        return
    print(f"building {_name(size, overlap)} ({len(chunks)} chunks)", flush=True)
    retriever.build_index(chunks)


def measure(size: int, overlap: int) -> dict[str, Any]:
    from src.retriever import HybridRetriever

    retriever = HybridRetriever(persist_dir=INDEX_ROOT / _label(size, overlap))
    questions = json.load(open(QUESTIONS_PATH, encoding="utf-8"))["questions"]
    methods = {
        "hybrid": lambda v, k: retriever._rrf_fuse(v, k, final_k=FINAL_K),
        "vector": lambda v, k: v[:FINAL_K],
        "bm25": lambda v, k: k[:FINAL_K],
    }
    rows: dict[str, dict[str, list]] = {m: {"all": [], "dev": [], "holdout": []} for m in methods}
    missed: dict[str, list[int]] = {m: [] for m in methods}
    context_words: list[int] = []
    for q in questions:
        vector = retriever._vector_search(q["question"], top_k=TOP_K)
        keyword = retriever._bm25_search(q["question"], top_k=TOP_K)
        any_hit = q.get("provenance") == "generated"
        for name, fuse in methods.items():
            top = fuse(vector, keyword)
            score = _score_one(_distinct_ranked_docs(top), q["expected_sources"], any_hit)
            rows[name]["all"].append(score)
            rows[name][q.get("split", "dev")].append(score)
            if score["recall@5"] == 0.0:
                missed[name].append(q["id"])
            if name == "hybrid":
                context_words.append(sum(len(r["text"].split()) for r in top))
    lengths = [len(c["text"].split()) for c in retriever._bm25_chunks]
    return {
        "size": None if size == WHOLE_PAGE else size,
        "overlap": overlap,
        "name": _name(size, overlap),
        "current": (size, overlap) == CURRENT,
        "chunks": len(lengths),
        "chunk_words_median": int(statistics.median(lengths)),
        "context_words_mean": round(statistics.mean(context_words)),
        "methods": {
            m: {
                "all": _agg(rows[m]["all"]),
                "dev": _agg(rows[m]["dev"]),
                "holdout": _agg(rows[m]["holdout"]),
                "missed": sorted(missed[m]),
            }
            for m in methods
        },
    }


def measure_small_to_big(size: int, overlap: int, top_k: int, page_words: dict[tuple[str, int], int]) -> dict[str, Any]:
    """Search small chunks, then hand the model each hit's whole page (its parent), the first FINAL_K distinct pages.

    Small chunks fit inside the embedder's 256 tokens and a page gives the model the full context, which is the
    argument for small-to-big. Scored the same way as measure(), so the rows compare directly.
    """
    from src.retriever import HybridRetriever

    retriever = HybridRetriever(persist_dir=INDEX_ROOT / _label(size, overlap))
    questions = json.load(open(QUESTIONS_PATH, encoding="utf-8"))["questions"]
    rows: dict[str, list] = {"all": [], "dev": [], "holdout": []}
    missed: list[int] = []
    context_words: list[int] = []
    for q in questions:
        vector = retriever._vector_search(q["question"], top_k=top_k)
        keyword = retriever._bm25_search(q["question"], top_k=top_k)
        parents: list[tuple[str, int]] = []
        for hit in retriever._rrf_fuse(vector, keyword, final_k=2 * top_k):
            parent = (hit["source_document"], int(hit["page_number"]))
            if parent not in parents:
                parents.append(parent)
        parents = parents[:FINAL_K]
        ranked = list(dict.fromkeys(doc for doc, _ in parents))
        score = _score_one(ranked, q["expected_sources"], q.get("provenance") == "generated")
        rows["all"].append(score)
        rows[q.get("split", "dev")].append(score)
        if score["recall@5"] == 0.0:
            missed.append(q["id"])
        context_words.append(sum(page_words[p] for p in parents))
    return {
        "name": f"{_name(size, overlap)} -> page, top_k {top_k}",
        "context_words_mean": round(statistics.mean(context_words)),
        "all": _agg(rows["all"]),
        "dev": _agg(rows["dev"]),
        "holdout": _agg(rows["holdout"]),
        "missed": sorted(missed),
    }


SMALL_TO_BIG: list[tuple[int, int, int]] = [(100, 10, 10), (100, 10, 20), (200, 20, 10), (200, 20, 20), (300, 30, 10)]


def render(stats: dict[str, Any], results: list[dict[str, Any]], small_to_big: list[dict[str, Any]]) -> str:
    share = stats["share_pages_at_most"]
    lines = [
        "# Chunk size and overlap sweep (retrieval only)",
        "",
        f"Retrieval only, no LLM, MiniLM embeddings, top_k={TOP_K} per retriever, RRF to {FINAL_K}, "
        "the 100 benchmark questions. Document-level scoring, like every retrieval number in this repo.",
        "",
        "## The corpus",
        "",
        f"- {stats['pages']} pages in {stats['documents']} documents. Median page {stats['words_median']} words, "
        f"90th percentile {stats['words_p90']}, longest {stats['words_max']}.",
        f"- Pages at or under 100 / 200 / 300 / 500 / 800 words: "
        f"{share['100']:.0%} / {share['200']:.0%} / {share['300']:.0%} / {share['500']:.0%} / {share['800']:.0%}. "
        "A page under the chunk size is one chunk whatever the size, so the size only changes the longer pages.",
        f"- {stats['share_pages_over_256_tokens']:.0%} of pages are longer than the 256 tokens MiniLM reads. "
        "Vector search sees only the start of a chunk longer than that, BM25 sees all of it.",
        "",
        "## Results",
        "",
        "Size and overlap are in words. Context is the mean words in the 5 chunks sent to the model.",
        "",
        "| size / overlap | chunks | context | hybrid R@1 | hybrid R@5 | MRR | missed "
        "| dev R@5 | holdout R@5 | vector R@5 | BM25 R@5 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        h = r["methods"]["hybrid"]
        name = f"**{r['name']} (current)**" if r["current"] else r["name"]
        lines.append(
            f"| {name} | {r['chunks']} | {r['context_words_mean']} | {h['all']['recall@1']:.2f} "
            f"| {h['all']['recall@5']:.2f} | {h['all']['mrr']:.2f} | {len(h['missed'])} "
            f"| {h['dev']['recall@5']:.3f} | {h['holdout']['recall@5']:.3f} "
            f"| {r['methods']['vector']['all']['recall@5']:.2f} | {r['methods']['bm25']['all']['recall@5']:.2f} |"
        )
    current = next(r for r in results if r["current"])["methods"]["hybrid"]
    lines += [
        "",
        "## Small-to-big: search small chunks, send the whole page",
        "",
        "Hybrid search over small chunks, then each hit is replaced by its page and the first 5 distinct pages go "
        "to the model. top_k is per retriever. Context is the mean words in those 5 pages.",
        "",
        "| method | context | R@1 | R@5 | MRR | missed | dev R@5 | holdout R@5 |",
        "|---|---|---|---|---|---|---|---|",
        f"| **500 / 50 chunks (current)** | {next(r for r in results if r['current'])['context_words_mean']} "
        f"| {current['all']['recall@1']:.2f} | {current['all']['recall@5']:.2f} | {current['all']['mrr']:.2f} "
        f"| {len(current['missed'])} | {current['dev']['recall@5']:.3f} | {current['holdout']['recall@5']:.3f} |",
    ]
    for r in small_to_big:
        lines.append(
            f"| {r['name']} | {r['context_words_mean']} | {r['all']['recall@1']:.2f} | {r['all']['recall@5']:.2f} "
            f"| {r['all']['mrr']:.2f} | {len(r['missed'])} | {r['dev']['recall@5']:.3f} "
            f"| {r['holdout']['recall@5']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measure", action="store_true", help="only measure indexes already built")
    args = parser.parse_args()

    pages = all_pages()
    stats = corpus_stats(pages)
    if not args.measure:
        for size, overlap in GRID:
            build(size, overlap, pages)
    results = [measure(size, overlap) for size, overlap in GRID]
    page_words = {(p["source_document"], p["page_number"]): len(p["text"].split()) for p in pages}
    small_to_big = [measure_small_to_big(s, o, k, page_words) for s, o, k in SMALL_TO_BIG]
    RESULT_JSON.write_text(
        json.dumps({"corpus": stats, "results": results, "small_to_big": small_to_big}, indent=2), encoding="utf-8"
    )
    report = render(stats, results, small_to_big)
    RESULT_MD.write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {RESULT_MD}")


if __name__ == "__main__":
    main()
