"""What Citera does when the answer is not in the documents, on 10,000 documents.

The 100-question benchmark cannot show this, because all 100 have an answer. The ten seed questions have two that do
not. Here three groups of questions go through real retrieval and the real prompt:

  present   a question whose document was found. It should be answered
  removed   the same question, with its document hidden from the caller by an access policy. The other 9,999 documents
            are still searched, so the model gets passages that look right and do not hold the answer. It should decline
  no_doc    questions the TechQA authors marked as having no answer in the notes. It should decline

present and removed are the same questions, so the only difference between them is whether the document is there.

    python -m eval.unanswerable_eval --scores-only   # free: could a similarity threshold do this?
    python -m eval.unanswerable_eval --n 20               # a local model through Ollama, also free, and slow on a CPU
    python -m eval.unanswerable_eval --n 100 --provider google   # a paid model, asks first
"""

from __future__ import annotations

import argparse
import contextvars
import json
import math
import random
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from eval.scale_corpus import SCALE_DIR
from src import config
from src.access import Principal
from src.agent import SYNTHESIZER_PROMPT, _format_evidence_block, cited_docs, follows_answer_contract, is_refusal
from src.config import PROJECT_ROOT, RETRIEVAL_FINAL_K, RETRIEVAL_TOP_K
from src.instrumentation import invoke, record_run
from src.retriever import HybridRetriever

OUT = PROJECT_ROOT / "eval" / "unanswerable_eval"
SEED = 7
READER = Principal("eval", frozenset({"reader"}))


def auc(positive: list[float], negative: list[float]) -> float:
    """The chance that a random answerable question scores above a random unanswerable one. 0.5 is a coin flip."""
    pooled = np.array(positive + negative)
    order = pooled.argsort(kind="stable")
    ranks = np.empty(len(pooled))
    ranks[order] = np.arange(1, len(pooled) + 1)
    for value in np.unique(pooled):  # equal scores share the average rank
        tied = pooled == value
        ranks[tied] = ranks[tied].mean()
    n, m = len(positive), len(negative)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / (1 + z * z / n)), min(1.0, (centre + half) / (1 + z * z / n))


def score_separation(retriever: HybridRetriever, questions: list[dict]) -> dict[str, Any]:
    """Does the best match's score say whether a question has an answer? If it did, no model would be needed."""
    scores: dict[str, dict[str, list[float]]] = {"vector": {}, "keyword": {}}
    for q in questions:
        group = q["expected_behavior"]
        vector, keyword = retriever._vector_search(q["question"], 1), retriever._bm25_search(q["question"], 1)
        scores["vector"].setdefault(group, []).append(vector[0]["score"] if vector else 0.0)
        scores["keyword"].setdefault(group, []).append(keyword[0]["score"] if keyword else 0.0)
    out = {}
    for name, by_group in scores.items():
        # the best a threshold could do, picked with hindsight: refuse 90% of the unanswerable, and what else goes
        cut = float(np.quantile(by_group["refuse"], 0.9))
        lost = float(np.mean(np.array(by_group["answer"]) <= cut))
        out[name] = {
            "auc": round(auc(by_group["answer"], by_group["refuse"]), 3),
            "answerable_questions_lost_when_90pct_of_unanswerable_are_refused": round(lost, 3),
        }
    return out


def hide(folder: Path, documents: list[str]) -> None:
    rules = [{"documents": ["*"], "groups": ["reader"]}]
    if documents:
        rules.insert(0, {"documents": documents, "groups": []})
    path = folder / f"policy_{time.monotonic_ns()}.json"
    path.write_text(json.dumps({"version": 1, "rules": rules}), encoding="utf-8")
    config.ACCESS_POLICY_PATH = str(path)


def ollama(model: str, url: str) -> Callable[[str], str]:
    client = httpx.Client(base_url=url, timeout=1800)

    def ask(prompt: str) -> str:
        reply = client.post(
            "/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "keep_alive": "30m",
                # the default context is shorter than five passages, and Ollama cuts a long prompt without saying so
                "options": {"temperature": 0, "seed": SEED, "num_predict": 300, "num_ctx": 8192},
            },
        )
        reply.raise_for_status()
        body = reply.json()
        if body.get("prompt_eval_count", 0) >= 7800:
            raise RuntimeError("the prompt filled the context window, so passages may have been cut")
        return body["message"]["content"]

    return ask


def paid(provider: str) -> tuple[str, Callable[[str], str]]:
    from src.llm_factory import default_model_label, get_llm

    llm = get_llm(provider)
    return default_model_label(provider), lambda prompt: invoke(llm, prompt, stage="synthesizer")


def pick(retriever: HybridRetriever, questions: list[dict], n: int) -> list[tuple[str, dict]]:
    """n questions for each group. present needs its document to have been found, or a decline would be correct."""
    order = random.Random(SEED).sample(questions, len(questions))
    found, no_doc = [], []
    for q in order:
        if q["expected_behavior"] == "refuse":
            if len(no_doc) < n:
                no_doc.append(q)
        elif len(found) < n:
            names = {c["source_document"] for c in retriever.retrieve(q["question"], access=READER)}
            if set(q["expected_sources"]) <= names:
                found.append(q)
    # interleaved, so a run that is stopped early still has all three groups
    return [item for a, b in zip(found, no_doc, strict=True)
            for item in (("present", a), ("removed", a), ("no_doc", b))]


def prompts(retriever: HybridRetriever, questions: list[dict], n: int) -> list[dict[str, Any]]:
    """What the model will be asked, built first so that nothing changes the access policy while it is answering."""
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            hide(Path(tmp), [])
            for group, q in pick(retriever, questions, n):
                hide(Path(tmp), q["expected_sources"] if group == "removed" else [])
                evidence = retriever.retrieve(q["question"], RETRIEVAL_TOP_K, RETRIEVAL_FINAL_K, access=READER)
                shown = {c["source_document"] for c in evidence}
                if group == "removed" and shown & set(q["expected_sources"]):
                    raise RuntimeError("the hidden document was retrieved")
                prompt = SYNTHESIZER_PROMPT.format(
                    user_query=q["question"], evidence_block=_format_evidence_block(evidence)
                )
                out.append({"group": group, "id": q["id"], "shown": shown, "prompt": prompt})
        finally:
            config.ACCESS_POLICY_PATH = ""
    return out


def run(asked: list[dict[str, Any]], ask: Callable[[str], str], out: Path, workers: int = 1,
        may_go_on: Callable[[], bool] = lambda: True) -> list[dict]:
    """Ask everything and write each answer down as it arrives. Stops asking when may_go_on says no."""

    def one(item: dict[str, Any]) -> dict | None:
        if not may_go_on():
            return None
        started = time.perf_counter()
        answer = ask(item["prompt"])
        return {
            "group": item["group"],
            "id": item["id"],
            "declined": is_refusal(answer),
            "withheld": not follows_answer_contract(answer),
            "cites_only_what_it_was_shown": cited_docs(answer) <= item["shown"],
            "seconds": round(time.perf_counter() - started, 1),
            "shown": sorted(item["shown"]),
            "answer": answer,
        }

    rows = []
    with open(out, "w", encoding="utf-8") as log, ThreadPoolExecutor(workers) as pool:
        # each call gets a copy of the context, so its cost is added to the run that is open here
        waiting = [pool.submit(contextvars.copy_context().run, one, item) for item in asked]
        try:
            for done in as_completed(waiting):
                row = done.result()
                if row is None:
                    continue
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                print(f"{len(rows):4} {row['group']:8} {row['id']}  declined={row['declined']}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    if len(rows) < len(asked):
        print(f"stopped at the spending limit after {len(rows)} of {len(asked)}")
    return rows


def summarise(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for group in ("present", "removed", "no_doc"):
        mine = [r for r in rows if r["group"] == group]
        declined = sum(r["declined"] for r in mine)
        # the service checks every answer: no citation and no decline means the caller never sees it
        withheld = sum(r["withheld"] for r in mine)
        low, high = wilson(declined, len(mine))
        out[group] = {
            "questions": len(mine), "declined": declined, "ci95": [round(low, 3), round(high, 3)],
            "withheld_by_the_output_check": withheld,
            "reached_the_caller_as_an_answer": len(mine) - declined - withheld,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=Path, default=SCALE_DIR / "index")
    parser.add_argument("--n", type=int, default=20, help="questions in each of the three groups")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", default="qwen2.5-coder:7b", help="for ollama")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--max-usd", type=float, default=0.50, help="stop a paid run at this cost")
    parser.add_argument("--yes", action="store_true", help="do not ask before using a paid model")
    args = parser.parse_args()

    questions = json.loads((SCALE_DIR / "questions.json").read_text(encoding="utf-8"))
    retriever = HybridRetriever(persist_dir=args.index)
    path = OUT.with_suffix(".json")
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"models": {}}
    if args.scores_only:
        result["score_threshold"] = score_separation(retriever, questions)
        print(json.dumps(result["score_threshold"], indent=1))
    else:
        if args.provider == "ollama":
            name, ask = args.model, ollama(args.model, args.url)
        else:
            if not args.yes and input(f"{args.n * 3} calls to a paid model ({args.provider}). Go on? [y/N] ") != "y":
                return
            name, ask = paid(args.provider)
        asked = prompts(retriever, questions, args.n)
        workers = 1 if args.provider == "ollama" else 5
        with record_run(query="unanswerable_eval") as spent:
            rows = run(
                asked, ask, SCALE_DIR / f"unanswerable_{name.replace(':', '_')}.jsonl", workers,
                lambda: spent.total_cost_usd < args.max_usd,
            )
        result["models"][name] = {
            **summarise(rows),
            "cost_usd": round(spent.total_cost_usd, 4),
            "tokens_in": spent.total_input_tokens,
            "tokens_out": spent.total_output_tokens,
        }
        print(json.dumps(result["models"][name], indent=1))
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
