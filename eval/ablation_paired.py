"""Compares two saved ablation configs question by question. No model is called.

    python -m eval.ablation_paired
    python -m eval.ablation_paired --refresh    # after a new ablation run

It reads `eval/ablation/scores.json`, which holds only the scores of every question, so anyone can repeat the
comparison. The full dumps, with questions and answers, stay out of git. --refresh rebuilds the scores from them.

`eval/ablation.py` reports the average of each config. The judge can move a single score by about 0.10, but that noise
shrinks when many questions are averaged, so the question to ask of a small gain is whether it shows up on more
questions than it is lost on. This answers that with a bootstrap interval and an exact sign test.
"""

import argparse
import json
import random
import statistics
from math import comb
from pathlib import Path

ABLATION = Path(__file__).resolve().parent / "ablation"
SETS = ("generated_questions_dev", "generated_questions_holdout", "multihop_questions")
A, B, C = "A_retrieve_only", "B_planner", "C_full"
METRICS = ("correctness", "groundedness", "evidence_recall", "latency_seconds", "cost_usd")
SCORES = ABLATION / "scores.json"


def refresh() -> None:
    """Copy the scores out of the full dumps of the last ablation run."""
    scores: dict = {}
    for dump in sorted(path for s in SETS for path in (ABLATION / s).glob("*_*.json")):
        questions = json.loads(dump.read_text(encoding="utf-8"))["per_question"]
        scores.setdefault(dump.parent.name, {})[dump.stem] = [
            {k: q.get(k) for k in ("id", "iterations", *METRICS)} for q in questions
        ]
    if not scores:
        raise SystemExit("no full dumps found, run `python -m eval.ablation` first")
    configs = [
        f'"{s}": {{\n' + ",\n".join(f'"{c}": [\n' + ",\n".join(map(json.dumps, rows)) + "\n]" for c, rows in by.items())
        for s, by in scores.items()
    ]
    SCORES.write_text("{\n" + "\n},\n".join(configs) + "\n}\n}\n", encoding="utf-8", newline="\n")


def load(question_set: str, config: str) -> dict:
    return {q["id"]: q for q in json.loads(SCORES.read_text(encoding="utf-8"))[question_set][config]}


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact p-value. Ties say nothing about direction and are left out."""
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2**n) if n else 1.0


def bootstrap(differences: list[float], rounds: int = 10_000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def compare(pairs: list[tuple[dict, dict]], metric: str) -> dict:
    values = [(x[metric], y[metric]) for x, y in pairs if x.get(metric) is not None and y.get(metric) is not None]
    differences = [y - x for x, y in values]
    higher, lower = sum(d > 1e-9 for d in differences), sum(d < -1e-9 for d in differences)
    return {
        "n": len(values),
        "before": statistics.mean(x for x, _ in values),
        "after": statistics.mean(y for _, y in values),
        "difference": statistics.mean(differences),
        "interval": bootstrap(differences),
        "higher": higher,
        "lower": lower,
        "p": sign_test(higher, lower),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="rebuild scores.json from the full dumps first")
    if parser.parse_args(argv).refresh:
        refresh()
    both_judged = (SETS[0], SETS[2])  # the full pipeline was not run on the held-out questions
    for title, sets, x, y in (
        *((f"planner, {s}", (s,), A, B) for s in SETS),
        ("planner, all three sets", SETS, A, B),
        ("planner and verifier, dev and multi-hop", both_judged, A, C),
    ):
        pairs = []
        for s in sets:
            before, after = load(s, x), load(s, y)
            pairs += [(before[i], after[i]) for i in before]
        print(f"\n{title}")
        for metric in METRICS:
            r = compare(pairs, metric)
            low, high = r["interval"]
            print(
                f"  {metric:16} n={r['n']:<4} {r['before']:.4f} -> {r['after']:.4f}  {r['difference']:+.4f} "
                f"[{low:+.4f}, {high:+.4f}]  higher on {r['higher']}, lower on {r['lower']}, p={r['p']:.4f}"
            )
    full = [q for s in both_judged for q in load(s, C).values()]
    print(f"\nthe verifier asked for a retry on {sum(q['iterations'] > 1 for q in full)} of {len(full)} questions")


if __name__ == "__main__":
    main()
