"""BM25 with an inverted index. The scores are the same numbers rank_bm25's BM25Okapi gives.

BM25Okapi looks every query word up in every chunk, in a Python loop, so its time grows with chunks x words. That is
fine for the 1,322 chunks Citera started with and not for 10,000 documents. This keeps, for each word, only the chunks
that contain it and the score it adds there, worked out once when the index is built. A query then adds up a few short
arrays.

The arithmetic is done in the same order as BM25Okapi, so the scores match bit for bit (tests/test_bm25.py checks that)
and every retrieval number measured before this change still stands.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


class InvertedBM25:
    """Build it from tokenised chunks, then call get_scores(query_tokens)."""

    def __init__(
        self, corpus: Iterable[Sequence[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25
    ) -> None:
        self.k1, self.b, self.epsilon = k1, b, epsilon
        frequencies: list[dict[str, int]] = []
        lengths: list[int] = []
        for tokens in corpus:
            frequencies.append(Counter(tokens))  # keeps first-seen order, which the idf average depends on
            lengths.append(len(tokens))
        self._build(frequencies, lengths)

    @classmethod
    def from_okapi(cls, okapi: Any) -> InvertedBM25:
        """Convert a BM25Okapi, which is what an index saved before this class existed holds."""
        self = cls.__new__(cls)
        self.k1, self.b, self.epsilon = okapi.k1, okapi.b, okapi.epsilon
        self._build(okapi.doc_freqs, okapi.doc_len)
        return self

    def _build(self, frequencies: list[dict[str, int]], lengths: list[int]) -> None:
        self.corpus_size = len(frequencies)
        if not self.corpus_size:
            raise ValueError("BM25 needs at least one chunk")
        doc_len = np.array(lengths)
        avgdl = sum(lengths) / self.corpus_size

        rows: dict[str, list[int]] = {}
        counts: dict[str, list[int]] = {}
        for row, freqs in enumerate(frequencies):
            for word, count in freqs.items():
                if word in rows:
                    rows[word].append(row)
                    counts[word].append(count)
                else:
                    rows[word] = [row]
                    counts[word] = [count]

        # a word in more than half the chunks would get a negative idf, so it gets a small positive one instead
        idf = {
            word: math.log(self.corpus_size - len(found) + 0.5) - math.log(len(found) + 0.5)
            for word, found in rows.items()
        }
        total_idf = 0.0
        for value in idf.values():
            total_idf += value  # not sum(), which rounds differently from Python 3.12 on
        floor = self.epsilon * (total_idf / len(idf)) if idf else 0.0

        # one long array each for rows and scores, and where each word's part starts and ends
        self._span: dict[str, tuple[int, int]] = {}
        total = sum(len(found) for found in rows.values())
        self._rows = np.empty(total, dtype=np.int32)
        self._scores = np.empty(total, dtype=np.float64)
        start = 0
        for word, found in rows.items():
            end = start + len(found)
            at = np.array(found, dtype=np.int32)
            freq = np.array(counts[word])
            weight = idf[word] if idf[word] >= 0 else floor
            self._rows[start:end] = at
            self._scores[start:end] = weight * (
                freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * doc_len[at] / avgdl))
            )
            self._span[word] = (start, end)
            start = end

    def get_scores(self, query: Iterable[str]) -> np.ndarray:
        """The score of every chunk. A word that appears twice in the query counts twice, as in BM25Okapi."""
        scores = np.zeros(self.corpus_size)
        for word in query:
            span = self._span.get(word)
            if span is not None:
                # a chunk appears once per word, so adding by index is safe
                scores[self._rows[span[0] : span[1]]] += self._scores[span[0] : span[1]]
        return scores


def top_rows(scores: np.ndarray, k: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """The k best rows, best first. Equal scores keep index order. Rows not in `allowed` are never returned."""
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    k = min(k, len(scores))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    # everything at or above the k-th best score, so that ties at the cut are settled by index order
    cut = np.partition(scores, len(scores) - k)[len(scores) - k]
    rows = np.flatnonzero(scores >= cut)
    rows = rows[np.argsort(-scores[rows], kind="stable")][:k]
    return rows[scores[rows] > -np.inf]
