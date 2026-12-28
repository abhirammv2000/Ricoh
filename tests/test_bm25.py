"""The inverted BM25 has to give the numbers rank_bm25 gives, because every retrieval result was measured with it."""

from __future__ import annotations

import pickle
import random

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from src.bm25 import InvertedBM25, top_rows


def make_corpus(chunks: int, seed: int) -> list[list[str]]:
    # a few very common words, so some have a negative idf and use the floor, and many rare ones
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(400)]
    weights = [1 / (i + 1) for i in range(400)]
    return [["the", *rng.choices(words, weights, k=rng.randint(1, 120))] for _ in range(chunks)]


@pytest.mark.parametrize("seed", range(5))
def test_scores_are_bit_for_bit_the_same_as_rank_bm25(seed):
    corpus = make_corpus(300, seed)
    old, new = BM25Okapi(corpus), InvertedBM25(corpus)
    rng = random.Random(seed + 100)
    for _ in range(20):
        query = rng.choices(["the", "missing-word", *(f"w{i}" for i in range(400))], k=rng.randint(1, 30))
        assert np.array_equal(new.get_scores(query), old.get_scores(query))


def test_an_index_saved_by_the_old_library_converts_to_the_same_scores():
    corpus = make_corpus(200, 1)
    old = pickle.loads(pickle.dumps(BM25Okapi(corpus)))
    query = ["the", "w3", "w3"]
    assert np.array_equal(InvertedBM25.from_okapi(old).get_scores(query), old.get_scores(query))


def test_it_survives_being_saved():
    index = InvertedBM25(make_corpus(50, 2))
    again = pickle.loads(pickle.dumps(index))
    assert np.array_equal(again.get_scores(["w1", "w2"]), index.get_scores(["w1", "w2"]))


def test_an_empty_corpus_is_an_error():
    with pytest.raises(ValueError):
        InvertedBM25([])


@pytest.mark.parametrize("seed", range(5))
def test_top_rows_is_a_stable_sort_with_the_hidden_rows_removed(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 6, 200).astype(float)  # many ties
    allowed = rng.random(200) < 0.3
    ranked = sorted(range(200), key=lambda i: -scores[i])
    assert top_rows(scores, 10).tolist() == ranked[:10]
    assert top_rows(scores, 10, allowed).tolist() == [i for i in ranked if allowed[i]][:10]


def test_top_rows_with_fewer_readable_rows_than_asked_for():
    scores = np.array([3.0, 2.0, 1.0])
    assert top_rows(scores, 10, np.array([False, True, False])).tolist() == [1]
    assert top_rows(scores, 10, np.zeros(3, dtype=bool)).tolist() == []
    assert top_rows(scores, 0).tolist() == []
