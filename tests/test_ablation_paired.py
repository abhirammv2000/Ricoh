"""The paired comparison of saved ablation runs."""

import pytest

from eval import ablation_paired as ap


def test_the_sign_test_matches_known_values():
    assert ap.sign_test(0, 0) == 1.0
    assert ap.sign_test(5, 5) == 1.0
    assert ap.sign_test(6, 0) == pytest.approx(0.03125)
    assert ap.sign_test(0, 6) == ap.sign_test(6, 0)


def test_unjudged_questions_are_left_out_and_ties_do_not_count():
    pairs = [
        ({"correctness": 0.5}, {"correctness": 1.0}),
        ({"correctness": 1.0}, {"correctness": 1.0}),
        ({"correctness": None}, {"correctness": 1.0}),
    ]
    r = ap.compare(pairs, "correctness")
    assert (r["n"], r["higher"], r["lower"]) == (2, 1, 0)
    assert r["difference"] == pytest.approx(0.25)


def test_the_numbers_quoted_in_the_docs_come_from_the_saved_runs(capsys):
    ap.main([])
    out = capsys.readouterr().out
    assert "0.9608 -> 0.9782  +0.0173" in out
    assert "higher on 22, lower on 5, p=0.0015" in out
    assert "a retry on 0 of 90 questions" in out
