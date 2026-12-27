"""The parts of the 10,000-document evaluation that could be quietly wrong, without the corpus or a model."""

from __future__ import annotations

import fitz
import pytest

from eval.scale_corpus import note_file_name, pick_notes, write_note_pdf
from eval.scale_eval import distinct_documents, recall
from eval.unanswerable_eval import auc, summarise, wilson
from src.agent import NO_EVIDENCE_ANSWER, follows_answer_contract, is_refusal
from src.ingest import read_document


def test_the_corpus_sample_is_repeatable_and_always_has_the_answers():
    names = [f"n{i}.pdf" for i in range(100)]
    chosen = pick_notes(names, {"n3.pdf", "n97.pdf"}, 20)
    assert chosen == pick_notes(names, {"n3.pdf", "n97.pdf"}, 20)
    assert {"n3.pdf", "n97.pdf"} <= set(chosen) and len(set(chosen)) == 20
    with pytest.raises(SystemExit):
        pick_notes(names, {"missing.pdf"}, 20)


def test_a_note_written_as_a_pdf_reads_back_whole(tmp_path):
    words = [f"word{i}" for i in range(3000)]
    path = tmp_path / note_file_name("corpus/swg1.txt")
    assert path.name == "ibm_swg1.pdf"
    pages = write_note_pdf("Title: a note \u2603\n\n" + " ".join(words), path)
    read, problem = read_document(path)
    assert problem is None and len(read) == pages > 1
    assert [w for p in read for w in p["text"].split() if w.startswith("word")] == words
    with fitz.open(path) as doc:
        assert all(b[2] <= doc[0].rect.width and b[3] <= doc[0].rect.height for b in doc[0].get_text("blocks"))


def test_recall_counts_documents_and_not_chunks():
    chunks = [{"source_document": d} for d in ("a", "a", "a", "b", "c")]
    assert distinct_documents(chunks) == ["a", "b", "c"]
    questions = [{"question": "q", "expected_sources": ["b", "zzz"]}]
    assert recall(questions, lambda text: chunks) == {"@1": 0.0, "@3": 1.0, "@5": 1.0}


def test_auc_and_wilson_on_known_values():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1, 1], [1, 1]) == 0.5
    low, high = wilson(20, 20)
    assert (round(low, 3), round(high, 3)) == (0.839, 1.0)


def test_a_decline_counts_as_one_and_an_uncited_answer_counts_as_withheld():
    def row(group, answer):
        return {"group": group, "declined": is_refusal(answer), "withheld": not follows_answer_contract(answer)}

    rows = [row("removed", NO_EVIDENCE_ANSWER), row("removed", "Do this."), row("removed", "Do this [a.pdf, Page 1].")]
    result = summarise(rows)["removed"]
    assert (result["declined"], result["withheld_by_the_output_check"], result["reached_the_caller_as_an_answer"]) == (
        1, 1, 1
    )
