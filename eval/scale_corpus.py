"""Build a corpus of 10,000 real documents, to measure Citera past the 733 it was tuned on.

It is the 733 Ricoh PDFs plus IBM support notes from TechQA (Apache-2.0, nvidia/TechQA-RAG-Eval on Hugging Face).
The notes are the same kind of text as the Ricoh documents: error codes, property names, install steps. That makes them
harder to tell apart from the right answer than general web text would be. Every note that a TechQA question is answered
by is included and the rest are a seeded random sample, so the same command always gives the same corpus.

Each note is written as a real PDF, because PDFs are what Citera ingests. The Ricoh PDFs are hard links, not copies.

    python -m eval.scale_corpus                 # eval/indexes/scale/{docs,questions.json}, about 45 MB downloaded
    python -m src.index_sync --data eval/indexes/scale/docs --out eval/indexes/scale/index --full
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import textwrap
import zipfile
from pathlib import Path

import fitz  # PyMuPDF

from src.config import DATA_DIR, PROJECT_ROOT
from src.ingest import list_documents

DATASET = "nvidia/TechQA-RAG-Eval"
SCALE_DIR: Path = PROJECT_ROOT / "eval" / "indexes" / "scale"
TOTAL_DOCUMENTS = 10_000
SEED = 7
NOTE_PREFIX = "ibm_"  # tells the two collections apart in results, and no Ricoh file starts with it

LINE_CHARS = 100
LINES_PER_PAGE = 62


def note_file_name(txt_name: str) -> str:
    return f"{NOTE_PREFIX}{Path(txt_name).stem}.pdf"


def write_note_pdf(text: str, path: Path) -> int:
    """Write plain text as a PDF with a real text layer. Returns the number of pages."""
    # the built-in PDF font only has Latin-1
    text = text.encode("latin-1", "replace").decode("latin-1")
    lines: list[str] = []
    for raw in text.splitlines():
        lines.extend(textwrap.wrap(raw, LINE_CHARS) or [""])
    doc = fitz.open()
    for start in range(0, max(len(lines), 1), LINES_PER_PAGE):
        page = doc.new_page(width=595, height=842)
        page.insert_text((40, 40), lines[start : start + LINES_PER_PAGE], fontsize=9, fontname="helv")
    doc.save(str(path), deflate=True)
    pages = doc.page_count
    doc.close()
    return pages


def pick_notes(all_names: list[str], required: set[str], count: int, seed: int = SEED) -> list[str]:
    """The required notes plus a seeded sample of the others, count in all."""
    missing = required - set(all_names)
    if missing:
        raise SystemExit(f"{len(missing)} notes that questions need are not in the download")
    if len(required) > count:
        raise SystemExit(f"{len(required)} notes are required but only {count} fit")
    others = sorted(set(all_names) - required)
    return sorted(required) + random.Random(seed).sample(others, count - len(required))


def load_questions(path: Path) -> list[dict]:
    """TechQA's questions in the shape the scale eval reads. An impossible question has no expected document."""
    out = []
    for q in json.loads(path.read_text(encoding="utf-8")):
        out.append(
            {
                "id": q["id"],
                "question": " ".join(q["question"].split()),
                "expected_behavior": "refuse" if q["is_impossible"] else "answer",
                "expected_sources": sorted({note_file_name(c["filename"]) for c in q["contexts"]}),
                "reference_answer": "" if q["is_impossible"] else q["answer"],
            }
        )
    return out


def build(out: Path = SCALE_DIR, total: int = TOTAL_DOCUMENTS) -> dict:
    from huggingface_hub import hf_hub_download

    ricoh = list_documents(DATA_DIR)
    if not ricoh:
        raise SystemExit(f"no Ricoh PDFs in {DATA_DIR}")
    docs = out / "docs"
    if docs.exists():
        shutil.rmtree(docs)
    docs.mkdir(parents=True)

    download = out / "download"
    corpus = hf_hub_download(DATASET, "corpus.zip", repo_type="dataset", local_dir=download)
    raw_questions = hf_hub_download(DATASET, "train.json", repo_type="dataset", local_dir=download)
    questions = load_questions(Path(raw_questions))
    required = {s for q in questions for s in q["expected_sources"]}

    for pdf in ricoh:
        try:
            os.link(pdf, docs / pdf.name)
        except OSError:  # another drive, or a file system with no hard links
            shutil.copy2(pdf, docs / pdf.name)

    with zipfile.ZipFile(corpus) as z:
        # the archive is read by name and never extracted, so a bad path in it cannot write anywhere
        by_pdf = {note_file_name(n): n for n in z.namelist() if n.endswith(".txt")}
        chosen = pick_notes(sorted(by_pdf), required, total - len(ricoh))
        pages = 0
        for i, name in enumerate(chosen, 1):
            pages += write_note_pdf(z.read(by_pdf[name]).decode("utf-8", "replace"), docs / name)
            if i % 2000 == 0:
                print(f"  {i}/{len(chosen)} notes written")

    (out / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {
        "documents": len(list_documents(docs)),
        "ricoh": len(ricoh),
        "ibm_notes": len(chosen),
        "ibm_pages": pages,
        "questions_answerable": sum(q["expected_behavior"] == "answer" for q in questions),
        "questions_unanswerable": sum(q["expected_behavior"] == "refuse" for q in questions),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=SCALE_DIR)
    parser.add_argument("--total", type=int, default=TOTAL_DOCUMENTS)
    args = parser.parse_args()
    build(args.out, args.total)
