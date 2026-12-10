"""Incremental index updates: only what changed is re-embedded, the live index is never written, bad files are skipped.

Every test makes real PDFs and a real index (Chroma and BM25) in a temporary folder with a stub embedding, so nothing
is downloaded and the committed indexes are not touched.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import fitz
import pytest

from src.index_sync import SyncError, read_record, sync_index
from src.ingest import ingest_all, read_document
from src.retriever import HybridRetriever
from tests.test_index_manifest import StubEmbedding


def _pdf(path: Path, *pages: str) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 545, 792), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _corpus(folder: Path) -> Path:
    folder.mkdir()
    _pdf(folder / "alpha.pdf", "Error SC542 means the fusing unit is too hot. Power off and wait.")
    _pdf(folder / "beta.pdf", "The bypass tray takes envelopes and labels up to 300 gsm.")
    _pdf(folder / "gamma.pdf", "Use the stopaiw command to stop the base product immediately.")
    return folder


def _docs_in(index_dir: Path, embedding: StubEmbedding) -> dict[str, int]:
    retriever = HybridRetriever(persist_dir=index_dir, embedding_function=embedding)
    in_bm25: dict[str, int] = {}
    for chunk in retriever._bm25_chunks:
        in_bm25[chunk["source_document"]] = in_bm25.get(chunk["source_document"], 0) + 1
    in_vectors: dict[str, int] = {}
    for meta in retriever._collection.get(include=["metadatas"])["metadatas"]:
        in_vectors[meta["source_document"]] = in_vectors.get(meta["source_document"], 0) + 1
    assert in_bm25 == in_vectors, "the two stores disagree"
    return in_bm25


def _fingerprint(folder: Path) -> dict[str, str]:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*")) if p.is_file()
    }


@pytest.fixture
def embedding() -> StubEmbedding:
    return StubEmbedding("stub-model")


def test_a_first_sync_builds_everything(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    report = sync_index(data, tmp_path / "v1", embedding_function=embedding)

    assert report.ok and report.mode == "full"
    assert report.added == ["alpha.pdf", "beta.pdf", "gamma.pdf"]
    assert _docs_in(tmp_path / "v1", embedding) == {"alpha.pdf": 1, "beta.pdf": 1, "gamma.pdf": 1}
    assert set(read_record(tmp_path / "v1")) == {"alpha.pdf", "beta.pdf", "gamma.pdf"}


def test_nothing_changed_means_nothing_is_embedded(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    sync_index(data, tmp_path / "v1", embedding_function=embedding)

    report = sync_index(data, tmp_path / "v2", from_dir=tmp_path / "v1", embedding_function=embedding)

    assert report.ok and report.mode == "incremental"
    assert (report.added, report.changed, report.removed) == ([], [], [])
    assert report.unchanged == 3 and report.chunks_embedded == 0


def test_an_update_re_embeds_only_what_changed_and_leaves_the_live_index_alone(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    sync_index(data, tmp_path / "v1", embedding_function=embedding)
    live_before = _fingerprint(tmp_path / "v1")

    _pdf(data / "beta.pdf", "The bypass tray now takes envelopes up to 350 gsm.", "A second page about labels.")
    (data / "gamma.pdf").unlink()
    _pdf(data / "delta.pdf", "Set the property to re-enable printers after a restart.")
    report = sync_index(data, tmp_path / "v2", from_dir=tmp_path / "v1", embedding_function=embedding)

    assert report.ok
    assert (report.added, report.changed, report.removed) == (["delta.pdf"], ["beta.pdf"], ["gamma.pdf"])
    assert report.unchanged == 1
    assert report.chunks_embedded == 3  # delta's page and beta's two pages, not alpha
    assert _docs_in(tmp_path / "v2", embedding) == {"alpha.pdf": 1, "beta.pdf": 2, "delta.pdf": 1}
    assert _fingerprint(tmp_path / "v1") == live_before


def test_bad_files_and_duplicates_are_skipped_and_reported(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    (data / "broken.pdf").write_bytes(b"this is not a pdf")
    _pdf(data / "scan.pdf", "")  # a page with no text, as a scan has
    shutil.copy(data / "alpha.pdf", data / "alpha_copy.pdf")
    locked = fitz.open()
    locked.new_page().insert_text((50, 50), "secret")
    locked.save(str(data / "locked.pdf"), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    locked.close()

    report = sync_index(data, tmp_path / "v1", embedding_function=embedding)

    reasons = dict(report.skipped)
    assert reasons["alpha_copy.pdf"] == "is a duplicate of alpha.pdf"
    assert reasons["broken.pdf"].startswith("could not be read")
    assert reasons["scan.pdf"].startswith("has no text layer")
    assert reasons["locked.pdf"] == "is encrypted"
    assert report.ok and report.added == ["alpha.pdf", "beta.pdf", "gamma.pdf"]
    assert set(_docs_in(tmp_path / "v1", embedding)) == {"alpha.pdf", "beta.pdf", "gamma.pdf"}


def test_a_damaged_update_keeps_the_good_version(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    sync_index(data, tmp_path / "v1", embedding_function=embedding)
    old_hash = read_record(tmp_path / "v1")["beta.pdf"]

    (data / "beta.pdf").write_bytes(b"%PDF-1.7 truncated upload")
    report = sync_index(data, tmp_path / "v2", from_dir=tmp_path / "v1", embedding_function=embedding)

    assert report.ok and report.changed == ["beta.pdf"]
    assert dict(report.skipped)["beta.pdf"].startswith("could not be read")
    assert _docs_in(tmp_path / "v2", embedding)["beta.pdf"] == 1
    assert read_record(tmp_path / "v2")["beta.pdf"] == old_hash  # so the next sync tries the file again


def test_the_sync_never_writes_into_a_folder_that_has_something_in_it(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    sync_index(data, tmp_path / "v1", embedding_function=embedding)

    with pytest.raises(SyncError, match="not empty"):
        sync_index(data, tmp_path / "v1", from_dir=tmp_path / "v1", embedding_function=embedding)


def test_an_index_from_another_embedding_model_needs_a_full_rebuild(tmp_path, embedding):
    data = _corpus(tmp_path / "data")
    sync_index(data, tmp_path / "v1", embedding_function=embedding)

    with pytest.raises(SyncError, match="--full"):
        sync_index(data, tmp_path / "v2", from_dir=tmp_path / "v1", embedding_function=StubEmbedding("other-model"))

    report = sync_index(
        data, tmp_path / "v3", from_dir=tmp_path / "v1", full=True, embedding_function=StubEmbedding("other-model")
    )
    assert report.ok and report.mode == "full"


def test_ingest_all_skips_a_bad_file_instead_of_stopping(tmp_path):
    data = _corpus(tmp_path / "data")
    (data / "broken.pdf").write_bytes(b"this is not a pdf")
    shutil.copy(data / "beta.pdf", data / "beta_again.pdf")

    chunks = ingest_all(data)

    assert {c["source_document"] for c in chunks} == {"alpha.pdf", "beta.pdf", "gamma.pdf"}
    assert read_document(data / "broken.pdf")[0] == []
