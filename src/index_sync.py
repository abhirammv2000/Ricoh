"""Bring a retrieval index up to date with the documents folder, re-embedding only what changed.

The live index is never written to. The sync copies it to a new folder, applies the changes there and checks the
result, so a crash halfway leaves the live index exactly as it was, and running the sync again starts over from the
live index. The service moves to the new index when CHROMA_DIR points at it and it restarts. /ready refuses traffic
until an index passes its checks, so with more than one container the switch has no downtime. The same path builds
an index for a new embedding model or chunk size (--full), next to the old one.

What changed is decided by a sha256 of each file, kept in documents.json next to the index:
  added      a file whose name is not in the record
  changed    a file whose hash differs from the record
  removed    a name in the record with no file
Files that cannot be indexed are skipped and reported, never fatal:
  - not a readable PDF, encrypted, no pages, or no text layer (a scan)
  - an exact copy of another file; the first by name is kept
A changed file that cannot be read keeps its old chunks, so a damaged upload does not delete the good version.

    python -m src.index_sync --out chroma_db_next            # update from the live index (CHROMA_DIR)
    python -m src.index_sync --out chroma_db_next --full     # rebuild everything
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import CHROMA_DIR, DATA_DIR
from src.index_manifest import sha256_file
from src.ingest import chunk_pages, list_documents, read_document

logger = logging.getLogger(__name__)

RECORD_NAME = "documents.json"


class SyncError(RuntimeError):
    """The sync cannot run as asked. Nothing was written to the live index."""


@dataclass
class SyncReport:
    mode: str
    out_dir: str
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    chunks_before: int = 0
    chunks_after: int = 0
    chunks_embedded: int = 0
    seconds: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def read_record(index_dir: Path) -> dict[str, str] | None:
    path = Path(index_dir) / RECORD_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_record(index_dir: Path, record: dict[str, str]) -> None:
    path = Path(index_dir) / RECORD_NAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _hash_documents(data_dir: Path) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Name -> sha256 for every PDF, leaving out exact copies of a file already seen."""
    hashes: dict[str, str] = {}
    first_with: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    for path in list_documents(data_dir):
        digest = sha256_file(path)
        if digest in first_with:
            skipped.append((path.name, f"is a duplicate of {first_with[digest]}"))
            continue
        first_with[digest] = path.name
        hashes[path.name] = digest
    return hashes, skipped


def sync_index(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    from_dir: str | Path | None = None,
    full: bool = False,
    embedding_function: Any = None,
) -> SyncReport:
    """Write an up-to-date index to out_dir, starting from the index in from_dir when it has a record."""
    from src.retriever import HybridRetriever

    started = time.perf_counter()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SyncError(f"{out_dir} is not empty. The sync only writes to a new folder")
    if from_dir is not None and Path(from_dir).resolve() == out_dir.resolve():
        raise SyncError("the output folder is the live index. The sync never writes to the live index")

    hashes, skipped = _hash_documents(data_dir)
    if not hashes:
        raise SyncError(f"no PDFs in {data_dir}")

    old = None if full or from_dir is None else read_record(Path(from_dir))
    if old is None:
        mode, old = "full", {}
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        mode = "incremental"
        shutil.copytree(from_dir, out_dir, dirs_exist_ok=True)

    retriever = HybridRetriever(persist_dir=out_dir, embedding_function=embedding_function)
    if mode == "incremental":
        # chunks of another size or vectors from another model cannot be mixed into this index
        before = retriever.check_index()
        if not before.ok:
            raise SyncError(
                "the live index does not match the configuration, so it cannot be updated in place: "
                + "; ".join(before.problems)
                + ". Rebuild it with --full"
            )

    report = SyncReport(mode=mode, out_dir=str(out_dir), skipped=skipped, chunks_before=len(retriever._bm25_chunks))
    report.added = sorted(n for n in hashes if n not in old)
    report.changed = sorted(n for n in hashes if n in old and old[n] != hashes[n])
    report.removed = sorted(n for n in old if n not in hashes)
    report.unchanged = sum(1 for n in hashes if old.get(n) == hashes[n])

    record = {n: h for n, h in old.items() if hashes.get(n) == h}
    drop = set(report.removed)
    new_chunks: list[dict[str, Any]] = []
    for name in report.added + report.changed:
        pages, problem = read_document(data_dir / name)
        if problem:
            report.skipped.append((name, problem))
            if name in old:
                record[name] = old[name]  # keep the version that was readable, and try again next time
            continue
        if name in old:
            drop.add(name)
        new_chunks.extend(chunk_pages(pages))
        record[name] = hashes[name]

    # a new file that could not be read was not added
    report.added = [n for n in report.added if n in record]

    if mode == "full":
        if not new_chunks:
            raise SyncError("no document could be indexed")
        retriever.build_index(new_chunks)
    elif drop or new_chunks:
        retriever.apply_changes(drop, new_chunks)
    write_record(out_dir, record)

    report.chunks_embedded = len(new_chunks)
    report.chunks_after = len(retriever._bm25_chunks)
    report.problems = retriever.check_index().problems
    report.seconds = round(time.perf_counter() - started, 1)
    return report


def _print(report: SyncReport) -> None:
    print(
        f"{report.mode} sync to {report.out_dir} in {report.seconds} s: "
        f"{len(report.added)} added, {len(report.changed)} changed, {len(report.removed)} removed, "
        f"{report.unchanged} unchanged. Chunks {report.chunks_before} -> {report.chunks_after}, "
        f"{report.chunks_embedded} embedded."
    )
    for name, reason in report.skipped:
        print(f"  skipped {name}: it {reason}")
    if report.ok:
        print("The new index passes its checks. Point CHROMA_DIR at it and restart to switch.")
    else:
        print("The new index FAILS its checks, do not switch to it:")
        for problem in report.problems:
            print(f"  - {problem}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(DATA_DIR), help="the documents folder")
    parser.add_argument("--from", dest="from_dir", default=str(CHROMA_DIR), help="the live index, read only")
    parser.add_argument("--out", required=True, help="a new, empty folder for the updated index")
    parser.add_argument("--full", action="store_true", help="re-embed every document")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    try:
        report = sync_index(args.data, args.out, from_dir=args.from_dir, full=args.full)
    except SyncError as exc:
        print(f"sync refused: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(asdict(report) | {"ok": report.ok}, indent=2))
    else:
        _print(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
