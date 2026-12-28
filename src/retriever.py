"""Hybrid retrieval: ChromaDB vector search and BM25, merged with reciprocal rank fusion.

Vector search runs offline with chromadb's bundled MiniLM, so retrieval needs no API key. BM25
catches exact things the vectors miss, like error codes and model numbers. Both indexes are saved
to disk. RRF merges the two ranked lists by rank, because their scores aren't comparable.

Both searches score every chunk and are exact. Chroma stores the vectors, but its approximate index is not used to
search them: with 10,000 documents a plain matrix product takes a few milliseconds, never misses a neighbour, and lets
a document the caller may not read be left out before ranking (src/access.py). docs/SCALE.md has the measurements.
"""

from __future__ import annotations

import logging
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.utils import embedding_functions

from src.access import AccessError, AccessPolicy, Principal, current_policy
from src.bm25 import InvertedBM25, top_rows
from src.config import (
    BM25_CHUNKS_PATH,
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    RERANK_CANDIDATE_POOL,
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RETRIEVAL_FINAL_K,
    RETRIEVAL_TOP_K,
    RRF_K,
)
from src.guardrails import looks_like_instructions
from src.index_manifest import (
    DEFAULT_EMBEDDING_NAME,
    IndexCheck,
    IndexManifest,
    check_files,
    make_manifest,
    verify_index,
    write_manifest,
)
from src.privacy import describe_query, trace_query

logger = logging.getLogger(__name__)

# the cross-encoder is slow to load, so keep it
_reranker = None

# making a retriever reopens chroma and unpickles the whole BM25 index, so share one
_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()

# how many different sets of groups to keep a ready-made mask for
MAX_CACHED_MASKS = 256


def get_retriever() -> HybridRetriever:
    """The shared HybridRetriever, made on first use. Call reset_retriever() after rebuilding the index."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:  # two first requests at once would load the index twice
            if _retriever is None:
                _retriever = HybridRetriever()
    return _retriever


def reset_retriever() -> None:
    """Drop the cached retriever so the next get_retriever() reloads from disk."""
    global _retriever
    _retriever = None


def _get_embedding_function():
    """The chroma embedding function for EMBEDDING_MODEL.

    None means leave the argument out so chroma uses its default (see __init__). Passing
    embedding_function=None explicitly would break every upsert.
    """
    if not EMBEDDING_MODEL:
        return None
    logger.info("Using embedding model '%s'.", EMBEDDING_MODEL)
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def _get_reranker(enabled: bool | None = None):
    """Load the cross-encoder the first time it's needed, or None if reranking is off.

    enabled defaults to RERANKER_ENABLED, the sweep passes it explicitly.
    """
    global _reranker
    want = RERANKER_ENABLED if enabled is None else enabled
    if not want:
        return None
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder  # lazy, heavy
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "RERANKER_ENABLED=true but sentence-transformers is not "
                "installed.  Run: pip install -r requirements-reranker.txt"
            ) from exc
        logger.info("Loading cross-encoder reranker '%s'...", RERANKER_MODEL)
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


@dataclass(frozen=True)
class _Vectors:
    """The vector index in memory. Row i of matrix belongs to ids[i], a chunk of documents[i]."""

    ids: list[str]
    documents: list[str]
    matrix: np.ndarray


class HybridRetriever:
    """Vector search plus BM25, merged with RRF.

    Call build_index(chunks) once, then retrieve(query). On later runs the constructor loads the
    saved BM25 index, so build_index isn't needed again.
    """

    def __init__(
        self,
        persist_dir: str | Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_function: Any = None,
    ) -> None:
        """Open (or create) the chroma collection and load the saved BM25 index if there is one.

        embedding_function overrides EMBEDDING_MODEL. It's None in production, the sweep passes one.
        """
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        # the BM25 files sit next to the chroma store they belong to. With fixed paths, a retriever
        # pointed at another folder got that folder's vectors and the default BM25 index.
        self._bm25_index_path = self._persist_dir / BM25_INDEX_PATH.name
        self._bm25_chunks_path = self._persist_dir / BM25_CHUNKS_PATH.name

        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
        )

        # leave embedding_function out (don't pass None) when no model is set, so chroma uses its
        # own default. None would override it and every upsert would fail.
        collection_kwargs: dict[str, Any] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine"},  # cosine similarity
        }
        embedding_fn = embedding_function or _get_embedding_function()
        if embedding_fn is not None:
            collection_kwargs["embedding_function"] = embedding_fn
        # the name goes into the index manifest, which is how a changed model is noticed. A function passed in
        # by the caller can name itself, and otherwise it is recorded as custom
        if embedding_function is not None:
            name = getattr(embedding_function, "name", None)
            self.embedding_name = str((name() if callable(name) else name) or "custom")
        else:
            self.embedding_name = EMBEDDING_MODEL or DEFAULT_EMBEDDING_NAME

        self._embed = embedding_fn or embedding_functions.DefaultEmbeddingFunction()

        self._collection = self._client.get_or_create_collection(**collection_kwargs)

        # the vectors in memory, read from chroma on the first search and dropped when the index changes
        self._vectors: _Vectors | None = None
        self._masks: dict[tuple[str, frozenset[str]], tuple[np.ndarray, np.ndarray]] = {}
        self._load_lock = threading.Lock()

        # load the saved BM25 index if there is one
        self._bm25: InvertedBM25 | None = None
        self._bm25_chunks: list[dict[str, Any]] = []
        self._load_bm25()

        logger.info(
            "HybridRetriever ready - Chroma collection '%s' "
            "(%d existing docs) at '%s'.  BM25: %s",
            collection_name,
            self._collection.count(),
            self._persist_dir,
            "loaded" if self._bm25 is not None else "NOT loaded",
        )

    # bm25 save and load

    def _save_bm25(self) -> None:
        """Pickle the BM25 index and its chunk list."""
        self._bm25_index_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self._bm25_index_path, "wb") as f:
            pickle.dump(self._bm25, f)

        with open(self._bm25_chunks_path, "wb") as f:
            pickle.dump(self._bm25_chunks, f)

        logger.info(
            "BM25 index + chunks saved to '%s'.", self._bm25_index_path.parent
        )

    def _load_bm25(self) -> None:
        """Load the pickled BM25 index and chunks, if they exist."""
        if self._bm25_index_path.exists() and self._bm25_chunks_path.exists():
            # a pickle runs code when it is loaded, so a file that differs from the manifest is not loaded
            check_files(self._persist_dir, self._bm25_index_path, self._bm25_chunks_path)
            with open(self._bm25_index_path, "rb") as f:
                saved = pickle.load(f)
            # an index built before src/bm25.py existed holds a BM25Okapi
            self._bm25 = saved if isinstance(saved, InvertedBM25) else InvertedBM25.from_okapi(saved)

            with open(self._bm25_chunks_path, "rb") as f:
                self._bm25_chunks = pickle.load(f)

            logger.info(
                "BM25 index loaded from disk: %d chunks.",
                len(self._bm25_chunks),
            )
        else:
            logger.info("No persisted BM25 index found - will need build_index().")

    # building the index

    def build_index(self, chunks: list[dict[str, Any]]) -> None:
        """Add the chunks from ingest.py to chroma and build the BM25 index.

        Safe to run twice, since chroma upserts by id. Chunks need id, text, source_document,
        page_number and chunk_index.
        """
        if not chunks:
            logger.warning("build_index called with empty chunk list.")
            return

        self._upsert(chunks)
        self._rebuild_bm25(chunks)

    def apply_changes(self, remove_documents: set[str], new_chunks: list[dict[str, Any]]) -> None:
        """Delete every chunk of the named documents, add new_chunks, and rebuild BM25 from what is left.

        Only new_chunks are embedded, which is the expensive part, so an update costs time in proportion to what
        changed. BM25 has no incremental update, but rebuilding it from the stored chunks takes about a second.
        index_sync.py calls this on a copy of the live index, never on the live one.
        """
        self._forget_loaded()
        for name in sorted(remove_documents):
            self._collection.delete(where={"source_document": name})
        if new_chunks:
            self._upsert(new_chunks)
        kept = [c for c in self._bm25_chunks if c["source_document"] not in remove_documents]
        all_chunks = kept + list(new_chunks)
        if not all_chunks:
            raise ValueError("the update would leave the index empty")
        self._rebuild_bm25(all_chunks)

    def _upsert(self, chunks: list[dict[str, Any]]) -> None:
        self._forget_loaded()
        # chroma caps a single upsert at about 41k docs, so go in batches of 5000
        batch_size = 5_000

        logger.info(
            "Upserting %d chunks into ChromaDB collection '%s'...",
            len(chunks),
            self._collection.name,
        )

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[
                    {
                        "source_document": c["source_document"],
                        "page_number": c["page_number"],
                        "chunk_index": c["chunk_index"],
                    }
                    for c in batch
                ],
            )
            logger.info(
                "  ChromaDB upsert batch %d-%d done.",
                i,
                min(i + batch_size, len(chunks)) - 1,
            )

    def _rebuild_bm25(self, chunks: list[dict[str, Any]]) -> None:
        # plain lowercase split, no stemming, so codes like SC542 still match
        tokenised_corpus = [
            c["text"].lower().split() for c in chunks
        ]
        self._bm25 = InvertedBM25(tokenised_corpus)
        self._bm25_chunks = chunks
        self._forget_loaded()
        self._save_bm25()
        self._write_manifest(chunks)

        logger.info(
            "BM25 index built and persisted: %d chunks.", len(chunks)
        )

    # the index manifest

    def _stored_embedding_dim(self) -> int | None:
        """The size of the vectors in the collection, or None if it is empty."""
        if self._collection.count() == 0:
            return None
        sample = self._collection.get(limit=1, include=["embeddings"])["embeddings"]
        return len(sample[0]) if sample is not None and len(sample) else None

    def _write_manifest(self, chunks: list[dict[str, Any]]) -> IndexManifest:
        manifest = make_manifest(
            self._persist_dir,
            collection=self._collection.name,
            embedding_model=self.embedding_name,
            embedding_dim=self._stored_embedding_dim() or 0,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            chunks=chunks,
            bm25_index_path=self._bm25_index_path,
            bm25_chunks_path=self._bm25_chunks_path,
        )
        write_manifest(self._persist_dir, manifest)
        return manifest

    def add_missing_manifest(self) -> IndexManifest:
        """A manifest for an index that was built before manifests existed. It records the index as it is and
        the current configuration, so only run it on an index you know was built with that configuration."""
        if not self.bm25_ready:
            raise RuntimeError("there is no BM25 index to describe")
        return self._write_manifest(self._bm25_chunks)

    def check_index(self, require_manifest: bool = True) -> IndexCheck:
        """Compare this index with its manifest and with the configuration. See src/index_manifest.py."""
        result = verify_index(
            self._persist_dir,
            embedding_model=self.embedding_name,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            vector_count=self._collection.count(),
            bm25_count=len(self._bm25_chunks),
            embedding_dim=self._stored_embedding_dim(),
            require_manifest=require_manifest,
        )
        # a warning and not a problem: the answer path withholds such chunks from the model anyway
        suspicious = [c for c in self._bm25_chunks if looks_like_instructions(c.get("text", ""))]
        if suspicious:
            result.warnings.append(
                f"{len(suspicious)} chunk(s) in the index look like instructions to the model, "
                f"for example in {suspicious[0].get('source_document', '?')}. They are withheld at answer time."
            )
        return result

    # what is kept in memory, and who may see it

    def _forget_loaded(self) -> None:
        with self._load_lock:
            self._vectors = None
            self._masks.clear()

    def _load_vectors(self) -> _Vectors:
        """Every vector in the collection as one matrix, with the id and document of each row."""
        with self._load_lock:
            if self._vectors is None:
                stored = self._collection.get(include=["embeddings", "metadatas"])
                matrix = np.asarray(stored["embeddings"], dtype=np.float32)
                if matrix.size:
                    # unit length, so a dot product is the cosine similarity
                    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                    matrix = matrix / np.where(norms == 0, 1, norms)
                self._vectors = _Vectors(
                    ids=stored["ids"],
                    documents=[str(m["source_document"]) for m in stored["metadatas"]],
                    matrix=matrix,
                )
            return self._vectors

    def document_names(self) -> list[str]:
        """Every document in the index, by name."""
        return sorted({c["source_document"] for c in self._bm25_chunks} | set(self._load_vectors().documents))

    def _readable_rows(self, policy: AccessPolicy, principal: Principal) -> tuple[np.ndarray, np.ndarray]:
        """Which vector rows and which BM25 rows this caller may read, as two arrays of true and false."""
        key = (policy.version, policy.groups_of(principal))
        found = self._masks.get(key)
        if found is None:
            vector_documents = self._load_vectors().documents
            bm25_documents = [c["source_document"] for c in self._bm25_chunks]
            readable = policy.readable({*vector_documents, *bm25_documents}, principal)
            found = (
                np.array([d in readable for d in vector_documents], dtype=bool),
                np.array([d in readable for d in bm25_documents], dtype=bool),
            )
            with self._load_lock:
                if len(self._masks) >= MAX_CACHED_MASKS:
                    self._masks.clear()
                self._masks[key] = found
        return found

    # vector search

    def _vector_search(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        allowed: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """The top chunks by cosine similarity, each with id, text, source, page, chunk_index and score."""
        vectors = self._load_vectors()
        if not vectors.ids:
            logger.warning("Vector store is empty; returning no vector hits.")
            return []

        embedded = np.asarray(self._embed([query])[0], dtype=np.float32)
        if embedded.shape[0] != vectors.matrix.shape[1]:
            raise ValueError(
                f"the query vector has {embedded.shape[0]} dimensions and the index has {vectors.matrix.shape[1]}"
            )
        scores = vectors.matrix @ (embedded / (float(np.linalg.norm(embedded)) or 1.0))
        rows = top_rows(scores, top_k, allowed)
        if not len(rows):
            return []

        wanted = [vectors.ids[row] for row in rows]
        stored = self._collection.get(ids=wanted, include=["documents", "metadatas"])
        by_id = {
            chunk_id: (text, meta)
            for chunk_id, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"], strict=True)
        }
        return [
            {
                "id": chunk_id,
                "text": by_id[chunk_id][0],
                "source_document": by_id[chunk_id][1]["source_document"],
                "page_number": by_id[chunk_id][1]["page_number"],
                "chunk_index": by_id[chunk_id][1]["chunk_index"],
                "score": float(scores[row]),
            }
            for chunk_id, row in zip(wanted, rows, strict=True)
        ]

    # bm25 search

    def _bm25_search(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        allowed: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Top chunks by BM25, in the same shape as _vector_search but with the raw BM25 score."""
        if self._bm25 is None:
            logger.warning("BM25 index not built; returning empty.")
            return []

        scores = self._bm25.get_scores(query.lower().split())
        ranked: list[dict[str, Any]] = []
        for row in top_rows(scores, top_k, allowed):
            if scores[row] <= 0:
                break  # the rest score zero
            chunk = self._bm25_chunks[row]
            ranked.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "source_document": chunk["source_document"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    "score": float(scores[row]),
                }
            )

        return ranked

    # rank fusion

    @staticmethod
    def _rrf_fuse(
        *ranked_lists: list[dict[str, Any]],
        k: int = RRF_K,
        final_k: int = RETRIEVAL_FINAL_K,
    ) -> list[dict[str, Any]]:
        """Merge ranked lists with reciprocal rank fusion and return the top final_k.

        A chunk's score is the sum of 1 / (k + rank) over the lists it appears in. It uses ranks
        only, so cosine and BM25 scores don't need to be on the same scale. Each result gets an
        rrf_score.
        """
        fused_scores: dict[str, float] = {}
        doc_lookup: dict[str, dict[str, Any]] = {}

        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                doc_id = doc["id"]
                fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                    1.0 / (k + rank)
                )
                # keep the first copy we see
                if doc_id not in doc_lookup:
                    doc_lookup[doc_id] = doc

        sorted_ids = sorted(
            fused_scores, key=fused_scores.get, reverse=True  # type: ignore[arg-type]
        )[:final_k]

        results: list[dict[str, Any]] = []
        for doc_id in sorted_ids:
            entry = dict(doc_lookup[doc_id])  # shallow copy
            entry["rrf_score"] = fused_scores[doc_id]
            results.append(entry)

        return results

    # public api

    def retrieve(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        final_k: int = RETRIEVAL_FINAL_K,
        rerank: bool | None = None,
        access: Principal | None = None,
    ) -> list[dict[str, Any]]:
        """Vector search and BM25, fused with RRF. This is what the agent calls.

        top_k is the candidates per method, final_k how many fused results to return, and rerank
        overrides RERANKER_ENABLED for this call (only the sweep does that).

        access is who is asking. With an access policy set it is required, and documents that caller may not read
        are left out before ranking. With no policy it is ignored.
        """
        policy = current_policy()
        if policy is not None and access is None:
            raise AccessError("access control is on and this search did not say who is asking")
        logger.info("Retrieving (%s)", describe_query(query))  # the question itself is not logged

        # imported here to avoid a cycle (instrumentation imports llm_factory, which imports config)
        from src.instrumentation import span as _span

        with _span("retrieval", query=trace_query(query)[:200], top_k=top_k, final_k=final_k) as sp:
            vector_allowed = bm25_allowed = None
            if policy is not None and access is not None:
                vector_allowed, bm25_allowed = self._readable_rows(policy, access)
                hidden = int(bm25_allowed.size - bm25_allowed.sum())
                sp.set(access_subject=access.subject, access_policy=policy.version, chunks_hidden=hidden)
                logger.info(
                    "  Access: subject=%s policy=%s hidden=%d of %d chunks",
                    access.subject, policy.version, hidden, bm25_allowed.size,
                )
            vector_results = self._vector_search(query, top_k=top_k, allowed=vector_allowed)
            bm25_results = self._bm25_search(query, top_k=top_k, allowed=bm25_allowed)

            logger.info(
                "  Vector hits: %d | BM25 hits: %d",
                len(vector_results),
                len(bm25_results),
            )

            reranker = _get_reranker(rerank)

            # with a reranker, fuse a bigger pool so it has more to reorder
            fuse_k = max(final_k, RERANK_CANDIDATE_POOL) if reranker else final_k
            fused = self._rrf_fuse(vector_results, bm25_results, final_k=fuse_k)

            if reranker is not None and fused:
                fused = self._rerank(reranker, query, fused, final_k)
                logger.info("  Reranked to top %d.", len(fused))
            else:
                logger.info("  Fused results: %d", len(fused))

            sp.set(
                vector_hits=len(vector_results),
                bm25_hits=len(bm25_results),
                reranked=reranker is not None,
                # which chunks went to the llm
                chunks=[
                    {
                        "id": d["id"],
                        "doc": d["source_document"],
                        "page": d["page_number"],
                        "rrf": round(d.get("rrf_score", 0.0), 5),
                    }
                    for d in fused
                ],
            )

        return fused

    @staticmethod
    def _rerank(
        reranker,
        query: str,
        docs: list[dict[str, Any]],
        final_k: int,
    ) -> list[dict[str, Any]]:
        """Re-score with the cross-encoder and keep the top final_k, each with a rerank_score."""
        pairs = [(query, d["text"]) for d in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(
            zip(docs, scores, strict=False), key=lambda x: x[1], reverse=True
        )[:final_k]
        out: list[dict[str, Any]] = []
        for doc, score in ranked:
            entry = dict(doc)
            entry["rerank_score"] = float(score)
            out.append(entry)
        return out

    def warm_up(self) -> None:
        """Load the embedding model and the vectors, so the first question does not wait for them. Returns no text."""
        self._load_vectors()
        self._embed(["warm up"])

    @property
    def index_size(self) -> int:
        """How many chunks are in the chroma collection."""
        return self._collection.count()

    @property
    def bm25_ready(self) -> bool:
        """Whether the BM25 index is loaded."""
        return self._bm25 is not None


# quick manual check

if __name__ == "__main__":
    import sys
    import time

    from src.ingest import ingest_all

    print("=" * 70)
    print("  Citera retrieval smoke test")
    print("=" * 70)

    print("\nIngesting PDFs...")
    chunks = ingest_all()

    if not chunks:
        print("No chunks found. Place PDFs in data/ first.")
        sys.exit(1)

    print(f"   {len(chunks)} chunks ingested.")

    print("\nBuilding hybrid index (ChromaDB + BM25)...")
    t0 = time.perf_counter()
    retriever = HybridRetriever()
    retriever.build_index(chunks)
    elapsed = time.perf_counter() - t0
    print(f"   Index built in {elapsed:.1f}s - {retriever.index_size} docs in ChromaDB.")
    print(f"   BM25 ready: {retriever.bm25_ready}")

    sample_queries = [
        "How do I fix error SC542?",
        "What paper sizes does the bypass tray support?",
        "How to configure network settings?",
    ]

    for query in sample_queries:
        print(f"\nQuery: \"{query}\"")
        print("-" * 60)
        results = retriever.retrieve(query)

        if not results:
            print("   (no results)")
            continue

        for i, r in enumerate(results, 1):
            snippet = r["text"][:120].replace("\n", " ") + "..."
            print(
                f"   {i}. [{r['source_document']} p.{r['page_number']}] "
                f"(RRF={r['rrf_score']:.4f})"
            )
            print(f"      {snippet}")

    print("\n" + "=" * 70)
    print("Smoke test complete.")
    print("=" * 70)
