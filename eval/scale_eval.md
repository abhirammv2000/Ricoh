# Retrieval at 10,000 documents

Written by `python -m eval.scale_eval`. What it means is in [docs/SCALE.md](../docs/SCALE.md).

10,000 documents, 23,329 chunks, 34.2 MB of vectors. Intel64 Family 6 Model 170 Stepping 4, GenuineIntel, Windows.

| Questions and index | recall@1 | recall@3 | recall@5 |
|---|---|---|---|
| ricoh, 733 documents | 0.780 | 0.890 | 0.940 |
| ricoh, 10,000 documents | 0.750 | 0.930 | 0.940 |
| techqa, 10,000 documents | 0.502 | 0.659 | 0.733 |
| techqa, vector only | 0.480 | 0.621 | 0.677 |
| techqa, keyword only | 0.470 | 0.587 | 0.625 |

| Step | median | 95th percentile |
|---|---|---|
| whole retrieval, now | 59.4 ms | 76.2 ms |
| query embedding | 47.4 ms | 64.4 ms |
| keyword, before (rank_bm25) | 474.3 ms | 1299.7 ms |
| keyword, now (inverted index) | 3.9 ms | 9.2 ms |
| vector, before (Chroma HNSW) | 5.6 ms | 12.2 ms |
| vector, now (exact) | 1.1 ms | 1.6 ms |
| filtered vector, Chroma where | 67.8 ms | 111.5 ms |

Keyword scores identical to rank_bm25: True. Share of the true 10 nearest chunks that Chroma's HNSW index found: 96.9%.

Access control: 2,130 searches as three callers returned 6,697 documents, 0 of them not allowed.
