# Chunk size and overlap sweep (retrieval only)

Retrieval only, no LLM, MiniLM embeddings, top_k=10 per retriever, RRF to 5, the 100 benchmark questions. Document-level scoring, like every retrieval number in this repo.

## The corpus

- 986 pages in 733 documents. Median page 391 words, 90th percentile 705, longest 991.
- Pages at or under 100 / 200 / 300 / 500 / 800 words: 7% / 22% / 38% / 66% / 96%. A page under the chunk size is one chunk whatever the size, so the size only changes the longer pages.
- 80% of pages are longer than the 256 tokens MiniLM reads. Vector search sees only the start of a chunk longer than that, BM25 sees all of it.

## Results

Size and overlap are in words. Context is the mean words in the 5 chunks sent to the model.

| size / overlap | chunks | context | hybrid R@1 | hybrid R@5 | MRR | missed | dev R@5 | holdout R@5 | vector R@5 | BM25 R@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 / 10 | 4816 | 467 | 0.67 | 0.89 | 0.77 | 11 | 0.871 | 0.933 | 0.89 | 0.84 |
| 200 / 20 | 2615 | 874 | 0.67 | 0.92 | 0.78 | 8 | 0.914 | 0.933 | 0.89 | 0.90 |
| 300 / 30 | 1877 | 1208 | 0.73 | 0.92 | 0.81 | 8 | 0.914 | 0.933 | 0.83 | 0.90 |
| **500 / 50 (current)** | 1322 | 1749 | 0.78 | 0.94 | 0.84 | 6 | 0.943 | 0.933 | 0.88 | 0.88 |
| 800 / 80 | 1027 | 2263 | 0.71 | 0.93 | 0.80 | 7 | 0.929 | 0.933 | 0.83 | 0.88 |
| whole page | 986 | 2321 | 0.71 | 0.93 | 0.79 | 7 | 0.929 | 0.933 | 0.83 | 0.88 |
| 200 / 0 | 2500 | 872 | 0.75 | 0.92 | 0.83 | 8 | 0.914 | 0.933 | 0.88 | 0.91 |
| 200 / 50 | 2840 | 885 | 0.73 | 0.93 | 0.81 | 7 | 0.914 | 0.967 | 0.91 | 0.90 |
| 500 / 0 | 1321 | 1731 | 0.74 | 0.96 | 0.83 | 4 | 0.971 | 0.933 | 0.88 | 0.89 |
| 500 / 100 | 1327 | 1792 | 0.77 | 0.95 | 0.84 | 5 | 0.957 | 0.933 | 0.86 | 0.88 |

## Small-to-big: search small chunks, send the whole page

Hybrid search over small chunks, then each hit is replaced by its page and the first 5 distinct pages go to the model. top_k is per retriever. Context is the mean words in those 5 pages.

| method | context | R@1 | R@5 | MRR | missed | dev R@5 | holdout R@5 |
|---|---|---|---|---|---|---|---|
| **500 / 50 chunks (current)** | 1749 | 0.78 | 0.94 | 0.84 | 6 | 0.943 | 0.933 |
| 100 / 10 -> page, top_k 10 | 2412 | 0.67 | 0.91 | 0.77 | 9 | 0.900 | 0.933 |
| 100 / 10 -> page, top_k 20 | 2392 | 0.67 | 0.92 | 0.77 | 8 | 0.914 | 0.933 |
| 200 / 20 -> page, top_k 10 | 2332 | 0.67 | 0.92 | 0.78 | 8 | 0.914 | 0.933 |
| 200 / 20 -> page, top_k 20 | 2424 | 0.71 | 0.94 | 0.81 | 6 | 0.943 | 0.933 |
| 300 / 30 -> page, top_k 10 | 2356 | 0.73 | 0.92 | 0.81 | 8 | 0.914 | 0.933 |
