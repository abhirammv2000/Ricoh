# Retrieval at 10,000 documents

Citera was built and measured on 733 documents. This is what happened at 10,000: what broke, what changed, and how well
it finds things now. The raw numbers are in [eval/scale_eval.md](../eval/scale_eval.md).

## The corpus

The 733 Ricoh PDFs, plus 9,267 IBM support notes from [TechQA](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)
(Apache-2.0), each written as a real PDF. That makes 10,000 documents and 23,329 chunks. The notes are full of error
codes, property names and install steps, like the Ricoh documents, so they compete for the same questions. Copies of
the Ricoh documents, or unrelated web text, would have made the test easier.

TechQA also brings 610 questions that real users asked, each answered by one known note. Nothing in Citera was tuned on
them.

## Does it still find the right document?

A question counts as found when a document that answers it is among the first 1, 3 or 5 documents.

| Questions | Documents | @1 | @3 | @5 |
|---|---|---|---|---|
| Ricoh, 100 | 733 | 0.78 | 0.89 | 0.94 |
| Ricoh, 100 | 10,000 | 0.75 | 0.93 | 0.94 |
| TechQA, 610 | 10,000 | 0.50 | 0.66 | 0.73 |

Adding 9,267 documents cost the Ricoh questions 3 points at the first place and nothing at five.

The TechQA number is the one to expect on documents Citera has not seen. The Ricoh questions were generated from the
documents, so they share words with them. The TechQA questions are forum posts, often long, and describe a symptom
where the note describes a cause. Using both searches still helps there: 0.73 together, against 0.68 for vectors alone
and 0.63 for keywords alone.

**The reranker does not help.** Citera has an optional cross-encoder (`ms-marco-MiniLM-L-6-v2`) that reorders the
passages before the best five are kept. I expected it to raise the TechQA number, so I tried it on 200 of those questions
and all 100 Ricoh ones ([eval/rerank_eval.json](../eval/rerank_eval.json)):

| | TechQA @1 | TechQA @5 | Ricoh @1 | Ricoh @5 |
|---|---|---|---|---|
| No reranker | 0.50 | 0.73 | 0.75 | 0.94 |
| Best of 20 passages | 0.52 | 0.715 | 0.76 | 0.96 |
| Best of 50 passages | 0.515 | 0.705 | 0.74 | 0.95 |

None of these differences is significant. On TechQA at five, the reranker over 20 passages found 12 documents the plain
search missed and lost 15 it had (p = 0.70). It also adds two to three seconds a question on a laptop CPU, so it stays
off.

The right note is among the first 20 passages for 85% of the TechQA questions and among the first five for 73%. So there
is room for a better reranker, but 15% of the notes are not found by either search, and no reranker can fix that. The
next thing to try is an embedding model trained on this kind of question.

## What was too slow

Median and 95th percentile on a laptop CPU, 10,000 documents:

| Step | Before | Now |
|---|---|---|
| Keyword search | 474 ms / 1,300 ms | 3.9 ms / 9.2 ms |
| Vector search | 5.6 ms / 12.2 ms | 1.1 ms / 1.6 ms |
| Vector search limited to the documents a caller may read | 68 ms / 112 ms | the same exact search, with a mask |
| Embedding the question | 47 ms / 64 ms | not changed |
| **Whole retrieval** | | **59 ms / 76 ms** |

**Keyword search.** `rank_bm25` scores every chunk for every word in the question. `src/bm25.py` keeps, for each word, a
list of the chunks that contain it, and only looks at those. The scores are the same to the last bit, which
`tests/test_bm25.py` checks, so every earlier measurement still holds.

**Vector search.** Chroma searches with HNSW, which is approximate, and here it returned 96.9% of the true ten nearest
chunks. All 23,329 vectors take 34 MB, so Citera now holds them in memory and compares the question with every one. That
is exact, faster at this size, and lets hidden documents be left out before ranking
([ACCESS_CONTROL.md](ACCESS_CONTROL.md)). Chroma still stores the vectors. With the same questions asked in turn with
access control off and on, turning it on added about 1% to the time.

On the 733-document index the new code returns the same chunks in the same order for 99 of the 100 questions, with the
same recall.

## Building the index

Reading and chunking 10,000 PDFs took about five minutes. Embedding took 77 minutes at about 5 chunks a second,
in a run where the laptop was on battery and went to sleep for part of it. Treat that as an upper bound: short runs on
the same machine did 11 a second. The build peaked at 1.2 GB of memory and skipped no files. After the first build,
`python -m src.index_sync` embeds only the documents that changed.

## Limits

- Exact vector search takes time in proportion to the number of chunks. At 1 ms for 23,000 chunks there is a lot of
  room, but somewhere in the millions an approximate index, or a search service, becomes the better choice.
- The index is loaded into each process. The service runs as one instance today, and a second one would load its own
  copy.
- The times were taken with the laptop plugged in. On battery the same search took about five times as long.
- These are search times for one caller at a time. Load with many callers was not measured at this size.
- The recall numbers are about finding the document. Answer quality was judged at 733 documents and not at 10,000.
- The live demo has served this index since 2026-12-28, on one Cloud Run instance with 1 CPU and 2 GB. It starts in
  about 33 seconds after a quiet spell. The times above are from the laptop, not from there.

## Doing it again

```bash
python -m eval.scale_corpus
python -m src.index_sync --data eval/indexes/scale/docs --out eval/indexes/scale/index --full
python -m eval.scale_eval
python -m eval.rerank_eval        # needs requirements-reranker.txt
```

No step calls a language model, so none of it costs money.
