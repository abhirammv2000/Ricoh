# Citera: an agentic RAG system for technical support

Citera answers questions about RICOH ProcessDirector using 733 help documents. Every answer has page-level citations. When the documents don't contain the answer, it says so instead of guessing.

**Live demo:** https://citera-theta.vercel.app

The page is React and TypeScript on Vercel ([web/](web/)). It calls the FastAPI service in [api/](api/) on Google Cloud Run through a server-side route that holds the API key, so the browser never sees it.

The demo searches 10,000 documents and runs on `gemini-3.6-flash`. You pick a team to ask as: Ricoh support, IBM support or both. Each team can only search its own documents, so *What does the media matching feature do?* is answered for the Ricoh team and declined for the IBM team. The scores below are for `claude-sonnet-4-6` over the 733 Ricoh documents, and in the provider comparison in [docs/EVALUATION.md](docs/EVALUATION.md) Gemini Flash scored correctness 0.953 against Sonnet's 0.993 on 20 questions. The service scales to zero, so the first visit after a quiet spell is slow while it starts.

It started as a group course project. Jayan Agarwal built the first version: ingestion, hybrid retrieval and the first agent loop. I rewrote much of the retrieval and agent code and added the evaluation harness, the ablation, the router and tool calling, per-request tracing, the API and the deployment path. `git log` shows who did what.

## What I found

I built a plan, retrieve, verify and retry pipeline and then measured it. One retrieval call turned out to be the best default, so the planner and verifier are off unless you switch them on.

Scores on 100 questions (70 dev, 30 held out). `claude-opus-5` judged `claude-sonnet-4-6` over the full corpus. Brackets are 95% bootstrap intervals.

| Metric | Score |
|---|---|
| Groundedness | 0.96 [0.95-0.98] |
| Correctness | 0.97 [0.94-0.99] |
| Citation precision | 1.00 |
| Answer vs refuse | 0.98 |
| Retrieval recall@5 | 0.94 |

Cost is $0.0157 and 10.1 s per query, with 1 LLM call.

The ablation, on the 70 dev questions:

| Config | Pipeline | Calls | Cost/query | Evidence recall | Correct |
|---|---|---|---|---|---|
| A | retrieve, synthesize | 1.0 | $0.0156 | 0.94 | 0.97 |
| B | A + planner | 2.0 | $0.0262 | 1.00 | 0.99 |
| C | B + verifier and retry | 3.0 | $0.0414 | 1.00 | 0.99 |

- The verifier asked for a retry on 0 of 90 questions, so it stays off.
- The planner raises evidence recall from 0.94 to 1.00 on the dev questions. On the 30 held-out questions A and B both reach 0.93, so that gain doesn't carry over. Across all 120 questions I tested, correctness goes from 0.961 to 0.978 (p = 0.0015). That is a small real gain for 1.6x the cost, so the planner stays behind `USE_PLANNER`.
- An earlier 10-question set gave flattering numbers. Growing it to 100 moved groundedness from 0.98 to 0.96.
- A cross-provider test on 20 questions found `gemini-3.6-flash` close to Sonnet on quality (0.95 against 0.99 correctness), while `gpt-4o-mini` loses 0.21 correctness. I first reported Gemini as 50 times cheaper. That was wrong, because of a wrong price in my table and uncounted thinking tokens ([the correction](docs/EVALUATION.md#cross-provider-bakeoff)).
- On the same 20 questions, a QLoRA fine-tune of Llama 3.1 8B on one GPU scored 0.94 correctness against Sonnet's 0.99. The judge's noise is about 0.10, so that gap is inside it and I cannot say they differ. Groundedness is lower (0.91 against 0.98) and latency is 25 s against 10 s.
- An optional Azure AI Search backend matches the local reranker on recall@5 and is much faster.

## At 10,000 documents

I added 9,267 IBM support notes to the 733 Ricoh documents and measured again, this time also with 610 questions real users asked on IBM's forums.

| Questions | Documents | Recall@1 | Recall@5 |
|---|---|---|---|
| Ricoh, 100 | 733 | 0.78 | 0.94 |
| Ricoh, 100 | 10,000 | 0.75 | 0.94 |
| TechQA, 610 | 10,000 | 0.50 | 0.73 |

- Recall on the Ricoh questions held. The TechQA number is lower, and it is the better guess for documents Citera has never seen.
- Finding the passages takes 59 ms (median, laptop CPU), and 47 ms of that is embedding the question. Keyword search was the slow part. I rewrote it and it went from 474 ms to 4 ms with identical scores.
- The optional reranker did not help on either set, so it stays off.
- When I hid the document that answers a question, Gemini Flash declined 24 of 26 times, and the other two answers were right, from another document. It also declined 4 of the 26 when the document was there ([details](docs/EVALUATION.md#when-the-answer-is-not-in-the-documents)).
- A policy file can say which groups may read which documents. Hidden documents are removed before ranking, so the model never sees them. In 2,130 searches by three callers, none returned a document the caller may not read.

The details and limits are in [docs/SCALE.md](docs/SCALE.md) and [docs/ACCESS_CONTROL.md](docs/ACCESS_CONTROL.md). The times are from a laptop. The live demo runs this index and this kind of policy.

Everything is written up in [docs/EVALUATION.md](docs/EVALUATION.md), including the corrections I made to my own earlier results.

## About the data

The 733 PDFs are RICOH ProcessDirector's public help documents. They are not in this repository (`data/` is gitignored). Two things in the repository are derived from them: `demo_index/`, a small slice of text chunks that lets CI and the demo run, and `finetune/data/`, the examples used for the fine-tune, which include retrieved passages. That text belongs to Ricoh and is used here for a student project.

## How it works

```
question -> (rewrite if it is a follow-up) -> retrieve -> synthesize -> cited answer
                                               vectors + BM25, merged with RRF
```

- **Ingest:** PyMuPDF reads the PDFs and keeps document and page. Text is cut into 500-word chunks with 50 words of overlap. 31 pages with screenshots also get a short description from a vision model.
- **Retrieve:** vector search (MiniLM vectors, stored in ChromaDB) and keyword search (BM25), merged with Reciprocal Rank Fusion. Vector search cannot match an exact token such as a message id or a property name, and keyword search cannot match a paraphrase. Each finds questions the other misses, so they are fused (measured in [docs/EVALUATION.md](docs/EVALUATION.md#hybrid-retrieval-and-the-fusion-method)). An optional cross-encoder reranker is available.
- **Answer:** a LangGraph pipeline calls Claude, which must cite `[Document, Page]` for every claim. It answers in the language of the question.
- **MCP:** `python -m src.mcp_server` serves `search_docs` and `index_info` read-only over stdio, so Claude Desktop or any MCP client can search the documentation with page citations. It never calls a language model. I checked it through a real MCP client over stdio against the real index (1,322 passages). With `TOOL_LOOP_VIA_MCP=true` the tool-calling agent becomes a client of this same server: it takes the tool definition from the server and sends each search over stdio. On all 100 eval questions that returns exactly what calling the retriever directly does, for about 60 ms more per search ([details](docs/EVALUATION.md#the-tool-loop-as-an-mcp-client)).
- **UI:** the public page in `web/` (React, TypeScript, Vite) shows the answer with its citations as page chips, the cost and the time. A Streamlit dashboard in `app/` shows every step and the chunks used, for local debugging. Each request is traced to a JSONL file.

## Quick start

```bash
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-your-key" > .env     # then put the PDFs in data/
streamlit run app/main.py
```

To run it as a service instead of the demo page:

```bash
docker build -f Dockerfile.api -t citera-api .
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-your-key -e API_KEYS=me:a-long-random-secret citera-api
curl -H "X-API-Key: a-long-random-secret" -d '{"query": "How do I configure the network settings?"}' \
     -H 'Content-Type: application/json' http://localhost:8000/query
```

[docs/OPERATIONS.md](docs/OPERATIONS.md) has the settings, the endpoints, the alerts and what to do when each fires.

Run the tests with `pip install -r requirements-dev.txt` and `pytest`. They run offline, the LLM is mocked, and a guard makes the suite unable to reach a paid API even by mistake. CI also runs a retrieval regression check against a small demo index, starts the container against a fake model provider and runs the failure drills. More commands, the evaluation scripts and deployment steps are in [docs/RUNNING.md](docs/RUNNING.md).

## Docs

- [docs/OVERVIEW.md](docs/OVERVIEW.md): the problem, the design and the tech stack
- [docs/DESIGN.md](docs/DESIGN.md): data handling and modeling choices
- [docs/EVALUATION.md](docs/EVALUATION.md): all the measurements
- [docs/SCALE.md](docs/SCALE.md): retrieval at 10,000 documents
- [docs/ACCESS_CONTROL.md](docs/ACCESS_CONTROL.md): who may read which document, and how it is enforced
- [docs/RUNNING.md](docs/RUNNING.md): running, testing, deploying
- [docs/OPERATIONS.md](docs/OPERATIONS.md): running the API as a service, its settings, alerts and runbook
- [docs/PRODUCTION_DESIGN.md](docs/PRODUCTION_DESIGN.md): why the API is built the way it is, what each choice was measured against, and what went wrong
- [docs/ROADMAP_STATUS.md](docs/ROADMAP_STATUS.md) and [docs/REPOSITORY_STRUCTURE.md](docs/REPOSITORY_STRUCTURE.md)

## Limits

- It doesn't watch the documents folder. `python -m src.index_sync` applies changes by re-embedding only the documents that changed, into a new index folder, and skips damaged files and duplicates ([docs/OPERATIONS.md](docs/OPERATIONS.md#the-index)).
- An answer takes about 10 to 15 seconds, which is too slow for live phone support.
- Declining is measured on a small sample: 51 questions with no known answer in the documents, on Gemini Flash. The 100-question benchmark hardly tests it, because those questions all have answers. The weak spot is a question that a related document almost answers.
- The judge is a Claude model. On 30 hand-labelled answers it agreed with a human on correctness 30 of 30 times and on groundedness 28 of 30 (Cohen's kappa 0.71). Both misses were answers the judge passed and the human failed, so its groundedness score runs a little generous ([docs/EVALUATION.md](docs/EVALUATION.md#checked-against-human-labels)).
- The public demo has no sign-in: the visitor picks a team, and the Vercel route sends that team's API key. Everyone asking as the same team shares a limit of 6 questions a minute (bursts of 10), and all of them share a $1 daily budget. The hard spend cap is prepaid Gemini credit with auto-reload off. The limits live in memory, so the service is held to one instance.
- The API in `api/` is built to run as a service: keys, per-key limits, a deadline, a concurrency cap, a daily spend cap, a readiness check, metrics, and answers from retrieval alone when the model is down. Since 2026-12-18 it serves the public demo on Cloud Run with Gemini Flash ([DEPLOYMENT.md](DEPLOYMENT.md#the-live-demo-the-api-on-cloud-run-and-a-react-page-on-vercel)). An earlier private test with a stub model measured a 25 to 37 s cold start ([Option E](DEPLOYMENT.md#option-e-the-http-api-on-cloud-run-tested-once-privately-then-deleted)), so the page wakes the service when it loads. On Gemini, `/query/stream` reports a cost of $0, so streamed answers are not counted against the daily budget. The demo uses `/query`, which counts them. Its rate limits, concurrency cap and budget are per process.
- [DEPLOYMENT.md](DEPLOYMENT.md) lists what is still missing, and [docs/OPERATIONS.md](docs/OPERATIONS.md) says how the service behaves when things go wrong.
