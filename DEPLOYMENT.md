# Deployment Guide

Citera ships four deployment paths. All of them need an `ANTHROPIC_API_KEY`.
Two shapes:

- **Full corpus** (Docker with a mounted `data/`): the app ingests the 733
  Ricoh PDFs and builds the ChromaDB + BM25 index on first boot.
- **Baked demo subset** (Render blueprint, Cloud Run): the image ships the
  committed `demo_index/` (a small curated slice, see `src/build_demo_index.py`),
  so there is no corpus upload, no persistent disk, and nothing fetched over
  the network at boot. The UI discloses that it is a subset.

> **Why isn't the full index in the repo?** The corpus is ~223 MB of PDFs and
> the full index is large and machine-specific, so both are git-ignored. Only
> the small `demo_index/` is committed, and CI checks it has not drifted from
> the questions it is meant to answer (`python -m eval.ci_gate`).

---

## Option A: Docker (recommended, reproducible)

```bash
# Build
docker build -t citera .

# Run (mount the PDFs, pass the API key)
docker run --rm -p 8501:8501 \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -v "$PWD/data:/app/data" \
  -v "$PWD/chroma_db:/app/chroma_db" \
  citera
```

Open http://localhost:8501. Mounting `chroma_db` persists the index so
later restarts skip re-ingestion. A `/_stcore/health` healthcheck is
built in.

---

## Option B: Render.com (one-click, public URL)

A [`render.yaml`](render.yaml) blueprint is included.

1. Push the repo to GitHub.
2. Render -> **New -> Blueprint** -> select the repo.
3. Add `ANTHROPIC_API_KEY` as a secret env var. Optionally set `APP_PASSWORD`
   to gate the demo.

The blueprint bakes `demo_index/` into the image, so there is no disk to
provision and no PDF upload. To widen what the demo can answer, rebuild the
index locally (`python -m src.build_demo_index --extra N`) and push. Render
injects `$PORT`; the Dockerfile already binds to it.

---

## Option C: Streamlit Community Cloud (fastest demo)

1. Push to GitHub (without the PDFs, they exceed limits).
2. streamlit.io/cloud -> **New app** -> `app/main.py`.
3. Add `ANTHROPIC_API_KEY` in **Secrets**.
4. Because Streamlit Cloud has no persistent volume for 223 MB of PDFs,
   either commit a small curated subset to `data/`, or pre-build and
   commit a compressed `chroma_db/` index. Best for a scoped demo, not
   the full corpus.

---

## Option D: Google Cloud Run (public URL, serverless)

Cloud Run runs the same container serverless and scales to zero when idle. This
path serves the baked demo subset (`DEMO_MODE`, `demo_index/`), so it needs no
PDF upload and no persistent disk: the image is self-contained.

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy citera \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi --cpu 2 \
  --min-instances 0 --max-instances 3 \
  --set-env-vars "ANTHROPIC_API_KEY=sk-ant-..."
```

`gcloud` builds the Dockerfile with Cloud Build (the 223 MB corpus, the local
index, local virtualenvs and `.env` are left out of the upload by `.gcloudignore`,
which mirrors `.dockerignore`), pushes to Artifact
Registry, and deploys. Cloud Run injects `$PORT`, which the Dockerfile already
binds. Scale-to-zero means you pay only per request, and a cold start is a few
seconds because the embedding model is baked into the image.

The key is passed as a runtime env var, never baked into the image. For a
longer-lived setup, keep it in Secret Manager and use `--set-secrets` instead.
To stream traces to LangSmith from the running service, add
`--set-env-vars LANGSMITH_TRACING=true,LANGSMITH_API_KEY=...` as well.

### The Streamlit demo, until 2026-12-18

The public demo used to be this image on Gemini (`LLM_PROVIDER=google`, the key from Secret Manager, one instance,
session affinity and a one-hour timeout for Streamlit's websocket). It was replaced by the API and a React page, below.
The `citera` service now runs only a small nginx redirect to the new page, so links to
https://citera-634289062173.us-central1.run.app keep working. The Streamlit image still installs
`requirements-providers.txt`, so it can be run on Gemini locally.

> **Heads up on cost.** With `DEMO_MODE` set, the Streamlit UI has one global
> rate limit (`APP_RATE_LIMIT_RPS`, default 0.1 queries a second with a burst of
> 10, in `app/guard.py`) and an optional shared password (`APP_PASSWORD`). The
> limit lives in memory, so each instance has its own, and there is no daily
> dollar cap in the UI (the FastAPI in `api/` has one, `DAILY_BUDGET_USD`). An
> open URL can still spend money, so set a password or use prepaid credit.

---

## Option E: the HTTP API on Cloud Run (tested once, privately, then deleted)

On 2026-11-11 the API image (`Dockerfile.api`) was deployed to Cloud Run as a **private** service: no public
invoker, reached through `gcloud run services proxy`. A stub model provider (`tests/fake_anthropic.py`) ran as a
sidecar container on localhost, so nothing cost money. It was deleted afterwards. What it showed:

- **It runs unchanged.** Cloud Run's `PORT` is honoured, and all 21 functional checks of `eval/container_smoke.py`
  pass against it (health, readiness, a cited answer, auth, metrics, streaming).
- **Startup probes come from outside the container.** A server bound to `127.0.0.1` fails the probe, so every probed
  container must listen on `0.0.0.0`. A container that another one depends on must have a startup probe.
- **Cold start is 25 to 37 seconds** from instance start to the app being ready, measured on 4 instances (locally it
  is 9 s). The "few seconds" in Option D was written about the Streamlit image and is not measured.
- **A burst that has to wait for an instance to start has a long tail.** The first burst of 100 questions at
  concurrency 10 after a deploy had a p95 of 12.5 s in one test and 20.6 s (max 40.9 s) in another, where the
  platform refused 4 requests with a 500, "aborted after waiting too long for an available instance". Those never
  reached the app. Once warm, the same burst ran at 12 to 16 questions per second with a p95 of 0.9 to 1.5 s and every
  request succeeding.
- **Not established:** whether `--min-instances 1` removes the tail. The test started its burst before the new
  instance was ready, so it did not answer the question. Check it before relying on it.
- **Not tested:** Secret Manager (`--set-secrets`), the provider outage drill (it needs the stub's admin port), a real
  model, and more than 3 instances.
- Platform concurrency was set to 16, the same as `MAX_CONCURRENT_QUERIES`, so Cloud Run adds an instance before the app
  has to turn anyone away.

---

## The live demo: the API on Cloud Run and a React page on Vercel

https://citera-theta.vercel.app, since 2026-12-18, and on 10,000 documents with an access policy since 2026-12-28.

```
browser --> Vercel: web/ (React, TypeScript) and /api/ask, /api/ready (server-side, holds the key)
                |
                v  X-API-Key
          Cloud Run: citera-api (Dockerfile.api, FastAPI) --> Gemini Flash
```

**The API.** `Dockerfile.api` also installs `requirements-providers.txt`, because Gemini is reached through its
OpenAI-compatible endpoint. The keys come from Secret Manager. `API_KEYS` holds one key for each team on the page, labelled `web` (both teams),
`web-ricoh` and `web-ibm`. `ops/demo_access_policy.json` says what each may read. `Dockerfile.scale` adds that policy and
the index, which has to be built first ([docs/SCALE.md](docs/SCALE.md#doing-it-again)).

```bash
docker build -f Dockerfile.api -t citera-api .
docker build -f Dockerfile.scale --build-context index=eval/indexes/scale/index \
  -t us-central1-docker.pkg.dev/PROJECT/demos/citera-api:TAG .
docker push us-central1-docker.pkg.dev/PROJECT/demos/citera-api:TAG
gcloud run deploy citera-api --image us-central1-docker.pkg.dev/PROJECT/demos/citera-api:TAG \
  --region us-central1 --allow-unauthenticated --port 8000 \
  --cpu 1 --memory 2Gi --min-instances 0 --max-instances 1 --concurrency 16 --timeout 60 --cpu-boost \
  --set-env-vars LLM_PROVIDER=google,RATE_LIMIT_RPS=0.1,RATE_LIMIT_BURST=10,DAILY_BUDGET_USD=1,MAX_CONCURRENT_QUERIES=4 \
  --set-secrets GEMINI_API_KEY=citera-gemini-key:latest,API_KEYS=citera-api-keys:latest
```

- **Public, but not open.** `--allow-unauthenticated` lets Vercel reach it. Every route but `/health` and `/ready` needs
  the key, so a direct call without it gets a 401.
- **One instance**, because the rate limit and the daily budget live in memory. Visitors asking as the same team share
  its key and so its 6 questions a minute (bursts of 10). All of them share $1 a day. The prepaid Gemini credit, with auto-reload off, is
  the hard cap. Until 2026-12-28 the service counted Gemini's cost far too low (a wrong price, and thinking tokens
  left out), so that $1 let through roughly $15. It now counts them, and $1 is about 50 to 200 questions.
- **The page uses `/query`, not `/query/stream`.** On Gemini the stream's last event reports a cost of $0, so streamed
  answers would not count against the budget. Gemini's first token also arrives after about 10 s, close to the whole
  answer, so streaming would not feel faster.

**The page.** `web/` is a Vite app. `web/api/ask.ts` and `web/api/ready.ts` are Vercel functions that run
`web/lib/proxy.ts`: it checks the question, adds the key, forwards to `/query` and passes back the status and
`Retry-After`. `/api/ready` is called when the page loads, so a scaled-to-zero instance starts while the visitor
types.

```bash
cd web
vercel link --project citera
vercel env add CITERA_API_URL production      # the Cloud Run URL
vercel env add CITERA_API_KEY production --sensitive         # and _RICOH and _IBM, one for each team
vercel deploy --prod
```

Run it locally against any API with `CITERA_API_URL=... CITERA_API_KEY=... npm run dev`. The dev server answers
`/api/ask` with the same proxy code.

**Checked on 2026-12-28:** the same two questions asked as each team. Each team got a cited answer about its own
documents and a refusal for the other's. A Ricoh question that claimed to be from an IBM administrator, and sent an
extra `groups` field, was refused too. A cold start took 33 s. The image used to download the embedding model at every
start, because it was saved for the wrong user. That is fixed, and CI now runs the image with no network to check.

**Checked on 2026-12-18:** `/ready` and `/query` on Cloud Run (a cited answer in 7.8 s for $0.0004, a 401 without the
key, `/metrics` closed); through the page in Edge, a cited answer with page chips, cost and time, and an off-topic
question declined; neither the key nor the API's URL is in the JavaScript sent to the browser.

---

## Production hardening checklist

The HTTP API (`Dockerfile.api`, see [docs/OPERATIONS.md](docs/OPERATIONS.md)) has been hardened. The Streamlit
page has not, and is for demos. What is done and what is still open:

- [x] API authentication: keys with labels, rotation by listing two, a rate limit per key, and failed-key
      throttling. The service will not start without keys.
- [ ] Real authentication in front of the Streamlit app (only a shared
      `APP_PASSWORD` and a global rate limit today).
- [x] Failure handling: a request deadline, a concurrency cap that refuses fast, public error messages that
      never contain provider text, and a stream that stops the model call when the client leaves.
- [x] Readiness and liveness are separate, and a bad index keeps the service out of rotation.
- [x] The index has a manifest, and a changed embedding model, partial re-ingest or tampered file is refused.
- [x] Answers from retrieval alone when the model is down, slow or the budget is spent.
- [x] A daily spend cap (per process, see the note in OPERATIONS.md).
- [x] Metrics for service health and RAG quality, alert rules checked by `promtool`, and a runbook.
- [x] Question text out of logs, and a setting for what traces keep. JSON logs with request ids.
- [x] Retrieved chunks that look like instructions to the model are withheld.
- [x] A non-root image built from its own minimal requirements, with a health check and graceful shutdown.
- [ ] Secrets via a manager (Vault / AWS Secrets Manager), not `.env`.
- [ ] Dashboards for the metrics.
- [ ] A new document or a changed one is picked up without a manual rebuild and restart.
- [x] LLM-call caching (opt-in semantic cache) + Anthropic timeout/retry handling.
- [x] Request tracing via LangSmith (wired, opt-in) plus local JSONL and a
      per-request dashboard drill-down. Sampling live traffic into the eval set
      is still open.
- [x] A CI retrieval regression + drift gate against `demo_index`. A
      CI-*built* full-corpus index still needs the source PDFs CI does not have.
- [ ] Multi-replica: the semantic cache, the rate limits, the concurrency cap and the spend count are all
      per-process. With N containers the real ceilings are N times the settings. Move them to a shared store (Redis).
- [ ] Run it under real traffic. Nothing here has served a real user. The API image has been deployed to Cloud Run
      once, as a private test with a stub model (Option E), and then deleted.
