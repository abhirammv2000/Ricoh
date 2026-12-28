"""The Citera HTTP API: ask a question, get an answer with page citations.

    GET  /health         is the process alive (never looks at the index)
    GET  /ready          can it answer correctly (503 with the reasons if not)
    POST /query          answer a question, with its cost and time
    POST /query/stream   the same, streamed as server-sent events
    GET  /metrics        Prometheus metrics

Run it with: uvicorn api.main:api --port 8000. The settings are in docs/OPERATIONS.md, and Dockerfile.api builds an
image.

When things go wrong:
  * no valid API key: 401. Callers are rate limited by key, so callers behind one proxy do not share a limit.
  * the model is slow or down, or the daily budget is spent: the answer is the passages retrieval found, marked
    degraded. With FALLBACK_TO_RETRIEVAL=false it is a 503 or 504 with a short message, never the provider's text.
  * a question runs past REQUEST_TIMEOUT_SECONDS: the model call is cancelled.
  * more than MAX_CONCURRENT_QUERIES at once: the extra ones wait QUEUE_TIMEOUT_SECONDS for a slot, then get a 503 with
    Retry-After.
  * the index is missing, empty, damaged or does not match the settings: 503 not_ready, and the model is not called.
  * a streaming client leaves: the model call stops, so nobody pays for an answer no one reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import math
import re
import threading
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from api.auth import ANONYMOUS, Authenticator, parse_keys
from api.body_limit import BodyLimitMiddleware
from api.budget import BUDGET_EXCEEDED, DailyBudget
from api.errors import NOT_READY, OVERLOADED, TIMEOUT, AnswerContractError, ApiError, PublicError, classify_error
from api.identity import TokenVerifier
from api.limits import ConcurrencyGate, Lease
from api.logging_config import configure_logging, request_id_var
from api.metrics import Metrics, MetricsMiddleware
from api.readiness import Readiness, compute_readiness, needs_recheck
from api.settings import Settings, SettingsError
from src.access import PolicyError, Principal, current_policy
from src.agent import (
    PROMPT_VERSION,
    AsyncNotSupportedError,
    StreamResult,
    arun_agent,
    astream_agent,
    async_pipeline_supported,
    follows_answer_contract,
    is_refusal,
    run_agent,
    stream_agent,
)
from src.config import RETRIEVAL_FINAL_K, RETRIEVAL_TOP_K, USE_PLANNER, USE_ROUTER, USE_TOOL_LOOP, USE_VERIFIER
from src.guardrails import screen_input
from src.instrumentation import record_run
from src.llm_factory import (
    _DEFAULT_MAX_RETRIES,
    _DEFAULT_TIMEOUT_SECONDS,
    default_model_label,
    import_provider_sdk,
    warm_up_client,
)
from src.privacy import trace_mode
from src.ratelimit import TokenBucketLimiter

log = logging.getLogger("citera.api")

# cap the input length, which bounds the cost of one request and rejects bad input early
MAX_QUERY_CHARS = 2000

# a request id from a caller is only trusted if it looks like an id, since it goes into logs and headers
_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestIdMiddleware:
    """Give every request an id (the caller's X-Request-ID if it looks safe, else a new one) and send it back.

    This is a plain ASGI middleware because the decorator style wraps the response in a way that breaks streaming and
    stops us cancelling it when the client leaves."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = ""
        for name, value in scope.get("headers", []):
            if name == b"x-request-id":
                supplied = value.decode("latin-1")
                break
        request_id = supplied if _REQUEST_ID_OK.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        # every log line written while this request is handled, by any module, carries the id
        token = request_id_var.set(request_id)

        async def send_with_id(message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)


def rate_limit(request: Request) -> None:
    """Reject a client that is over its rate with 429 and a Retry-After hint."""
    # a caller who authenticated is counted by their key. Behind a proxy every caller shares one address, so
    # counting by address would make them all share one limit. With no key (auth off), it is the address
    identity = getattr(request.state, "client", ANONYMOUS)
    client = identity.label if identity is not ANONYMOUS else (request.client.host if request.client else "unknown")
    limiter: TokenBucketLimiter = request.app.state.limiter
    if not limiter.allow(client):
        wait = math.ceil(limiter.retry_after(client)) or 1
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(wait)},
        )


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class Source(BaseModel):
    document: str
    page: int | str
    excerpt: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    cost_usd: float
    llm_calls: int
    latency_seconds: float
    # only present when the model could not be reached and the answer is the retrieved passages. They are
    # left out of a normal response, so existing callers see exactly what they saw before
    degraded: bool | None = None
    sources: list[Source] | None = None


# the failures that retrieval can cover for. The other errors (a full service, a bad request, our own bad
# credentials) would not be fixed by showing passages
_DEGRADABLE_CODES = frozenset({"model_unavailable", "timeout", "budget_exceeded", "invalid_answer"})

DEGRADED_ANSWER = (
    "I could not write an answer just now because the language model is not available. "
    "These are the passages most relevant to your question."
)


def _screen(query: str) -> None:
    """Turn away a known jailbreak or override pattern with a 400, before any LLM call."""
    verdict = screen_input(query)
    if not verdict.allowed:
        raise HTTPException(status_code=400, detail=verdict.reason)


def _principal(request: Request) -> Principal:
    """Who is asking, as authentication established it. Nothing in the question can change it."""
    return getattr(request.state, "client", ANONYMOUS).principal


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def _error_response(error: PublicError, request_id: str) -> JSONResponse:
    headers = {"Retry-After": str(error.retry_after)} if error.retry_after else {}
    body = {"detail": error.message, "code": error.code, "request_id": request_id}
    return JSONResponse(body, status_code=error.status, headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        # check the index and load the models before the first question, not during it. The first request
        # used to take 2.7 s against 0.4 s for the rest, because it loaded the embedding model
        configure_logging(settings.log_format)
        if trace_mode() == "full":
            log.warning(
                "traces store the full text of every question. Set TRACE_QUERY_MODE=hash for a deployed service."
            )
        readiness = await refresh_readiness(force=True)
        if readiness.ready:
            await asyncio.to_thread(_warm_up)
            try:
                # the SDK import is slow and blocking, so it goes in a thread. The client has to be built in
                # this loop, which is the one that serves requests
                await asyncio.to_thread(import_provider_sdk)
                warm_up_client()
            except Exception:
                log.exception("warming up the model client failed. The first question will pay for it")
            log.info(
                "ready: index_version=%s chunks=%d embedding_model=%s",
                readiness.index_version, readiness.chunks, readiness.embedding_model,
            )
        yield

    app = FastAPI(title="Citera RAG API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    # RATE_LIMIT_RPS requests a second with a burst of RATE_LIMIT_BURST, for each caller (see rate_limit)
    app.state.limiter = TokenBucketLimiter(rate_per_sec=settings.rate_limit_rps, capacity=settings.rate_limit_burst)
    app.state.readiness = None
    app.state.readiness_lock = asyncio.Lock()
    worst_case = _DEFAULT_TIMEOUT_SECONDS * (_DEFAULT_MAX_RETRIES + 1)
    if settings.request_timeout_seconds < worst_case:
        # not an error: a provider that fails fast is retried inside the deadline. A provider that is slow
        # AND failing will hit the deadline first, and the caller sees a 504 instead of a 503
        log.warning(
            "REQUEST_TIMEOUT_SECONDS (%.0f) is shorter than the model client's worst case "
            "(LLM_TIMEOUT_SECONDS %.0f x %d tries = %.0f s). A slow, failing provider will give a 504.",
            settings.request_timeout_seconds, _DEFAULT_TIMEOUT_SECONDS, _DEFAULT_MAX_RETRIES + 1, worst_case,
        )
    try:
        keys = parse_keys(settings.api_keys)
    except ValueError as exc:
        raise SettingsError(f"API_KEYS is not valid: {exc}") from None
    tokens = None
    if settings.jwt_enabled:
        tokens = TokenVerifier(
            settings.jwt_issuer, settings.jwt_audience, settings.jwt_jwks_url, settings.jwt_groups_claim
        )
    if not keys and tokens is None and not settings.auth_disabled:
        raise SettingsError(
            "API_KEYS is not set. Set it to one or more keys, or set API_AUTH_DISABLED=true to run "
            "with no authentication (for a laptop only)."
        )
    authenticate = Authenticator(keys, enabled=not settings.auth_disabled, tokens=tokens)
    app.state.authenticate = authenticate
    budget = DailyBudget(settings.daily_budget_usd)
    app.state.budget = budget
    if settings.auth_disabled:
        log.warning("API_AUTH_DISABLED is set: anyone who can reach this service can use it")
    policy = current_policy()  # a policy that is not valid stops the service from starting
    log.info(
        "document access: %s",
        f"policy {policy.version}, {len(policy.rules)} rules" if policy else "off, every caller reads every document",
    )
    log.info(
        "auth %s (%d keys), daily budget %s, request timeout %.0f s, %d concurrent",
        "off" if settings.auth_disabled else "on", len(keys),
        f"${settings.daily_budget_usd:.2f}" if budget.enabled else "off",
        settings.request_timeout_seconds, settings.max_concurrent_queries,
    )
    app.state.gate = ConcurrencyGate(settings.max_concurrent_queries)
    metrics = Metrics()
    app.state.metrics = metrics
    metrics.set_build(default_model_label(), PROMPT_VERSION)
    metrics.in_flight.set_function(lambda: app.state.gate.in_flight)
    metrics.budget_spent.set_function(lambda: budget.spent_usd)
    metrics.budget_limit.set_function(lambda: budget.limit_usd if budget.enabled else 0.0)
    # added first so it is innermost: the request id and the metrics both see its 413
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes, on_refused=metrics.observe_error)
    app.add_middleware(MetricsMiddleware, metrics=metrics)
    app.add_middleware(RequestIdMiddleware)

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        metrics.observe_error(exc.error.code)
        return _error_response(exc.error, _request_id(request))

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        # the last stop for anything not handled below. The caller gets a generic 500 with the request id
        log.exception("unhandled error, request_id=%s", _request_id(request))
        public = classify_error(exc)
        metrics.observe_error(public.code)
        return _error_response(public, _request_id(request))

    async def refresh_readiness(force: bool = False) -> Readiness:
        """The cached readiness, recomputed when there is none, when forced, or when a failure is old enough."""
        if not force and not needs_recheck(app.state.readiness):
            return app.state.readiness
        async with app.state.readiness_lock:
            if not force and not needs_recheck(app.state.readiness):
                return app.state.readiness
            readiness = await asyncio.to_thread(compute_readiness, settings.require_index_manifest)
            app.state.readiness = readiness
            metrics.set_readiness(readiness.ready, readiness.index_version, readiness.embedding_model)
            if not readiness.ready:
                log.error("not ready: %s", "; ".join(readiness.problems))
            return readiness

    def policy_problem() -> str | None:
        """What is wrong with the access policy now, if anything. The rest of readiness is cached once it is good,
        but the policy file can change while the service runs."""
        try:
            current_policy()
        except PolicyError as exc:
            log.error("not ready: %s", exc)
            return str(exc)
        return None

    async def require_ready() -> None:
        """Refuse a question while the index is not fit to answer from, instead of calling the model with no
        evidence and returning a confident refusal."""
        if not (await refresh_readiness()).ready or policy_problem():
            raise ApiError(NOT_READY)

    def finish_run(rec: Any, outcome: str) -> None:
        """Record a finished question in the metrics, and its cost against the daily budget."""
        metrics.observe_run(rec, outcome)
        budget.record(rec.total_cost_usd)

    def run_meta() -> dict[str, str]:
        """What produced this answer, for the trace: the index, the model, the prompt and the pipeline."""
        flags = [n for n, on in (("planner", USE_PLANNER), ("verifier", USE_VERIFIER), ("tool_loop", USE_TOOL_LOOP),
                                 ("router", USE_ROUTER)) if on]
        readiness = app.state.readiness
        return {
            "index_version": readiness.index_version if readiness else "unknown",
            "model": default_model_label(),
            "prompt_version": PROMPT_VERSION,
            "pipeline": "+".join(["retrieve", "synthesize"] + flags),
        }

    async def degraded_sources(query: str, access: Principal) -> list[dict[str, Any]]:
        """The passages retrieval finds for a question, for when the model cannot be reached. Retrieval does
        not depend on the model, so it still works. Empty if it fails or finds nothing."""
        try:
            from src.agent import get_retriever

            found = await asyncio.wait_for(
                asyncio.to_thread(
                    get_retriever().retrieve, query, top_k=RETRIEVAL_TOP_K, final_k=RETRIEVAL_FINAL_K, access=access
                ),
                timeout=5.0,
            )
        except Exception:
            log.exception("the retrieval fallback failed")
            return []
        return [
            {
                "document": d.get("source_document", "unknown"),
                "page": d.get("page_number", "?"),
                "excerpt": " ".join(d.get("text", "").split())[:300],
                "score": round(float(d.get("rrf_score", 0.0)), 5),
            }
            for d in found
        ]

    async def take_slot(request: Request) -> Lease:
        """A slot to run one question, or a 503 if the service is full."""
        lease = await app.state.gate.acquire(settings.queue_timeout_seconds)
        if lease is None:
            log.warning("turned away, service full, request_id=%s", _request_id(request))
            raise ApiError(OVERLOADED)
        return lease

    @app.get("/health")
    def health() -> dict:
        """Is the process alive. It does not look at the index, so a bad index cannot make an orchestrator
        restart the process in a loop."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Can this instance give a correct answer. 503 with the reasons when it cannot."""
        readiness = await refresh_readiness()
        problem = policy_problem() if readiness.ready else None
        if readiness.ready and not problem:
            return JSONResponse(
                {
                    "status": "ready",
                    "index_version": readiness.index_version,
                    "chunks": readiness.chunks,
                    "embedding_model": readiness.embedding_model,
                }
            )
        return JSONResponse(
            {"status": "not_ready", "problems": [problem] if problem else readiness.problems},
            status_code=503,
            headers={"Retry-After": str(NOT_READY.retry_after)},
        )

    @app.get("/metrics", dependencies=[Depends(authenticate)])
    def metrics_endpoint() -> Response:
        """Prometheus metrics. See api/metrics.py for what each one means."""
        body, content_type = metrics.render()
        return Response(body, media_type=content_type)

    @app.post(
        "/query", response_model=QueryResponse, response_model_exclude_none=True,
        dependencies=[Depends(authenticate), Depends(rate_limit)],
    )
    async def query(request: Request, req: QueryRequest, response: Response) -> QueryResponse:
        """Answer one question and return the answer with its cost and time.

        It is traced like a UI request (traces/traces.jsonl). It uses the async arun_agent, which only handles the
        default setup. For any other setup it catches AsyncNotSupportedError and runs the sync run_agent in a worker
        thread. A thread cannot be cancelled, so after a timeout it keeps running until the provider call gives up,
        which the client timeout limits."""
        _screen(req.query)
        await require_ready()
        lease = await take_slot(request)
        started = time.perf_counter()
        access = _principal(request)
        try:
            with record_run(query=req.query) as rec:
                rec.meta.update(run_meta())
                try:
                    if budget.exceeded:
                        raise ApiError(BUDGET_EXCEEDED)
                    async with asyncio.timeout(settings.request_timeout_seconds):
                        try:
                            answer = await arun_agent(req.query, access=access)
                        except AsyncNotSupportedError:
                            answer = await asyncio.to_thread(run_agent, req.query, access=access)
                    if not follows_answer_contract(answer):
                        # logged by length only, since the text may be what an injected instruction asked for
                        log.error(
                            "answer withheld: no citation and no refusal, request_id=%s len=%d",
                            _request_id(request),
                            len(answer),
                        )
                        raise AnswerContractError()
                except Exception as exc:
                    public = classify_error(exc)
                    log.error(
                        "query failed, request_id=%s code=%s error=%s: %s",
                        _request_id(request), public.code, type(exc).__name__, exc,
                    )
                    if settings.fallback_to_retrieval and public.code in _DEGRADABLE_CODES:
                        sources = await degraded_sources(req.query, access)
                        if sources:
                            # the caller still gets the evidence and is told it is degraded. No error is raised,
                            # so the outage is counted here (a raised error is counted by its own handler)
                            metrics.observe_error(public.code)
                            response.headers["X-Citera-Degraded"] = public.code
                            finish_run(rec, "degraded")
                            return QueryResponse(
                                answer=DEGRADED_ANSWER,
                                cost_usd=rec.total_cost_usd,
                                llm_calls=rec.llm_calls,
                                latency_seconds=round(time.perf_counter() - started, 3),
                                degraded=True,
                                sources=sources,
                            )
                    finish_run(rec, "error")
                    raise ApiError(public) from exc
                finish_run(rec, "refused" if is_refusal(answer) else "answered")
        finally:
            lease.release()
        return QueryResponse(
            answer=answer,
            cost_usd=rec.total_cost_usd,
            llm_calls=rec.llm_calls,
            latency_seconds=round(time.perf_counter() - started, 3),
        )

    async def async_events(query: str, request_id: str, lease: Lease, access: Principal):
        """The stream for the default pipeline. It runs in the task that serves the response, so when the
        client goes away that task is cancelled, the cancel reaches the provider's HTTP stream, and the
        provider stops generating."""
        outcome = "abandoned"  # stays this if the response is cancelled because the client left
        result = StreamResult()
        parts: list[str] = []
        try:
            with record_run(query=query) as rec:
                rec.meta.update(run_meta())
                try:
                    try:
                        if budget.exceeded:
                            raise ApiError(BUDGET_EXCEEDED)
                        async with asyncio.timeout(settings.request_timeout_seconds):
                            async for text in astream_agent(query, result, access=access):
                                parts.append(text)
                                yield _sse({"token": text})
                    except Exception as exc:
                        public = classify_error(exc)
                        log.error(
                            "stream failed, request_id=%s code=%s error=%s: %s",
                            request_id, public.code, type(exc).__name__, exc,
                        )
                        metrics.observe_error(public.code)
                        payload = {"error": public.message, "code": public.code, "request_id": request_id}
                        sources = []
                        if settings.fallback_to_retrieval and public.code in _DEGRADABLE_CODES:
                            sources = await degraded_sources(query, access)
                        if sources:
                            payload.update(degraded=True, sources=sources)
                        outcome = "degraded" if sources else "error"
                        yield _sse(payload)
                        return
                    full = "".join(parts)
                    outcome = "refused" if is_refusal(full) else "answered"
                    done = {
                        "done": True,
                        "ttft_seconds": result.ttft_seconds,
                        "cost_usd": rec.total_cost_usd,
                        "llm_calls": rec.llm_calls,
                    }
                    if not follows_answer_contract(full):
                        # the tokens have been sent, so all that can be done is to say the answer is not to be trusted
                        done["contract_ok"] = False
                        metrics.observe_error("invalid_answer")
                        log.error(
                            "streamed answer broke the citation contract, request_id=%s len=%d", request_id, len(full)
                        )
                    yield _sse(done)
                finally:
                    finish_run(rec, outcome)
                    metrics.observe_ttft(result.ttft_seconds)
        finally:
            lease.release()
            log.info("stream finished, request_id=%s outcome=%s", request_id, outcome)

    @app.post("/query/stream", dependencies=[Depends(authenticate), Depends(rate_limit)])
    async def query_stream(request: Request, req: QueryRequest) -> StreamingResponse:
        """Stream the answer as server-sent events.

        Each token is a data: {"token": "..."} event. A last data: {"done": true, ...} event carries the cost, call
        count and time to first token. A failure is a data: {"error": ..., "code": ...} event with the same public
        message /query would give.

        Starlette runs each step of a sync generator in a different thread context, which breaks the tracer's
        ContextVar. So the traced run happens in one worker thread and passes tokens to the response through a queue.
        When the client leaves or the deadline passes, the worker is told to stop and closes the agent's generator,
        which closes the provider connection."""
        _screen(req.query)
        await require_ready()
        lease = await take_slot(request)
        request_id = _request_id(request)
        access = _principal(request)
        if not async_pipeline_supported() and budget.exceeded:
            lease.release()
            raise ApiError(BUDGET_EXCEEDED)
        if async_pipeline_supported():
            return _LeasedStreamingResponse(
                async_events(req.query, request_id, lease, access), lease, media_type="text/event-stream"
            )
        loop = asyncio.get_running_loop()
        channel: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop = threading.Event()
        result = StreamResult()
        summary: dict[str, Any] = {}
        parts: list[str] = []

        def emit(kind: str, value: Any) -> None:
            loop.call_soon_threadsafe(channel.put_nowait, (kind, value))

        def produce() -> None:
            outcome = "abandoned"
            try:
                with record_run(query=req.query) as rec:
                    rec.meta.update(run_meta())
                    chunks = stream_agent(req.query, result, access=access)
                    try:
                        for chunk in chunks:
                            if stop.is_set():
                                log.info("stream worker stopping early, request_id=%s", request_id)
                                break
                            parts.append(chunk)
                            emit("token", chunk)
                        else:
                            outcome = "refused" if is_refusal("".join(parts)) else "answered"
                    finally:
                        chunks.close()
                    summary["cost_usd"] = rec.total_cost_usd
                    summary["llm_calls"] = rec.llm_calls
                    finish_run(rec, outcome)
                    metrics.observe_ttft(result.ttft_seconds)
            except Exception as exc:  # surface the failure instead of hanging
                public = classify_error(exc)
                log.error(
                    "stream failed, request_id=%s code=%s error=%s: %s",
                    request_id, public.code, type(exc).__name__, exc,
                )
                metrics.observe_error(public.code)
                emit("error", public)
            finally:
                emit("done", None)

        # a plain thread does not inherit context variables, so run it in a copy of this context to keep the request id
        context = contextvars.copy_context()
        worker = threading.Thread(target=context.run, args=(produce,), daemon=True)
        worker.start()
        deadline = time.monotonic() + settings.request_timeout_seconds

        async def events():
            outcome = "client_gone"  # stays this if the response is cancelled while we wait
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    try:
                        kind, value = await asyncio.wait_for(channel.get(), timeout=max(remaining, 0.001))
                    except TimeoutError:
                        stop.set()
                        outcome = "timeout"
                        log.error("stream timed out, request_id=%s", request_id)
                        yield _sse({"error": TIMEOUT.message, "code": TIMEOUT.code, "request_id": request_id})
                        break
                    if kind == "token":
                        yield _sse({"token": value})
                    elif kind == "error":
                        outcome = "error"
                        yield _sse({"error": value.message, "code": value.code, "request_id": request_id})
                        break
                    else:
                        outcome = "done"
                        payload = {"done": True, "ttft_seconds": result.ttft_seconds, **summary}
                        yield _sse(payload)
                        break
            finally:
                # runs on a normal end, on a timeout, and when the client disconnects and the response
                # is cancelled, so the worker always learns to stop
                stop.set()
                lease.release()
                log.info("stream finished, request_id=%s outcome=%s", request_id, outcome)

        return _LeasedStreamingResponse(events(), lease, media_type="text/event-stream")

    return app


def _warm_up() -> None:
    """Load the embedding model and the vectors before the first question needs them."""
    from src.agent import get_retriever

    get_retriever().warm_up()


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


class _LeasedStreamingResponse(StreamingResponse):
    """A streaming response that gives its slot back even if the body never starts.

    The body generator releases the slot when it finishes, but a generator that is never iterated never runs its cleanup
    (a client can vanish between the headers and the first read). Releasing twice is harmless, so doing it here as well
    costs nothing."""

    def __init__(self, content, lease: Lease, **kwargs) -> None:
        super().__init__(content, **kwargs)
        self._lease = lease

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._lease.release()


api = create_app()
