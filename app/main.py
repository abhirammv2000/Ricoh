"""Streamlit chat app for Citera.

Each answer has an expander (the "Glass Box") with the evidence behind it: retrieved chunks, cost and
latency, and which stages ran. The sidebar has model info and a reset button.
"""

# these two have to run before the other imports
import os
import sys

os.environ["ANONYMIZED_TELEMETRY"] = "False"

# streamlit runs this file directly, so put the project root on the path to import src
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import logging
import time

import streamlit as st

# importing config sets up logging
from src.config import (  # noqa: F401
    CHROMA_DIR,
    DEFAULT_LLM_PROVIDER,
    DEMO_MODE,
    USE_PLANNER,
)

# Suppress noisy loggers in Streamlit context
for _quiet in ("src.ingest", "src.retriever", "chromadb", "httpx", "httpcore"):
    logging.getLogger(_quiet).setLevel(logging.WARNING)

from app.guard import allow_query, password_ok, required_password
from src import feedback
from src.access import Principal
from src.agent import StreamResult, stream_agent
from src.conversation import Turn
from src.guardrails import screen_input
from src.ingest import ingest_all
from src.instrumentation import record_run
from src.llm_factory import _DEFAULT_MODELS
from src.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# everyone who opens this page shares one identity. With an access policy set (src/access.py) it reads the documents
# open to everyone, plus those of any groups named here
UI_PRINCIPAL = Principal(
    "ui", frozenset(g.strip() for g in os.getenv("APP_ACCESS_GROUPS", "").split(",") if g.strip())
)

# shown instead of an answer when the agent fails. A constant so the history builder can skip it
ERROR_ANSWER = "Sorry, something went wrong while answering. Please try again."


def conversation_history(messages: list[dict]) -> list[Turn]:
    """The finished question and answer pairs in the chat, as Turns. Unanswered and error turns are skipped."""
    turns: list[Turn] = []
    for prev, curr in zip(messages, messages[1:], strict=False):
        if (
            prev["role"] == "user"
            and curr["role"] == "assistant"
            and curr["content"] != ERROR_ANSWER
        ):
            turns.append(Turn(question=prev["content"], answer=curr["content"]))
    return turns


# page setup

st.set_page_config(
    page_title="Citera",
    layout="wide",
    initial_sidebar_state="expanded",
)


# css

st.markdown(
    """
    <style>
    /* Global font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .main-header h1 {
        color: #e94560;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .main-header p {
        color: #a8b2c1;
        margin: 0.3rem 0 0 0;
        font-size: 0.9rem;
    }

    /* Glass Box expander styling */
    .glass-box {
        background: rgba(22, 33, 62, 0.6);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(233, 69, 96, 0.2);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    .glass-box h4 {
        color: #e94560;
        margin: 0 0 0.5rem 0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .glass-box ul {
        margin: 0;
        padding-left: 1.2rem;
    }
    .glass-box li {
        color: #c8d0dc;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
    }

    /* Evidence cards */
    .evidence-card {
        background: rgba(15, 52, 96, 0.4);
        border-left: 3px solid #e94560;
        padding: 0.6rem 0.8rem;
        margin: 0.4rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: #c8d0dc;
    }
    .evidence-card strong {
        color: #e94560;
    }

    /* Stat pills in sidebar */
    .stat-pill {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(233, 69, 96, 0.3);
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin: 0.3rem 0;
        text-align: center;
    }
    .stat-pill .label {
        color: #8892a4;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stat-pill .value {
        color: #e94560;
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* Chat message fine-tuning */
    .stChatMessage {
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# session state

def init_session() -> None:
    """Set up session state on first load."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "retriever_ready" not in st.session_state:
        st.session_state.retriever_ready = False
    if "total_queries" not in st.session_state:
        st.session_state.total_queries = 0

init_session()


# password gate for the public demo, only active when APP_PASSWORD is set
if required_password() is not None and not st.session_state.get("authed", False):
    st.markdown("### This demo is password protected")
    pw = st.text_input("Password", type="password")
    if pw:
        if password_ok(pw):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


# loading the index (once)

@st.cache_resource(show_spinner="Loading retrieval index...")
def get_retriever() -> HybridRetriever:
    """Load or build the hybrid retriever (cached across reruns)."""
    retriever = HybridRetriever()

    if retriever.index_size == 0 or not retriever.bm25_ready:
        chunks = ingest_all()
        if chunks:
            retriever.build_index(chunks)

    return retriever


def ensure_index() -> None:
    """Make sure the index is loaded before accepting queries."""
    if not st.session_state.retriever_ready:
        retriever = get_retriever()
        st.session_state.retriever_ready = True
        st.session_state.index_size = retriever.index_size


# glass box

def render_glass_box(state: dict, latency: float) -> None:
    """The expander with the agent's evidence and metrics."""

    with st.expander("Agent Thoughts & Evidence", expanded=False):

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Latency", f"{latency:.1f}s")
        with col2:
            st.metric("Retrieval passes", state.get("iterations", "?"))
        with col3:
            # an empty status means the verifier is off, not that it failed
            status = state.get("verification_status") or "off"
            st.metric("Verification", status)

        # latency, cost and tokens for this request, from the trace
        trace = state.get("trace")
        if trace:
            ttft = trace.get("ttft_seconds")
            ttft_str = f"{ttft:.1f}s to first token  |  " if ttft else ""
            st.caption(
                f"{ttft_str}"
                f"${trace['cost_usd']:.4f}  |  "
                f"{trace['llm_calls']} LLM calls  |  "
                f"{trace['input_tokens']:,} in / {trace['output_tokens']:,} out tokens"
            )

        # -- Follow-up rewrite: shown only when history changed the question --
        condensed = state.get("condensed_query")
        if condensed:
            st.markdown("#### Follow-up rewritten for retrieval")
            st.caption(
                "This was a follow-up, so it was rewritten to stand on its own "
                "before searching the docs:"
            )
            st.markdown(f"> {condensed}")

        st.divider()

        # -- Plan: only meaningful when the planner stage is enabled --
        if USE_PLANNER:
            st.markdown("#### Plan")
            st.json(
                {
                    "sub_queries": state.get("sub_queries", []),
                    "entities": state.get("entities", []),
                },
                expanded=True,
            )
        else:
            st.markdown("#### Plan")
            st.caption(
                "Planner and verifier stages are **disabled by default**. A "
                "progressive-removal ablation found the single-retrieval path "
                "matched or beat the full agentic pipeline on every quality "
                "metric at 3.1× lower cost and 1.6× lower latency, so the "
                "query is sent to retrieval unchanged. Set `USE_PLANNER=true` "
                "/ `USE_VERIFIER=true` to re-enable. See §7 of the README."
            )

        st.divider()

        # -- Evidence: retrieved chunks (JSON formatted) --
        evidence = state.get("retrieved_evidence", [])
        st.markdown(f"#### Evidence - {len(evidence)} chunks retrieved")

        if evidence:
            evidence_display = []
            for i, e in enumerate(evidence, 1):
                evidence_display.append({
                    "index": i,
                    "source": e.get("source_document", "unknown"),
                    "page": e.get("page_number", "?"),
                    "snippet": e.get("text", "")[:200].replace("\n", " "),
                })
            st.json(evidence_display, expanded=False)
        else:
            st.caption("No evidence retrieved.")


def _on_feedback(trace_id: str) -> None:
    """Save the vote and any comment for one answer. Runs from a widget callback."""
    vote = feedback.vote_from_widget(st.session_state.get(f"fb_{trace_id}"))
    if vote is None:
        return
    feedback.record_for_trace(
        st.session_state.messages,
        trace_id,
        vote,
        comment=st.session_state.get(f"fbc_{trace_id}", ""),
    )


def render_feedback(state: dict) -> None:
    """Thumbs under an answer, plus a short comment box after a thumbs down."""
    trace_id = (state.get("trace") or {}).get("trace_id")
    if not trace_id:
        return
    st.caption("Did this answer your question?")
    st.feedback("thumbs", key=f"fb_{trace_id}", on_change=_on_feedback, args=(trace_id,))
    if st.session_state.get(f"fb_{trace_id}") == 0:
        st.text_input(
            "What went wrong? (optional)",
            key=f"fbc_{trace_id}",
            on_change=_on_feedback,
            args=(trace_id,),
        )


def render_perf_dashboard() -> None:
    """Aggregate cost and latency across every recorded request."""
    from src import perf

    records = perf.load_traces()
    summary = perf.summarize(records)
    if summary["queries"] == 0:
        st.caption("No traces yet. Ask a question to populate the dashboard.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Requests", summary["queries"])
    col2.metric("Mean cost", f"${summary['cost_usd']['mean']:.4f}")
    col3.metric("p95 latency", f"{summary['latency_seconds']['p95']:.1f}s")
    col4.metric("Total spend", f"${summary['cost_usd']['total']:.2f}")

    fb = feedback.summarize(feedback.load_feedback())
    if fb["total"]:
        st.caption(
            f"Answer feedback: {fb['up']} up, {fb['down']} down ({fb['up_rate']:.0%}, "
            f"95% range {fb['ci_low']:.0%} to {fb['ci_high']:.0%}). Small samples give wide ranges."
        )

    st.caption("Latency per request in seconds, most recent last")
    st.bar_chart([r.get("total_traced_seconds", 0.0) for r in records])

    if summary["by_stage"]:
        st.caption("Where the time and money go, by stage")
        st.table(
            [
                {
                    "stage": stage,
                    "calls": agg["calls"],
                    "seconds": agg["seconds"],
                    "cost_usd": agg["cost_usd"],
                }
                for stage, agg in summary["by_stage"].items()
            ]
        )

    # drill into one request: which chunks produced it, at what rank and score
    st.divider()
    st.caption("Drill into one request")
    recent = list(reversed(records))[:30]

    def _label(i: int) -> str:
        r = recent[i]
        return f"{r.get('started_at', '')[:19]}  ${r.get('total_cost_usd', 0):.4f}  {r.get('query', '')[:48]}"

    picked = st.selectbox(
        "Request", range(len(recent)), format_func=_label, key="trace_drilldown"
    )
    _render_trace(perf.format_trace(recent[picked]))


def _render_trace(t: dict) -> None:
    """Render one formatted trace (src.perf.format_trace) in the dashboard."""
    st.markdown(
        f"**{t['llm_calls']} LLM calls · ${t['total_cost_usd']:.5f} · "
        f"{t['total_traced_seconds']:.1f}s · "
        f"{t['total_input_tokens']:,} in / {t['total_output_tokens']:,} out**"
    )
    st.caption(f"`{t['trace_id']}`  ·  {t['query']}")

    for i, s in enumerate(t["spans"], 1):
        head = f"{i}. **{s['stage']}** ({s['kind']}) · {s['latency_seconds']:.2f}s"
        if s["kind"] == "llm":
            head += f", ${s['cost_usd']:.5f}, {s['input_tokens']:,}in/{s['output_tokens']:,}out"
        st.markdown(head)
        if s.get("error"):
            st.error(s["error"])
        r = s.get("retrieval")
        if r:
            st.caption(
                f"vector {r['vector_hits']} · bm25 {r['bm25_hits']}"
                f"{' · reranked' if r['reranked'] else ''}"
            )
            st.table(
                [
                    {"rank": j, "document": c["doc"], "page": c["page"], "rrf": c["rrf"]}
                    for j, c in enumerate(r["chunks"], 1)
                ]
            )
        g = s.get("citation_guardrail")
        if g:
            if g["valid"]:
                st.caption(f"citations check out: {g['cited']}")
            else:
                st.warning(f"cited but not retrieved: {g['fabricated']}")


# sidebar

with st.sidebar:
    st.markdown("## System Controls")
    st.divider()

    # Model info
    provider = DEFAULT_LLM_PROVIDER
    model_name = _DEFAULT_MODELS.get(provider, "unknown")

    st.markdown(
        f'<div class="stat-pill">'
        f'<div class="label">LLM Provider</div>'
        f'<div class="value">{provider.title()}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="stat-pill">'
        f'<div class="label">Model</div>'
        f'<div class="value">{model_name}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Index status
    ensure_index()
    idx_size = st.session_state.get("index_size", 0)
    st.markdown(
        f'<div class="stat-pill">'
        f'<div class="label">Index Size</div>'
        f'<div class="value">{idx_size:,} chunks</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="stat-pill">'
        f'<div class="label">Queries This Session</div>'
        f'<div class="value">{st.session_state.total_queries}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # Reset button
    if st.button("Reset Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.rerun()

    st.divider()
    st.caption("Citera, agentic RAG over RICOH ProcessDirector docs")
    st.caption("by Abhiram")


# chat

st.markdown(
    '<div class="main-header">'
    "<h1>Citera</h1>"
    "<p>Grounded technical support over RICOH ProcessDirector documentation</p>"
    "</div>",
    unsafe_allow_html=True,
)

# the hosted demo uses a small subset while the published metrics are on the full 733 documents,
# so say so
if DEMO_MODE:
    _n = "a reduced subset"
    try:
        import json as _json

        _manifest = CHROMA_DIR / "manifest.json"
        if _manifest.exists():
            _m = _json.loads(_manifest.read_text(encoding="utf-8"))
            _n = f"{_m['document_count']} of 733 documents"
    except Exception:  # pragma: no cover - display-only
        pass
    st.info(
        f"**Demo deployment.** This instance searches **{_n}** so the image "
        "stays small and limits redistribution of RICOH's documentation. "
        "The published evaluation metrics were measured on the **full "
        "733-document corpus**, this demo shows the system working, it does "
        "not reproduce the benchmark. Questions outside the subset will be "
        "correctly refused. Try: *What does the media matching feature do?* "
        "or *How do I create control rules for an inserter?*",
        icon="ℹ",
    )

# Performance and cost dashboard, aggregated across every recorded request.
with st.expander("Performance and cost dashboard", expanded=False):
    render_perf_dashboard()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # If this was an assistant message with agent state, show Glass Box
        if msg["role"] == "assistant" and "agent_state" in msg:
            render_glass_box(msg["agent_state"], msg.get("latency", 0))
            render_feedback(msg["agent_state"])

if user_input := st.chat_input("Ask a Ricoh technical support question..."):

    # rate limit on the public demo so one visitor can't run up the bill (off locally)
    if not allow_query():
        st.warning(
            "The demo is at its query rate limit right now. Please wait a few "
            "seconds and try again. This cap keeps the public demo's API cost "
            "bounded."
        )
        st.stop()

    # the same prompt injection screen the API uses
    verdict = screen_input(user_input)
    if not verdict.allowed:
        st.warning(f"This question can't be processed: {verdict.reason}")
        st.stop()

    # history before this question is added, so a follow-up like "how do I copy that?" can be
    # rewritten to stand alone (src/conversation.py)
    history = conversation_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # stream the answer as it is written
    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        result = StreamResult()
        try:
            with record_run(query=user_input) as rec:
                answer = st.write_stream(
                    stream_agent(user_input, result, history=history, access=UI_PRINCIPAL)
                )
            state = dict(result.final_state or {})
            state["condensed_query"] = result.condensed_query
            state["trace"] = {
                "trace_id": rec.trace_id,
                "cost_usd": rec.total_cost_usd,
                "llm_calls": rec.llm_calls,
                "input_tokens": rec.total_input_tokens,
                "output_tokens": rec.total_output_tokens,
                "ttft_seconds": result.ttft_seconds,
            }
        except Exception as e:
            logger.error("Agent error: %s", e)
            answer = ERROR_ANSWER
            st.markdown(answer)
            state = {}
        latency = time.perf_counter() - t0

        if state:
            render_glass_box(state, latency)
            render_feedback(state)

    # Save to history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "agent_state": state,
            "latency": latency,
        }
    )
    st.session_state.total_queries += 1
