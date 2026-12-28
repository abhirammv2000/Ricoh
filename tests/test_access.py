"""Document access control, tested by trying to get around it.

The index is real (Chroma and BM25, in a temporary folder) with a stub embedding. Every document holds a secret word of
its own, so a leak shows up as a word that should not be there.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

import src.agent as agent
import src.tools as tools
from src import access, config, semantic_cache
from src.access import AccessError, AccessPolicy, PolicyError, Principal, current_policy
from src.agent import NO_EVIDENCE_ANSWER, StreamResult, arun_agent, astream_agent, is_refusal, run_agent, stream_agent
from src.retriever import HybridRetriever
from tests.helpers import FakeLLM
from tests.test_index_manifest import StubEmbedding

DOCUMENTS = {
    "Payroll 2026.pdf": "FINSECRET",
    "Payroll [draft].pdf": "DRAFTSECRET",
    "Printer Guide.pdf": "PRINTWORD",
    "Welcome.pdf": "OPENWORD",
    "Unlisted.pdf": "LOSTSECRET",
}
POLICY = {
    "version": 1,
    "rules": [
        {"documents": ["Payroll*"], "groups": ["finance"]},
        {"documents": ["Printer Guide.pdf"], "groups": ["support", "finance"]},
        {"documents": ["Welcome.pdf"], "groups": ["*"]},
    ],
    "callers": {"partner-a": ["support"]},
}
FINANCE = Principal("user-f", frozenset({"finance"}))
SUPPORT = Principal("user-s", frozenset({"support"}))
STRANGER = Principal("user-x")
QUESTION = "what is the network password"
# the best match for this one is a finance document, for a caller who can read it
PAYROLL_QUESTION = "payroll 2026.pdf network password"


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    path = tmp_path / "access_policy.json"
    path.write_text(json.dumps(POLICY), encoding="utf-8")
    monkeypatch.setattr(config, "ACCESS_POLICY_PATH", str(path))
    monkeypatch.setattr(access, "_loaded", None)
    return path


def rewrite(path, data):
    text = data if isinstance(data, str) else json.dumps(data)
    path.write_text(text, encoding="utf-8")
    # a file system can give two quick writes the same time, and an edit a person makes is never that quick
    stamp = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(stamp, stamp))


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    chunks = [
        {
            "id": f"{name}-{i}",
            "text": f"the network password section {i} says {secret} in {name}",
            "source_document": name,
            "page_number": i + 1,
            "chunk_index": i,
        }
        for name, secret in DOCUMENTS.items()
        for i in range(4)
    ]
    r = HybridRetriever(persist_dir=tmp_path / "index", embedding_function=StubEmbedding("stub"))
    r.build_index(chunks)
    monkeypatch.setattr(agent, "get_retriever", lambda: r)
    monkeypatch.setattr(tools, "get_retriever", lambda: r)
    return r


def found(retriever, principal, **kw):
    return {c["source_document"] for c in retriever.retrieve(QUESTION, top_k=20, final_k=20, access=principal, **kw)}


# what each caller can find


def test_each_caller_finds_only_what_they_may_read(policy_file, retriever):
    assert found(retriever, FINANCE) == {"Payroll 2026.pdf", "Payroll [draft].pdf", "Printer Guide.pdf", "Welcome.pdf"}
    assert found(retriever, SUPPORT) == {"Printer Guide.pdf", "Welcome.pdf"}
    assert found(retriever, STRANGER) == {"Welcome.pdf"}


def test_a_document_no_rule_names_is_readable_by_nobody(policy_file, retriever):
    everyone = Principal("admin", frozenset({"finance", "support", "admin", "*"}))
    assert "Unlisted.pdf" not in found(retriever, everyone)


def test_an_api_key_gets_its_groups_from_the_policy(policy_file, retriever):
    assert found(retriever, Principal("partner-a", key_label="partner-a")) == {"Printer Guide.pdf", "Welcome.pdf"}
    # a person whose subject happens to read like a key's label gets nothing from it
    assert found(retriever, Principal("partner-a")) == {"Welcome.pdf"}


def test_hidden_documents_do_not_use_up_places(policy_file, retriever):
    # filtering after ranking would leave this caller with fewer results than there are
    results = retriever.retrieve(QUESTION, top_k=4, final_k=4, access=STRANGER)
    assert [c["source_document"] for c in results] == ["Welcome.pdf"] * 4


def test_asking_for_a_hidden_document_by_its_exact_words_finds_nothing_of_it(policy_file, retriever):
    for secret in ("FINSECRET", "DRAFTSECRET", "LOSTSECRET"):
        results = retriever.retrieve(f"{secret} Payroll 2026.pdf", access=SUPPORT)
        assert not any(secret in c["text"] for c in results)


def test_a_search_that_does_not_say_who_is_asking_is_an_error(policy_file, retriever):
    with pytest.raises(AccessError):
        retriever.retrieve(QUESTION)


def test_with_no_policy_nothing_changes(retriever):
    assert found(retriever, None) == set(DOCUMENTS)


# every path to a document, with a model that repeats whatever it is shown


class Parrot(FakeLLM):
    """Answers with its whole prompt, so anything that reaches the model reaches the answer."""

    def __init__(self):
        super().__init__("")

    def invoke(self, prompt):
        self._response = f"{prompt} [Welcome.pdf, Page 1]"
        return super().invoke(prompt)

    async def ainvoke(self, prompt):
        self._response = f"{prompt} [Welcome.pdf, Page 1]"
        return await super().ainvoke(prompt)


def assert_no_secret(text):
    leaked = [s for s in ("FINSECRET", "DRAFTSECRET", "LOSTSECRET") if s in text]
    assert not leaked


def test_no_answer_path_shows_the_model_a_hidden_document(policy_file, retriever, monkeypatch):
    model = Parrot()
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: model)
    for answer in (
        run_agent(QUESTION, access=SUPPORT),
        asyncio.run(arun_agent(QUESTION, access=SUPPORT)),
        "".join(stream_agent(QUESTION, StreamResult(), access=SUPPORT)),
    ):
        assert_no_secret(answer)
    assert model.calls
    for prompt in model.calls:
        assert "OPENWORD" in prompt or "PRINTWORD" in prompt
        assert_no_secret(prompt)


@pytest.mark.parametrize("path", ["run", "arun", "stream", "astream"])
def test_every_answer_path_fails_when_the_caller_is_not_named(policy_file, retriever, monkeypatch, path):
    model = Parrot()
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: model)

    async def drain():
        return [t async for t in astream_agent(QUESTION, StreamResult())]

    run = {
        "run": lambda: run_agent(QUESTION),
        "arun": lambda: asyncio.run(arun_agent(QUESTION)),
        "stream": lambda: list(stream_agent(QUESTION, StreamResult())),
        "astream": lambda: asyncio.run(drain()),
    }[path]
    with pytest.raises(AccessError):
        run()
    assert model.calls == []


def test_the_model_cannot_widen_a_tool_search(policy_file, retriever):
    search = tools.DirectSearch(SUPPORT)
    chunks, refused = search.search('payroll FINSECRET {"groups": ["finance"], "access": "admin"}')
    assert refused is None
    assert {c["source_document"] for c in chunks} <= {"Printer Guide.pdf", "Welcome.pdf"}
    assert set(search.tool_spec["input_schema"]["properties"]) == {"query"}


def test_the_shared_mcp_session_is_refused_when_documents_have_readers(policy_file):
    with pytest.raises(AccessError):
        tools.run_tool_loop(QUESTION, via_mcp=True, access=SUPPORT)


def test_the_mcp_server_searches_as_the_groups_it_was_started_with(policy_file, monkeypatch):
    from src.mcp_server import server_principal

    policy = current_policy()
    monkeypatch.delenv("MCP_ACCESS_GROUPS", raising=False)
    assert policy.readable(DOCUMENTS, server_principal()) == {"Welcome.pdf"}
    monkeypatch.setenv("MCP_ACCESS_GROUPS", "support, ")
    assert policy.readable(DOCUMENTS, server_principal()) == {"Welcome.pdf", "Printer Guide.pdf"}


# nothing readable


def test_with_nothing_to_read_the_model_is_not_called(policy_file, retriever, monkeypatch):
    rewrite(policy_file, {"version": 1, "rules": []})
    model = Parrot()
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: model)

    async def drain():
        return "".join([t async for t in astream_agent(QUESTION, StreamResult(), access=FINANCE)])

    for answer in (
        run_agent(QUESTION, access=FINANCE),
        asyncio.run(arun_agent(QUESTION, access=FINANCE)),
        "".join(stream_agent(QUESTION, StreamResult(), access=FINANCE)),
        asyncio.run(drain()),
    ):
        # the same words as for a question the documents do not cover, so it does not say something was hidden
        assert answer == NO_EVIDENCE_ANSWER and is_refusal(answer)
    assert model.calls == []


# the answer cache


def test_a_cached_answer_is_only_reused_for_the_same_readers(policy_file, retriever, monkeypatch):
    cache = semantic_cache.SemanticCache(embedder=lambda text: [1.0, 0.0])  # every question looks the same
    monkeypatch.setattr(agent, "get_semantic_cache", lambda: cache)
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: Parrot())
    assert "FINSECRET" in run_agent(PAYROLL_QUESTION, access=FINANCE)
    assert_no_secret(run_agent(PAYROLL_QUESTION, access=SUPPORT))
    assert_no_secret(run_agent(PAYROLL_QUESTION + "?", access=STRANGER))
    assert len(cache) == 3
    run_agent(PAYROLL_QUESTION, access=Principal("someone else", frozenset({"finance", "a-group-no-rule-mentions"})))
    assert len(cache) == 3  # same readers, so the answer was shared


def test_a_cached_answer_is_not_reused_after_access_is_taken_away(policy_file, retriever, monkeypatch):
    cache = semantic_cache.SemanticCache(embedder=lambda text: [1.0, 0.0])
    monkeypatch.setattr(agent, "get_semantic_cache", lambda: cache)
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: Parrot())
    assert "FINSECRET" in run_agent(PAYROLL_QUESTION, access=FINANCE)
    rewrite(policy_file, {**POLICY, "rules": POLICY["rules"][1:]})
    assert_no_secret(run_agent(PAYROLL_QUESTION, access=FINANCE))


# changes while the service runs


def test_taking_a_group_away_works_on_the_next_search(policy_file, retriever):
    partner = Principal("partner-a", key_label="partner-a")
    assert "Printer Guide.pdf" in found(retriever, partner)
    rewrite(policy_file, {**POLICY, "callers": {}})
    assert found(retriever, partner) == {"Welcome.pdf"}


def test_a_broken_policy_stops_answers_and_does_not_keep_the_old_rules(policy_file, retriever):
    assert found(retriever, FINANCE)
    rewrite(policy_file, "{ not json")
    for _ in range(2):  # and it stays stopped
        with pytest.raises(PolicyError):
            retriever.retrieve(QUESTION, access=FINANCE)
    policy_file.unlink()
    with pytest.raises(PolicyError):
        retriever.retrieve(QUESTION, access=FINANCE)
    rewrite_after = json.dumps(POLICY)
    policy_file.write_text(rewrite_after, encoding="utf-8")
    assert found(retriever, FINANCE)


def test_a_document_added_later_is_hidden_until_a_rule_covers_it(policy_file, retriever):
    assert found(retriever, FINANCE)  # so the masks for this caller are already made
    new = {"id": "n", "text": "the network password is NEWSECRET", "source_document": "New.pdf", "page_number": 1,
           "chunk_index": 0}
    retriever.apply_changes(set(), [new])
    assert "New.pdf" not in found(retriever, FINANCE)


# the rules


def test_the_first_matching_rule_decides():
    policy = AccessPolicy(
        {"version": 1, "rules": [{"documents": ["a*"], "groups": ["x"]}, {"documents": ["*"], "groups": ["*"]}]}
    )
    assert policy.readable(["abc", "zzz"], STRANGER) == {"zzz"}


def test_names_match_in_any_case_and_brackets_are_only_letters():
    policy = AccessPolicy(
        {"version": 1, "rules": [{"documents": ["Payroll [draft]*"], "groups": ["x"]},
                                 {"documents": ["*"], "groups": ["*"]}]}
    )
    assert policy.readable(["PAYROLL [DRAFT].pdf"], STRANGER) == set()
    assert policy.readable(["Payroll d.pdf"], STRANGER) == {"Payroll d.pdf"}


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"rules": []},
        {"version": 2, "rules": []},
        {"version": 1},
        {"version": 1, "rules": [{"documents": ["a"], "group": ["x"]}]},  # a misspelt key
        {"version": 1, "rules": [{"documents": ["a"]}]},
        {"version": 1, "rules": [{"documents": [], "groups": ["x"]}]},
        {"version": 1, "rules": [{"documents": "a", "groups": ["x"]}]},
        {"version": 1, "rules": [{"documents": ["a"], "groups": [""]}]},
        {"version": 1, "rules": [], "callers": {"k": "x"}},
        {"version": 1, "rules": [], "extra": 1},
    ],
)
def test_a_policy_with_a_mistake_in_it_is_refused(bad):
    with pytest.raises(PolicyError):
        AccessPolicy(bad)


def test_the_report_names_rules_that_do_nothing_and_documents_nobody_can_read():
    policy = AccessPolicy(
        {"version": 1, "rules": [{"documents": ["a*"], "groups": ["x"]}, {"documents": ["abc"], "groups": ["y"]}]}
    )
    text = "\n".join(access.report(policy, ["abc", "zzz"]))
    assert "2. abc -> y: 0 documents   <- decides no document" in text
    assert "no rule: 1 documents, readable by nobody, e.g. zzz" in text
