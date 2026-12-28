"""Who the caller is, over HTTP: sign-in tokens, API keys, and what each may be shown.

The tokens are signed with real RSA and EC keys made for the test. The attacks are the usual ones on JWT checks.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

import api.main as apimod
import src.agent as agent
from api.auth import Authenticator
from api.identity import InvalidTokenError, KeysUnavailableError, TokenVerifier, _KeyFinder
from api.main import create_app
from api.readiness import Readiness
from api.settings import Settings, SettingsError
from src.access import PolicyError
from tests.test_access import POLICY, Parrot, assert_no_secret, policy_file, retriever, rewrite  # noqa: F401
from tests.test_api_auth import call

ISSUER, AUDIENCE = "https://login.example.com/", "citera"
RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
EC_KEY = ec.generate_private_key(ec.SECP256R1())
KEY = "partner-secret-0001"


def claims(**changes):
    now = int(time.time())
    out = {"iss": ISSUER, "aud": AUDIENCE, "sub": "ana@example.com", "iat": now, "exp": now + 300,
           "groups": ["support"], **changes}
    return {k: v for k, v in out.items() if v is not None}


def token(key=RSA_KEY, algorithm="RS256", headers=None, **changes):
    return jwt.encode(claims(**changes), key, algorithm=algorithm, headers=headers)


def verifier(public=None, **kwargs):
    return TokenVerifier(ISSUER, AUDIENCE, find_key=lambda t: public or RSA_KEY.public_key(), **kwargs)


# checking a token


def test_a_good_token_gives_the_groups_and_hides_who_it_was():
    who = verifier().verify(token())
    assert who.groups == {"support"}
    assert who.key_label is None
    assert who.subject.startswith("user-") and "ana" not in who.subject


def test_es256_is_accepted_and_groups_can_be_a_string_in_another_claim():
    who = verifier(EC_KEY.public_key(), groups_claim="roles").verify(
        token(EC_KEY, "ES256", groups=None, roles="support finance")
    )
    assert who.groups == {"support", "finance"}


def test_two_people_with_the_same_id_at_two_providers_are_not_the_same_person():
    other = TokenVerifier("https://b/", AUDIENCE, find_key=lambda t: RSA_KEY.public_key())
    assert verifier().verify(token()).subject != other.verify(token(iss="https://b/")).subject


@pytest.mark.parametrize(
    "changes",
    [
        {"exp": int(time.time()) - 3600},
        {"iss": "https://evil.example.com/"},
        {"aud": "another-app"},
        {"exp": None},
        {"iss": None},
        {"aud": None},
        {"sub": None},
        {"iat": None},
        {"iat": int(time.time()) + 3600},
        {"groups": {"support": True}},
        {"groups": [1, 2]},
    ],
)
def test_a_token_with_a_wrong_or_missing_claim_is_refused(changes):
    with pytest.raises(InvalidTokenError):
        verifier().verify(token(**changes))


def _forge(header, key=b""):
    def part(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=")

    signed = part(header) + b"." + part(claims(groups=["finance"]))
    signature = hmac.new(key, signed, hashlib.sha256).digest() if key else b""
    return (signed + b"." + base64.urlsafe_b64encode(signature).rstrip(b"=")).decode()


def test_forged_tokens_are_refused():
    public_pem = RSA_KEY.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    good = token()
    head, body, signature = good.split(".")
    altered = base64.urlsafe_b64encode(json.dumps(claims(groups=["finance"])).encode()).rstrip(b"=").decode()
    for forged in (
        _forge({"alg": "none"}),
        _forge({"alg": "HS256"}, public_pem),  # the public key used as a shared secret
        token(OTHER_KEY),
        f"{head}.{altered}.{signature}",
        f"{head}.{body}.",
        "a.b.c",
        "..",
    ):
        with pytest.raises(InvalidTokenError):
            verifier().verify(forged)


class FakeJwks:
    def __init__(self, *kids, fail=False):
        self.kids, self.fail, self.fetches = list(kids), fail, 0

    def get_signing_keys(self, refresh=False):
        if self.fail:
            raise jwt.PyJWKClientConnectionError("down")
        self.fetches += refresh
        return [type("K", (), {"key_id": k, "key": RSA_KEY.public_key()})() for k in self.kids]


def test_made_up_key_ids_cannot_make_us_flood_the_provider():
    jwks = FakeJwks("k1")
    find = _KeyFinder(jwks)
    assert find(token(headers={"kid": "k1"})) is not None
    assert jwks.fetches == 0
    for i in range(50):
        with pytest.raises(InvalidTokenError):
            find(token(headers={"kid": f"made-up-{i}"}))
    assert jwks.fetches == 1


def test_a_rotated_key_is_picked_up():
    jwks = FakeJwks("old")
    find = _KeyFinder(jwks)
    find(token(headers={"kid": "old"}))
    original = jwks.get_signing_keys
    jwks.get_signing_keys = lambda refresh=False: (jwks.kids.append("new") if refresh else None) or original(refresh)
    assert find(token(headers={"kid": "new"})) is not None


def test_a_provider_that_is_down_is_not_reported_as_a_bad_token():
    with pytest.raises(KeysUnavailableError):
        TokenVerifier(ISSUER, AUDIENCE, find_key=_KeyFinder(FakeJwks(fail=True))).verify(token(headers={"kid": "k"}))


@pytest.mark.parametrize(
    "partial",
    [{"jwt_issuer": ISSUER}, {"jwt_issuer": ISSUER, "jwt_audience": AUDIENCE},
     {"jwt_issuer": ISSUER, "jwt_audience": AUDIENCE, "jwt_jwks_url": "http://login.example.com/keys"}],
)
def test_half_a_token_setup_does_not_start(partial):
    with pytest.raises(SettingsError):
        create_app(Settings(api_keys=f"partner-a:{KEY}", **partial))


# the whole service: a real index, a policy file, and a model that repeats what it is shown


@pytest.fixture
def app(policy_file, retriever, monkeypatch):  # noqa: F811
    monkeypatch.setattr(apimod, "compute_readiness", lambda require=True: Readiness(index_version="t", chunks=1))
    monkeypatch.setattr(agent, "get_llm", lambda *a, **k: Parrot())
    built = create_app(Settings(api_keys=f"partner-a:{KEY}", rate_limit_burst=1000))
    built.state.authenticate.tokens = verifier()
    return built


def ask(app, path="/query", bearer=None, key=None, query="payroll 2026.pdf network password", **extra):
    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    if key:
        headers["X-API-Key"] = key
    headers.update(extra.pop("headers", {}))
    return call(app, "POST", path, headers=headers, json={"query": query, **extra})


def test_two_people_ask_the_same_question_and_get_what_each_may_read(app):
    finance = ask(app, bearer=token(groups=["finance"]))
    support = ask(app, bearer=token(groups=["support"]))
    assert finance.status_code == support.status_code == 200
    assert "FINSECRET" in finance.json()["answer"]
    assert_no_secret(support.text)
    assert "PRINTWORD" in support.json()["answer"]


def test_an_api_key_is_limited_too(app):
    reply = ask(app, key=KEY)
    assert reply.status_code == 200 and "PRINTWORD" in reply.text
    assert_no_secret(reply.text)


def test_a_caller_cannot_ask_for_groups_in_the_request(app):
    reply = ask(app, bearer=token(), groups=["finance"], access={"groups": ["finance"]},
                headers={"X-Groups": "finance", "X-Forwarded-Groups": "finance"})
    assert reply.status_code == 200
    assert_no_secret(reply.text)


def test_a_bad_token_is_a_401_that_does_not_say_why_and_is_not_logged(app, caplog):
    bad = token(aud="another-app")
    reply = ask(app, bearer=bad)
    assert reply.status_code == 401
    assert "audience" not in reply.text.lower()
    assert bad not in caplog.text and "InvalidAudienceError" in caplog.text


def test_bad_tokens_are_throttled_like_bad_keys(app):
    codes = [ask(app, bearer=token(OTHER_KEY)).status_code for _ in range(14)]
    assert codes[0] == 401 and codes[-1] == 429
    assert ask(app, bearer=token()).status_code == 200


def test_when_the_provider_is_down_sign_in_is_a_503(app):
    def down(t):
        raise jwt.PyJWKClientConnectionError("https://login.example.com down")

    app.state.authenticate.tokens = TokenVerifier(ISSUER, AUDIENCE, find_key=down)
    reply = ask(app, bearer=token())
    assert reply.status_code == 503 and "login.example.com" not in reply.text
    assert ask(app, key=KEY).status_code == 200


def test_the_fallback_passages_follow_the_same_rules(app, monkeypatch):
    class DownError(Exception):
        status_code = 529

    async def no_model(q, access=None):
        raise DownError("overloaded")

    monkeypatch.setattr(apimod, "arun_agent", no_model)
    support = ask(app, bearer=token())
    assert support.json()["degraded"] is True and support.json()["sources"]
    assert {s["document"] for s in support.json()["sources"]} <= {"Printer Guide.pdf", "Welcome.pdf"}
    assert_no_secret(support.text)
    assert "FINSECRET" in ask(app, bearer=token(groups=["finance"])).text


def test_a_question_only_hidden_documents_answer_looks_like_one_with_no_answer(app, policy_file):  # noqa: F811
    rewrite(policy_file, {**POLICY, "rules": POLICY["rules"][:1]})
    hidden = ask(app, bearer=token()).json()
    nothing = ask(app, bearer=token(), query="zebra migration patterns").json()
    assert hidden["answer"] == nothing["answer"]
    assert set(hidden) == set(nothing) and hidden["llm_calls"] == nothing["llm_calls"] == 0


def test_a_broken_policy_is_a_503_until_it_is_fixed(app, policy_file):  # noqa: F811
    assert ask(app, bearer=token()).status_code == 200
    rewrite(policy_file, "{")
    reply = ask(app, bearer=token())
    assert reply.status_code == 503 and reply.json()["code"] == "not_ready"
    assert call(app, "GET", "/ready").status_code == 503
    rewrite(policy_file, {**POLICY, "callers": {}})
    assert ask(app, bearer=token()).status_code == 200
    assert call(app, "GET", "/ready").status_code == 200


def test_a_broken_policy_stops_the_service_from_starting(policy_file):  # noqa: F811
    rewrite(policy_file, "{")
    with pytest.raises(PolicyError):
        create_app(Settings(api_keys=f"partner-a:{KEY}"))


def test_a_value_shaped_like_a_token_is_not_tried_as_a_key():
    from api.auth import parse_keys

    guard = Authenticator(parse_keys("odd:a.b.c"), enabled=True, tokens=verifier())
    assert guard._from_token("a.b.c") is None
