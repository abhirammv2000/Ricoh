"""API key and sign-in token authentication, and who a request is for when it comes to rate limiting.

API_KEYS holds one or more keys separated by commas. A key can have a label, like `partner-a:the-secret`. The label is
what shows up in logs and what a client's rate limit is counted against. A key with no label gets one made from its
hash, which names it without giving it away. To rotate a key, add the new one, move callers over, then remove the old
one.

Two details that are easy to get wrong:

* Keys are compared as SHA-256 digests with hmac.compare_digest, and every key is checked on every request. The
  comparison does not stop at the first different byte, and the time it takes does not reveal which key matched or how
  long the right one is.
* Wrong attempts are counted per source address and limited, so a key cannot be guessed quickly. This is the only place
  the client address is used. A caller who authenticated is limited by their key, because behind a proxy every caller
  shares one address.

A person can also sign in with a token from an identity provider (api/identity.py), which carries their groups. A bearer
value shaped like a token is only ever checked as a token, so a failed one is not tried again as a key.

Auth is on by default. The service will not start with no keys and no token provider unless API_AUTH_DISABLED=true,
which is for a laptop.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from dataclasses import dataclass

from fastapi import Request

from api.errors import ApiError, PublicError
from api.identity import InvalidTokenError, KeysUnavailableError, TokenVerifier, looks_like_token
from src.access import Principal
from src.ratelimit import TokenBucketLimiter

log = logging.getLogger("citera.api")

API_KEY_HEADER = "X-API-Key"

UNAUTHORIZED = PublicError(401, "unauthorized", "A valid API key or sign-in token is required.")
SIGN_IN_UNAVAILABLE = PublicError(
    503, "sign_in_unavailable", "Sign-in cannot be checked right now. Try again shortly.", retry_after=10
)
TOO_MANY_FAILURES = PublicError(
    429, "too_many_failed_attempts", "Too many failed attempts. Wait and try again.", retry_after=60
)

# these answer a probe or a load balancer, so they work with no key
OPEN_PATHS = frozenset({"/health", "/ready"})


@dataclass(frozen=True)
class Client:
    """Who a request is for. The label is safe to log. principal is what document access is decided on."""

    label: str
    principal: Principal = Principal("anonymous")


ANONYMOUS = Client(label="anonymous")


@dataclass(frozen=True)
class ApiKey:
    label: str
    digest: bytes


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def parse_keys(raw: str) -> list[ApiKey]:
    """Turn the API_KEYS string into keys. Blank entries are dropped. Raises ValueError for a duplicate label."""
    keys: list[ApiKey] = []
    seen: set[str] = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        label, sep, secret = entry.partition(":")
        if not sep:
            secret, label = entry, "key-" + _digest(entry).hex()[:8]
        label, secret = label.strip(), secret.strip()
        if not secret:
            raise ValueError(f"the API key labelled {label!r} is empty")
        if label in seen:
            raise ValueError(f"two API keys share the label {label!r}")
        seen.add(label)
        keys.append(ApiKey(label=label, digest=_digest(secret)))
    return keys


def match_key(supplied: str, keys: list[ApiKey]) -> Client | None:
    """The client whose key matches, or None. Every key is compared, so timing does not say which one matched."""
    supplied_digest = _digest(supplied)
    found: Client | None = None
    for key in keys:
        if hmac.compare_digest(supplied_digest, key.digest) and found is None:
            found = Client(label=key.label, principal=Principal(key.label, key_label=key.label))
    return found


def supplied_key(request: Request) -> str:
    """The key from X-API-Key, or from an Authorization: Bearer header, which is what scrapers can send."""
    header = request.headers.get(API_KEY_HEADER)
    if header:
        return header.strip()
    auth = request.headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


class Authenticator:
    def __init__(
        self,
        keys: list[ApiKey],
        enabled: bool,
        failures: TokenBucketLimiter | None = None,
        tokens: TokenVerifier | None = None,
    ) -> None:
        self.keys = keys
        self.tokens = tokens
        self.enabled = enabled
        # ten wrong keys in a burst from one address, then one more a minute
        self.failures = failures or TokenBucketLimiter(rate_per_sec=1 / 60, capacity=10)

    def __call__(self, request: Request) -> Client:
        """A dependency. Returns the client, or raises 401 (wrong or no key or token) or 429 (too many wrong ones)."""
        if not self.enabled or request.url.path in OPEN_PATHS:
            client = ANONYMOUS
        else:
            source = request.client.host if request.client else "unknown"
            supplied = supplied_key(request)
            if self.tokens is not None and looks_like_token(supplied):
                client = self._from_token(supplied)
            else:
                client = match_key(supplied, self.keys) if supplied else None
            if client is None:
                if not self.failures.allow(source):
                    raise ApiError(TOO_MANY_FAILURES)
                raise ApiError(UNAUTHORIZED)
        request.state.client = client
        return client

    def _from_token(self, token: str) -> Client | None:
        try:
            principal = self.tokens.verify(token)
        except InvalidTokenError as exc:
            log.warning("sign-in token refused: %s", exc)  # the reason, never the token
            return None
        except KeysUnavailableError as exc:
            log.error("the identity provider's keys could not be fetched: %s", exc)
            raise ApiError(SIGN_IN_UNAVAILABLE) from exc
        return Client(label=principal.subject, principal=principal)
