"""Sign-in tokens: who the user is and which groups they are in, from the company's identity provider.

An API key says which application is calling. When documents have readers, the service has to know which person is
asking. A front end that signs people in (Entra ID, Okta, Auth0, Google) sends their token as `Authorization: Bearer
<token>`, and this checks it and reads the groups out of it.

What is checked, and why:

* The signature, with the provider's public keys. Only RS256 and ES256 are accepted. A token cannot pick its own
  algorithm, so `none`, and an HMAC made with the public key as the secret, are both refused.
* `iss` and `aud`, so a token from another provider, or one issued for another application, is not accepted here.
* `exp`, `iat` and `sub` have to be present. Groups are only as fresh as the token, so keep tokens short.

Groups come only from the signed token. Nothing in the request body or another header can add one.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from typing import Any

import jwt

from src.access import Principal

log = logging.getLogger("citera.api")

ALGORITHMS = ("RS256", "ES256")
REQUIRED_CLAIMS = ("exp", "iat", "iss", "aud", "sub")
CLOCK_SKEW_SECONDS = 30
REFETCH_SECONDS = 30.0


class InvalidTokenError(Exception):
    """The token is not acceptable. The caller is told only that sign-in failed, and the reason is logged."""


class KeysUnavailableError(Exception):
    """The provider's public keys could not be fetched, so no token can be checked. Not the caller's fault."""


def looks_like_token(value: str) -> bool:
    """Whether a bearer value has the three-part shape of a JWT. An API key can be sent as a bearer value too."""
    return value.count(".") == 2


class _KeyFinder:
    """The provider's public key for a token, from a cache.

    A key id that is not in the cache can mean the provider has rotated its keys, so the list is fetched again. It
    is fetched at most once per REFETCH_SECONDS, because anyone can send a token with a made-up key id.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._refetched_at = float("-inf")

    def __call__(self, token: str) -> Any:
        wanted = jwt.get_unverified_header(token).get("kid")
        for refresh in (False, True):
            if refresh:
                if time.monotonic() - self._refetched_at < REFETCH_SECONDS:
                    break
                self._refetched_at = time.monotonic()
            for key in self._client.get_signing_keys(refresh):
                if key.key_id == wanted:
                    return key.key
        raise InvalidTokenError("no public key has the token's key id")


class TokenVerifier:
    """Check a token and return who it belongs to.

    find_key maps a token to the public key that should have signed it. By default that is the provider's JWKS
    address, whose keys are cached, so a request does not wait for the provider.
    """

    def __init__(
        self,
        issuer: str,
        audience: str,
        jwks_url: str = "",
        groups_claim: str = "groups",
        find_key: Callable[[str], Any] | None = None,
    ) -> None:
        self.issuer, self.audience, self.groups_claim = issuer, audience, groups_claim
        if find_key is None:
            find_key = _KeyFinder(jwt.PyJWKClient(jwks_url, lifespan=3600, timeout=5))
        self._find_key = find_key

    def verify(self, token: str) -> Principal:
        try:
            if jwt.get_unverified_header(token).get("alg") not in ALGORITHMS:
                raise InvalidTokenError("the algorithm is not allowed")
            claims = jwt.decode(
                token,
                self._find_key(token),
                algorithms=list(ALGORITHMS),
                issuer=self.issuer,
                audience=self.audience,
                leeway=CLOCK_SKEW_SECONDS,
                options={"require": list(REQUIRED_CLAIMS)},
            )
        except jwt.PyJWKClientConnectionError as exc:
            raise KeysUnavailableError(str(exc)) from exc
        except (jwt.PyJWTError, ValueError, TypeError) as exc:
            raise InvalidTokenError(type(exc).__name__) from exc

        groups = claims.get(self.groups_claim, [])
        if isinstance(groups, str):
            groups = groups.split()  # some providers send a space separated string, as OAuth scopes are
        if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
            raise InvalidTokenError(f"the {self.groups_claim} claim is not a list of names")
        # sub can be an email address, so logs, traces and rate limits use a hash of it
        subject = hashlib.sha256(f"{claims['iss']}|{claims['sub']}".encode()).hexdigest()[:12]
        return Principal(subject=f"user-{subject}", groups=frozenset(groups))
