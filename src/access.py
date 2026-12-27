"""Who may read which document.

The rules live in one JSON file, named by ACCESS_POLICY_PATH. With no file set, access control is off and everyone who
can call the service can read every document, which is what the public demo does.

    {
      "version": 1,
      "rules": [
        {"documents": ["Payroll*.pdf"], "groups": ["finance"]},
        {"documents": ["*"],            "groups": ["support", "finance"]}
      ],
      "callers": {"partner-a": ["support"]}
    }

* The first rule that matches a document decides, like a firewall. A document no rule matches is readable by nobody.
* `callers` gives groups to API keys, by label. A user who signs in with a token brings their groups in the token.
* The group "*" in a rule means anyone who can reach the service.
* Names are compared without regard to case, so a file saved as payroll.pdf does not slip past a Payroll* rule.

How it is enforced:

* In the retriever, before anything is ranked (HybridRetriever.retrieve). Documents the caller may not read are never
  candidates, so they cannot reach the model, a citation, the fallback passages or a tool result, and they do not take
  up places that a readable document should have had.
* Every search has to say who is asking. With a policy set, a search with no principal raises AccessError, so a code
  path that forgets fails with an error and not with someone else's documents.
* The file is checked for changes on every search, so taking a group away works on the next question, with no restart
  and no re-index. If the new file is not valid the service stops answering until it is. It does not carry on with the
  old rules, because the change may have been a removal.

A caller is not told that something was withheld. They get the same reply as for a question the documents do not cover.
How much of the index was hidden from them goes to the log and the trace.

    python -m src.access check                       # is the file valid, and what does it leave out
    python -m src.access explain --groups support    # what these groups can read
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import config

EVERYONE = "*"
SCHEMA_VERSION = 1


class AccessError(RuntimeError):
    """A search was made without saying who is asking. This is a bug in the calling code."""


class PolicyError(ValueError):
    """The policy file is missing or not valid. Nothing is answered until it is fixed."""


@dataclass(frozen=True)
class Principal:
    """Who is asking. subject is safe to log. key_label is set only for an API key, whose groups are in the policy."""

    subject: str
    groups: frozenset[str] = frozenset()
    key_label: str | None = None


@dataclass(frozen=True)
class _Rule:
    patterns: tuple[re.Pattern[str], ...]
    groups: frozenset[str]
    shown: str

    def matches(self, name: str) -> bool:
        return any(p.fullmatch(name) for p in self.patterns)


def _pattern(text: str) -> re.Pattern[str]:
    """A name with * as the only special character. fnmatch also treats [ as special, and file names contain it."""
    return re.compile(".*".join(re.escape(part) for part in text.casefold().split("*")), re.DOTALL)


def _strings(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise PolicyError(f"{where} must be a list of names")
    return [v.strip() for v in value]


def _only_keys(value: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PolicyError(f"{where} must be an object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        # a misspelt key would otherwise be ignored, and a rule that is ignored is a rule nobody notices
        raise PolicyError(f"{where} has unknown keys: {', '.join(unknown)}")
    return value


class AccessPolicy:
    """The rules from one version of the file. It never changes after it is built."""

    def __init__(self, data: Mapping[str, Any], version: str = "inline") -> None:
        data = _only_keys(data, {"version", "rules", "callers"}, "the policy")
        if data.get("version") != SCHEMA_VERSION:
            raise PolicyError(f"the policy must have \"version\": {SCHEMA_VERSION}")
        if not isinstance(data.get("rules"), list):
            raise PolicyError("the policy needs a list of rules")
        self.version = version
        self.rules: list[_Rule] = []
        for i, raw in enumerate(data["rules"], 1):
            rule = _only_keys(raw, {"documents", "groups"}, f"rule {i}")
            documents = _strings(rule.get("documents"), f"rule {i} documents")
            groups = _strings(rule.get("groups"), f"rule {i} groups")  # an empty list means nobody, on purpose
            if not documents:
                raise PolicyError(f"rule {i} names no documents")
            self.rules.append(_Rule(tuple(_pattern(d) for d in documents), frozenset(groups), ", ".join(documents)))
        self._known_groups = frozenset(g for r in self.rules for g in r.groups) - {EVERYONE}
        callers = data.get("callers", {})
        if not isinstance(callers, dict):
            raise PolicyError("callers must be an object")
        self.callers = {label: frozenset(_strings(g, f"caller {label}")) for label, g in callers.items()}

    def rule_for(self, document: str) -> _Rule | None:
        name = document.casefold()
        return next((r for r in self.rules if r.matches(name)), None)

    def groups_of(self, principal: Principal) -> frozenset[str]:
        """The principal's groups that a rule mentions. An API key's are looked up here, so a change is immediate."""
        granted = self.callers.get(principal.key_label, frozenset()) if principal.key_label else frozenset()
        return (principal.groups | granted) & self._known_groups

    def readable(self, documents: Iterable[str], principal: Principal) -> set[str]:
        """The documents this principal may read."""
        groups = self.groups_of(principal) | {EVERYONE}
        out = set()
        for document in documents:
            rule = self.rule_for(document)
            if rule is not None and rule.groups & groups:
                out.add(document)
        return out

    def scope(self, principal: Principal) -> str:
        """An id shared by everyone who sees the same documents under this version. It keeps cached answers apart."""
        basis = json.dumps([self.version, sorted(self.groups_of(principal))])
        return hashlib.sha256(basis.encode()).hexdigest()[:16]


def load_policy(path: str | Path) -> AccessPolicy:
    try:
        raw = Path(path).read_bytes()
        data = json.loads(raw)
    except OSError as exc:
        raise PolicyError(f"the access policy could not be read ({type(exc).__name__})") from exc
    except ValueError as exc:
        raise PolicyError(f"the access policy is not valid JSON: {exc}") from exc
    return AccessPolicy(data, version=hashlib.sha256(raw).hexdigest()[:12])


_loaded: tuple[tuple[str, int, int], AccessPolicy] | None = None
_lock = threading.Lock()


def current_policy() -> AccessPolicy | None:
    """The policy in force, or None when access control is off. Read again when the file changes."""
    global _loaded
    path = config.ACCESS_POLICY_PATH
    if not path:
        return None
    try:
        stat = Path(path).stat()
    except OSError as exc:
        raise PolicyError(f"the access policy could not be read ({type(exc).__name__})") from exc
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _loaded is None or _loaded[0] != key:
            # a bad file raises here, now and on every later call, because the new key is only kept if it loads
            _loaded = (key, load_policy(path))
        return _loaded[1]


def cache_scope(principal: Principal | None) -> str:
    """Which cached answers a caller may be given. Empty when access control is off."""
    policy = current_policy()
    if policy is None:
        return ""
    if principal is None:
        raise AccessError("access control is on and the caller was not named")
    return policy.scope(principal)


# command line: check a policy against the documents in the index


def _indexed_documents() -> list[str]:
    from src.retriever import get_retriever

    return get_retriever().document_names()


def report(policy: AccessPolicy, documents: list[str]) -> list[str]:
    """What the policy does to these documents, in plain lines."""
    by_rule: dict[int, int] = {}
    unmatched = []
    for document in documents:
        rule = policy.rule_for(document)
        if rule is None:
            unmatched.append(document)
        else:
            by_rule[id(rule)] = by_rule.get(id(rule), 0) + 1
    lines = [f"policy {policy.version}: {len(policy.rules)} rules, {len(documents)} documents in the index"]
    for i, rule in enumerate(policy.rules, 1):
        count = by_rule.get(id(rule), 0)
        note = "" if count else "   <- decides no document, check the name or the order"
        readers = ", ".join(sorted(rule.groups)) or "nobody"
        lines.append(f"  {i}. {rule.shown} -> {readers}: {count} documents{note}")
    example = f", e.g. {unmatched[0]}" if unmatched else ""
    lines.append(f"  no rule: {len(unmatched)} documents, readable by nobody{example}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a document access policy")
    parser.add_argument("command", choices=["check", "explain"])
    parser.add_argument("--policy", default=config.ACCESS_POLICY_PATH)
    parser.add_argument("--groups", default="", help="for explain: a comma separated list of groups")
    args = parser.parse_args(argv)
    if not args.policy:
        print("no policy: set ACCESS_POLICY_PATH or pass --policy", file=sys.stderr)
        return 2
    try:
        policy = load_policy(args.policy)
    except PolicyError as exc:
        print(f"NOT OK: {exc}", file=sys.stderr)
        return 1
    documents = _indexed_documents()
    if args.command == "check":
        print("\n".join(report(policy, documents)))
        return 0
    groups = frozenset(g.strip() for g in args.groups.split(",") if g.strip())
    names = sorted(policy.readable(documents, Principal("explain", groups)))
    print(f"{len(names)} of {len(documents)} documents")
    for name in names:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
