# Who may read which document

By default every caller can search every document, which is right for a public demo and wrong for a company. This is how
to give documents readers, how it is enforced, and what it does not do.

## Turning it on

Write a policy file and point `ACCESS_POLICY_PATH` at it:

```json
{
  "version": 1,
  "rules": [
    {"documents": ["Payroll*.pdf"], "groups": ["finance"]},
    {"documents": ["Welcome.pdf"],  "groups": ["*"]},
    {"documents": ["*"],            "groups": ["support", "finance"]}
  ],
  "callers": {"partner-a": ["support"]}
}
```

- The first rule that matches a document decides. A document no rule matches can be read by nobody.
- `"*"` as a group means anyone who can reach the service. In a document name, `*` matches any text.
- Names match in any case, so `payroll.pdf` does not slip past `Payroll*`.
- `callers` gives groups to API keys, by label.

Check it before using it. The first command points out rules that decide nothing and documents nobody can read:

```bash
python -m src.access check --policy access_policy.json
python -m src.access explain --policy access_policy.json --groups support
```

## Who is asking

| Caller | Where the groups come from |
|---|---|
| An application, with an API key | `callers` in the policy, by the key's label |
| A person, with a sign-in token | The `groups` claim of a signed JWT from the identity provider |
| The Streamlit page | `APP_ACCESS_GROUPS`. Everyone on the page shares one identity |
| The MCP server | `MCP_ACCESS_GROUPS`, set by whoever starts it |

For sign-in tokens set `JWT_ISSUER`, `JWT_AUDIENCE` and `JWT_JWKS_URL` (and `JWT_GROUPS_CLAIM` if the groups are
somewhere else). The service checks the signature against the provider's public keys, the issuer, the audience and the
expiry, and only accepts RS256 and ES256. Setting some of the three and not the others stops it from starting.

Groups come only from the policy file and the signed token. Nothing in the question, the body, a header or a tool call
can add one.

## How it is enforced

**In the retriever, before ranking.** Every path to a document goes through `HybridRetriever.retrieve`: the answer, the
stream, the tool loop, the router, the MCP server, and the passages returned when the model is down. Documents the
caller may not read are taken out before anything is ranked, in both the vector and the keyword search. Filtering after
ranking would be simpler, but then hidden documents use up places and the caller gets fewer results than there are,
sometimes none.

**A search that does not say who is asking is an error.** With a policy set, `retrieve` raises `AccessError` if no
caller is named. A new code path that forgets breaks loudly and does not show anyone else's documents.

**The model never sees a hidden document**, so no prompt can talk it into revealing one. Access is not something the
model is asked to respect.

**Cached answers are kept apart.** The optional answer cache is keyed on the policy version and the caller's groups, so
an answer written for finance is never given to support.

**Changes take effect on the next question.** The file is checked on every search. If a new version is not valid, the
service answers 503 until it is fixed. It does not keep using the old rules, because the change may have been taking
somebody's access away.

**The caller is not told.** A question that only hidden documents answer gets the same reply as one no document answers.
How many chunks were hidden goes to the log and the trace, with the caller's id. For a person that id is a hash, not
their name or email.

## How it was tested

`tests/test_access.py` and `tests/test_api_access.py` use a real index in which every document holds its own secret word,
and a stand-in model that repeats everything it is shown, so any leak becomes visible text. They cover each answer path,
forged and expired tokens, a public key used as an HMAC secret, made-up key ids, groups sent in the body and in headers,
prompt text asking for more access, cache reuse between groups, removal of access while running, and a broken policy.

To check that the tests can fail, the enforcement was broken on purpose, one part at a time, and they had to notice. All
seven were caught:

- no filter on the vector search
- no filter on the keyword search
- a search with no caller treated as allowed
- cached answers shared between groups
- the passages shown when the model is down fetched with someone else's groups
- the old rules kept when the new file is broken
- a sign-in token made for a different application accepted

At 10,000 documents, 710 questions were asked by three callers: one who may read only the Ricoh documents, one who may
read only the IBM notes, and one who may read nothing. The 2,130 searches returned 6,697 documents and none of them was
one the caller may not read. The Ricoh reader found the right document as often as someone with full access
([SCALE.md](SCALE.md)).

## On the live demo

https://citera-theta.vercel.app runs with [ops/demo_access_policy.json](../ops/demo_access_policy.json). The visitor
picks one of three teams and the server-side route sends that team's API key, which the browser never sees. Because
anyone can pick any team, the demo shows how the rules work and does not protect anything. Sign-in tokens are not
turned on there. They were tested with generated keys, and not with a real identity provider.

## What it does not do

- It works on whole documents. A page or a paragraph cannot have its own readers.
- Rules match file names. It does not read permissions from SharePoint, Google Drive or another source. A sync that
  writes the policy file is the place to add that.
- A person keeps the groups in their token until it expires, so keep tokens short. Taking a group out of a rule is
  immediate.
- Keyword scores use word counts from the whole index, hidden documents included. This can change the order of two
  readable passages. It cannot show a hidden one.
- Exact copies of a file are indexed once, under the first name. If the copies have different readers, the rule for that
  first name is the one that counts.
- `TOOL_LOOP_VIA_MCP` is refused when a policy is set, because one MCP session serves the whole process and has one
  identity.
- The Azure AI Search backend, which the service does not use, does not apply the policy.
