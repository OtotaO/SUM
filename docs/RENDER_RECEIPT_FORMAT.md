# Render Receipt Format (v0.9.A wire spec)

**Status:** stable; produced by Phase E.1 v0.9.A `worker/src/receipt/sign.ts`.
**Schema identifier:** `sum.render_receipt.v1`
**Cryptography:** Ed25519 (RFC 8032) over JCS-canonical bytes (RFC 8785), wrapped as a detached JWS (RFC 7515 §A.5) with public keys distributed via JWKS (RFC 7517).

A render receipt is a signed event log: "this Worker rendered this tome from these triples at these slider positions at this time, using this model, on this provider." It is NOT a truth claim about the tome's content — that's the bench's NLI audit's job, not the receipt's. Read §5 (Trust Scope) before assuming what a verified receipt proves.

The bar for this document: a consumer should be able to implement a working receipt verifier from this spec without reading the Worker source. If you find yourself reaching for `worker/src/receipt/sign.ts`, that's a defect in this spec — please file an issue.

---

## 1. Wire format

A successful `/api/render` response carries a `render_receipt` field with this shape when the operator has configured signing and signing succeeds (otherwise the render comes back without it):

```json
{
  "render_receipt": {
    "schema": "sum.render_receipt.v1",
    "kid": "sum-render-2026-04-26-1",
    "payload": {
      "render_id": "<sha256-trunc-16-hex>",
      "sliders_quantized": {
        "audience": 0.5,
        "density": 1.0,
        "formality": 0.5,
        "length": 0.5,
        "perspective": 0.5
      },
      "triples_hash": "sha256-<hex>",
      "tome_hash": "sha256-<hex>",
      "model": "claude-haiku-4-5-20251001",
      "provider": "anthropic",
      "signed_at": "2026-04-26T14:23:01.000Z",
      "digital_source_type": "trainedAlgorithmicMedia"
    },
    "jws": "<protected-b64>..<signature-b64>"
  }
}
```

The four top-level keys are siblings, not nested:

| Field | Type | Purpose |
|---|---|---|
| `schema` | string | Schema identifier. v1 today; future versions add new identifiers, never mutate this value's meaning. |
| `kid` | string | Key ID matching one entry in the issuer's JWKS at `/.well-known/jwks.json`. Used by the verifier to pick the right public key. |
| `payload` | object | The signed-over object. Verifier JCS-canonicalises this exact object and verifies `jws` against the resulting bytes. |
| `jws` | string | Detached JWS: `<protected-header-base64url>..<signature-base64url>`. Middle segment is empty (the JCS-canonical payload bytes are the detached payload). |

### 1.1 Payload field semantics

| Field | Type | Source of truth |
|---|---|---|
| `render_id` | string | First 16 hex chars of SHA-256 over the UTF-8 bytes of the Worker's cache key followed by the tome. Since #500 (merged 2026-09-08), the cache key is `render-v2:<key>:<provider>`: `<key>` is the first 32 hex chars of SHA-256 over `JSON.stringify({sliders, triples})`, where `triples` are the request's triples before density is applied, sorted componentwise by code point, and `sliders` are the quantized sliders with their keys in alphabetical order; `<provider>` is `anthropic`, `openai` or `canonical`. Receipts the Worker signed before #500, such as `fixtures/render_receipts/source_render.json`, hash `<key>` alone or, from #202 (merged 2026-05-11) when the request named a provider, `<key>:<provider>`, with the triples in JavaScript's default sort order (each triple compared as its comma-joined string, by UTF-16 code unit). Python's `cache_key` has `<key>`'s shape, but Python's JSON writes some strings and numbers differently, so its bytes can differ. Verifiers require `render_id` and do not recompute it. Stable per (triples, sliders, provider, tome); not a freshness token. |
| `sliders_quantized` | object | The post-quantize slider values. Density passes through unchanged; LLM axes are snapped to bin centres `{0.1, 0.3, 0.5, 0.7, 0.9}`. See [`SLIDER_CONTRACT.md`](SLIDER_CONTRACT.md). |
| `triples_hash` | string | `sha256-<hex>` of JCS-canonicalised triples. Sort order: **componentwise tuple-lex** (matches Python's default `sorted()` on tuples) — NOT a string-join-sort. The componentwise rule keeps separator characters from leaking into the comparison space when triple components contain `|`. Cross-runtime byte-stable: Python `jcs` on `sorted(tuple(t) for t in triples)` and TypeScript `canonicalize` on the componentwise-sorted array produce the same bytes. |
| `tome_hash` | string | `sha256-<hex>` of the tome's UTF-8 bytes. Verifier rehashes the response's `tome` field and compares. |
| `model` | string | The model that ACTUALLY served the call, taken from the LLM API response's reported `model` field — NOT the configured-default. May be a more specific snapshot id than the requested tag (e.g., Anthropic resolves `claude-haiku-4-5-20251001` → a dated snapshot). When the API doesn't echo a model, the value is `<requested>_inferred` so the inference itself is visible. For canonical-path renders (no LLM), the value is the literal string `canonical-deterministic-v0`. |
| `provider` | string | One of the values enumerated in §1.2. |
| `signed_at` | string | ISO-8601 UTC timestamp at issuance time. See §1.3 for cache-HIT durability semantics. Verifiers read it in the receipt timestamp form of §6.1 (see §6.2). |
| `digital_source_type` | string | C2PA `digitalSourceType` per spec.c2pa.org v2.4 (values unchanged 2.2→2.4). See §7. |

### 1.2 Provider taxonomy

The `provider` field distinguishes how the tome was produced:

| Value | Meaning |
|---|---|
| `anthropic` | Direct call to `https://api.anthropic.com/v1/messages`. |
| `cf-ai-gateway-anthropic` | Call routed through Cloudflare AI Gateway (`CF_AI_GATEWAY_BASE` env was set at issuance). The Anthropic model still served; the gateway is a transparent proxy with caching and observability. |
| `openai` | Direct call to `https://api.openai.com/v1/chat/completions`. Selected by request body `{"provider":"openai"}` on `/api/render` (requires `OPENAI_API_KEY` configured on the Worker). |
| `cf-ai-gateway-openai` | Call routed through Cloudflare AI Gateway (`CF_AI_GATEWAY_BASE` env was set at issuance). The OpenAI model still served; the gateway is a transparent proxy with caching and observability. |
| `canonical-path` | No LLM call. The tome was produced by `deterministicTome(triples)` — pure algorithmic prose composition from the post-density triple set. Pairs with `digital_source_type: "algorithmicMedia"`. |

A consumer MUST treat unknown provider values as opaque metadata (signed, but interpretable only by issuer-aware tools). See §1.4 forward-compat policy.

### 1.3 Cache-HIT durability

Receipts are stamped at issuance time — i.e., during the original cache miss. Subsequent cache HITs on the same key serve the receipt verbatim, INCLUDING the original `signed_at`. This means:

- A response returned today may carry `signed_at` from hours or days ago. That is correct, not stale: the receipt asserts "I, the issuer, attested to this render at the timestamp shown."
- The receipt's `kid` MUST remain queryable in JWKS as long as cached responses can be returned with that kid. See §6 rotation cadence.
- A consumer requiring freshness (e.g., for time-bound trust) MUST compare `signed_at` against their own clock and reject receipts older than their freshness window. The receipt does not enforce a freshness policy.

### 1.4 Forward-compat policy

The v1 schema is stable. Future revisions:
- MAY add new fields to `payload`. Verifiers MUST treat unknown fields as opaque-but-signed metadata.
- MUST NOT remove or rename existing fields.
- MUST bump the `schema` identifier to `sum.render_receipt.v2` (etc.) for breaking changes.
- New protected-header fields that change verification semantics MUST land in the JWS `crit` array, forcing older verifiers to fail closed per RFC 7515 §4.1.11.
- A v1 verifier rejects any protected-header member outside `alg` and the registered JWS header names (§2), so a receipt carrying a new header member fails to verify everywhere until verifiers that know the member are deployed.

A v1-aware verifier will continue to verify v1 receipts forever.

---

## 2. Verifier algorithm

The verifier needs three inputs:
- The full `render_receipt` block from a `/api/render` response.
- The issuer's JWKS, fetched once from `/.well-known/jwks.json` and cached per the response's `Cache-Control: max-age` header (default 3600 seconds).
- A JOSE library that supports detached JWS verification with `b64: false` (RFC 7797).

### 2.1 Six-step procedure

```
1. Parse receipt.kid. Look up the matching key in jwks.keys by kid.
   If no match → REJECT (unknown key id).
   The key MUST be an Ed25519 public key (kty "OKP", crv "Ed25519");
   otherwise → REJECT (malformed JWKS), whatever is wrong in a later step.

2. Take receipt.payload (the object, not the string). JCS-canonicalise
   it (RFC 8785). Encode to UTF-8 bytes. This is the detached payload.
   If a number in the payload is above 2^53 − 1 in magnitude, or the bytes
   number over 128,000 → REJECT (malformed receipt). SUM's Python signer,
   `sign_jose_envelope`, refuses both.

3. Split receipt.jws on "." → [protected_b64, middle, signature_b64].
   The middle segment MUST be empty (detached payload encoding).
   If middle is non-empty → REJECT (malformed JWS).
   protected_b64 and signature_b64, and the key's x in jwks, MUST be
   canonical unpadded base64url (RFC 7515 §2): base64url characters
   only, no "=", and the unused low bits of the last character zero
   (signature: 86 characters; x: 43). Otherwise → REJECT. jose's
   flattenedVerify accepts a respelled or padded signature and WebCrypto
   a respelled or padded x, and a header the issuer signed in such a
   spelling verifies, so check before decoding; SUM's Python and JS
   verifiers both do.
   Before verifying the signature, decode the protected header and
   apply one rule, in this order, in Python and in the JS verifiers:
   protected_b64 at most 512 characters, its bytes UTF-8 without a BOM,
   and a JSON object (NaN and Infinity are not JSON) → else REJECT
   (malformed JWS); every name in crit one the verifier supports (only
   b64) → else REJECT (unknown crit extension); alg in the algorithm
   registry → else REJECT (unsupported alg); no member outside alg and
   the registered JWS header names listed next → else REJECT (malformed
   JWS); each registered JWS header name that is present has its type (jku and x5u an http or https URL
   string; jwk an object; kid, x5t, x5t#S256, typ and cty a string; x5c
   and crit an array of strings; b64 a boolean) → else REJECT
   (malformed JWS); b64 false and crit including "b64" → else REJECT
   (header invariant).
   The key's other members follow one rule in both runtimes: no private
   member d; key_ops, when present, an array of distinct strings that
   includes "verify"; use, when present, "sig"; alg, when present,
   "EdDSA" or "Ed25519" (its RFC 9864 name, which WebCrypto writes on
   export). Otherwise → REJECT (malformed JWKS). Build the public key
   from kty, crv and x alone, so no library can build it from another
   member.

4. Construct the flattened JWS object:
   { protected: protected_b64, payload: <JCS bytes from step 2>, signature: signature_b64 }

5. Verify with jose.flattenedVerify(flattened, key). Catch
   ERR_JWS_SIGNATURE_VERIFICATION_FAILED → REJECT.

6. Inspect the verified protected header. It MUST contain:
     alg: "EdDSA"
     kid: <matching receipt.kid>
     b64: false
     crit: ["b64"]
   Any deviation → REJECT (header tampering).
```

Note the choice of `flattenedVerify` (not `compactVerify`): for `b64: false` detached payloads, the flattened API accepts the protected/payload/signature as separate inputs without requiring the consumer to manually splice the unencoded payload into a compact serialisation. Cleaner contract.

### 2.2 Positive example (TypeScript / Node)

```typescript
import { flattenedVerify, createRemoteJWKSet } from "jose";
import canonicalize from "canonicalize";

const JWKS = createRemoteJWKSet(
  new URL("https://sum-demo.ototao.workers.dev/.well-known/jwks.json")
);

async function verifyReceipt(receipt: any): Promise<boolean> {
  const canonicalBytes = new TextEncoder().encode(canonicalize(receipt.payload)!);
  const [protected_b64, middle, signature_b64] = receipt.jws.split(".");
  if (middle !== "") throw new Error("not a detached JWS");
  // Steps 2 and 3: also apply the payload limit and the protected-header
  // rule (§2.1), and require canonical unpadded base64url for protected_b64,
  // signature_b64 and the key's x, and the key member rule (omitted here
  // for brevity).
  const result = await flattenedVerify(
    { protected: protected_b64, payload: canonicalBytes, signature: signature_b64 },
    JWKS
  );
  // result.protectedHeader.{alg, kid, b64, crit} are inspectable.
  return result.protectedHeader.alg === "EdDSA"
      && result.protectedHeader.kid === receipt.kid
      && result.protectedHeader.b64 === false
      && Array.isArray(result.protectedHeader.crit)
      && result.protectedHeader.crit.includes("b64");
}
```

### 2.3 Negative example — tampered receipt

A consumer that mutates ANY signed field MUST get a verification error. Concrete:

```typescript
// Take a valid receipt and tamper with the tome_hash.
const tampered = JSON.parse(JSON.stringify(originalReceipt));
tampered.payload.tome_hash = "sha256-deadbeef" + tampered.payload.tome_hash.slice(15);

try {
  await verifyReceipt(tampered);
  throw new Error("should not have verified");
} catch (e) {
  // Expected: ERR_JWS_SIGNATURE_VERIFICATION_FAILED
  console.log(e.code); // "ERR_JWS_SIGNATURE_VERIFICATION_FAILED"
}
```

Same expected error if `sliders_quantized.formality` is changed, if any character of `model` is altered, if `signed_at` is shifted, if `digital_source_type` is rewritten, etc. Every payload field is signed; tampering any one bit invalidates the signature.

---

## 3. Library recommendations

| Runtime | JOSE | JCS |
|---|---|---|
| TypeScript / JavaScript (Node ≥ 20 verified; canonicalize 5 declares ≥ 22; browsers, Cloudflare Workers, Deno, Bun) | [`jose@>=6`](https://github.com/panva/jose) (panva, MIT) | [`canonicalize@>=3`](https://www.npmjs.com/package/canonicalize) (Erdtman, Apache 2.0) |
| Python (3.10+) | [`joserfc`](https://pypi.org/project/joserfc/) or [`authlib`](https://pypi.org/project/Authlib/) (both active, both EdDSA + detached JWS) | [`jcs`](https://pypi.org/project/jcs/) (Erdtman, Apache 2.0) |
| Go | `github.com/go-jose/go-jose/v3` | `github.com/cyberphone/json-canonicalization/go/src/webpki.org/jsoncanonicalizer` |
| Rust | `josekit` or `jsonwebtoken` | `serde-jcs` |

The TypeScript pair is what the Worker uses to produce receipts; the Python pair is what `sum_engine_internal/` uses to verify them in the bench (v0.9.C). All four pairs are tested against the JCS interop suite and produce byte-identical canonical bytes for the receipt's payload shape — Probe 3 of the v0.9.A research pass confirmed 10/10 edge cases byte-identical between TS `canonicalize@3` and Python `jcs`.

Avoid: hand-rolled JSON canonicalisers (the integer-vs-float-zero edge case bites every implementation), and JOSE libraries that don't support `b64: false` per RFC 7797 (most modern libraries do; check before committing).

---

## 4. Cross-runtime canonicalisation rule

**The single most surprising rule:** JCS normalises integer-valued floats. `1.0` becomes `1`. `1.00` becomes `1`. `-0` becomes `0`. This follows RFC 8785's adoption of ECMAScript's `Number.prototype.toString` algorithm (RFC 8785 §3.2.2.3).

For the slider's `density: 1.0`, this means the canonical signed-payload bytes contain `"density":1`, not `"density":1.0`.

**The correctness implication:** consumers MUST run the receipt's `payload` through their language's JCS implementation before computing the signed-over bytes. A naive `JSON.stringify(receipt.payload)` will diverge on this exact rule and the signature will fail to verify.

Concrete:

```javascript
// WRONG — diverges from issuer canonicalisation
const bytes_wrong = new TextEncoder().encode(JSON.stringify(receipt.payload));

// RIGHT
import canonicalize from "canonicalize";
const bytes_right = new TextEncoder().encode(canonicalize(receipt.payload));

// Same input, different bytes:
//   JSON.stringify({a: 1.0}) === '{"a":1}'   on V8 (incidentally correct)
//   JSON.stringify({a: 1.5}) === '{"a":1.5}' (also correct)
//   JSON.stringify({b: 1, a: 2}) === '{"b":1,"a":2}'   (WRONG — keys not sorted)
//   canonicalize({b: 1, a: 2})    === '{"a":2,"b":1}'  (right)
```

Property-sorted, then each value canonicalised per the RFC. Strings are UTF-8 with the standard JSON escapes; arrays preserve order; objects sort keys lexicographically.

If your verifier's bytes don't match the issuer's bytes, your signature won't verify even with a correct key. The canonicalisation step is where ~all verifier bugs hide.

---

## 5. Trust scope

A verified receipt PROVES:

| Claim | Defence mechanism |
|---|---|
| The issuer (holder of the `kid`'s private key) attested to this render. | Ed25519 signature; verified with public JWK at the kid. |
| The tome bytes match `tome_hash` at issuance time. | `tome_hash` is signed; consumer rehashes response.tome and compares. |
| The slider position is `sliders_quantized`. | Signed field. |
| The triple set hash is `triples_hash`. | Signed field. Note: this is the post-density set, not the pre-density input. |
| The model that served was `model` on provider `provider`. | Signed; sourced from the API's reported `model`, not the configured-default — see §1.1. |
| The render was issued no later than `signed_at`. | Signed timestamp; only as trustworthy as the issuer's clock. |
| The tome is AI-generated (or canonical-path). | `digital_source_type` per C2PA — see §7. |

A verified receipt DOES NOT PROVE:

| Non-claim | Why not |
|---|---|
| The tome's content is factually accurate. | The receipt is a render attestation, not a truth oracle. Fact preservation across slider axes is verified by the bench's NLI audit (see [`SLIDER_CONTRACT.md`](SLIDER_CONTRACT.md)). |
| The render is fresh. | `signed_at` is at issuance, not retrieval. Cache-HIT responses serve old timestamps verbatim — see §1.3. Consumers requiring freshness must enforce it themselves. |
| The issuer is honest. | Receipt verifies the issuer signed it; if the issuer's environment was misconfigured (wrong model in `SUM_DEFAULT_MODEL_ANTHROPIC`), the receipt records the misconfiguration faithfully — including the misconfigured value. The receipt is honest about what the issuer asserted; it does not validate the issuer's beliefs. |
| The tome was generated FROM these triples. | Hashes are consistent at issuance time. The receipt asserts "I observed this tome and these triples together"; the relationship between them (LLM-rendered, canonical-path, etc.) is asserted by `provider` + `digital_source_type` but not cryptographically bound. |

### 5.1 Threat model

**Defends against:**
- *Tome substitution.* The signed `tome_hash` lets verifiers detect any byte change to the rendered prose.
- *Slider lying.* `sliders_quantized` is signed; consumer can reject if the slider claim doesn't match what they requested.
- *Model claim drift.* `model` + `provider` are sourced from the served call, not configuration.
- *Replay across renders.* `render_id` is content-addressed; replaying receipt A against tome B will fail at the rehash step.

**Does NOT defend against:**
- *Issuer key compromise.* If the private key leaks, an attacker can forge receipts. Mitigation: rotate (§6) and monitor for anomalous receipt issuance. Not eliminated.
- *Freshness replay.* An old, valid receipt remains a valid receipt — that's the durability semantics. Consumers requiring freshness must check `signed_at` against their own clock and reject older than their window. Receipt does not carry a freshness token.
- *Issuer collusion.* If the issuer signs intentionally false claims, the receipt is internally consistent but externally wrong. This is the trust-the-issuer assumption every signature scheme makes.

### 5.2 Privacy

Receipts carry hashes only — never raw triples or tome bytes. `tome_hash` is preimage-resistant (sha-256); the receipt cannot be used to recover the rendered content.

This means receipts are SAFE to:
- Log to plaintext audit trails.
- Share publicly (e.g., as a "this content was AI-generated, here's the proof" attestation).
- Archive long-term without exposing the underlying content.

The receipt is also a privacy-preserving alternative to logging full responses: a downstream system can keep the receipt forever and discard the response body, retaining the ability to verify (against a future re-fetch) without retaining the prose itself.

---

## 6. Key rotation

Rotation is the standard JWKS pattern:

1. Generate a new keypair with `node scripts/cert/gen_render_keypair.ts <new-kid>` (from the repo root; Node 22.18 or later in the 22 line, or 23.6 or later).
2. ADD the new public JWK to the existing JWKS — DO NOT replace. The JWKS now has two `keys[]` entries.
3. Upload the new private JWK as the secret: `wrangler secret put RENDER_RECEIPT_SIGNING_JWK < /tmp/render_receipt_private.jwk`
4. Update `RENDER_RECEIPT_SIGNING_KID` to the new kid.
5. Wipe the tempfile: `rm -P /tmp/render_receipt_private.jwk` (macOS / BSD) or `shred -u` (GNU/Linux).
6. Deploy. New renders sign with the new kid; old receipts continue to verify against the old kid in JWKS.
7. After the rotation grace window passes (see below), remove the old kid from JWKS and redeploy.

**Rotation cadence ≥ render cache TTL.** The render cache TTL is 24 hours by default (`bin_cache.ts::DEFAULT_TTL_SECONDS`). A kid rotated out of JWKS sooner than 24 hours could leave cached responses serving receipts whose key is no longer queryable, breaking verifiers.

For extended trust windows (e.g., long-term audit logs), the grace window is whatever your downstream consumers expect — there is no fixed number. The conservative rule: never remove a kid from JWKS while any consumer might still try to verify a receipt that references it.

### 6.1 Revocation surface (Phase E.1 G3)

Rotation alone is not revocation. A kid that was compromised mid-window kept signing receipts during the compromise; a verifier with a fresh JWKS still accepts those receipts because the compromised kid is still listed as current. Rotation gracefully transitions to a new kid; revocation tells future verifiers to **stop trusting** a kid effective at a specific timestamp, regardless of whether the kid still appears in JWKS.

The revocation surface lives at `/.well-known/revoked-kids.json`:

```json
{
  "schema": "sum.revoked_kids.v1",
  "issued_at": "2026-04-29T12:00:00.000Z",
  "revoked": [
    {
      "kid": "sum-render-2026-04-15-1",
      "effective_revocation_at": "2026-04-15T18:00:00.000Z",
      "reason": "compromise"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `kid` | The render-receipt kid being revoked. |
| `effective_revocation_at` | An instant in the receipt timestamp form: `YYYY-MM-DDTHH:MM:SS` with uppercase `T`, a real calendar date, seconds 00 to 59, an optional fraction of 1 to 9 digits (truncated to milliseconds), then `Z` or a `±HH:MM` offset, for example `2026-04-27T00:45:16Z`. This is a strict profile of RFC 3339, which also allows lowercase `t` and `z`, longer fractions and a leap second. Verifiers treat any other form as malformed and fail closed, so a receipt under that kid is rejected. Receipts with `signed_at` **at or after** this moment, for any entry under their kid, MUST be rejected. Receipts with `signed_at` **before** the effective time of every entry under their kid retain their original validity (they were signed legitimately, before the compromise window). |
| `reason` | One of `compromise`, `superseded`, `policy`. Audit-trail honesty; consumers can branch policy on the reason but the verifier reject decision is reason-agnostic. |

**Verifier behaviour.** A verifier given a revocation list:

1. Collects every entry in `revoked[]` whose `kid` is `receipt.kid`. A kid may appear more than once, and the order of the list does not matter.
2. For each of them, compares `receipt.payload.signed_at` against that entry's `effective_revocation_at`, both read with the instant grammar above. If either is not such an instant → reject with `revoked_kid` (fail closed).
3. If `signed_at >= effective_revocation_at` for any of them → reject with the `revoked_kid` error class (distinct from `signature_invalid` so the operator-side distinction between "tampered" and "issued under a now-revoked key" is visible at the consumer). The earliest effective time therefore decides.
4. Otherwise (signed_at earlier than every listed effective time), continue verification normally.

**Verifier fetch cadence.** Same as JWKS: `Cache-Control: public, max-age=3600` (default 1 h). Verifiers SHOULD treat the revocation list as fail-open on fetch failure (network error, 5xx response) — a network glitch shouldn't reject otherwise-valid receipts. But for trust-critical contexts, callers can opt into fail-closed by passing an empty `{"revoked": []}` only when fetch succeeds.

**Scope:** revocation invalidates **future** trust. A receipt that VERIFIED before its kid was revoked can be archived as "verified-as-of timestamp X"; revocation does not retroactively unverify the past. The before-vs-after-effective-time check is the load-bearing distinction — it preserves the audit trail for legitimate historical renders while still rejecting any new use of the compromised kid.

**Why distinct from JWKS removal:** JWKS removal silently breaks every consumer cached response with the removed kid (verifier sees `unknown_kid`). Revocation surfaces the operator's INTENT — "this kid was compromised" — separately from JWKS hygiene. An operator can leave the kid in JWKS for the rotation grace window AND publish it on the revocation list with `effective_revocation_at` = compromise-detection time; receipts within the legitimate window (signed_at before compromise) keep verifying, receipts after reject with `revoked_kid` instead of being silently accepted.

### 6.2 Replay defense (`signed_at` window)

The signature alone proves *who signed* and *what* was signed; it does not prove *when* the consumer should accept the receipt. A valid receipt captured at time T₁ can be re-presented at T₂ — a replay attempt, or simply a cache HIT served past its freshness budget — unless the receiver enforces a window.

The verifier exposes an opt-in window via `max_age_seconds` (Python) / `maxAgeSeconds` (JS / browser). Default behaviour does NOT enforce — long-lived archival receipts remain valid.

```python
from sum_engine_internal.render_receipt import verify_receipt

# Default: no window check (preserves historical fixtures + archival)
result = verify_receipt(receipt, jwks)

# Replay-defense: reject receipts older than 5 minutes
result = verify_receipt(receipt, jwks, max_age_seconds=300)

# With explicit skew tolerance (default 60s)
result = verify_receipt(
    receipt, jwks,
    max_age_seconds=300,
    max_future_skew_seconds=120,
)
```

```javascript
import { verifyReceipt } from "./receipt_verifier.js";

// Default: no window check
const r = await verifyReceipt(receipt, jwks);

// Replay-defense (revokedKids slot stays null)
const r = await verifyReceipt(receipt, jwks, null, {
  maxAgeSeconds: 300,
  maxFutureSkewSeconds: 60,
});
```

When `max_age_seconds` is set, the verifier rejects with `signed_at_out_of_window` if:
- `now − payload.signed_at > max_age_seconds` (stale), OR
- `payload.signed_at − now > max_future_skew_seconds` (future-dated beyond skew)

`signed_at` is read with the instant grammar of `effective_revocation_at` (§6.1), with integer-millisecond arithmetic, in Python and in the JS verifiers. Any other form, including a timezone-less time, is rejected with `signed_at_out_of_window`, so the reading of `signed_at` does not depend on the Python version or the machine's time zone.

The error class is distinct from `signature_invalid` because the receipt is *cryptographically valid* — the caller has rejected it by policy. Operationally this matters for incident response: `signature_invalid` → tampering; `signed_at_out_of_window` → replay attempt, stale cache, or a `signed_at` not in the receipt timestamp form.

**Receiver-policy guidance** matches the transform-receipt contract; see [`TRANSFORM_RECEIPT_FORMAT.md`](TRANSFORM_RECEIPT_FORMAT.md) §6.2 for the per-use-case window table.

**Default is opt-out.** `max_age_seconds=None` (the default) preserves historical-fixture validity and long-lived archival use cases. Opt in per-use-case rather than enforcing globally.

---

## 7. C2PA `digital_source_type` alignment

The `digital_source_type` field uses the C2PA `digitalSourceType` taxonomy. SUM tracks the [C2PA Specification v2.4](https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html) (current as of 2026-04). The two values SUM emits — `trainedAlgorithmicMedia` and `algorithmicMedia` — are **unchanged across C2PA 2.2 → 2.4**; the values below remain authoritative.

| Value | Meaning | When emitted |
|---|---|---|
| `trainedAlgorithmicMedia` | Generated by a trained AI model. | LLM-path renders (any non-default LLM axis). |
| `algorithmicMedia` | Generated by a deterministic algorithm — not a trained model. | Canonical-path renders (all LLM axes at neutral, only density non-default). |

Both labels are honest about what produced the bytes. A consumer reading a receipt cannot mistake an AI-generated tome for a deterministic one or vice versa. C2PA-aware tooling can correctly attribute AI-generated content without SUM-specific knowledge.

**Deliberate text-on-image-taxonomy mapping.** As of C2PA 2.4 (Apr 2026), the spec remains image/video-first; no formal text-content profile has landed in 2.x. SUM applies the existing AI-vs-deterministic taxonomy to LLM-rendered prose because the *attribution semantics* are identical (was-this-produced-by-a-trained-model) — only the payload mode differs. If C2PA later ships a text-content profile that supersedes this mapping, SUM will mint a new field rather than overload the existing one (forward-compat per `docs/COMPATIBILITY_POLICY.md`).

---

## Appendix A: Worked end-to-end example

This is a complete trace from JWKS publication through receipt verification. Cryptographic byte values (`x`, signature) and the `render_id` are illustrative (the `render_id` does not follow from section 1.1's recipe for these inputs): your run will produce different bytes, but the structural shapes will match exactly.

### A.1 Issuer's JWKS at `/.well-known/jwks.json`

```json
{
  "keys": [
    {
      "kty": "OKP",
      "crv": "Ed25519",
      "alg": "EdDSA",
      "use": "sig",
      "kid": "sum-render-2026-04-26-1",
      "x": "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo"
    }
  ]
}
```

Headers:
```
HTTP/2 200
content-type: application/jwk-set+json
cache-control: public, max-age=3600
```

### A.2 Render request

```http
POST /api/render HTTP/1.1
Host: sum-demo.ototao.workers.dev
Content-Type: application/json

{
  "triples": [
    ["alice", "graduated", "2012"],
    ["alice", "born", "1990"]
  ],
  "slider_position": {
    "density": 1.0,
    "length": 0.5,
    "formality": 0.7,
    "audience": 0.5,
    "perspective": 0.5
  }
}
```

### A.3 Render response (truncated for clarity)

```json
{
  "tome": "Alice was born in 1990. She graduated in 2012.",
  "triples_used": [["alice", "born", "1990"], ["alice", "graduated", "2012"]],
  "drift": [],
  "cache_status": "miss",
  "llm_calls_made": 1,
  "wall_clock_ms": 1453,
  "quantized_sliders": {
    "density": 1.0,
    "length": 0.5,
    "formality": 0.7,
    "audience": 0.5,
    "perspective": 0.5
  },
  "render_id": "e34df444f6ea1c92",
  "render_receipt": {
    "schema": "sum.render_receipt.v1",
    "kid": "sum-render-2026-04-26-1",
    "payload": {
      "render_id": "e34df444f6ea1c92",
      "sliders_quantized": {
        "audience": 0.5,
        "density": 1.0,
        "formality": 0.7,
        "length": 0.5,
        "perspective": 0.5
      },
      "triples_hash": "sha256-7d3decf66362edbafbb397c1aa5af525e76df3bd666128fcc53aa3baf42e4618",
      "tome_hash": "sha256-7979a8d1f307bd269a7ea7fb2ecfc121ef80a08fc5b7dfbdb07841d3aabb6b63",
      "model": "claude-haiku-4-5-20251001",
      "provider": "anthropic",
      "signed_at": "2026-04-26T14:23:01.000Z",
      "digital_source_type": "trainedAlgorithmicMedia"
    },
    "jws": "eyJhbGciOiJFZERTQSIsImtpZCI6InN1bS1yZW5kZXItMjAyNi0wNC0yNi0xIiwiYjY0IjpmYWxzZSwiY3JpdCI6WyJiNjQiXX0..AbCdEf1234...XYZ"
  }
}
```

### A.4 JCS-canonical bytes of the payload

The `payload` object from §A.3, run through `canonicalize()`, produces exactly these UTF-8 bytes (no whitespace, keys lex-sorted at every level):

```
{"digital_source_type":"trainedAlgorithmicMedia","model":"claude-haiku-4-5-20251001","provider":"anthropic","render_id":"e34df444f6ea1c92","signed_at":"2026-04-26T14:23:01.000Z","sliders_quantized":{"audience":0.5,"density":1,"formality":0.7,"length":0.5,"perspective":0.5},"tome_hash":"sha256-7979a8d1f307bd269a7ea7fb2ecfc121ef80a08fc5b7dfbdb07841d3aabb6b63","triples_hash":"sha256-7d3decf66362edbafbb397c1aa5af525e76df3bd666128fcc53aa3baf42e4618"}
```

Note `density:1` (not `1.0`) — the JCS integer-float normalisation rule from §4 applied to a real payload. The hashes are computable from §A.3's literals: `tome_hash = sha256(utf8("Alice was born in 1990. She graduated in 2012."))`, and `triples_hash = sha256(canonicalize(componentwise-tuple-lex-sorted §A.3 triples))`. Reproduce both in any JOSE-aware runtime; if your bytes differ, the canonicalisation step is the most likely culprit.

### A.5 Verification command

```typescript
// verify-receipt.ts — minimal verifier.
import { flattenedVerify, createRemoteJWKSet } from "jose";
import canonicalize from "canonicalize";

const ISSUER = "https://sum-demo.ototao.workers.dev";
const JWKS = createRemoteJWKSet(new URL(`${ISSUER}/.well-known/jwks.json`));

async function main() {
  const response = await fetch(`${ISSUER}/api/render`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      triples: [["alice", "graduated", "2012"], ["alice", "born", "1990"]],
      slider_position: { density: 1.0, length: 0.5, formality: 0.7, audience: 0.5, perspective: 0.5 },
    }),
  });
  const body = await response.json();
  const r = body.render_receipt;

  const canonical = new TextEncoder().encode(canonicalize(r.payload)!);
  const [proto, middle, sig] = r.jws.split(".");
  if (middle !== "") throw new Error("not a detached JWS");
  // Steps 2 and 3: also apply the payload limit and the protected-header
  // rule (§2.1), and require canonical unpadded base64url for proto, sig
  // and the key's x, and the key member rule (omitted here for brevity).

  const result = await flattenedVerify(
    { protected: proto, payload: canonical, signature: sig },
    JWKS,
  );
  console.log("VERIFIED:", {
    kid: result.protectedHeader.kid,
    alg: result.protectedHeader.alg,
    b64: result.protectedHeader.b64,
    crit: result.protectedHeader.crit,
    payload: r.payload,
  });
}
main().catch((e) => { console.error("REJECTED:", e.code ?? e.message); process.exit(1); });
```

Expected stdout on success:
```
VERIFIED: {
  kid: 'sum-render-2026-04-26-1',
  alg: 'EdDSA',
  b64: false,
  crit: [ 'b64' ],
  payload: { ... }
}
```

### A.6 Tampered receipt — expected failure

```typescript
// Take r, mutate any signed field, re-verify.
r.payload.sliders_quantized.formality = 0.6;  // was 0.7

// Repeat steps A.5. Expected stderr:
//   REJECTED: ERR_JWS_SIGNATURE_VERIFICATION_FAILED
```

Same expected outcome from mutating any other signed field: `tome_hash`, `triples_hash`, `model`, `provider`, `signed_at`, `digital_source_type`, or any nested slider value. Every payload field is signed; tampering any one bit invalidates the signature.

If your verifier accepts a receipt with a mutated signed field, it has a defect — the canonicalisation step is the most common culprit. Re-read §4.

---

## Document history

| Version | Date | Notes |
|---|---|---|
| v0.9.A | 2026-04-26 | Initial spec landing alongside the v0.9.A Worker implementation. |
| #202 | 2026-05-11 | A request that names a provider adds `:<provider>` to the Worker's cache key, and with it to `render_id`. Recorded in section 1.1 by #637. |
| #500 | 2026-09-08 | The Worker's cache key, and with it `render_id`, gained the `render-v2:` prefix and a provider token on every render, and its triples are sorted componentwise by code point. Recorded in section 1.1 by #637. |
| #637 | 2026-12-07 | Section 1.1 gives `render_id` as the Worker computes it, before and after #500. No signed bytes change. |
