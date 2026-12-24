// SUM render-receipt verifier (Phase E.1 v0.9.B).
//
// Implements the verifier algorithm from
// docs/RENDER_RECEIPT_FORMAT.md §2.1, plus the unknown-schema check
// (docs/RECEIPT_FAMILY_SPEC.md §2) and the forward-compat rules of
// §1.4 (RFC 7515 §4.1.11 crit-extension fail-closed, and no
// unregistered protected-header member). Uses the vendored ESM bundle at
// vendor/sum-verify-deps.js — no CDN, no network at page load.
//
// Same module is consumed by:
//   - test_render_receipt_verify.js  (Node smoke against the
//     fixture set under fixtures/render_receipts/).
//   - index.html                     (in-page Verify-last-render
//     button next to the rendered tome).
//   - any third-party verifier UI    (this file is the public
//     surface for the v0.9.B trust loop).

import { flattenedVerify, canonicalize } from "./vendor/sum-verify-deps.js";

export const SUPPORTED_SCHEMA = "sum.render_receipt.v1";

// Payload fields REQUIRED by sum.render_receipt.v1. `receipt.schema` sits OUTSIDE the
// JWS and is therefore attacker-editable: relabelling another receipt
// family to this schema makes the schema check above pass on a payload
// this verifier has never validated. A genuine signature over a DIFFERENT
// family's payload is still a genuine signature, so the crypto alone does
// not close this. Same bug class as JWT alg-confusion.
//
// Kept byte-for-byte in step with the Python REQUIRED_PAYLOAD_FIELDS in
// sum_engine_internal/render_receipt/verifier.py. Cross-runtime accept/reject parity is the
// contract the trust triangle asserts; a divergence here is a defect.
export const REQUIRED_PAYLOAD_FIELDS = Object.freeze([
  "render_id",
  "sliders_quantized",
  "triples_hash",
  "tome_hash",
  "model",
  "provider",
  "signed_at",
  "digital_source_type",
]);

function checkPayloadShape(payload) {
  const missing = REQUIRED_PAYLOAD_FIELDS.filter(
    (f) => !Object.prototype.hasOwnProperty.call(payload, f),
  );
  if (missing.length > 0) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      `payload declares schema ${SUPPORTED_SCHEMA} but is missing ` +
        `required field(s) ${JSON.stringify(missing)}: refusing to verify ` +
        `a payload of another receipt family ` +
        `(schema is not covered by the signature)`,
    );
  }
}


// crit extensions this verifier knows how to handle. RFC 7515
// §4.1.11: a verifier MUST reject closed on critical extensions it
// doesn't understand. b64=false is the unencoded-payload semantics
// from RFC 7797 — the only critical extension v1 receipts use.
export const KNOWN_CRIT_EXTENSIONS = new Set(["b64"]);

// The protected-header rule, the same in jose_envelope.py: size limits (the
// libraries' own limits differ, joserfc's by version and jose has none), no
// member but alg and the registered JWS header names, the type joserfc
// requires of each registered JWS header name (RFC 7515 section
// 4.1, plus b64 from RFC 7797; alg is checked against the algorithm registry
// instead), and a strict UTF-8 decoder that keeps a BOM (ignoreBOM) so
// JSON.parse refuses it, as Python's decode and json.loads do. The default
// decoder dropped a BOM and turned invalid bytes into U+FFFD.
export const MAX_PROTECTED_HEADER_B64_CHARS = 512;
export const MAX_PAYLOAD_JCS_BYTES = 128000;

// The largest magnitude a payload number may have: 2^53 - 1
// (Number.MAX_SAFE_INTEGER). Above it, for example, JSON.parse reads
// 9007199254740993 as 9007199254740992 and canonicalize writes the integer
// 10^21 as 1e+21, while Python writes an integer's exact digits; a signature
// over one runtime's bytes then fails in the other. Every number above
// the bound is a whole number, and after parsing 1e21 and
// 1000000000000000000000 are the same number, so the bound applies however a
// number is written. The Python verifier applies it at the same step, with
// the same class.
export const MAX_PAYLOAD_NUMBER_MAGNITUDE = Number.MAX_SAFE_INTEGER;

// The first finite number in `value` above the bound, or undefined. An object
// reached twice (shared, or a cycle in an object built in code) is walked once.
function numberBeyondMagnitude(value) {
  const stack = [value];
  const seen = new Set();
  while (stack.length > 0) {
    const v = stack.pop();
    if (typeof v === "number") {
      // NaN and the infinities fail canonicalization, as before.
      if (Number.isFinite(v) && Math.abs(v) > MAX_PAYLOAD_NUMBER_MAGNITUDE) return v;
    } else if (v !== null && typeof v === "object" && !seen.has(v)) {
      seen.add(v);
      for (const k of Object.keys(v)) stack.push(v[k]);
    }
  }
  return undefined;
}
const isString = (v) => typeof v === "string";
const isHttpUrl = (v) => isString(v) && (v.startsWith("http://") || v.startsWith("https://"));
const isStringArray = (v) => Array.isArray(v) && v.every(isString);
const REGISTERED_HEADER_TYPES = [
  ["jku", isHttpUrl, "an http or https URL string"],
  ["jwk", (v) => v !== null && typeof v === "object" && !Array.isArray(v), "an object"],
  ["kid", isString, "a string"],
  ["x5u", isHttpUrl, "an http or https URL string"],
  ["x5c", isStringArray, "an array of strings"],
  ["x5t", isString, "a string"],
  ["x5t#S256", isString, "a string"],
  ["typ", isString, "a string"],
  ["cty", isString, "a string"],
  ["crit", isStringArray, "an array of strings"],
  ["b64", (v) => typeof v === "boolean", "a boolean"],
];
// The only names a protected header may carry: alg plus the names above.
const HEADER_NAMES = new Set(["alg", ...REGISTERED_HEADER_TYPES.map(([name]) => name)]);
const STRICT_UTF8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

// Error classes (runtime-neutral; mirrored by the v0.9.C Python
// verifier). See fixtures/render_receipts/README.md.
export const ERROR_CLASSES = Object.freeze({
  MALFORMED_RECEIPT: "malformed_receipt",
  MALFORMED_JWS: "malformed_jws",
  MALFORMED_JWKS: "malformed_jwks",
  UNKNOWN_KID: "unknown_kid",
  KID_MISMATCH: "kid_mismatch",
  SCHEMA_UNKNOWN: "schema_unknown",
  CRIT_UNKNOWN_EXTENSION: "crit_unknown_extension",
  HEADER_INVARIANT_VIOLATED: "header_invariant_violated",
  SIGNATURE_INVALID: "signature_invalid",
  REVOKED_KID: "revoked_kid",
  UNSUPPORTED_ALG: "unsupported_alg",
  SIGNED_AT_OUT_OF_WINDOW: "signed_at_out_of_window",
});

// G3 crypto-agility: signature algorithms accepted under `current`
// in the in-tree algorithm registry (docs/ALGORITHM_REGISTRY.md).
// A `alg` claim outside this set is rejected with `unsupported_alg`,
// distinct from `header_invariant_violated`. Mirrors
// SUPPORTED_SIGNATURE_ALGORITHMS in the Python verifier.
export const SUPPORTED_SIGNATURE_ALGORITHMS = new Set(["EdDSA"]);

export class VerifyError extends Error {
  constructor(errorClass, message) {
    super(message);
    this.errorClass = errorClass;
    this.name = "VerifyError";
  }
}

function b64urlDecodeToBytes(s) {
  const pad = "=".repeat((4 - (s.length % 4)) % 4);
  const std = (s + pad).replace(/-/g, "+").replace(/_/g, "/");
  if (typeof atob === "function") {
    const bin = atob(std);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  // Node fallback (smoke test path)
  return Uint8Array.from(Buffer.from(s, "base64url"));
}

// A JWS signature segment and a JWK `x` must be the canonical unpadded
// base64url of their bytes: the right length, base64url characters only (no
// "=", as RFC 7515 section 2 requires), and the unused low bits of the last
// character zero. atob and WebCrypto ignore those bits and padding. The Python
// verifier applies the same rule (jose_envelope._is_canonical_b64url), so both
// runtimes give the same verdict on a padded or respelled signature or key.
const B64URL_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
function isCanonicalB64url(s, nBytes) {
  const len = Math.ceil((nBytes * 4) / 3);
  const spareBits = len * 6 - nBytes * 8;
  return typeof s === "string" && s.length === len && /^[A-Za-z0-9_-]+$/.test(s) &&
    B64URL_ALPHABET.indexOf(s[len - 1]) % (1 << spareBits) === 0;
}

// The protected header segment follows the same rule at any length: base64url
// characters only, no "=", a length that is not 1 mod 4, spare low bits zero.
function isCanonicalB64urlSegment(s) {
  if (typeof s !== "string" || !/^[A-Za-z0-9_-]+$/.test(s) || s.length % 4 === 1) return false;
  const spareBits = [0, 0, 4, 2][s.length % 4];
  return B64URL_ALPHABET.indexOf(s[s.length - 1]) % (1 << spareBits) === 0;
}

// Why this JWK may not verify an EdDSA signature, or null if it may. The same
// rule as _jwk_member_error in the Python verifier, applied before import so
// both runtimes reject the same keys with the same class: WebCrypto refused a
// private key, key_ops without "verify" and use other than "sig", while
// joserfc accepted a private key and refused some of the others (key_ops
// without "verify", use "enc", another alg) only at verify time.
// alg may be "EdDSA" or its RFC 9864 name "Ed25519", which WebCrypto writes
// when it exports an Ed25519 key; the protected header must still name EdDSA.
function jwkMemberError(jwk) {
  const has = (k) => Object.prototype.hasOwnProperty.call(jwk, k);
  if (has("d")) return "carries the private key member d; a verification key set holds public keys only";
  if (has("key_ops")) {
    const ops = jwk.key_ops;
    if (!Array.isArray(ops) || !ops.every((o) => typeof o === "string") ||
        new Set(ops).size !== ops.length || !ops.includes("verify")) {
      return 'key_ops must be an array of distinct strings that includes "verify"';
    }
  }
  if (has("use") && jwk.use !== "sig") return 'use must be "sig"';
  if (has("alg") && jwk.alg !== "EdDSA" && jwk.alg !== "Ed25519") return 'alg must be "EdDSA" or "Ed25519"';
  return null;
}

async function importEd25519Jwk(jwk) {
  // EdDSA / Ed25519 (OKP) JWK import via SubtleCrypto. Supported in
  // Node ≥20, Chrome 113+, Firefox 129+, Safari 17+. Older
  // browsers fail at this step with a precise error message. (Node
  // gained Ed25519 in 18.4, but the vendored canonicalize@5 calls
  // String.prototype.isWellFormed, which Node has only from 20.
  // Node 20 is verified; canonicalize 5 itself declares Node >= 22.)
  if (jwk.kty !== "OKP" || jwk.crv !== "Ed25519") {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWKS,
      `expected OKP/Ed25519 JWK, got kty=${jwk.kty} crv=${jwk.crv}`,
    );
  }
  if (!isCanonicalB64url(jwk.x, 32)) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWKS,
      "JWK x is not the canonical base64url of a 32-byte Ed25519 public key",
    );
  }
  const memberError = jwkMemberError(jwk);
  if (memberError !== null) {
    throw new VerifyError(ERROR_CLASSES.MALFORMED_JWKS, `JWK ${memberError}`);
  }
  // Import the public key from x alone, so no implementation can build it
  // from another member; the key that verifies is the x a pin names.
  return crypto.subtle.importKey(
    "jwk",
    { kty: "OKP", crv: "Ed25519", x: jwk.x },
    { name: "Ed25519" },
    false,
    ["verify"],
  );
}

const REVOKED_KIDS_SCHEMA = "sum.revoked_kids.v1";
// The receipt timestamp form (RENDER_RECEIPT_FORMAT.md §6.1), a strict profile
// of RFC 3339: uppercase T and Z, seconds required (00 to 59), an optional
// fraction of 1 to 9 digits truncated to milliseconds, Z or +-HH:MM.
// Shared line for line with _instant_ms in the Python verifier.
const INSTANT = /^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?(Z|([+-])([0-9]{2}):([0-9]{2}))$/;

function daysFromCivil(y, m, d) {
  y -= m <= 2 ? 1 : 0;
  const era = Math.floor((y >= 0 ? y : y - 399) / 400);
  const yoe = y - era * 400;
  const doy = Math.floor((153 * (m + (m > 2 ? -3 : 9)) + 2) / 5) + d - 1;
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy;
  return era * 146097 + doe - 719468;
}

// Epoch milliseconds for an instant in the receipt timestamp form, or null.
export function parseInstantMs(value) {
  if (typeof value !== "string") return null;
  const m = INSTANT.exec(value);
  if (!m) return null;
  const [y, mo, d, h, mi, s] = [1, 2, 3, 4, 5, 6].map((i) => Number(m[i]));
  const ms = Number((m[7] || "").padEnd(3, "0").slice(0, 3));
  const leap = y % 4 === 0 && (y % 100 !== 0 || y % 400 === 0);
  const daysInMonth = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (!(mo >= 1 && mo <= 12 && d >= 1 && d <= daysInMonth[mo - 1] && h <= 23 && mi <= 59 && s <= 59)) {
    return null;
  }
  let offset = 0;
  if (m[8] !== "Z") {
    const oh = Number(m[10]);
    const om = Number(m[11]);
    if (oh > 23 || om > 59) return null;
    offset = (oh * 60 + om) * (m[9] === "+" ? 1 : -1);
  }
  return (((daysFromCivil(y, mo, d) * 24 + h) * 60 + mi) * 60 + s) * 1000 + ms - offset * 60000;
}

// Accept the entry list or the served sum.revoked_kids.v1 document; fail
// closed on anything else, and on any entry that is not an object.
function revocationEntries(revokedKids) {
  let list = revokedKids;
  if (list && typeof list === "object" && !Array.isArray(list)) {
    // The served document, or the bare {"revoked": [...]} form that
    // RENDER_RECEIPT_FORMAT §6.1 describes; any other object fails closed.
    const schema = list.schema === undefined ? REVOKED_KIDS_SCHEMA : list.schema;
    if (schema === REVOKED_KIDS_SCHEMA && Array.isArray(list.revoked)) {
      list = list.revoked;
    } else {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        "revoked_kids must be a list of revocation entries or the " +
          "sum.revoked_kids.v1 document served at " +
          "/.well-known/revoked-kids.json; failing closed",
      );
    }
  }
  if (!Array.isArray(list)) {
    throw new VerifyError(
      ERROR_CLASSES.REVOKED_KID,
      `revoked_kids must be a list of revocation entries, got ${typeof list}; failing closed`,
    );
  }
  for (const entry of list) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        "revocation list contains a non-object entry; failing closed",
      );
    }
    if (typeof entry.kid !== "string" || entry.kid === "") {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        "revocation list entry has no non-empty string kid; failing closed",
      );
    }
  }
  return list;
}

/**
 * Check the receipt's kid against a revocation list and reject with
 * REVOKED_KID when signed_at is at or after effective_revocation_at. Every
 * entry for the kid is checked, so the earliest effective time decides and a
 * malformed duplicate fails closed whatever the list order.
 * Mirrors sum_engine_internal.render_receipt.verifier._check_revoked_kid:
 * the same accepted input shapes, the same instant grammar and the same
 * millisecond arithmetic (cases: Tests/fixtures/revocation_instants.json).
 *
 * @param {object} receipt
 * @param {Array<{kid: string, effective_revocation_at: string, reason?: string}>|{schema?: string, revoked: Array}} revokedKids
 *   the entry list, or the sum.revoked_kids.v1 document; anything else fails closed
 */
function checkRevokedKid(receipt, revokedKids) {
  const entries = revocationEntries(revokedKids);
  const kid = receipt && receipt.kid;
  if (typeof kid !== "string") return;
  const payload = receipt && receipt.payload;
  const signedAt = payload && typeof payload === "object" ? payload.signed_at : undefined;

  for (const entry of entries) {
    if (entry.kid !== kid) continue;
    const effectiveAt = entry.effective_revocation_at;
    const effective = parseInstantMs(effectiveAt);
    if (effective === null) {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        `kid ${JSON.stringify(kid)} appears on revocation list with malformed ` +
          `effective_revocation_at=${JSON.stringify(effectiveAt)}; failing closed`,
      );
    }
    const signed = parseInstantMs(signedAt);
    if (signed === null) {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        `kid ${JSON.stringify(kid)} on revocation list and receipt has no ` +
          `parseable signed_at; failing closed`,
      );
    }
    // Compare instants; a string compare put "...16.849Z" before "...16Z".
    if (signed >= effective) {
      throw new VerifyError(
        ERROR_CLASSES.REVOKED_KID,
        `kid ${JSON.stringify(kid)} revoked effective ${effectiveAt}; ` +
          `receipt signed at ${signedAt} (>= effective time)`,
      );
    }
    // signed_at < this entry's effective time. Keep checking: another entry
    // for the same kid may be earlier or malformed, and stopping here made
    // the verdict depend on the order of the list.
  }
}

/**
 * Verify a SUM render receipt against a JWKS.
 *
 * @param {object} receipt - { schema, kid, payload, jws }
 * @param {object} jwks    - { keys: [...] }
 * @param {Array=} revokedKids - Optional G3 revocation list. When
 *   provided, kids on the list with signed_at >= effective_revocation_at
 *   are rejected with REVOKED_KID. Pass undefined or null to skip
 *   revocation entirely (default; backwards-compat with v0.9.C).
 * @returns {Promise<{ verified: true, kid: string, protectedHeader: object, payload: object }>}
 * @throws  {VerifyError}  - on any failure, with .errorClass set to one of ERROR_CLASSES.
 */
/**
 * Verify a sum.render_receipt.v1 envelope.
 *
 * Optional replay-defense window: pass `{maxAgeSeconds, maxFutureSkewSeconds}`
 * in the fourth argument to reject receipts whose `payload.signed_at`
 * is outside the acceptance window. Default (omitted) does NOT
 * enforce. See docs/RENDER_RECEIPT_FORMAT.md §6.2.
 *
 * @param {object} receipt
 * @param {object} jwks
 * @param {Array|null} [revokedKids] G3 revocation list (optional).
 * @param {object} [opts]
 * @param {number} [opts.maxAgeSeconds] Max age in seconds (opt-in).
 * @param {number} [opts.maxFutureSkewSeconds=60] Clock-skew tolerance.
 */
export async function verifyReceipt(receipt, jwks, revokedKids, opts) {
  const { maxAgeSeconds = null, maxFutureSkewSeconds = 60 } = opts || {};
  // ---- G3 revocation gate (runs BEFORE crypto verify) ----
  // A kid that was both revoked AND tampered surfaces as
  // `revoked_kid` (more actionable for an operator — points at
  // "rotate + revoke" rather than "investigate the signature").
  if (revokedKids != null) {
    checkRevokedKid(receipt, revokedKids);
  }

  // ---- Step 0 (shape gate) ----
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      "receipt is not an object",
    );
  }

  // ---- Step 0.5 (forward-compat: schema) ----
  // Per RECEIPT_FAMILY_SPEC.md §2, a verifier fails closed on a
  // receipt with an unknown schema identifier. This is
  // future-proofing for v2.
  if (receipt.schema !== SUPPORTED_SCHEMA) {
    throw new VerifyError(
      ERROR_CLASSES.SCHEMA_UNKNOWN,
      `unsupported receipt schema: ${typeof receipt.schema === "string" ? receipt.schema : `(${typeof receipt.schema})`} ` +
        `(this verifier handles ${SUPPORTED_SCHEMA})`,
    );
  }

  const { kid, payload, jws } = receipt;
  if (typeof kid !== "string" || !kid) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      "receipt.kid missing or empty",
    );
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      "receipt.payload missing or non-object",
    );
  }
  if (typeof jws !== "string" || !jws) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      "receipt.jws missing or empty",
    );
  }

  // ---- Step 1: kid lookup in JWKS ----
  // Validate JWKS shape first: an array's `.keys` is Array.prototype.keys (a
  // function), so `(arrayJwks?.keys || []).find` throws TypeError — fail closed
  // with a clean class instead, matching the Python core.
  if (jwks === null || typeof jwks !== "object" || Array.isArray(jwks) || !Array.isArray(jwks.keys)) {
    throw new VerifyError(ERROR_CLASSES.MALFORMED_JWKS, "jwks must be an object with a 'keys' array");
  }
  const key = jwks.keys.find((k) => k && typeof k === "object" && k.kid === kid);
  if (!key) {
    throw new VerifyError(
      ERROR_CLASSES.UNKNOWN_KID,
      `no key in JWKS for kid=${kid}`,
    );
  }

  if (key.kty !== "OKP" || key.crv !== "Ed25519") {
    // Checked here, at step 1, as in Python, so a key of another type is
    // malformed_jwks whatever else is wrong with the receipt.
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWKS,
      // A member that is not a string is named by its type: an object
      // whose toString is not callable would throw while being printed.
      `expected OKP/Ed25519 JWK for kid=${kid}, got kty=${typeof key.kty === "string" ? key.kty : `(${typeof key.kty})`} crv=${typeof key.crv === "string" ? key.crv : `(${typeof key.crv})`}`,
    );
  }

  // ---- Step 2: JCS-canonicalize payload ----
  // A number above MAX_PAYLOAD_NUMBER_MAGNITUDE (see its definition).
  let big;
  try {
    big = numberBeyondMagnitude(payload);
  } catch (e) {
    throw new VerifyError(ERROR_CLASSES.MALFORMED_RECEIPT, "payload could not be read");
  }
  if (big !== undefined) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      `payload holds ${big}; the limit is 2^53 - 1 in magnitude (write a larger value as a string)`,
    );
  }
  // canonicalize throws a plain Error on a lone surrogate or a non-finite
  // number (JSON.parse reads 1e999 as Infinity). Python rejects both as
  // malformed_receipt, so name the class here too.
  let canonicalText;
  try {
    canonicalText = canonicalize(payload);
  } catch (e) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      `payload could not be JCS-canonicalized: ${e.message}`,
    );
  }
  if (canonicalText === undefined || canonicalText === null) {
    throw new VerifyError(ERROR_CLASSES.MALFORMED_RECEIPT, "payload could not be JCS-canonicalized");
  }
  const canonicalBytes = new TextEncoder().encode(canonicalText);
  if (canonicalBytes.length > MAX_PAYLOAD_JCS_BYTES) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_RECEIPT,
      `payload is ${canonicalBytes.length} bytes after JCS canonicalization; the limit is ${MAX_PAYLOAD_JCS_BYTES}`,
    );
  }

  // ---- Step 3: split detached JWS ----
  // At most 4 pieces, so a jws of many dots allocates no more than that.
  const parts = jws.split(".", 4);
  if (parts.length !== 3) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWS,
      `JWS must have exactly 3 segments, got ${parts.length > 3 ? "more than 3" : parts.length}`,
    );
  }
  const [proto, middle, signature] = parts;
  if (middle !== "") {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWS,
      "detached JWS middle segment must be empty (RFC 7515 §A.5)",
    );
  }

  // ---- Step 3.5 (forward-compat): inspect protected header BEFORE verify ----
  // The crit-extension rule per RFC 7515 §4.1.11: a verifier that
  // doesn't understand a critical extension MUST reject. We can
  // read the header bytes without verifying — they're encoded in
  // the protected segment, not derived from the signature. Doing
  // this BEFORE signature verification means a future crit
  // extension surfaces as crit_unknown_extension (the spec's
  // intended fail-closed class), not as signature_invalid.
  let header;
  if (!isCanonicalB64urlSegment(proto)) {
    throw new VerifyError(ERROR_CLASSES.MALFORMED_JWS, "protected header is not canonical unpadded base64url");
  }
  if (proto.length > MAX_PROTECTED_HEADER_B64_CHARS) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWS,
      `protected header is ${proto.length} base64url characters; the limit is ${MAX_PROTECTED_HEADER_B64_CHARS}`,
    );
  }
  try {
    const headerJson = STRICT_UTF8.decode(b64urlDecodeToBytes(proto));
    header = JSON.parse(headerJson);
  } catch (e) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWS,
      `protected header is not valid JSON: ${e.message}`,
    );
  }
  // Valid JSON is not enough: RFC 7515 §4 requires an object. `null` would
  // throw a raw TypeError on the property access below, and an array would
  // slip past a bare typeof check (typeof [] === "object") to fail later as
  // signature_invalid — both escaping the declared class. Matches the Python
  // guard in jose_envelope.py.
  if (!header || typeof header !== "object" || Array.isArray(header)) {
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWS,
      `protected header must be a JSON object, got ${
        header === null ? "null" : Array.isArray(header) ? "array" : typeof header
      }`,
    );
  }
  if (Array.isArray(header.crit)) {
    for (const ext of header.crit) {
      if (!KNOWN_CRIT_EXTENSIONS.has(ext)) {
        throw new VerifyError(
          ERROR_CLASSES.CRIT_UNKNOWN_EXTENSION,
          `protected header crit contains unsupported extension: ${typeof ext === "string" ? ext : `(${typeof ext})`}`,
        );
      }
    }
  }

  // ---- Step 3.6: G3 alg-registry check (crypto-agility) ----
  // Cross-check the protected header's `alg` against the in-tree
  // algorithm registry BEFORE signature verification. Mirrors the
  // Python verifier's pre-jose alg check; defends against the
  // JWT/JWS classic "alg downgrade" / "alg confusion" attack
  // pattern. See docs/ALGORITHM_REGISTRY.md.
  if (typeof header.alg !== "string" || !SUPPORTED_SIGNATURE_ALGORITHMS.has(header.alg)) {
    throw new VerifyError(
      ERROR_CLASSES.UNSUPPORTED_ALG,
      `protected header alg=${JSON.stringify(header.alg)} is not in the ` +
        `supported algorithm registry ` +
        `(${JSON.stringify([...SUPPORTED_SIGNATURE_ALGORITHMS])}); see ` +
        `docs/ALGORITHM_REGISTRY.md`,
    );
  }

  // ---- Step 3.7: registered header members and their types ----
  // A member outside the registered names is refused before the signature,
  // as in Python (joserfc refused it there as signature_invalid).
  for (const name of Object.keys(header)) {
    if (!HEADER_NAMES.has(name)) {
      throw new VerifyError(
        ERROR_CLASSES.MALFORMED_JWS,
        `protected header member ${JSON.stringify(name)} is not a registered JWS header name`,
      );
    }
  }
  for (const [name, hasType, wanted] of REGISTERED_HEADER_TYPES) {
    if (Object.prototype.hasOwnProperty.call(header, name) && !hasType(header[name])) {
      throw new VerifyError(ERROR_CLASSES.MALFORMED_JWS, `protected header ${name} must be ${wanted}`);
    }
  }

  // ---- Step 3.8: unencoded-payload invariants, before the signature ----
  // The same check as step 6, made before verifying, as in Python: jose builds
  // the signing input from b64, and this verifier always passes the raw bytes,
  // so another b64 value would otherwise surface as signature_invalid.
  if (header.b64 !== false) {
    throw new VerifyError(
      ERROR_CLASSES.HEADER_INVARIANT_VIOLATED,
      `expected b64=false (detached payload encoding), got b64=${JSON.stringify(header.b64)}`,
    );
  }
  if (!Array.isArray(header.crit) || !header.crit.includes("b64")) {
    throw new VerifyError(
      ERROR_CLASSES.HEADER_INVARIANT_VIOLATED,
      `expected crit array containing "b64", got ${JSON.stringify(header.crit)}`,
    );
  }

  // ---- Step 4: import the key ----
  let cryptoKey;
  try {
    cryptoKey = await importEd25519Jwk(key);
  } catch (e) {
    if (e instanceof VerifyError) throw e;
    throw new VerifyError(
      ERROR_CLASSES.MALFORMED_JWKS,
      `JWKS key for kid=${kid} could not be imported: ${e.message}`,
    );
  }

  // ---- Step 5: cryptographic verify ----
  const flattened = {
    protected: proto,
    payload: canonicalBytes,
    signature,
  };

  if (!isCanonicalB64url(signature, 64)) {
    throw new VerifyError(
      ERROR_CLASSES.SIGNATURE_INVALID,
      "signature is not the canonical base64url of a 64-byte Ed25519 signature",
    );
  }
  let result;
  try {
    result = await flattenedVerify(flattened, cryptoKey);
  } catch (e) {
    // jose throws with .code = "ERR_JWS_SIGNATURE_VERIFICATION_FAILED"
    // on signature failure. Other crypto errors (bad encoding,
    // unsupported alg, etc.) come through with different codes;
    // surface them as signature_invalid since the receipt cannot
    // be trusted regardless.
    throw new VerifyError(
      ERROR_CLASSES.SIGNATURE_INVALID,
      `signature verification failed: ${e.code || e.message}`,
    );
  }

  // ---- Step 6: assert protected header invariants ----
  const ph = result.protectedHeader;
  if (ph.alg !== "EdDSA") {
    throw new VerifyError(
      ERROR_CLASSES.HEADER_INVARIANT_VIOLATED,
      `expected alg=EdDSA, got ${ph.alg}`,
    );
  }
  if (ph.kid !== receipt.kid) {
    throw new VerifyError(
      ERROR_CLASSES.KID_MISMATCH,
      `protected header kid=${ph.kid} != receipt.kid=${receipt.kid}`,
    );
  }
  if (ph.b64 !== false) {
    throw new VerifyError(
      ERROR_CLASSES.HEADER_INVARIANT_VIOLATED,
      `expected b64=false (detached payload encoding), got b64=${ph.b64}`,
    );
  }
  if (!Array.isArray(ph.crit) || !ph.crit.includes("b64")) {
    throw new VerifyError(
      ERROR_CLASSES.HEADER_INVARIANT_VIOLATED,
      `expected crit array containing "b64", got ${JSON.stringify(ph.crit)}`,
    );
  }

  // ---- Step 7: optional replay-window check ----
  // Default (maxAgeSeconds=null) does NOT enforce. See
  // docs/RENDER_RECEIPT_FORMAT.md §6.2 for the receiver-policy
  // contract. Cryptographic integrity is already proven above; this
  // is a policy-layer rejection ("the receipt is genuine but I don't
  // accept it at this age").
  if (maxAgeSeconds !== null) {
    enforceSignedAtWindow(payload, maxAgeSeconds, maxFutureSkewSeconds);
  }

  // AFTER the signature is proven, mirroring the Python ordering: it keeps
  // the malformed_jws / signature_invalid precedence intact and does not
  // leak payload shape to a caller without a valid signature.
  checkPayloadShape(payload);

  return {
    verified: true,
    kid,
    protectedHeader: ph,
    payload,
  };
}

// The replay window reads signed_at with the revocation grammar above, the
// same one the Python verifier uses: Date.parse also accepted naive local
// times, date-only and RFC 2822 strings, so the runtimes disagreed.
function parseSignedAtRender(s) {
  const ms = parseInstantMs(s);
  if (ms === null) {
    throw new Error(`signed_at ${JSON.stringify(s)} is not in the receipt timestamp form (RENDER_RECEIPT_FORMAT.md §6.1)`);
  }
  return ms;
}

function enforceSignedAtWindow(payload, maxAgeSeconds, maxFutureSkewSeconds) {
  const signedAt = payload && payload.signed_at;
  if (typeof signedAt !== "string") {
    throw new VerifyError(
      ERROR_CLASSES.SIGNED_AT_OUT_OF_WINDOW,
      `max_age_seconds=${maxAgeSeconds} requested but payload.signed_at is missing or non-string (${JSON.stringify(signedAt)}); failing closed`,
    );
  }
  let signedAtMs;
  try {
    signedAtMs = parseSignedAtRender(signedAt);
  } catch (e) {
    throw new VerifyError(
      ERROR_CLASSES.SIGNED_AT_OUT_OF_WINDOW,
      `max_age_seconds=${maxAgeSeconds} requested but ${e.message}`,
    );
  }
  const nowMs = Date.now();
  const ageSeconds = (nowMs - signedAtMs) / 1000;
  if (ageSeconds > maxAgeSeconds) {
    throw new VerifyError(
      ERROR_CLASSES.SIGNED_AT_OUT_OF_WINDOW,
      `receipt signed_at=${signedAt} is ${ageSeconds.toFixed(0)}s old; max_age_seconds=${maxAgeSeconds}`,
    );
  }
  if (-ageSeconds > maxFutureSkewSeconds) {
    throw new VerifyError(
      ERROR_CLASSES.SIGNED_AT_OUT_OF_WINDOW,
      `receipt signed_at=${signedAt} is ${(-ageSeconds).toFixed(0)}s in the future; max_future_skew_seconds=${maxFutureSkewSeconds}`,
    );
  }
}
