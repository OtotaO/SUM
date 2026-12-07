"""Meaning-layer MCP tools — the receipt family for agent swarms.

Registered on the same hardened server as the legacy bundle surface
(``server.py``). These tools expose SUM's flagship layer over stdio:

  verify_receipt        the four sum_verify schemas (meaning-risk, render,
                        transform, chain), dispatched exactly like
                        ``python -m sum_verify`` (Stage A + optional side-band
                        replay); returns the same honest verdict shape the CLI
                        prints, proxy caveat included. The research-tier
                        perspective schema is not in this offline path.
  meaning_diff          per-document kept / dropped / added readout under a
                        named entailment judge (``sum meaning-diff``).
  depth_frontier        the whole faithful-to-compressed ladder with
                        per-rung diffs (``sum depth-diff``).
  mint_meaning_receipt  guided issuance, BYO private key ONLY.
  mint_chain_receipt    compose hop receipts into a certified chain,
                        BYO private key ONLY.

Concurrency contract (the swarm requirement, stated honestly):

  * Verification is pure crypto + integer math over per-call inputs — no
    shared mutable state, safe under arbitrary parallelism. ``verify_receipt``
    runs in the default executor so concurrent calls genuinely overlap.
  * The model judge (NLI / embedding) is NOT assumed re-entrant: torch
    inference shares model state, so every judge call serialises behind one
    in-process lock. For true parallel judging run N server processes.
  * Every result carries a ``concurrency`` hint field saying which of the
    two regimes the tool ran under, so an orchestrating agent can plan.

Key policy (non-negotiable): the mint tools accept a caller-supplied
private JWK and NEVER generate, store, or log key material. A request
without a usable private key is refused with ``error_class="schema"`` —
key custody stays with the caller. The audit line logs shapes and timing
only (``errors.py``), never values, so the key never reaches stderr either.

Optional-extra boundaries (each tool tags the gap instead of crashing):
``verify_receipt`` needs ``[verify]`` (joserfc + cryptography);
``meaning_diff`` / ``depth_frontier`` / the mint tools need ``[research]``;
the NLI judge needs ``[judge]``. Missing extras return
``error_class="extractor_unavailable"`` with the pip install hint —
that class means "the capability's backing dependency is not installed."
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from sum_engine_internal.mcp_server.args import OptionalText

from sum_engine_internal.mcp_server.errors import (
    ErrorClass,
    error_result,
    success_result,
)

# Reuse the server's text cap so prose limits stay in one story.
MAX_TEXT_CHARS: int = 200_000
MAX_LOSSES: int = 100_000       # far above any real corpus, below DoS
MAX_HOPS: int = 64              # chains are short; 64 is generous
MAX_VERSIONS: int = 16          # frontier rungs per call
# `pairs` is the JUDGED twin of `losses` — one pair yields exactly one loss —
# but every entry costs a model-judge call over prose instead of arriving as a
# pre-computed number, so it cannot share MAX_LOSSES. 1 000 is >15x the
# largest corpus this project has ever certified (n=64 in BOTH committed
# binding-gate goldens, n=16 in the demo golden) and sits in the existing tier
# structure: 16 judged prose rungs < 64 hops < 1 000 judged pairs << 100 000
# cheap numbers. A caller with a genuinely larger corpus scores it offline and
# mints through the BYO-`losses` path, which stays capped at MAX_LOSSES.
MAX_PAIRS: int = 1_000
# The count cap alone still admits 1 000 x 2 x MAX_TEXT_CHARS = 400 MB of
# prose, so the aggregate is capped too, at the same value as server.py's
# MAX_TOME_CHARS — the largest single-call text volume this server already
# accepts. (Duplicated rather than imported: server.py imports this module.)
# ~13.7x the 728 462 chars of the BillSum binding-gate corpus.
MAX_PAIRS_TOTAL_CHARS: int = 10_000_000
# Derived, not invented: a chain carries at most MAX_HOPS hops, each possibly
# signed by a distinct key, plus the chain key itself. Above that a caller-
# supplied JWKS is not a key directory, it is a work amplifier (the hop-JWKS
# merge below is a linear scan per key).
MAX_JWKS_KEYS: int = MAX_HOPS + 1

# One lock for every model-judge invocation (torch inference is not
# assumed re-entrant-safe). Verification never takes this lock.
_JUDGE_LOCK = asyncio.Lock()

_VERIFY_HINT = (
    "verification is pure crypto + integer math over per-call inputs; "
    "safe under arbitrary parallelism"
)
_JUDGE_HINT = (
    "model-judge calls serialise behind one in-process lock; for true "
    "parallel judging run N server processes"
)

_DIFF_SCOPE = (
    "per-document MEASUREMENT under the named judge; not a certified bound. "
    "Proxy is blind to arrangement, sound, connotation, implicature. For a "
    "(1-delta) distribution-free bound use a sum.meaning_risk_receipt.v1 "
    "over a named corpus."
)

_EMBEDDING_CAVEAT = (
    "the embedding judge is brittle at the claim level and corpus-dependent "
    "(near zero correlation on abstractive FRANK-XSum; F18 paraphrase "
    "misranking); for a load-bearing readout use scorer='nli'"
)


def _need_verify_extra() -> "tuple[ErrorClass, str] | None":
    try:
        import joserfc  # noqa: F401
        return None
    except ImportError:
        return (
            ErrorClass.EXTRACTOR_UNAVAILABLE,
            "receipt verification needs the [verify] extra: "
            "pip install 'sum-engine[verify]'",
        )


def _need_research_extra() -> "tuple[ErrorClass, str] | None":
    try:
        import sum_engine_internal.research.meaning  # noqa: F401
        return None
    except ImportError:
        return (
            ErrorClass.EXTRACTOR_UNAVAILABLE,
            "this tool needs the [research] extra: "
            "pip install 'sum-engine[research,receipt-verify]'",
        )


def _load_scorer(scorer: str) -> "tuple[Any, tuple[ErrorClass, str] | None]":
    """Load an ENTAILMENT judge. lexical is rejected up front: it has no
    per-claim entailment, so a kept/dropped/added readout under it would be
    fabricated structure (the same rule the CLI enforces)."""
    if not isinstance(scorer, str) or scorer not in {"nli", "embedding"}:
        return None, (
            ErrorClass.SCHEMA,
            "scorer must be 'nli' or 'embedding' (lexical has no per-claim "
            "entailment; the CLI rejects it for diffs too). nli needs the "
            "[judge] extra and is the load-bearing choice.",
        )
    try:
        from sum_cli.main import _load_meaning_scorer
        loaded, err = _load_meaning_scorer(scorer)
        if err:
            return None, (ErrorClass.EXTRACTOR_UNAVAILABLE, err)
        return loaded, None
    except ImportError as exc:
        return None, (
            ErrorClass.EXTRACTOR_UNAVAILABLE,
            f"scorer {scorer!r} unavailable: {type(exc).__name__} — nli "
            "needs pip install 'sum-engine[research,judge]'",
        )


def _judge_cache_miss(exc: BaseException, scorer: str) -> "tuple[ErrorClass, str] | None":
    """extractor_unavailable when exc is the offline judge cache miss, else None.

    The judge models load on first score. The server runs offline unless
    SUM_MCP_ALLOW_NETWORK=1 (it sets HF_HUB_OFFLINE), so with the pinned model
    absent from the local Hugging Face cache, transformers raises OSError,
    which callers saw as an internal error with no message. Only that case
    is converted: an OSError while the model IS cached is still internal.
    """
    if not isinstance(exc, OSError) or os.environ.get("HF_HUB_OFFLINE") != "1":
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        from sum_engine_internal.research.meaning import local_judge
    except ImportError:
        return None
    if scorer == "nli":
        repo, rev = local_judge.DEFAULT_NLI_MODEL_ID, local_judge.DEFAULT_NLI_MODEL_REVISION
    else:
        repo, rev = local_judge.DEFAULT_MODEL_ID, local_judge.DEFAULT_MODEL_REVISION
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=rev)
    except Exception:  # noqa: BLE001 - a cache probe must not mask the real error
        return None
    if isinstance(cached, str):
        return None
    return (
        ErrorClass.EXTRACTOR_UNAVAILABLE,
        f"the {scorer} judge model {repo} is not in the local Hugging Face "
        "cache, and this server runs offline unless SUM_MCP_ALLOW_NETWORK=1. "
        "Fetch it once with network access (for example, run "
        f"`sum meaning-diff --scorer {scorer} SOURCE RENDERING` on any two "
        "text files) or restart the server with SUM_MCP_ALLOW_NETWORK=1.",
    )


def _validate_prose(name: str, value: Any) -> "tuple[ErrorClass, str] | None":
    if not isinstance(value, str):
        return (ErrorClass.SCHEMA, f"{name} must be a string, got {type(value).__name__}")
    if len(value) > MAX_TEXT_CHARS:
        return (
            ErrorClass.INPUT_TOO_LARGE,
            f"{name} exceeds {MAX_TEXT_CHARS} chars (got {len(value)})",
        )
    if not value.strip():
        return (ErrorClass.SCHEMA, f"{name} is empty after stripping whitespace")
    return None


def _validate_losses(losses: Any) -> "tuple[ErrorClass, str] | None":
    if not isinstance(losses, list) or not losses:
        return (ErrorClass.SCHEMA, "losses must be a non-empty list of numbers in [0, 1]")
    if len(losses) > MAX_LOSSES:
        return (ErrorClass.INPUT_TOO_LARGE, f"losses exceeds {MAX_LOSSES} entries")
    for x in losses:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return (ErrorClass.SCHEMA, "losses entries must be numbers")
        if not (0.0 <= float(x) <= 1.0):
            return (ErrorClass.SCHEMA, "losses entries must lie in [0, 1]")
    return None


def _validate_pairs(pairs: Any) -> "tuple[ErrorClass, str] | None":
    """Shape + size gate for the judged corpus, mirroring ``_validate_losses``.

    Called BEFORE the optional-extra gates and before any judge loads, which
    is the doctrine server.py already states for its own caps: reject
    oversized input before any extractor runs.

    Fails CLOSED and never truncates. Silent truncation here would be the
    worst bug this surface could have: the receipt names ``corpus_id`` and
    binds a bound to the losses actually scored, so minting over a silently
    shortened corpus would certify a DIFFERENT corpus than the caller named,
    with a valid signature over it.
    """
    if not isinstance(pairs, list) or not pairs or not all(
        isinstance(p, dict) and isinstance(p.get("source"), str)
        and isinstance(p.get("rendering"), str)
        for p in pairs
    ):
        return (
            ErrorClass.SCHEMA,
            'pairs must be a non-empty list of {"source": str, '
            '"rendering": str}',
        )
    if len(pairs) > MAX_PAIRS:
        return (
            ErrorClass.INPUT_TOO_LARGE,
            f"pairs exceeds {MAX_PAIRS} entries (got {len(pairs)}); each "
            "entry costs a model-judge call. Nothing is truncated — a "
            "receipt minted over a shortened corpus would certify a "
            "different corpus than the one it names. Score a larger corpus "
            f"offline and mint through the BYO losses path (<= {MAX_LOSSES} "
            "entries, with scorer_name).",
        )
    total_chars = 0
    for i, p in enumerate(pairs):
        for field in ("source", "rendering"):
            err = _validate_prose(f"pairs[{i}].{field}", p[field])
            if err is not None:
                return err
            total_chars += len(p[field])
    if total_chars > MAX_PAIRS_TOTAL_CHARS:
        return (
            ErrorClass.INPUT_TOO_LARGE,
            f"pairs total prose exceeds {MAX_PAIRS_TOTAL_CHARS} chars "
            f"(got {total_chars}); split the corpus and mint per part, or "
            "score offline and use the BYO losses path. Nothing is "
            "truncated.",
        )
    return None


def _validate_jwks_size(name: str, jwks: Any) -> "tuple[ErrorClass, str] | None":
    """Cap a caller-supplied key list at ``MAX_JWKS_KEYS``.

    Only fires when ``keys`` is actually a list: a missing / non-list ``keys``
    stays with the verifier's existing MALFORMED_JWKS taxonomy so the error
    class does not shift under this change.
    """
    if isinstance(jwks, dict):
        keys = jwks.get("keys")
        if isinstance(keys, list) and len(keys) > MAX_JWKS_KEYS:
            return (
                ErrorClass.INPUT_TOO_LARGE,
                f"{name}.keys exceeds {MAX_JWKS_KEYS} entries "
                f"(got {len(keys)}); a chain needs at most one key per hop "
                f"(<= {MAX_HOPS}) plus the chain key.",
            )
    return None


def _require_private_jwk(private_jwk: Any) -> "tuple[ErrorClass, str] | None":
    """BYO key, or nothing. This server never generates or stores keys."""
    if not isinstance(private_jwk, dict) or not private_jwk.get("d"):
        return (
            ErrorClass.SCHEMA,
            "mint tools require a caller-supplied Ed25519 PRIVATE JWK "
            "(kty=OKP, crv=Ed25519, with 'd'). This server never generates "
            "or stores key material — key custody stays with the caller "
            "(generate one offline, e.g. `sum mint-meaning --gen-key DIR`).",
        )
    if private_jwk.get("kty") != "OKP" or private_jwk.get("crv") != "Ed25519":
        return (
            ErrorClass.SCHEMA,
            "private_jwk must be an Ed25519 OKP JWK (kty='OKP', crv='Ed25519')",
        )
    return None


def _public_jwks_of(private_jwk: dict, kid: str) -> dict:
    pub = {k: v for k, v in private_jwk.items() if k != "d"}
    pub.setdefault("kty", "OKP")
    pub.setdefault("crv", "Ed25519")
    pub["kid"] = kid
    pub.setdefault("alg", "EdDSA")
    pub.setdefault("use", "sig")
    return {"keys": [pub]}


class _SignerRefused(Exception):
    """sign_jose_envelope refused the receipt (a kid that makes the protected
    header longer than the verifiers take, a payload over their size limit, or
    a payload number above 2^53 - 1 in magnitude).
    The caller chose those values, so it is a schema error, with the reason."""


def _sign(signer: Any, payload: dict, private_jwk: dict, kid: str) -> dict:
    try:
        return signer(payload, private_jwk=private_jwk, kid=kid)
    except ValueError as exc:
        # Only the signer's own limits; a malformed key stays as it was.
        if "; the limit is " not in str(exc):
            raise
        raise _SignerRefused(str(exc)) from exc


def _classify_verify_error(exc: Exception) -> ErrorClass:
    """Map sum_verify's exception taxonomy onto the server's error classes.

    By class, not by exact name: the render and transform verifiers raise
    subclasses of JoseEnvelopeError (VerifyError), which a name match
    reported as internal errors.
    """
    from sum_engine_internal.infrastructure.jose_envelope import JoseEnvelopeError
    from sum_verify import UnsupportedSchemaError
    from sum_verify._chain import ChainReceiptDisclosureError, ChainReceiptReplayError
    from sum_verify._meaning import MeaningReceiptDisclosureError, MeaningReceiptReplayError

    if isinstance(exc, UnsupportedSchemaError):
        return ErrorClass.SCHEMA
    if isinstance(exc, JoseEnvelopeError):
        return ErrorClass.SIGNATURE
    if isinstance(exc, (
        MeaningReceiptReplayError,
        MeaningReceiptDisclosureError,
        ChainReceiptReplayError,
        ChainReceiptDisclosureError,
    )):
        return ErrorClass.STRUCTURAL
    return ErrorClass.INTERNAL


def _chain_verdict(payload: dict, *, hops_given: bool, losses_given: bool) -> dict:
    from sum_verify._verdict import scope_fields

    # Only the end-to-end leg is replayed from losses; hop envelopes get
    # signature, disclosure and mirrored-field checks, no bound arithmetic.
    replayed = losses_given
    verdict: dict[str, Any] = {
        "verified": True,
        "schema": "sum.chain_receipt.v1",
        "replayed": replayed,
        "hop_envelopes_checked": hops_given,
        "end_to_end_replayed": losses_given,
        "n_hops": payload.get("n_hops"),
    }
    if "not_covered" in payload:
        verdict["not_covered"] = payload.get("not_covered")
    # statistical_scope / sampling_status, issuer_asserted_budget (no surface
    # replays per-hop losses), joint_delta, budget_scope.
    verdict.update(scope_fields("sum.chain_receipt.v1", payload, replayed=replayed))
    return verdict


def _flat_verdict(schema: str, payload: Any, *, losses_given: bool) -> dict:
    from sum_verify._verdict import proxy_caveat, scope_fields

    replayed = losses_given and schema == "sum.meaning_risk_receipt.v1"
    verdict: dict[str, Any] = {"verified": True, "schema": schema, "replayed": replayed}
    if isinstance(payload, dict):
        for k in ("scorer", "not_covered"):
            if k in payload:
                verdict[k] = payload[k]
    # Scope fields + the bound, labelled issuer-asserted unless replayed;
    # `controlled` only rides a replayed bound (sum_verify._verdict).
    verdict.update(scope_fields(schema, payload, replayed=replayed))
    if schema == "sum.meaning_risk_receipt.v1":
        verdict["proxy_caveat"] = proxy_caveat(replayed)
    return verdict


def register_meaning_tools(mcp: Any) -> None:
    """Register the meaning-layer tools on an existing FastMCP server."""

    # ------------------------------------------------------------------
    # verify_receipt
    # ------------------------------------------------------------------

    @mcp.tool()
    async def verify_receipt(
        receipt: dict,
        jwks: dict,
        losses: "list[float] | None" = None,
        hops: "list[dict] | None" = None,
        max_age_seconds: "int | None" = None,
    ) -> dict:
        """Verify a SUM receipt offline (the four schemas ``sum_verify``
        handles: meaning-risk, render, transform, chain).

        The fifth family schema, ``sum.perspective_risk_receipt.v1``, is
        research-tier and is not verifiable through this dependency-light
        offline path; it is rejected with ``error_class="schema"`` naming the
        supported schemas.

        Dispatches exactly like ``python -m sum_verify``: Stage A
        (signature / schema / disclosure) always; Stage B replay when the
        side-band evidence is supplied. Returns the same honest verdict
        shape the CLI prints — including the ``proxy_caveat`` on
        meaning-risk receipts and the ``budget_scope`` honesty line on
        chains. verified=true is a cryptographic fact, never proof that
        meaning was preserved.

        Args:
            receipt: The signed envelope (dict with ``schema``/``kid``/
                ``payload``/``jws``).
            jwks: Issuer public JWKS ``{"keys": [...]}``, at most
                ``MAX_JWKS_KEYS`` keys.
            losses: Optional committed loss vector — replays a
                meaning-risk receipt's bound, or a chain's end_to_end leg.
            hops: Optional ordered per-hop envelopes for a chain receipt
                (hash-checked, verified, mirrors compared).
            max_age_seconds: Optional replay-defense window on
                ``signed_at``.

        Returns:
            Success: the CLI verdict shape + ``concurrency`` hint.
            Failure: ``{verified: false, error_class, errors}``.
        """
        t0 = time.perf_counter()
        try:
            err = _need_verify_extra()
            if err is not None:
                return error_result("verify_receipt", t0, *err, verified=False)
            if not isinstance(receipt, dict) or not isinstance(jwks, dict):
                return error_result(
                    "verify_receipt", t0, ErrorClass.SCHEMA,
                    "receipt and jwks must both be dicts", verified=False,
                )
            jerr = _validate_jwks_size("jwks", jwks)
            if jerr is not None:
                return error_result("verify_receipt", t0, *jerr, verified=False)
            import sum_verify

            schema = receipt.get("schema")
            if schema not in sum_verify.SUPPORTED_SCHEMAS:
                return error_result(
                    "verify_receipt", t0, ErrorClass.SCHEMA,
                    f"unsupported schema {schema!r}; this server handles "
                    f"{', '.join(sorted(sum_verify.SUPPORTED_SCHEMAS))}",
                    verified=False,
                )
            if losses is not None:
                lerr = _validate_losses(losses)
                if lerr is not None:
                    return error_result("verify_receipt", t0, *lerr, verified=False)
            if hops is not None:
                if not isinstance(hops, list) or not all(isinstance(h, dict) for h in hops):
                    return error_result(
                        "verify_receipt", t0, ErrorClass.SCHEMA,
                        "hops must be a list of hop receipt envelopes (dicts)",
                        verified=False,
                    )
                if len(hops) > MAX_HOPS:
                    return error_result(
                        "verify_receipt", t0, ErrorClass.INPUT_TOO_LARGE,
                        f"hops exceeds {MAX_HOPS} entries", verified=False,
                    )

            def _run() -> dict:
                if schema == "sum.chain_receipt.v1":
                    payload = sum_verify.verify_chain_receipt(
                        receipt, jwks,
                        hop_envelopes=hops,
                        end_to_end_losses=losses,
                        max_age_seconds=max_age_seconds,
                    )
                    return _chain_verdict(
                        payload,
                        hops_given=hops is not None,
                        losses_given=losses is not None,
                    )
                result = sum_verify.verify(
                    receipt, jwks, losses=losses, max_age_seconds=max_age_seconds
                )
                payload = result if isinstance(result, dict) else getattr(result, "payload", {})
                return _flat_verdict(schema, payload, losses_given=losses is not None)

            # Pure crypto + math: no judge lock; run in the executor so
            # concurrent verifications genuinely overlap.
            try:
                verdict = await asyncio.get_running_loop().run_in_executor(None, _run)
            except Exception as exc:  # verification failure -> tagged verdict
                return error_result(
                    "verify_receipt", t0, _classify_verify_error(exc),
                    f"{type(exc).__name__}: {exc}", verified=False,
                )

            return success_result(
                "verify_receipt", t0,
                **verdict,
                concurrency=_VERIFY_HINT,
            )
        except Exception as exc:
            return error_result(
                "verify_receipt", t0, ErrorClass.INTERNAL, type(exc).__name__,
                verified=False,
            )

    # ------------------------------------------------------------------
    # meaning_diff
    # ------------------------------------------------------------------

    @mcp.tool()
    async def meaning_diff(source: str, rendering: str, scorer: str = "nli") -> dict:
        """Per-document kept / dropped / added readout under a named judge.

        The MCP analogue of ``sum meaning-diff``. A MEASUREMENT for THIS
        document — never a certified bound; the scope field says so on
        every result. scorer='nli' (needs the [judge] extra) is the
        load-bearing choice; 'embedding' is allowed but its result carries
        the brittleness caveat; 'lexical' is rejected (no per-claim
        entailment). Judge calls serialise behind one in-process lock —
        for parallel judging run N server processes.

        Returns:
            Success: ``{loss, recall, fidelity, source_claims,
            preserved_claims, dropped_claims, added_claims, scorer,
            scorer_version, scope, concurrency}``.
            Failure: ``{error_class, errors}``.
        """
        t0 = time.perf_counter()
        try:
            for name, value in (("source", source), ("rendering", rendering)):
                err = _validate_prose(name, value)
                if err is not None:
                    return error_result("meaning_diff", t0, *err)
            rerr = _need_research_extra()
            if rerr is not None:
                return error_result("meaning_diff", t0, *rerr)
            loaded, serr = _load_scorer(scorer)
            if serr is not None:
                return error_result("meaning_diff", t0, *serr)

            async with _JUDGE_LOCK:
                r = await asyncio.get_running_loop().run_in_executor(
                    None, loaded.explain, source, rendering
                )

            fields: dict[str, Any] = {
                "loss": r.loss,
                "recall": r.recall,
                "fidelity": r.fidelity,
                # Counts, not sentences: MeaningReadout declares these int
                # (len(src) and len(src) - len(dropped)). list() on an int
                # raised TypeError on every real call while the regression
                # test's hand-typed tuple stub sailed through. The pin now
                # builds its readout via the real explain_meaning_loss.
                "source_claims": r.source_claims,
                "preserved_claims": r.preserved_claims,
                "dropped_claims": list(r.dropped_claims),
                # MeaningReadout names this ``unsupported_claims`` (transform
                # sentences the source does not ground). The wire key stays
                # ``added_claims`` for the documented tool contract.
                "added_claims": list(r.unsupported_claims),
                "scorer": loaded.name,
                "scorer_version": loaded.version,
                "scope": _DIFF_SCOPE,
                "inspection": getattr(r, "inspection", None),
                "scorer_instrument": getattr(loaded, "instrument", None),
                "concurrency": _JUDGE_HINT,
            }
            if scorer == "embedding":
                fields["judge_caveat"] = _EMBEDDING_CAVEAT
            return success_result("meaning_diff", t0, **fields)
        except Exception as exc:
            miss = _judge_cache_miss(exc, scorer)
            if miss is not None:
                return error_result("meaning_diff", t0, *miss)
            return error_result(
                "meaning_diff", t0, ErrorClass.INTERNAL, type(exc).__name__
            )

    # ------------------------------------------------------------------
    # depth_frontier
    # ------------------------------------------------------------------

    @mcp.tool()
    async def depth_frontier(
        source: str, versions: "list[str]", scorer: str = "nli"
    ) -> dict:
        """Kept / dropped / added at EVERY rung of a faithful-to-compressed
        ladder, plus the loss-per-compression slope.

        The MCP analogue of ``sum depth-diff``: pass the source and the
        pre-made renderings most-faithful first. A per-document
        MEASUREMENT under the named judge, never a certified bound.
        Judge calls serialise behind one in-process lock.

        Returns:
            Success: ``{rungs: [...], scorer, scorer_version, scope,
            concurrency}`` where each rung mirrors ``sum depth-diff
            --json`` (label, compression_ratio, meaning_loss, claims...).
            Failure: ``{error_class, errors}``.
        """
        t0 = time.perf_counter()
        try:
            err = _validate_prose("source", source)
            if err is not None:
                return error_result("depth_frontier", t0, *err)
            if not isinstance(versions, list) or not versions:
                return error_result(
                    "depth_frontier", t0, ErrorClass.SCHEMA,
                    "versions must be a non-empty list of rendering strings "
                    "(most-faithful first)",
                )
            if len(versions) > MAX_VERSIONS:
                return error_result(
                    "depth_frontier", t0, ErrorClass.INPUT_TOO_LARGE,
                    f"versions exceeds {MAX_VERSIONS} entries",
                )
            for i, v in enumerate(versions):
                err = _validate_prose(f"versions[{i}]", v)
                if err is not None:
                    return error_result("depth_frontier", t0, *err)
            rerr = _need_research_extra()
            if rerr is not None:
                return error_result("depth_frontier", t0, *rerr)
            loaded, serr = _load_scorer(scorer)
            if serr is not None:
                return error_result("depth_frontier", t0, *serr)

            from sum_engine_internal.research.frontier import RenderFrontier

            renderings = [(f"v{i}", {}, text) for i, text in enumerate(versions)]

            def _run() -> list:
                frontier = RenderFrontier.from_renderings(source, renderings, loaded)
                return [r.as_dict() for r in frontier.depth_diff(loaded)]

            async with _JUDGE_LOCK:
                rungs = await asyncio.get_running_loop().run_in_executor(None, _run)

            return success_result(
                "depth_frontier", t0,
                rungs=rungs,
                scorer=loaded.name,
                scorer_version=loaded.version,
                scope=_DIFF_SCOPE,
                concurrency=_JUDGE_HINT,
            )
        except Exception as exc:
            miss = _judge_cache_miss(exc, scorer)
            if miss is not None:
                return error_result("depth_frontier", t0, *miss)
            return error_result(
                "depth_frontier", t0, ErrorClass.INTERNAL, type(exc).__name__
            )

    # ------------------------------------------------------------------
    # mint_meaning_receipt
    # ------------------------------------------------------------------

    @mcp.tool()
    async def mint_meaning_receipt(
        private_jwk: dict,
        kid: str,
        corpus_id: str,
        transform: str,
        loss_definition: str,
        losses: "list[float] | None" = None,
        pairs: "list[dict] | None" = None,
        scorer: str = "nli",
        scorer_name: OptionalText = None,
        scorer_version: str = "unversioned",
        delta: float = 0.05,
        method: str = "empirical_bernstein",
        alpha_target: "float | None" = None,
    ) -> dict:
        """Mint a signed ``sum.meaning_risk_receipt.v1`` (BYO private key).

        The MCP analogue of ``sum mint-meaning``. Two modes: BYO ``losses``
        (requires ``scorer_name`` naming the judge that produced them), or
        ``pairs`` = [{"source":..., "rendering":...}] scored here under
        ``scorer`` (judge lock applies). ``pairs`` is capped at
        ``MAX_PAIRS`` (1 000) entries and ``MAX_PAIRS_TOTAL_CHARS``
        (10 000 000) chars of prose in total; over either, the call is
        REFUSED with ``error_class="input_too_large"`` — never truncated,
        because a receipt over a trimmed corpus would certify a different
        corpus than the ``corpus_id`` it names. Larger corpora go through
        the BYO ``losses`` path (<= ``MAX_LOSSES``).
        The receipt self-verifies through
        the sum_verify path before it is returned; if that fails you get an
        error, never a bad receipt. This server NEVER generates or stores
        keys — supply an Ed25519 private JWK; only the derived public JWKS
        is returned.

        Returns:
            Success: ``{receipt, public_jwks, verdict, losses, warnings,
            concurrency}``.
            Failure: ``{error_class, errors}``.
        """
        t0 = time.perf_counter()
        try:
            kerr = _require_private_jwk(private_jwk)
            if kerr is not None:
                return error_result("mint_meaning_receipt", t0, *kerr)
            for name, value in (
                ("kid", kid), ("corpus_id", corpus_id),
                ("transform", transform), ("loss_definition", loss_definition),
            ):
                if not isinstance(value, str) or not value.strip():
                    return error_result(
                        "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                        f"{name} must be a non-empty string",
                    )
            if (losses is None) == (pairs is None):
                return error_result(
                    "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                    "provide exactly one of losses (BYO, with scorer_name) "
                    "or pairs (scored here)",
                )
            if pairs is not None:
                # Size gate BEFORE the extras / judge load: an oversized
                # corpus is rejected before any dependency or model is
                # touched, and never silently trimmed.
                perr = _validate_pairs(pairs)
                if perr is not None:
                    return error_result("mint_meaning_receipt", t0, *perr)
            if method not in {"auto", "hoeffding", "clopper_pearson", "empirical_bernstein"}:
                return error_result(
                    "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                    f"unknown method {method!r}",
                )
            if alpha_target is not None:
                # build_payload's rule (research/meaning/receipt.py), checked
                # here so a bad value is a schema error, not an internal one.
                try:
                    alpha_ok = 0.0 <= float(alpha_target) <= 1.0
                except (TypeError, ValueError, OverflowError):
                    alpha_ok = False
                if not alpha_ok:
                    return error_result(
                        "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                        f"alpha_target must be a number in [0, 1]; got {alpha_target!r}",
                    )
            rerr = _need_research_extra()
            if rerr is not None:
                return error_result("mint_meaning_receipt", t0, *rerr)
            verr = _need_verify_extra()
            if verr is not None:
                return error_result("mint_meaning_receipt", t0, *verr)

            from sum_engine_internal.research.meaning import (
                build_payload,
                certify_meaning_risk,
                score_pairs,
                sign_meaning_risk_receipt,
            )
            import sum_verify
            from sum_verify._verdict import proxy_caveat, scope_fields

            evaluation_manifest = None
            if losses is not None:
                lerr = _validate_losses(losses)
                if lerr is not None:
                    return error_result("mint_meaning_receipt", t0, *lerr)
                if not isinstance(scorer_name, str) or not scorer_name.strip():
                    return error_result(
                        "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                        "BYO losses require scorer_name as a NON-EMPTY STRING "
                        "(name the judge that produced them; it rides the "
                        "signed payload, so it must be a string, not a dict/"
                        "list — the receipt is conditional on it)",
                    )
                if not isinstance(scorer_version, str) or not scorer_version.strip():
                    return error_result(
                        "mint_meaning_receipt", t0, ErrorClass.SCHEMA,
                        "scorer_version must be a non-empty string (it rides "
                        "the signed payload)",
                    )
                loss_vec = [float(x) for x in losses]
                judge_name, judge_version = scorer_name, scorer_version
            else:
                # pairs were shape- and size-validated above, before the
                # extras gates.
                loaded, serr = _load_scorer(scorer)
                if serr is not None:
                    return error_result("mint_meaning_receipt", t0, *serr)
                tuples = [(p["source"], p["rendering"]) for p in pairs]
                async with _JUDGE_LOCK:
                    loss_vec = await asyncio.get_running_loop().run_in_executor(
                        None, score_pairs, tuples, loaded
                    )
                judge_name, judge_version = loaded.name, loaded.version
                from sum_engine_internal.research.meaning.evidence import build_evaluation_manifest
                evaluation_manifest = build_evaluation_manifest(
                    tuples, loaded, transform_configuration={"description": transform,
                                                            "generation_provenance": "caller_supplied_outputs"},
                )

            def _mint() -> "tuple[dict, dict, dict]":
                guarantee = certify_meaning_risk(
                    loss_vec, scorer_name=judge_name,
                    scorer_version=judge_version, delta=delta, method=method,
                )
                payload = build_payload(
                    guarantee=guarantee, losses=loss_vec, corpus_id=corpus_id,
                    transform=transform, alpha_target=alpha_target,
                    loss_definition=loss_definition,
                    evaluation_manifest=evaluation_manifest,
                )
                receipt = _sign(sign_meaning_risk_receipt, payload, private_jwk, kid)
                public_jwks = _public_jwks_of(private_jwk, kid)
                # Self-verify through the real verifier before handing it out.
                verified_payload = sum_verify.verify_meaning_risk_receipt(
                    receipt, public_jwks, losses=loss_vec
                )
                return receipt, public_jwks, verified_payload

            receipt, public_jwks, verified_payload = (
                await asyncio.get_running_loop().run_in_executor(None, _mint)
            )

            warnings: list[str] = []
            n = len(loss_vec)
            if n < 30:
                warnings.append(
                    f"n={n} is small: distribution-free bounds are wide at "
                    "this size and the receipt may certify little; that is "
                    "honest, not an error."
                )
            if verified_payload.get("risk_upper_bound_micro", 0) >= 999_999:
                warnings.append(
                    "risk_upper_bound is ~1.0 — the certificate is vacuous "
                    "(it bounds the loss by the trivial maximum). Do not "
                    "present it as evidence of preservation."
                )

            return success_result(
                "mint_meaning_receipt", t0,
                receipt=receipt,
                public_jwks=public_jwks,
                verdict={
                    "verified": True,
                    "replayed": True,
                    # n / method / delta / scope / the replayed bound:
                    **scope_fields(
                        "sum.meaning_risk_receipt.v1", verified_payload,
                        replayed=True,
                    ),
                    "proxy_caveat": proxy_caveat(True),
                },
                losses=[round(float(x), 6) for x in loss_vec],
                warnings=warnings,
                concurrency=_JUDGE_HINT if pairs is not None else _VERIFY_HINT,
            )
        except _SignerRefused as exc:
            return error_result("mint_meaning_receipt", t0, ErrorClass.SCHEMA, str(exc))
        except Exception as exc:
            miss = _judge_cache_miss(exc, scorer) if pairs is not None else None
            if miss is not None:
                return error_result("mint_meaning_receipt", t0, *miss)
            return error_result(
                "mint_meaning_receipt", t0, ErrorClass.INTERNAL, type(exc).__name__
            )

    # ------------------------------------------------------------------
    # mint_chain_receipt
    # ------------------------------------------------------------------

    @mcp.tool()
    async def mint_chain_receipt(
        private_jwk: dict,
        kid: str,
        hop_envelopes: "list[dict]",
        end_to_end_losses: "list[float] | None" = None,
        scorer_name: OptionalText = None,
        scorer_version: str = "1",
        loss_definition: OptionalText = None,
        delta: float = 0.05,
        method: str = "hoeffding",
        hops_jwks: "dict | None" = None,
    ) -> dict:
        """Compose signed hop receipts into a ``sum.chain_receipt.v1``
        (BYO private key).

        The MCP analogue of ``sum mint-chain``: ordered hop envelopes (in
        transformation order, >= 2) become one signed chain with an
        integer-exact Bonferroni budget; optionally a directly-measured
        end-to-end leg (requires ``scorer_name`` + ``loss_definition``).
        The mandatory ``budget_scope`` honesty field rides the payload: the
        budget is the sum of the per-hop bound values (a bound on the SUM of
        per-hop expected losses only if every hop's sampling assumptions
        hold), NOT the end-to-end loss (directed loss, no triangle
        inequality). The verdict reports it as ``issuer_asserted_budget``
        with ``joint_delta``; no derived confidence is shown. The chain
        self-verifies (with ``hops_jwks`` merged in when the hops were
        signed by other keys; at most ``MAX_JWKS_KEYS`` keys) before it is
        returned. BYO key only.

        Returns:
            Success: ``{receipt, public_jwks, verdict, concurrency}``.
            Failure: ``{error_class, errors}``.
        """
        t0 = time.perf_counter()
        try:
            kerr = _require_private_jwk(private_jwk)
            if kerr is not None:
                return error_result("mint_chain_receipt", t0, *kerr)
            if not isinstance(kid, str) or not kid.strip():
                return error_result(
                    "mint_chain_receipt", t0, ErrorClass.SCHEMA,
                    "kid must be a non-empty string",
                )
            if (
                not isinstance(hop_envelopes, list)
                or len(hop_envelopes) < 2
                or not all(isinstance(h, dict) for h in hop_envelopes)
            ):
                return error_result(
                    "mint_chain_receipt", t0, ErrorClass.SCHEMA,
                    "hop_envelopes must be >= 2 signed meaning-risk receipt "
                    "envelopes in transformation order",
                )
            if len(hop_envelopes) > MAX_HOPS:
                return error_result(
                    "mint_chain_receipt", t0, ErrorClass.INPUT_TOO_LARGE,
                    f"hop_envelopes exceeds {MAX_HOPS} entries",
                )
            jerr = _validate_jwks_size("hops_jwks", hops_jwks)
            if jerr is not None:
                return error_result("mint_chain_receipt", t0, *jerr)
            if end_to_end_losses is not None:
                lerr = _validate_losses(end_to_end_losses)
                if lerr is not None:
                    return error_result("mint_chain_receipt", t0, *lerr)
                if (
                    not isinstance(scorer_name, str) or not scorer_name.strip()
                    or not isinstance(loss_definition, str)
                    or not loss_definition.strip()
                ):
                    return error_result(
                        "mint_chain_receipt", t0, ErrorClass.SCHEMA,
                        "end_to_end_losses require scorer_name and "
                        "loss_definition as NON-EMPTY STRINGS (the leg is a "
                        "separate DIRECT measurement with its own named judge; "
                        "both ride the signed payload)",
                    )
                if not isinstance(scorer_version, str) or not scorer_version.strip():
                    return error_result(
                        "mint_chain_receipt", t0, ErrorClass.SCHEMA,
                        "scorer_version must be a non-empty string (it rides "
                        "the signed end-to-end leg)",
                    )
            rerr = _need_research_extra()
            if rerr is not None:
                return error_result("mint_chain_receipt", t0, *rerr)
            verr = _need_verify_extra()
            if verr is not None:
                return error_result("mint_chain_receipt", t0, *verr)

            from sum_engine_internal.research.meaning import (
                build_chain_payload,
                build_end_to_end_leg,
                sign_chain_receipt,
            )
            import sum_verify

            def _mint() -> "tuple[dict, dict, dict]":
                leg = None
                if end_to_end_losses is not None:
                    leg = build_end_to_end_leg(
                        [float(x) for x in end_to_end_losses],
                        scorer_name=scorer_name,
                        scorer_version=scorer_version,
                        loss_definition=loss_definition,
                        delta=delta,
                        method=method,
                    )
                payload = build_chain_payload(hop_envelopes, end_to_end=leg)
                receipt = _sign(sign_chain_receipt, payload, private_jwk, kid)
                public_jwks = _public_jwks_of(private_jwk, kid)
                if isinstance(hops_jwks, dict):
                    for key in hops_jwks.get("keys", []):
                        if not isinstance(key, dict):
                            continue
                        # Strip private members before merging: this field is
                        # named public_jwks and callers are invited to
                        # distribute it. A caller easily passes the PRIVATE hop
                        # signing JWKS by mistake (the dict it minted the hops
                        # with); republishing 'd' would leak the hop key. This
                        # is the same filter _public_jwks_of applies to the
                        # chain key (#7).
                        pub_key = {k: v for k, v in key.items() if k != "d"}
                        if pub_key not in public_jwks["keys"]:
                            public_jwks["keys"].append(pub_key)
                verified_payload = sum_verify.verify_chain_receipt(
                    receipt, public_jwks,
                    hop_envelopes=hop_envelopes,
                    end_to_end_losses=(
                        [float(x) for x in end_to_end_losses]
                        if end_to_end_losses is not None else None
                    ),
                )
                return receipt, public_jwks, verified_payload

            try:
                receipt, public_jwks, verified_payload = (
                    await asyncio.get_running_loop().run_in_executor(None, _mint)
                )
            except _SignerRefused as exc:
                return error_result("mint_chain_receipt", t0, ErrorClass.SCHEMA, str(exc))
            except Exception as exc:
                return error_result(
                    "mint_chain_receipt", t0, _classify_verify_error(exc),
                    f"{type(exc).__name__}: {exc}",
                )

            verdict = _chain_verdict(
                verified_payload,
                hops_given=True,
                losses_given=end_to_end_losses is not None,
            )
            return success_result(
                "mint_chain_receipt", t0,
                receipt=receipt,
                public_jwks=public_jwks,
                verdict=verdict,
                concurrency=_VERIFY_HINT,
            )
        except Exception as exc:
            return error_result(
                "mint_chain_receipt", t0, ErrorClass.INTERNAL, type(exc).__name__
            )
