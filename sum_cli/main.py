"""SUM CLI entry point.

Subcommands:
    sum attest     — stdin prose → CanonicalBundle JSON on stdout
                     (optionally HMAC + Ed25519 + per-triple ledger)
    sum verify     — bundle → exit 0 on match, 1 on signature/state mismatch
    sum render     — bundle → tome text under 5-axis slider control
                     (inverse of attest; --use-worker for LLM axes + signed receipt)
    sum resolve    — prov_id → ProvenanceRecord JSON (ledger lookup)
    sum ledger     — introspect a ledger: list | stats | head
    sum inspect    — structural read of a bundle (no crypto, no reconstruction)
    sum schema     — JSON Schema for bundle | provenance | credential
    sum --version  — print version string
    sum --help     — auto-generated usage

Design notes (read once, explained here so the code stays terse):

  - argparse only. No click, no typer. Stdlib keeps the install minimal and
    cold-start fast (`python -c "import sum_cli"` must stay under 100 ms).
  - Heavy imports (spacy, openai, akashic ledger) are lazy. Loading the
    module to call --version or --help must NOT drag the whole
    sum_engine_internal.algorithms.* tree into memory.
  - Stdin / stdout / stderr contract is Unix-shaped: one thing in, one
    thing out, diagnostics on stderr, exit code signals success/failure.
    Agents can pipe sum into jq, into file > bundle.json, into
    curl -d @bundle.json, etc. — standard tool composition.
  - Every command prints machine-readable output on stdout (JSON) and
    human-readable context on stderr. Quiet by default unless --verbose.
  - No surprises. `sum attest` exits with non-zero if extraction yielded
    zero triples (nothing to attest is a failure, not a success).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from typing import Any, Optional

# Suppress transformers' `FutureWarning: torch.utils._pytree._register_pytree_node
# is deprecated`. The library prints this warning to stdout on import (not
# stderr), which poisons `sum attest > bundle.json` — the resulting file
# starts with the warning text before the JSON envelope, making it
# unparseable. Suppressing the warning at CLI-entry time is the smallest
# fix that doesn't require upstream-library patching. Surfaced as F1 in
# docs/DOGFOOD_FINDINGS_2026-05-17.md.
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
# Some transformer paths emit through torch directly; cover both.
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

from sum_cli import __version__
from sum_cli._shapes import shape_error


# ─── Extractor selection (lazy, dependency-aware) ────────────────────

def _pick_extractor(override: Optional[str] = None) -> str:
    """Pick the extractor at runtime. Honors --extractor override; otherwise
    adapts to whichever dependency is installed.

    Rules:
      1. If --extractor is given, honor it (fail fast if deps missing).
      2. If spaCy is importable, prefer 'sieve' (offline). The probe
         constructs ``DeterministicSieve()`` which auto-downloads
         ``en_core_web_sm`` on first run if missing — surfaces the
         download as a one-line stderr announcement, then proceeds.
         Direct ``spacy.load`` would NOT trigger the auto-download
         and would silently fall through, which broke cold-install
         onboarding (PyPI install → first ``sum attest`` → "no
         extractor available" even though [sieve] was just installed).
      3. If spaCy is importable but the sieve cannot start (for example
         the model download fails offline), stop with a fix-it message.
         Never fall back to a network extractor silently: that would
         send the user's text to a third party they did not choose.
      4. Only when spaCy is NOT importable and OPENAI_API_KEY is set,
         use 'llm', and say on stderr that the text goes to OpenAI.
      5. Otherwise, fail with a helpful install hint.
    """
    if override:
        return override
    import importlib.util

    try:
        # Presence, not importability: an installed spaCy that fails to
        # import (a missing dependency, a numpy ABI break) is broken, not
        # absent, and must get the fix-it message below.
        spacy_installed = importlib.util.find_spec("spacy") is not None
    except Exception:
        spacy_installed = True
    if spacy_installed:
        try:
            import spacy  # noqa: F401 — availability check only
            # Construct the sieve so its OSError-catching auto-downloader
            # fires when en_core_web_sm is absent. The sieve instance is
            # discarded; ``cmd_attest`` will reconstruct it. Cheap because
            # spaCy caches the loaded model in-process.
            from sum_engine_internal.algorithms.syntactic_sieve import DeterministicSieve
            DeterministicSieve()
        except Exception as exc:
            raise SystemExit(
                "sum: spaCy is installed but the offline sieve could not start "
                f"({type(exc).__name__}: {exc}).\n"
                "    Repair spaCy and its model:\n"
                "                     pip install -U 'sum-engine[sieve]' && python -m spacy download en_core_web_sm\n"
                "    Or extract with OpenAI instead (sends the text to api.openai.com):\n"
                "                     --extractor llm\n"
                "SUM does not switch to a network extractor on its own."
            ) from None
        return "sieve"
    if os.environ.get("OPENAI_API_KEY"):
        print(
            "sum: spaCy is not installed, so extraction uses OpenAI and sends "
            "the text to api.openai.com. Pass --extractor to choose explicitly.",
            file=sys.stderr,
        )
        return "llm"
    raise SystemExit(
        "sum: no extractor available. Install one of:\n"
        "    pip install 'sum-engine[sieve]' && python -m spacy download en_core_web_sm\n"
        "    pip install 'sum-engine[llm]'   && export OPENAI_API_KEY=...\n"
        "Or pass --extractor explicitly."
    )


def _extract_sieve(text: str, *, allow_download: bool = True) -> list[tuple[str, str, str]]:
    from sum_engine_internal.algorithms.syntactic_sieve import DeterministicSieve
    sieve = DeterministicSieve(allow_download=allow_download)
    return sieve.extract_triplets(text, suppressed_notice=sys.stderr)


def _extract_sieve_with_provenance(text: str, source_uri: str):
    """Sieve extraction that also returns per-triple ProvenanceRecords.

    Used by the --ledger path so every triple comes with its
    originating byte range in the source. Returns a pair:

        (triples, [(triple, ProvenanceRecord), …])

    Triples are the same list _extract_sieve would return; the paired
    form carries the extra evidence the ledger needs.
    """
    from sum_engine_internal.algorithms.syntactic_sieve import DeterministicSieve

    sieve = DeterministicSieve()  # type: ignore[no-untyped-call]
    pairs = sieve.extract_with_provenance(text, source_uri=source_uri, suppressed_notice=sys.stderr)
    triples = [triple for triple, _ in pairs]
    return triples, pairs


def _extract_llm(text: str, model: str) -> list[tuple[str, str, str]]:
    import asyncio
    from sum_engine_internal.ensemble.live_llm_adapter import LiveLLMAdapter
    adapter = LiveLLMAdapter(model=model)
    return asyncio.run(adapter.extract_triplets(text))


def _extract(
    text: str, extractor: str, model: Optional[str], *, allow_download: bool = True,
) -> list[tuple[str, str, str]]:
    if extractor == "sieve":
        return _extract_sieve(text, allow_download=allow_download)
    if extractor == "llm":
        return _extract_llm(text, model or "gpt-4o-mini-2024-07-18")
    raise SystemExit(f"sum: unknown extractor {extractor!r}")


# ─── attest ──────────────────────────────────────────────────────────

def _read_input(path: Optional[str]) -> str:
    if path is None or path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _ingest_path(path: str, *, fmt: str = "auto") -> tuple[str, str, dict]:
    """Read input from *path* and return (text, source_uri, sidecar).

    ``fmt`` controls the omni-format pivot:

      - ``auto`` (default): route by file extension. Plaintext and
        markdown are read directly; PDF/HTML/DOCX/EPUB/etc. are
        converted through markitdown (requires
        ``pip install 'sum-engine[omni-format]'``).
      - ``raw``: read bytes verbatim, decode as UTF-8 (CRLF→LF
        normalised). No conversion, no markitdown dep needed.
      - ``markdown``: same as auto for already-markdown files;
        for other formats, force-route through markitdown.

    The returned ``sidecar`` is a dict of conversion metadata to
    attach to the bundle's ``sum_cli`` block so verifiers can
    replay the conversion: input_format, converter id, markdown
    sha256, original-bytes length and URI.

    The source URI is anchored to the **original input bytes**,
    not the markdown — a receipt for a PDF binds to the PDF, not
    to the markdown intermediate.
    """
    from sum_engine_internal.adapters.format_pivot import (
        ConvertedDocument,
        convert_to_markdown,
    )

    if fmt == "raw":
        text = _read_input(path)
        # Read the bytes ourselves to anchor source_uri; _read_input
        # already decoded with UTF-8 strict mode but for source URI
        # determinism we hash the on-disk bytes.
        from pathlib import Path
        raw_bytes = Path(path).read_bytes() if path and path != "-" else text.encode("utf-8")
        source_uri = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
        return text, source_uri, {
            "input_format": "raw",
            "converter": "raw-readthrough",
            "source_bytes_len": len(raw_bytes),
        }

    if path is None or path == "-":
        # stdin can't be omni-converted (no extension to route by).
        text = sys.stdin.read()
        source_uri = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        return text, source_uri, {
            "input_format": "plaintext",
            "converter": "stdin-readthrough",
            "source_bytes_len": len(text.encode("utf-8")),
        }

    converted: ConvertedDocument = convert_to_markdown(path)
    sidecar = {
        "input_format": converted.input_format,
        "converter": converted.converter,
        "source_bytes_len": converted.source_bytes_len,
        "markdown_sha256": converted.markdown_sha256,
    }
    return converted.markdown, converted.source_uri, sidecar


class _PemFileKeyManager:
    """Single-file Ed25519 KeyManager adapter.

    Satisfies the surface CanonicalCodec actually uses — ``ensure_keypair``
    and ``get_public_key_bytes`` — by loading a PKCS8 Ed25519 PEM file
    produced by ``python -m scripts.generate_did_web``. No rotation, no
    archive: a bundle mint is a single point-in-time act, and key
    management lives in the generator script, not in this CLI.
    """

    def __init__(self, pem_path):
        from pathlib import Path

        self._path = Path(pem_path)
        self._private_key = None
        self._public_key = None

    def ensure_keypair(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        if self._private_key is not None and self._public_key is not None:
            return self._private_key, self._public_key
        sk = serialization.load_pem_private_key(self._path.read_bytes(), password=None)
        if not isinstance(sk, Ed25519PrivateKey):
            raise SystemExit(
                f"sum: {self._path} is not an Ed25519 private key "
                f"(CanonicalCodec's public-key attestation is Ed25519-only). "
                f"Regenerate with `python -m scripts.generate_did_web`."
            )
        self._private_key = sk
        self._public_key = sk.public_key()
        return self._private_key, self._public_key

    def get_public_key_bytes(self) -> bytes:
        from cryptography.hazmat.primitives import serialization

        _, pub = self.ensure_keypair()
        return pub.public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )


def _load_ed25519_key(pem_path: str) -> _PemFileKeyManager:
    from pathlib import Path

    path = Path(pem_path)
    if not path.exists():
        raise SystemExit(
            f"sum: Ed25519 key not found at {path}. "
            f"Generate one with: python -m scripts.generate_did_web "
            f"--domain YOUR.DOMAIN --private-key-out {path} "
            f"(see docs/DID_SETUP.md)."
        )
    return _PemFileKeyManager(path)


def cmd_attest(args: argparse.Namespace) -> int:
    fmt = getattr(args, "format", "auto") or "auto"
    try:
        if args.input and args.input != "-":
            text, derived_uri, format_sidecar = _ingest_path(args.input, fmt=fmt)
            text = text.strip()
        else:
            # stdin: no extension to route by; treat as plaintext.
            text = _read_input(args.input).strip()
            derived_uri = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
            format_sidecar = {
                "input_format": "plaintext",
                "converter": "stdin-readthrough",
                "source_bytes_len": len(text.encode("utf-8")),
            }
    except RuntimeError as e:
        # markitdown missing for an omni-format input → actionable error
        print(f"sum: {e}", file=sys.stderr)
        return 4
    except FileNotFoundError as e:
        print(f"sum: {e}", file=sys.stderr)
        return 2

    if not text:
        print("sum: empty input", file=sys.stderr)
        return 2

    # Source URI: caller override > original-bytes hash. The original-
    # bytes hash anchors the bundle to the artifact-as-shipped (the PDF
    # itself, not the markdown), preserving the verifiable claim.
    source_uri = args.source or derived_uri

    extractor = _pick_extractor(args.extractor)
    if args.verbose:
        print(
            f"sum: extractor={extractor} format={format_sidecar.get('input_format')} "
            f"source={source_uri}",
            file=sys.stderr,
        )

    # Build the CanonicalBundle via the existing codec path — no
    # reimplementation of Ed25519/HMAC, no reimplementation of canonical
    # tome generation. The CLI is a thin wrapper.
    from sum_engine_internal.algorithms.semantic_arithmetic import GodelStateAlgebra
    from sum_engine_internal.ensemble.tome_generator import AutoregressiveTomeGenerator
    from sum_engine_internal.infrastructure.canonical_codec import CanonicalCodec

    key_manager = _load_ed25519_key(args.ed25519_key) if args.ed25519_key else None

    algebra = GodelStateAlgebra()  # type: ignore[no-untyped-call]

    # Three extraction paths, all converging on (state, triples):
    #
    #   --ledger             → provenance-recording sieve (per-triple
    #                          byte ranges; cannot use chunked path
    #                          because the byte-range extractor is
    #                          one-shot).
    #
    #   --extractor=sieve    → chunked path via state_for_corpus.
    #                          Single-chunk fast path for inputs ≤
    #                          chunk_chars (current behaviour); for
    #                          larger inputs the spaCy sentencizer
    #                          chunks on sentence boundaries and the
    #                          state remains byte-identical to the
    #                          unchunked encoding (Tests/test_chunked_
    #                          state_composition.py asserts this).
    #
    #   --extractor=llm      → unchunked LLM extraction. The chunked
    #                          equivalence does NOT hold for LLM
    #                          extractors (they resolve coreference
    #                          across chunk boundaries) — see
    #                          compose_chunk_states docstring. Future
    #                          work could add a chunked LLM path with
    #                          a different equivalence claim, but it
    #                          is NOT this PR.
    prov_records = None
    if args.ledger:
        if extractor != "sieve":
            raise SystemExit(
                f"sum: --ledger requires --extractor=sieve (today's only "
                f"provenance-producing extractor). Got extractor={extractor!r}. "
                f"Re-run with --extractor=sieve, or omit --ledger."
            )
        triples, prov_records = _extract_sieve_with_provenance(text, source_uri)
        state = algebra.encode_chunk_state(list(triples))
    elif extractor == "sieve":
        from sum_engine_internal.algorithms.chunked_corpus import state_for_corpus
        state, triples = state_for_corpus(text, algebra, suppressed_notice=sys.stderr)
    else:
        triples = _extract(text, extractor, args.model)
        state = algebra.encode_chunk_state(list(triples))

    if not triples:
        print(
            "sum: extractor returned zero triples. "
            "Input may be too short or hedged, or every sentence negated, conditional, "
            "a question or cross-clause; see docs/FEATURE_CATALOG.md entries 6-9.",
            file=sys.stderr,
        )
        return 3

    tome_generator = AutoregressiveTomeGenerator(algebra)
    codec = CanonicalCodec(
        algebra,
        tome_generator,
        signing_key=args.signing_key,
        key_manager=key_manager,
    )
    bundle = codec.export_bundle(
        state,
        branch=args.branch,
        title=args.title,
    )

    # Surface the extracted axioms on the bundle so downstream transforms
    # (`sum transform apply compose`, slider input shape) can consume the
    # attest output directly without re-parsing canonical_tome. The data
    # exists internally as ``triples``; before this it was dropped at
    # serialization. Additive — the signature covers
    # ``canonical_tome|state_integer|timestamp``, not the bundle JSON, so
    # writing a new top-level key does not invalidate any existing
    # signature. Format mirrors what compose._bundle_triples expects:
    # list of {subject, predicate, object} dicts.
    bundle["axioms"] = [
        {"subject": s, "predicate": p, "object": o}
        for (s, p, o) in triples
    ]

    # Optional: attach a lightweight sidecar naming the extractor + source
    # URI so downstream consumers can trace provenance without the full
    # AkashicLedger. This is additive — the CanonicalBundle schema
    # ignores unknown keys, so adding them is forward-compatible.
    bundle["sum_cli"] = {
        "extractor": extractor,
        "source_uri": source_uri,
        "cli_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        # Omni-format pivot record. ``input_format`` and ``converter``
        # let a verifier replay the conversion: re-fetch the bytes
        # whose sha256 matches source_uri, run the named converter
        # version, hash the markdown, compare to ``markdown_sha256``.
        # Drift in any of those surfaces immediately.
        **format_sidecar,
    }

    # Ledger path: record byte-level provenance for every extracted
    # triple and attach the returned prov_ids to the bundle so downstream
    # tools (sum resolve, other AkashicLedger clients) can walk from an
    # axiom back to its source byte range and original sentence excerpt.
    if args.ledger and prov_records is not None:
        import asyncio
        from sum_engine_internal.infrastructure.akashic_ledger import AkashicLedger

        ledger = AkashicLedger(db_path=args.ledger)

        async def _record_all():
            ids = []
            for (s, p, o), rec in prov_records:
                axiom_key = f"{s.lower()}||{p.lower()}||{o.lower()}"
                pid = await ledger.record_provenance(rec, axiom_key=axiom_key)
                ids.append(pid)
            return ids

        prov_ids = asyncio.run(_record_all())
        bundle["sum_cli"]["prov_ids"] = prov_ids
        bundle["sum_cli"]["ledger"] = args.ledger
        if args.verbose:
            print(
                f"sum: recorded {len(prov_ids)} provenance entries → {args.ledger}",
                file=sys.stderr,
            )

    json.dump(bundle, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")

    if args.verbose:
        print(
            f"sum: minted {len(triples)} axiom(s), state_integer has "
            f"{len(bundle['state_integer'])} digits",
            file=sys.stderr,
        )

    from sum_cli.audit_log import emit_audit_event
    emit_audit_event("attest", {
        "source_uri": source_uri,
        "axiom_count": len(triples),
        "state_integer_digits": len(bundle["state_integer"]),
        "extractor": extractor,
        "branch": args.branch,
        "signed": "public_signature" in bundle,
        "hmac": "signature" in bundle,
        "input_format": format_sidecar.get("input_format"),
    })
    return 0


# ─── attest-batch ────────────────────────────────────────────────────


def cmd_attest_batch(args: argparse.Namespace) -> int:
    """Attest each input file independently and emit one bundle per
    line of stdout (JSONL).

    Per-file independence: a parse failure on one file does not abort
    the batch; the file is reported on stderr and the run continues.
    Exit code is 0 if every file produced a bundle, 1 if any file
    failed.

    Constraints (deliberately narrower than ``sum attest``):
      - ``--ledger`` is unsupported here. Batch ledger writes need a
        per-file db routing decision; out of scope for this surface.
        Use ``sum attest --ledger`` per file when provenance is
        required.
      - ``--ed25519-key`` and ``--signing-key`` apply to every bundle
        in the batch (one signing identity for the whole run).
      - ``--source`` is auto-derived per file (sha256: of the file's
        bytes); no override (would collide across files).

    Output shape: one bundle JSON per line on stdout, in input
    order. Stable for piping to ``jq -c`` or further filters.
    """
    files: list[str] = list(getattr(args, "files", []) or [])
    if not files:
        print(
            "sum: attest-batch requires at least one input file. "
            "Use `sum attest` for a single file from stdin.",
            file=sys.stderr,
        )
        return 2

    extractor = _pick_extractor(args.extractor)
    if args.verbose:
        print(
            f"sum: attest-batch extractor={extractor} files={len(files)}",
            file=sys.stderr,
        )

    # Build a single algebra + codec for the whole batch. The algebra's
    # axiom→prime cache is process-local but every prime is deterministic,
    # so re-encoding the same triple in two files produces the same
    # prime — no cross-file state pollution to worry about.
    from sum_engine_internal.algorithms.semantic_arithmetic import GodelStateAlgebra
    from sum_engine_internal.ensemble.tome_generator import AutoregressiveTomeGenerator
    from sum_engine_internal.infrastructure.canonical_codec import CanonicalCodec

    key_manager = _load_ed25519_key(args.ed25519_key) if args.ed25519_key else None
    algebra = GodelStateAlgebra()  # type: ignore[no-untyped-call]
    tome_generator = AutoregressiveTomeGenerator(algebra)
    codec = CanonicalCodec(
        algebra,
        tome_generator,
        signing_key=args.signing_key,
        key_manager=key_manager,
    )

    fmt = getattr(args, "format", "auto") or "auto"

    # Optional MinHash-based dedup. When --dedup-threshold is set,
    # each file's text is sketched with a 128-permutation MinHash
    # over word 3-shingles; files whose Jaccard estimate against any
    # earlier-accepted file equals or exceeds the threshold are
    # skipped (reported on stderr in `sum: file=<path> dedup_skipped`
    # form). Threshold semantics: 1.0 = byte-identical only, 0.0 = nuke
    # the batch. Empirically, 0.85 catches near-duplicates without
    # confusing "two docs about the same topic" with "the same doc."
    # Disabled when --dedup-threshold is None or absent.
    dedup_threshold: Optional[float] = getattr(args, "dedup_threshold", None)
    accepted_signatures: list[tuple[str, "object"]] = []  # (path, MinHash)
    if dedup_threshold is not None and not (0.0 < dedup_threshold <= 1.0):
        print(
            f"sum: --dedup-threshold must be in (0.0, 1.0], got {dedup_threshold}",
            file=sys.stderr,
        )
        return 2

    failed = 0
    succeeded = 0
    deduplicated = 0
    for path in files:
        try:
            text, source_uri, format_sidecar = _ingest_path(path, fmt=fmt)
            text = text.strip()
        except FileNotFoundError as e:
            print(f"sum: file={path} error=read_failed: {e}", file=sys.stderr)
            failed += 1
            continue
        except RuntimeError as e:
            # Conversion failure (markitdown missing or upstream error)
            print(f"sum: file={path} error=conversion_failed: {e}", file=sys.stderr)
            failed += 1
            continue
        except OSError as e:
            print(f"sum: file={path} error=read_failed: {e}", file=sys.stderr)
            failed += 1
            continue

        if not text:
            print(f"sum: file={path} error=empty_input", file=sys.stderr)
            failed += 1
            continue

        # Dedup pre-check: hash before extracting. Skipping files at
        # this point saves the expensive sieve / LLM call.
        if dedup_threshold is not None:
            from sum_engine_internal.algorithms.minhash import signature_for_text
            sig = signature_for_text(text)
            duplicate_of: Optional[str] = None
            best_jaccard = 0.0
            for prior_path, prior_sig in accepted_signatures:
                j = sig.jaccard(prior_sig)
                if j > best_jaccard:
                    best_jaccard = j
                    if j >= dedup_threshold:
                        duplicate_of = prior_path
            if duplicate_of is not None:
                print(
                    f"sum: file={path} dedup_skipped "
                    f"jaccard={best_jaccard:.3f} duplicate_of={duplicate_of}",
                    file=sys.stderr,
                )
                deduplicated += 1
                continue

        try:
            if extractor == "sieve":
                from sum_engine_internal.algorithms.chunked_corpus import (
                    state_for_corpus,
                )
                state, triples = state_for_corpus(text, algebra, suppressed_notice=sys.stderr, notice_label=f"file={path}")
            else:
                triples = _extract(text, extractor, args.model)
                state = algebra.encode_chunk_state(list(triples))
        except Exception as e:  # noqa: BLE001 — surface ANY extraction failure
            print(
                f"sum: file={path} error=extraction_failed: {e!r}",
                file=sys.stderr,
            )
            failed += 1
            continue

        if not triples:
            print(
                f"sum: file={path} error=zero_triples "
                f"(input may be too short or hedged, or every sentence negated, conditional, a question or cross-clause)",
                file=sys.stderr,
            )
            failed += 1
            continue

        # Record the signature only AFTER successful extraction so
        # files that failed earlier guards (empty input, conversion
        # error) don't poison the dedup set.
        if dedup_threshold is not None:
            accepted_signatures.append((path, sig))

        bundle = codec.export_bundle(
            state,
            branch=args.branch,
            title=args.title,
        )
        bundle["sum_cli"] = {
            "extractor": extractor,
            "source_uri": source_uri,
            "source_path": path,
            "cli_version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "batch": True,
            # Omni-format pivot metadata (per file): see cmd_attest
            # for the verifier-replay contract.
            **format_sidecar,
        }
        # JSONL: compact, one line per record, no pretty-print.
        json.dump(bundle, sys.stdout)
        sys.stdout.write("\n")
        succeeded += 1
        if args.verbose:
            print(
                f"sum: file={path} ok triples={len(triples)} "
                f"digits={len(bundle['state_integer'])}",
                file=sys.stderr,
            )

    if args.verbose or failed or deduplicated:
        msg = f"sum: attest-batch done — {succeeded} succeeded, {failed} failed"
        if deduplicated:
            msg += f", {deduplicated} dedup_skipped"
        print(msg, file=sys.stderr)
    return 0 if failed == 0 else 1


# ─── verify ──────────────────────────────────────────────────────────

_SUPPORTED_CANONICAL_FORMAT = "1.0.0"
_SUPPORTED_PRIME_SCHEME = "sha256_64_v1"


def _verify_ed25519_bundle(bundle: dict) -> str:
    """Verify the embedded Ed25519 signature over the SUM payload line.

    Returns one of:
      * "absent"    — no Ed25519 fields present; nothing to verify.
      * "verified"  — signature validates against the embedded pubkey.
      * "invalid"   — fields are present but verification failed.

    Self-contained — no key lookup, no network. The bundle embeds the
    Ed25519 public key alongside its signature; a verifier needs only
    the public key's hex and the standard Ed25519 primitive.
    """
    pub_sig = bundle.get("public_signature")
    pub_key = bundle.get("public_key")
    if not pub_sig or not pub_key:
        return "absent"
    try:
        import base64

        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        sig_b64 = pub_sig.split(":", 1)[1]
        pub_b64 = pub_key.split(":", 1)[1]
        sig_bytes = base64.b64decode(sig_b64)
        pub_bytes = base64.b64decode(pub_b64)
        key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        payload = (
            f"{bundle['canonical_tome']}|"
            f"{bundle['state_integer']}|"
            f"{bundle['timestamp']}"
        ).encode("utf-8")
        key.verify(sig_bytes, payload)
        return "verified"
    except (InvalidSignature, Exception):
        return "invalid"


def _verify_hmac_bundle(bundle: dict, signing_key: Optional[str]) -> str:
    """Verify the HMAC-SHA256 signature over the SUM payload line.

    Returns one of:
      * "absent"    — no signature field present and no key supplied.
      * "missing"   — a key was supplied but the bundle carries no HMAC
                      signature. Callers MUST reject: supplying a key
                      asserts the bundle must carry that HMAC, and
                      accepting its absence lets an attacker strip the
                      HMAC and re-sign with their own Ed25519 key
                      (downgrade). Mirrors CanonicalCodec.import_bundle.
      * "skipped"   — field present but no --signing-key supplied.
      * "verified"  — field present and verifies under the supplied key.
      * "invalid"   — field present but does not verify.

    Truthful: "skipped" is not a pass. In --strict mode the caller
    must treat it as a failure. An empty key counts as no key, as in
    CanonicalCodec; a non-string signature is "invalid", not a crash.
    The CLI and MCP callers reject an explicitly empty key as a usage
    error before calling this helper.
    """
    if not signing_key:
        signing_key = None
    sig = bundle.get("signature")
    if not sig:
        return "missing" if signing_key is not None else "absent"
    if signing_key is None:
        return "skipped"
    if not isinstance(sig, str):
        return "invalid"
    import hashlib
    import hmac as _hmac

    payload = (
        f"{bundle['canonical_tome']}|"
        f"{bundle['state_integer']}|"
        f"{bundle['timestamp']}"
    ).encode("utf-8")
    expected = (
        "hmac-sha256:"
        + _hmac.new(signing_key.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    )
    return (
        "verified"
        if _hmac.compare_digest(
            expected.encode("utf-8"), sig.encode("utf-8", "surrogatepass")
        )
        else "invalid"
    )


def _build_verify_explanation(
    *,
    bundle: dict,
    axioms: int,
    ed25519_status: str,
    hmac_status: str,
    extraction: dict,
) -> dict:
    """Produce a ``sum.verify_explained.v1`` layered report.

    Companion to the destination design in
    ``docs/ZENITH_FRAMING_2026-05-16.md`` §5. Each verification
    dimension carries a status, a human-readable detail string, and
    an epistemic-status tag per ``docs/PROOF_BOUNDARY.md`` §5
    (``provable`` / ``certified`` / ``empirical-benchmark`` /
    ``not-asserted``).

    v1 surfaces what the existing verifier already checks; the
    forward-compat levers (source-evidence-coverage,
    semantic-preservation) are present with ``not-measured`` status
    when not applicable, so consumers can branch on them today and
    the doc stays stable when the underlying signals arrive.
    """
    # Cryptographic integrity — provable layer.
    if ed25519_status == "verified":
        crypto_status = "pass"
        crypto_detail = "Ed25519 signature verifies against embedded public key"
    elif ed25519_status == "absent" and hmac_status == "verified":
        crypto_status = "pass"
        crypto_detail = "HMAC signature verifies against caller-supplied key"
    elif ed25519_status == "absent" and hmac_status == "absent":
        crypto_status = "absent"
        crypto_detail = "no signatures present — integrity not cryptographically attested"
    else:
        crypto_status = "advisory"
        crypto_detail = f"ed25519={ed25519_status}, hmac={hmac_status}"

    # Canonical reconstruction — provable layer.
    canonical_status = "pass"  # we wouldn't reach this code on mismatch
    canonical_detail = (
        f"reconstruct(parse(canonical_tome)) = state_integer "
        f"({axioms} axioms parsed, state matches)"
    )

    # Axiom consistency: unsigned, and verify does not re-run z3.
    consistency_check = cc if isinstance(cc := bundle.get("axiom_consistency_check"), dict) else {}
    if consistency_check.get("consistent") is True:
        consistency_status = "advisory"
        consistency_detail = f"bundle states z3 consistent, n_predicates_checked={consistency_check.get('n_predicates_checked', 0)} (unsigned; verify does not re-run it)"
    elif consistency_check.get("consistent") is False:
        consistency_status = "advisory"
        consistency_detail = f"bundle states unsat_core: {consistency_check.get('unsat_core', [])} (unsigned; verify does not re-run it)"
    else:
        consistency_status = "absent"
        consistency_detail = "no usable axiom_consistency_check (absent, not an object, or no boolean consistent)"

    # Extraction provenance: from the unsigned sum_cli sidecar, not re-run.
    if extraction.get("verifiable") is True:
        ext_status = "verifiable"
        ext_detail = (
            f"unsigned sidecar states extractor={extraction.get('extractor')!r}, "
            f"a deterministic extractor; verify does not re-run it"
        )
    elif extraction.get("extractor"):
        ext_status = "advisory"
        ext_detail = (
            f"unsigned sidecar states extractor={extraction.get('extractor')!r}, "
            f"non-deterministic, not re-run; re-extraction may not reproduce the axiom set"
        )
    else:
        ext_status = "absent"
        ext_detail = "no extraction provenance in bundle"

    # Source evidence coverage — v1: not yet populated by attest, but
    # the layer is present for forward-compat. Transform receipts
    # surface this via source_chain_hash; bundles will surface it once
    # the evidence-chain layer is wired into sum attest.
    source_evidence_status = "absent"
    source_evidence_detail = (
        "bundle carries no source_chain_hash; "
        "evidence chain not bound to source byte ranges"
    )

    # Semantic preservation — empirical-benchmark layer. Not measured
    # at verify-time; the slider bench (docs/SLIDER_CONTRACT.md)
    # measures it per-rendering. Present here so future tooling can
    # populate when a bench receipt is available.
    semantic_status = "not_measured"
    semantic_detail = (
        "verify does not measure semantic preservation; "
        "see docs/SLIDER_CONTRACT.md for the per-axis benchmark contract"
    )

    # Truth of content — explicitly not-asserted. The whole point of
    # the proof-boundary discipline.
    truth_status = "not_asserted"
    truth_detail = (
        "verify attests the issuer signed this bundle. It does NOT "
        "attest factual truth of the content. See "
        "docs/PROOF_BOUNDARY.md §5."
    )

    # Recommended action — synthesised from the above.
    if crypto_status == "pass":
        recommended = (
            "the signature and canonical reconstruction check out; the "
            "extractor and consistency fields are unsigned, so treat them "
            "as the bundle's claims; NOT safe as factual authority without "
            "independent verification"
        )
    elif crypto_status == "absent":
        recommended = (
            "bundle has no cryptographic attestation; treat as "
            "advisory only; re-attest with a signing key before "
            "downstream consumers rely on it"
        )
    else:
        recommended = "review the per-check details above before reuse"

    # Known gaps — surface the things this verifier specifically does
    # NOT prove, so the consumer doesn't infer more than is true.
    known_gaps = [
        "Truth of content (not asserted; verify is signature + reconstruction)",
        "Source evidence coverage (no source_chain binding in this bundle)",
        "Semantic preservation (not measured at verify-time; see slider bench)",
    ]
    known_gaps.append(
        "No extraction provenance in the bundle" if ext_status == "absent"
        else "Extraction provenance is the unsigned sidecar's claim; verify does not re-run the extractor"
    )
    if crypto_status == "absent":
        known_gaps.append(
            "No cryptographic signature (bundle authorship not attested)"
        )

    return {
        "schema": "sum.verify_explained.v1",
        # As the exit code: no check failed (an unchecked HMAC is advisory).
        "verified": crypto_status in ("pass", "absent", "advisory"),
        "checks": {
            "cryptographic_integrity": {
                "status": crypto_status,
                "detail": crypto_detail,
                "epistemic_status": "provable",
            },
            "canonical_reconstruction": {
                "status": canonical_status,
                "detail": canonical_detail,
                "epistemic_status": "provable",
            },
            "axiom_consistency": {
                "status": consistency_status,
                "detail": consistency_detail,
                "epistemic_status": "not-asserted",
            },
            "extraction_provenance": {
                "status": ext_status,
                "detail": ext_detail,
                "epistemic_status": "not-asserted",
            },
            "source_evidence_coverage": {
                "status": source_evidence_status,
                "detail": source_evidence_detail,
                "epistemic_status": "not-asserted",
            },
            "semantic_preservation": {
                "status": semantic_status,
                "detail": semantic_detail,
                "epistemic_status": "empirical-benchmark",
            },
            "truth_of_content": {
                "status": truth_status,
                "detail": truth_detail,
                "epistemic_status": "not-asserted",
            },
        },
        "known_gaps": known_gaps,
        "recommended_action": recommended,
    }


def cmd_verify(args: argparse.Namespace) -> int:
    # An explicitly empty key is a usage error, not "no key": it is what
    # `--signing-key "$UNSET_VAR"` produces, and silently falling back to
    # Ed25519-only (embedded-key) verification would drop the HMAC
    # requirement the caller asked for.
    if args.signing_key is not None and not args.signing_key:
        print(
            "sum: --signing-key is empty; pass the HMAC key, or omit the "
            "flag to verify without HMAC",
            file=sys.stderr,
        )
        return 2
    try:
        raw = _read_input(args.input)
    except OSError as e:
        # Documented contract: 2 = malformed/unreadable input, 1 = a
        # verification failure. A missing file must not read as "tampered".
        print(f"sum: cannot read input: {e}", file=sys.stderr)
        return 2
    try:
        bundle = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"sum: bundle is not valid JSON: {e}", file=sys.stderr)
        return 2

    # Required fields per the Phase 16 ABI.
    if (rc := shape_error(bundle, "bundle")):
        return rc
    for field in ("canonical_tome", "state_integer", "canonical_format_version"):
        if field not in bundle:
            print(f"sum: bundle missing required field: {field}", file=sys.stderr)
            return 2

    if bundle["canonical_format_version"] != _SUPPORTED_CANONICAL_FORMAT:
        print(
            f"sum: unsupported canonical_format_version "
            f"{bundle['canonical_format_version']!r} "
            f"(this CLI speaks {_SUPPORTED_CANONICAL_FORMAT})",
            file=sys.stderr,
        )
        return 2

    # Prime-scheme gate: the reconstruction below assumes sha256_64_v1. A
    # bundle under any other scheme would factor differently and silently
    # produce a state-integer mismatch. Reject up front with a clear
    # pointer rather than let the error surface as "state integer mismatch".
    declared_scheme = bundle.get("prime_scheme", _SUPPORTED_PRIME_SCHEME)
    if declared_scheme != _SUPPORTED_PRIME_SCHEME:
        print(
            f"sum: unsupported prime_scheme {declared_scheme!r} "
            f"(this CLI speaks {_SUPPORTED_PRIME_SCHEME}). "
            f"See docs/PROOF_BOUNDARY.md for the active scheme registry.",
            file=sys.stderr,
        )
        return 2

    # Signature verification runs BEFORE reconstruction — a forged bundle
    # with a valid-looking tome but mismatched signatures should fail on
    # the cryptographic gate first, before we spend CPU on factoring.
    ed25519_status = _verify_ed25519_bundle(bundle)
    hmac_status = _verify_hmac_bundle(bundle, args.signing_key)

    if ed25519_status == "invalid":
        print(
            "sum: ✗ Ed25519 signature invalid — "
            "bundle content does not match the embedded public key",
            file=sys.stderr,
        )
        return 1
    if hmac_status == "invalid":
        print(
            "sum: ✗ HMAC signature invalid — "
            "bundle tampered or signed with a different key",
            file=sys.stderr,
        )
        return 1
    if hmac_status == "missing":
        print(
            "sum: ✗ --signing-key supplied but the bundle carries no HMAC "
            "signature — refusing a possibly stripped (downgraded) bundle",
            file=sys.stderr,
        )
        return 1
    if args.strict:
        if ed25519_status == "absent" and hmac_status == "absent":
            print(
                "sum: ✗ --strict: no signatures present to verify",
                file=sys.stderr,
            )
            return 1
        if hmac_status == "skipped":
            print(
                "sum: ✗ --strict: HMAC signature present but no --signing-key supplied",
                file=sys.stderr,
            )
            return 1

    # Reconstruct the state integer from the canonical tome lines — same
    # logic verify.js runs in Node, same bytes Python produces. The state is
    # the LCM of the axioms' primes, which (distinct axioms get distinct
    # primes) is the product of the distinct primes; folding math.lcm was
    # quadratic in the axiom count.
    import re
    from sum_engine_internal.algorithms.semantic_arithmetic import GodelStateAlgebra
    from sum_engine_internal.infrastructure.big_int import decimal_to_int, product_of

    algebra = GodelStateAlgebra()  # type: ignore[no-untyped-call]
    pattern = re.compile(r"^The (\S+) (\S+) (.+)\.$")
    primes = set()
    axioms = 0
    parsed_triples: list[tuple[str, str, str]] = []
    for line in bundle["canonical_tome"].splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        subj, pred, obj = match.group(1), match.group(2), match.group(3)
        primes.add(algebra.get_or_mint_prime(subj, pred, obj))
        axioms += 1
        parsed_triples.append((subj, pred, obj))
    state = product_of(primes)

    claimed_state_str = bundle["state_integer"]
    try:
        claimed_state = decimal_to_int(claimed_state_str)
    except ValueError:
        print(f"sum: state_integer is not an integer: {claimed_state_str!r}", file=sys.stderr)
        return 2

    expected_count = bundle.get("axiom_count")
    if expected_count is not None and axioms != expected_count:
        print(
            f"sum: ✗ axiom count mismatch (parsed {axioms}, claimed {expected_count})",
            file=sys.stderr,
        )
        return 1

    if state != claimed_state:
        got_str = str(state)
        # Show both ends: low-order tampering leaves long identical
        # prefixes, which made the old prefix-only message look
        # self-contradictory.
        def _abbrev(s: str) -> str:
            return s if len(s) <= 28 else f"{s[:16]}…{s[-8:]}"
        print(
            f"sum: ✗ state integer mismatch: "
            f"claimed {_abbrev(claimed_state_str)} ({len(claimed_state_str)} digits), "
            f"reconstructed {_abbrev(got_str)} ({len(got_str)} digits)",
            file=sys.stderr,
        )
        return 1

    # The `axioms` key is a convenience mirror written at attest time so
    # downstream transforms (`sum transform apply compose`) can consume
    # the bundle without re-parsing canonical_tome. The signature covers
    # canonical_tome|state_integer|timestamp — NOT the mirror — so a
    # verified bundle with a silently edited mirror would green-light
    # data that compose then trusts. Cross-check it against the tome.
    mirror = bundle.get("axioms")
    if mirror is not None:
        try:
            mirror_triples = [
                (str(a["subject"]), str(a["predicate"]), str(a["object"]))
                for a in mirror
            ]
        except (TypeError, KeyError, IndexError):
            print(
                "sum: ✗ axioms mirror is malformed "
                "(expected a list of {subject, predicate, object} objects)",
                file=sys.stderr,
            )
            return 1
        if sorted(mirror_triples) != sorted(parsed_triples):
            print(
                "sum: ✗ axioms mirror does not match canonical_tome — the "
                "unsigned convenience copy was modified after attest "
                "(downstream compose would consume the modified copy)",
                file=sys.stderr,
            )
            return 1

    # Extraction provenance — closes the THREAT_MODEL.md §3.3
    # "signed ≠ true" visibility gap. The signature proves the
    # canonical tome maps to the state integer; it does NOT prove
    # the axioms are factually correct, and it does NOT prove
    # re-extraction would be reproducible. Surfacing the extractor
    # as a first-class verify-output field lets a downstream
    # consumer branch on `extraction.verifiable` without parsing
    # the sum_cli sidecar by hand.
    sidecar = bundle.get("sum_cli") if isinstance(bundle.get("sum_cli"), dict) else None
    extractor = sidecar.get("extractor") if sidecar else None
    extraction = {
        "extractor": extractor,                      # "sieve" | "llm" | None
        "verifiable": extractor == "sieve",          # deterministic re-extraction
        "source": "sum_cli sidecar" if sidecar else "absent",
    }

    # ── --explain: layered per-dimension report ─────────────────────────
    # Productizes the proof-boundary discipline as user-visible output.
    # Each check carries: status (pass/advisory/absent/...) + detail +
    # epistemic_status (provable / certified / empirical-benchmark /
    # not-asserted). See docs/ZENITH_FRAMING_2026-05-16.md §5 for the
    # destination design.
    if getattr(args, "explain", False):
        explained = _build_verify_explanation(
            bundle=bundle,
            axioms=axioms,
            ed25519_status=ed25519_status,
            hmac_status=hmac_status,
            extraction=extraction,
        )
        json.dump(explained, sys.stdout, indent=2 if args.pretty else None)
        sys.stdout.write("\n")
        from sum_cli.audit_log import emit_audit_event
        emit_audit_event("verify", {
            "ok": True,
            "axiom_count": axioms,
            "state_integer_digits": len(claimed_state_str),
            "branch": bundle.get("branch", "main"),
            "signatures": {"hmac": hmac_status, "ed25519": ed25519_status},
            "extraction": extraction,
            "explain": True,
        })
        return 0

    # Machine-readable success payload on stdout; human message on stderr.
    result = {
        "ok": True,
        "axioms": axioms,
        "state_integer_digits": len(claimed_state_str),
        "branch": bundle.get("branch", "main"),
        "bundle_version": bundle.get("bundle_version", "unknown"),
        "signatures": {"hmac": hmac_status, "ed25519": ed25519_status},
        "extraction": extraction,
    }
    json.dump(result, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    marks = f"hmac={hmac_status}, ed25519={ed25519_status}"
    if extractor:
        verif = "verifiable" if extraction["verifiable"] else "advisory"
        marks += f", extractor={extractor} ({verif})"
    print(
        f"sum: ✓ verified {axioms} axiom(s), state integer matches ({marks})",
        file=sys.stderr,
    )

    from sum_cli.audit_log import emit_audit_event
    emit_audit_event("verify", {
        "ok": True,
        "axiom_count": axioms,
        "state_integer_digits": len(claimed_state_str),
        "branch": bundle.get("branch", "main"),
        "signatures": {"hmac": hmac_status, "ed25519": ed25519_status},
        "extraction": extraction,
    })
    return 0


# ─── render ──────────────────────────────────────────────────────────
#
# The inverse of `sum attest`. Reads a CanonicalBundle, parses its
# triples back from the canonical tome, and re-emits a tome under
# explicit slider control. Closes the "tags ↔ tomes" symmetry from
# the shell — the engine and the Worker have always supported it,
# the CLI did not until now.
#
# Two paths:
#
#   local (default)
#     Only the density slider is honoured. Non-density axes default
#     to 0.5 (neutral); any deviation requires the LLM extrapolator
#     and is rejected with an actionable error pointing at
#     --use-worker. Output is the deterministic canonical tome with
#     the slider header recorded above the body, matching what
#     `generate_controlled` writes in-process.
#
#   --use-worker URL
#     POSTs {triples, slider_position} to <URL>/api/render and
#     returns the LLM-conditioned tome plus the signed render_receipt
#     (sum.render_receipt.v1). Uses urllib so no new runtime
#     dependency. Errors from the Worker (network, non-2xx, malformed
#     response) surface on stderr with a non-zero exit.
#
# Default stdout is the tome text only — symmetric with `sum attest`'s
# JSON-on-stdout default for its own native artefact. `--json` returns
# a structured envelope (`{tome, sliders, mode, render_receipt?}`) for
# callers that need the receipt. `--output` writes the tome text to a
# file regardless of `--json`.

_TOME_LINE_RE_RENDER = None  # lazy-compiled below in _parse_tome_triples


def _parse_tome_triples(canonical_tome: str) -> list[tuple[str, str, str]]:
    """Parse `The S P O.` lines from a canonical tome back into triples.

    Same regex `cmd_verify` uses for state reconstruction, kept private
    here so the render path stays independent of verify's import graph.
    Lines that don't match the canonical pattern are ignored — the tome
    may include header lines (`@canonical_version: ...`, `# Title`,
    `## Subject`) that are not axioms.
    """
    global _TOME_LINE_RE_RENDER
    if _TOME_LINE_RE_RENDER is None:
        import re
        _TOME_LINE_RE_RENDER = re.compile(r"^The (\S+) (\S+) (.+)\.$")
    triples: list[tuple[str, str, str]] = []
    for line in canonical_tome.splitlines():
        match = _TOME_LINE_RE_RENDER.match(line.strip())
        if match:
            triples.append((match.group(1), match.group(2), match.group(3)))
    return triples


def _post_render_to_worker(
    worker_url: str,
    triples: list[tuple[str, str, str]],
    sliders_dict: dict,
) -> dict:
    """POST to <worker_url>/api/render and return the parsed JSON.

    Pure-stdlib (urllib) so the CLI gains no new runtime dep. Raises
    RuntimeError with an actionable message on network / HTTP / JSON
    error; the caller surfaces it on stderr and returns non-zero.
    """
    import urllib.error
    import urllib.request

    base = worker_url.rstrip("/")
    endpoint = f"{base}/api/render"
    payload = json.dumps({
        "triples": [list(t) for t in triples],
        "slider_position": sliders_dict,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "content-type": "application/json",
            # Cloudflare in front of hosted Workers (incl. the
            # default sum-demo.ototao.workers.dev) rejects the
            # default Python urllib User-Agent with HTTP 403 /
            # error 1010. Identify ourselves as a known scripted
            # client so the request passes the bot-detection layer.
            "user-agent": f"sum-cli/{__version__} (+https://github.com/OtotaO/SUM)",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        # The Worker returns {"error": "..."} on documented failures.
        try:
            err_body = e.read().decode("utf-8")
        except Exception:
            err_body = ""
        raise RuntimeError(
            f"worker {endpoint} returned HTTP {e.code}: {err_body or e.reason}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"worker {endpoint} unreachable: {e.reason}") from e

    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"worker {endpoint} returned non-JSON body: {body[:200]!r} ({e})"
        ) from e


def cmd_render(args: argparse.Namespace) -> int:
    raw = _read_input(args.input)
    try:
        bundle = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"sum: bundle is not valid JSON: {e}", file=sys.stderr)
        return 2

    for field in ("canonical_tome", "canonical_format_version"):
        if field not in bundle:
            print(f"sum: bundle missing required field: {field}", file=sys.stderr)
            return 2

    if bundle["canonical_format_version"] != _SUPPORTED_CANONICAL_FORMAT:
        print(
            f"sum: unsupported canonical_format_version "
            f"{bundle['canonical_format_version']!r} "
            f"(this CLI speaks {_SUPPORTED_CANONICAL_FORMAT})",
            file=sys.stderr,
        )
        return 2

    triples = _parse_tome_triples(bundle["canonical_tome"])
    if not triples:
        print(
            "sum: bundle's canonical_tome contains zero parseable axiom lines. "
            "Nothing to render.",
            file=sys.stderr,
        )
        return 3

    # Build TomeSliders early so out-of-range values fail fast with a
    # consistent error message before we touch the algebra or network.
    from sum_engine_internal.ensemble.tome_sliders import TomeSliders

    try:
        sliders = TomeSliders(
            density=args.density,
            length=args.length,
            formality=args.formality,
            audience=args.audience,
            perspective=args.perspective,
        )
    except ValueError as e:
        print(f"sum: invalid slider value: {e}", file=sys.stderr)
        return 2

    sliders_dict = {
        "density": sliders.density,
        "length": sliders.length,
        "formality": sliders.formality,
        "audience": sliders.audience,
        "perspective": sliders.perspective,
    }

    # ── Worker path ──────────────────────────────────────────────────
    if args.use_worker:
        try:
            response = _post_render_to_worker(args.use_worker, triples, sliders_dict)
        except RuntimeError as e:
            print(f"sum: {e}", file=sys.stderr)
            return 1

        tome_text = response.get("tome", "")
        if not isinstance(tome_text, str) or not tome_text:
            print(
                "sum: worker response missing or empty 'tome' field",
                file=sys.stderr,
            )
            return 1

        envelope = {
            "tome": tome_text,
            "sliders": sliders_dict,
            "mode": "worker",
            "worker_url": args.use_worker,
        }
        # Surface the worker's render-time metadata so the JSON envelope
        # is self-describing for downstream consumers (cache_status,
        # drift, render_id, the signed receipt). All optional.
        for key in (
            "render_receipt",
            "render_id",
            "drift",
            "cache_status",
            "llm_calls_made",
            "wall_clock_ms",
            "quantized_sliders",
            "triples_used",
        ):
            if key in response:
                envelope[key] = response[key]

        return _emit_render_output(envelope, args)

    # ── Local deterministic path ─────────────────────────────────────
    if sliders.requires_extrapolator():
        non_neutral = [
            f"{name}={getattr(sliders, name)}"
            for name in ("length", "formality", "audience", "perspective")
            if abs(getattr(sliders, name) - 0.5) > 1e-9
        ]
        print(
            "sum: non-neutral LLM-conditioned axes ("
            + ", ".join(non_neutral)
            + ") require an LLM extrapolator. The local CLI render path "
            "actions only the density slider. Either:\n"
            "  • drop the affected sliders to 0.5 (neutral) for a "
            "deterministic local render, or\n"
            "  • pass --use-worker https://sum-demo.ototao.workers.dev to render via "
            "the hosted Worker (returns a signed render_receipt).",
            file=sys.stderr,
        )
        return 2

    from sum_engine_internal.algorithms.semantic_arithmetic import GodelStateAlgebra
    from sum_engine_internal.ensemble.tome_generator import AutoregressiveTomeGenerator

    algebra = GodelStateAlgebra()  # type: ignore[no-untyped-call]
    from sum_engine_internal.infrastructure.big_int import product_of

    # The LCM of the primes: the product of the distinct ones (see cmd_verify).
    state = product_of({algebra.get_or_mint_prime(s, p, o) for s, p, o in triples})

    tome_generator = AutoregressiveTomeGenerator(algebra)
    tome_text = tome_generator.generate_controlled(
        state, sliders=sliders, title=args.title,
    )

    envelope = {
        "tome": tome_text,
        "sliders": sliders_dict,
        "mode": "local-deterministic",
        "axiom_count_input": len(triples),
        "title": args.title,
    }
    return _emit_render_output(envelope, args)


def _emit_render_output(envelope: dict, args: argparse.Namespace) -> int:
    """Write the rendered tome to --output (or stdout) and emit either
    plain text or the JSON envelope on stdout depending on --json.

    Both flags compose: `--output tome.md --json` writes the tome text
    to tome.md AND prints the JSON envelope to stdout, so a caller can
    keep the receipt while persisting the prose. Without --json the
    JSON envelope is discarded after extraction.
    """
    tome_text = envelope["tome"]

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(tome_text)
                if not tome_text.endswith("\n"):
                    f.write("\n")
        except OSError as e:
            print(f"sum: cannot write --output {args.output!r}: {e}", file=sys.stderr)
            return 1

    if args.json:
        json.dump(envelope, sys.stdout, indent=2 if args.pretty else None)
        sys.stdout.write("\n")
    elif not args.output:
        # Default path: tome text on stdout, no metadata. Matches the
        # `sum render < bundle.json > tome.md` pipeline shape.
        sys.stdout.write(tome_text)
        if not tome_text.endswith("\n"):
            sys.stdout.write("\n")

    if args.verbose:
        kind = envelope.get("mode", "unknown")
        msg = f"sum: rendered {len(tome_text)} chars via mode={kind}"
        if "render_receipt" in envelope:
            kid = envelope["render_receipt"].get("kid", "?")
            msg += f", receipt kid={kid}"
        print(msg, file=sys.stderr)

    from sum_cli.audit_log import emit_audit_event
    audit_payload: dict = {
        "mode": envelope.get("mode"),
        "axiom_count_input": envelope.get("axiom_count_input"),
        "tome_chars": len(tome_text),
        "sliders": envelope.get("sliders"),
    }
    if "render_receipt" in envelope:
        receipt = envelope["render_receipt"]
        audit_payload["render_receipt_kid"] = receipt.get("kid")
        audit_payload["render_receipt_schema"] = receipt.get("schema")
        audit_payload["worker_url"] = envelope.get("worker_url")
    emit_audit_event("render", audit_payload)
    return 0


# ─── resolve ─────────────────────────────────────────────────────────

def cmd_resolve(args: argparse.Namespace) -> int:
    import asyncio
    from sum_engine_internal.infrastructure.akashic_ledger import AkashicLedger

    ledger = AkashicLedger(db_path=args.db)
    record = asyncio.run(ledger.get_provenance_record(args.prov_id))
    if record is None:
        print(f"sum: prov_id {args.prov_id!r} not found in {args.db}", file=sys.stderr)
        return 1

    payload = record.to_dict() if hasattr(record, "to_dict") else dict(record.__dict__)
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


# ─── ledger ──────────────────────────────────────────────────────────
#
# Agentic-first introspection for an AkashicLedger. An agent that wants to
# know "what's in this ledger?" without already having a prov_id in hand
# previously had no answer — resolve looked up by id, and no other command
# enumerated. These three subcommands fill that gap: list (NDJSON rows),
# stats (one-shot summary), head (current state integer per branch).
#
# Output discipline: one JSON object per line (NDJSON) for list, a single
# pretty-printed JSON object for stats and head. Agents can pipe list
# into jq / jsonl tooling; humans can read stats / head directly.

def _open_ledger_or_exit(db_path: str):
    """Sanity-check the ledger path. Exit 2 with a clear message if the
    file does not exist — the ledger auto-creates tables on __init__,
    so "opening" a nonexistent path would silently make a new empty
    database, which is almost never what an agent introspecting a
    ledger wants."""
    from pathlib import Path

    from sum_engine_internal.infrastructure.akashic_ledger import AkashicLedger

    if not Path(db_path).exists():
        print(
            f"sum: ledger not found at {db_path}. "
            f"Mint one with: sum attest --ledger {db_path} < prose.txt",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return AkashicLedger(db_path=db_path)


def cmd_ledger_list(args: argparse.Namespace) -> int:
    """Enumerate prov_ids with their linked axiom_keys and evidence spans.

    Output: NDJSON (one record per line). --axiom filters to a single
    axiom_key; --since takes a date or date-time and keeps records
    at or after that instant (no offset means UTC); --limit caps the rows
    that pass both. Filters combine with AND (sum_cli/_ledger_list.py).
    """
    _open_ledger_or_exit(args.db)
    from sum_cli._ledger_list import emit_rows
    return emit_rows(args)


def cmd_ledger_stats(args: argparse.Namespace) -> int:
    """Emit a one-shot summary of the ledger's state."""
    import asyncio
    import sqlite3

    ledger = _open_ledger_or_exit(args.db)

    with sqlite3.connect(args.db) as conn:
        total_prov, = conn.execute(
            "SELECT COUNT(*) FROM provenance_records"
        ).fetchone()
        distinct_axioms, = conn.execute(
            "SELECT COUNT(DISTINCT axiom_key) FROM axiom_provenance"
        ).fetchone()
        # Pull min/max timestamp across the stored JSON; SQLite cannot
        # index inside JSON blobs without a generated column, so we
        # accept the scan — ledger introspection is not a hot path.
        ts_rows = conn.execute(
            "SELECT record_json FROM provenance_records"
        ).fetchall()

    timestamps = [
        json.loads(r[0]).get("timestamp", "") for r in ts_rows
        if r[0]
    ]
    from sum_cli._ledger_list import earliest_and_latest
    earliest, latest = earliest_and_latest(timestamps)

    chain_tip = asyncio.run(ledger.get_chain_tip())
    branch_heads = asyncio.run(ledger.load_branch_heads())
    # Size in digits, not the integer itself (branch heads get huge and
    # an agent parsing JSON does not want a megabyte integer inline).
    branches = {
        name: {"state_integer_digits": len(str(state_int))}
        for name, state_int in branch_heads.items()
    }

    out = {
        "db_path": args.db,
        "provenance_records_total": total_prov,
        "distinct_axiom_keys": distinct_axioms,
        "earliest_timestamp": earliest,
        "latest_timestamp": latest,
        "chain_tip_hash": chain_tip,
        "branches": branches,
    }
    json.dump(out, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0


def cmd_ledger_head(args: argparse.Namespace) -> int:
    """Emit current state integer for one branch (if --branch) or all."""
    import asyncio

    ledger = _open_ledger_or_exit(args.db)
    heads = asyncio.run(ledger.load_branch_heads())
    if args.branch:
        state = heads.get(args.branch)
        if state is None:
            print(
                f"sum: branch {args.branch!r} not found in {args.db}. "
                f"Known branches: {sorted(heads)}",
                file=sys.stderr,
            )
            return 1
        out = {"branch": args.branch, "state_integer": str(state)}
    else:
        # String-encode every branch's state integer to avoid JSON
        # int-precision loss for agents whose parsers use doubles.
        out = {
            "branches": {
                name: {"state_integer": str(state)}
                for name, state in heads.items()
            }
        }
    json.dump(out, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0


# ─── inspect ─────────────────────────────────────────────────────────
#
# Fast, crypto-free read of a bundle's structural shape. Answers "what
# does this bundle contain?" without running Ed25519 verification,
# re-deriving primes, or reconstructing the state integer — useful when
# an agent wants to route based on bundle attributes before deciding
# whether to pay the full verify cost.

def cmd_inspect(args: argparse.Namespace) -> int:
    raw = _read_input(args.input)
    try:
        b = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"sum: bundle is not valid JSON: {e}", file=sys.stderr)
        return 2
    if (rc := shape_error(b, "inspect")):
        return rc

    # Count axioms by parsing the canonical tome's line structure — same
    # regex verify uses, but we do not build primes or check the state.
    import re
    line_re = re.compile(r"^The (\S+) (\S+) (.+)\.$")
    tome = b.get("canonical_tome", "")
    axiom_lines = [
        line for line in tome.splitlines()
        if line_re.match(line.strip())
    ]

    state_str = b.get("state_integer", "")
    signatures = {
        "hmac_present": bool(b.get("signature")),
        "ed25519_present": bool(b.get("public_signature") and b.get("public_key")),
    }

    out = {
        "bundle_version": b.get("bundle_version"),
        "canonical_format_version": b.get("canonical_format_version"),
        "prime_scheme": b.get("prime_scheme", "sha256_64_v1"),
        "branch": b.get("branch"),
        "timestamp": b.get("timestamp"),
        "is_delta": bool(b.get("is_delta", False)),
        "axiom_count_claimed": b.get("axiom_count"),
        "axiom_count_parsed": len(axiom_lines),
        "state_integer_digits": len(state_str),
        "signatures": signatures,
        # Surface sum_cli sidecar if present — agents want to know
        # whether a bundle carries provenance refs without digging.
        "sum_cli": b.get("sum_cli"),
    }
    json.dump(out, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0


# ─── schema ──────────────────────────────────────────────────────────
#
# Print JSON Schema for each output shape. Agents validating SUM output
# programmatically previously had to reverse-engineer the shape from
# prose docs; these schemas are the ground truth.

_BUNDLE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/OtotaO/SUM/schemas/canonical-bundle.json",
    "title": "CanonicalBundle",
    "description": "A self-contained, optionally-signed SUM knowledge transport unit.",
    "type": "object",
    "required": [
        "bundle_version", "canonical_format_version", "branch",
        "axiom_count", "canonical_tome", "state_integer", "timestamp",
    ],
    "properties": {
        "bundle_version": {"type": "string", "examples": ["1.1.0"]},
        "canonical_format_version": {"type": "string", "examples": ["1.0.0"]},
        "branch": {"type": "string"},
        "axiom_count": {"type": "integer", "minimum": 0},
        "canonical_tome": {
            "type": "string",
            "description": "Markdown-ish rendering with `The S P O.` lines, one axiom per line.",
        },
        "state_integer": {
            "type": "string",
            "description": "Decimal-encoded Gödel state integer (string, not number, to preserve precision).",
            "pattern": "^[0-9]+$",
        },
        "state_integer_hex": {"type": "string", "pattern": "^0x[0-9a-f]+$"},
        "timestamp": {"type": "string", "format": "date-time"},
        "prime_scheme": {"type": "string", "enum": ["sha256_64_v1", "sha256_128_v2"]},
        "is_delta": {"type": "boolean"},
        "signature": {
            "type": "string",
            "pattern": "^hmac-sha256:[0-9a-f]{64}$",
            "description": "Optional HMAC-SHA256 over {tome|state|timestamp}.",
        },
        "public_signature": {
            "type": "string",
            "pattern": "^ed25519:.+$",
            "description": "Optional Ed25519 signature (base64) over {tome|state|timestamp}.",
        },
        "public_key": {
            "type": "string",
            "pattern": "^ed25519:.+$",
            "description": "Optional embedded Ed25519 public key (base64).",
        },
        "sum_cli": {
            "type": "object",
            "description": "Non-normative sidecar from the sum CLI: extractor, source_uri, prov_ids, cli_version.",
            "additionalProperties": True,
        },
    },
    "additionalProperties": True,
}

_PROVENANCE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/OtotaO/SUM/schemas/provenance-record.json",
    "title": "ProvenanceRecord",
    "description": "Byte-level evidence that a given axiom was extracted from a specific source span by a specific extractor.",
    "type": "object",
    "required": ["source_uri", "byte_start", "byte_end", "extractor_id", "timestamp", "text_excerpt"],
    "properties": {
        "source_uri": {
            "type": "string",
            "description": "sha256:<64-hex>, doi:, https://, or urn:sum:source:.",
        },
        "byte_start": {"type": "integer", "minimum": 0},
        "byte_end": {"type": "integer", "minimum": 1},
        "extractor_id": {"type": "string", "examples": ["sum.sieve:deterministic_v2"]},
        "timestamp": {"type": "string", "format": "date-time"},
        "text_excerpt": {"type": "string", "maxLength": 1024},
        "schema_version": {"type": "string", "examples": ["1.0.0"]},
    },
    "additionalProperties": False,
}

_CREDENTIAL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/OtotaO/SUM/schemas/verifiable-credential.json",
    "title": "VerifiableCredential 2.0 (eddsa-jcs-2022)",
    "description": "W3C VC 2.0 credential shape SUM emits via sign_credential. Not a complete VC 2.0 schema — just the subset SUM produces.",
    "type": "object",
    "required": ["@context", "type", "issuer", "credentialSubject", "proof"],
    "properties": {
        "@context": {"type": "array", "items": {"type": "string"}},
        "type": {"type": "array", "items": {"type": "string"}},
        "issuer": {"type": "string", "description": "did:key:, did:web:, or https://"},
        "validFrom": {"type": "string", "format": "date-time"},
        "credentialSubject": {"type": "object"},
        "proof": {
            "type": "object",
            "required": ["type", "cryptosuite", "verificationMethod", "proofPurpose", "proofValue"],
            "properties": {
                "type": {"const": "DataIntegrityProof"},
                "cryptosuite": {"const": "eddsa-jcs-2022"},
                "verificationMethod": {"type": "string"},
                "proofPurpose": {"const": "assertionMethod"},
                "proofValue": {"type": "string", "description": "Multibase base58btc-encoded Ed25519 signature."},
                "created": {"type": "string", "format": "date-time"},
            },
        },
    },
    "additionalProperties": True,
}

_SCHEMA_BY_NAME = {
    "bundle": _BUNDLE_SCHEMA,
    "provenance": _PROVENANCE_SCHEMA,
    "credential": _CREDENTIAL_SCHEMA,
}


def cmd_schema(args: argparse.Namespace) -> int:
    schema = _SCHEMA_BY_NAME.get(args.shape)
    if schema is None:
        print(
            f"sum: unknown schema {args.shape!r}. Known: "
            f"{sorted(_SCHEMA_BY_NAME)}",
            file=sys.stderr,
        )
        return 2
    json.dump(schema, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


# ─── compliance ──────────────────────────────────────────────────────
#
# Per-regime validators consuming sum.audit_log.v1. The audit log is
# regime-agnostic substrate; ``sum compliance check`` is the actionable
# layer that turns it into a pass/fail verdict for a specific regime.
# Exit code 0 when ok=true, 1 otherwise — pipe-friendly for CI gates.

_COMPLIANCE_REGIMES: dict[str, str] = {
    "eu-ai-act-article-12": (
        "EU AI Act (Regulation (EU) 2024/1689) Article 12 — record-"
        "keeping for high-risk AI systems. Pins per-row traceability "
        "fields (timestamp, operation, cli_version), schema, and "
        "operation-specific anchors (source_uri / axiom_count / "
        "state_integer_digits / mode)."
    ),
    "gdpr-article-30": (
        "GDPR (Regulation (EU) 2016/679) Article 30 — Records of "
        "Processing Activities. Pins the per-row floor enabling Art "
        "30 reporting (schema, timestamp, ISO-8601-UTC parseability, "
        "processing-category indicator, processor identity). The "
        "controller separately maintains record-set-scope metadata "
        "(Art 30(1)(a)–(g) controller name, purposes, categories, "
        "recipients, transfers, retention, security measures) "
        "out-of-band; this validator does not pin those."
    ),
    "hipaa-164-312-b": (
        "HIPAA Security Rule 45 CFR § 164.312(b) — Audit Controls "
        "(Technical Safeguards). Pins the per-row form requirements "
        "for an audit recording that supports examination of "
        "activity (schema, timestamp, ISO-8601-UTC, activity type, "
        "system component identification, per-operation examination "
        "anchors). Deployment-scope obligations — auditor function, "
        "retention, ePHI inventory — live outside this validator."
    ),
    "iso-27001-8-15": (
        "ISO/IEC 27001:2022 Annex A.8.15 — Logging. Pins the per-"
        "row form floor an audit log must satisfy for the recording "
        "to count as a 'produced' log under A.8.15 (schema, "
        "timestamp, ISO-8601-UTC, activity, system component). The "
        "'stored', 'protected', 'analysed' verbs map to deployment-"
        "scope obligations (file-system policy, access control, "
        "SIEM integration) outside this validator."
    ),
    "soc-2-cc-7-2": (
        "SOC 2 Trust Services Criteria CC7.2 — System Operations. "
        "Pins the per-row form floor required to enable the "
        "monitoring criterion (schema, timestamp, ISO-8601-UTC, "
        "activity classification, system component identification). "
        "The detection / monitoring / analysis activities themselves "
        "(SIEM rules, alert routing, oncall rotations) live at "
        "deployment scope outside this validator."
    ),
    "pci-dss-4-req-10": (
        "PCI DSS v4.0 Requirement 10 — Log and Monitor All Access "
        "to System Components and Cardholder Data. Pins per-row "
        "content visible in audit_log.v1 against Req 10.2.2 (event "
        "content) plus 10.6 (consistent time): schema, timestamp, "
        "ISO-8601-UTC, event type, origination, event-content "
        "completeness. NOT pinned: 10.1 organisational policies; "
        "10.2.1.* specific event-type coverage; 10.2.2 user "
        "identification (audit_log.v1 has no user_id field); 10.3 "
        "log file protection; 10.4 log review process; 10.5 12-"
        "month retention; 10.7 failure detection / alerting."
    ),
}


def _compliance_validators():
    """Return the regime → validate-callable dispatch table.

    Built lazily to avoid importing compliance modules at CLI
    startup (each module imports the dataclass infrastructure;
    deferring keeps `sum --help` cold-start fast). Registered
    regimes must match :data:`_COMPLIANCE_REGIMES` keys exactly —
    a mismatch surfaces as a KeyError at dispatch, intentional
    (better than silent fallthrough)."""
    from sum_engine_internal.compliance import (  # local import — see docstring
        eu_ai_act_article_12,
        gdpr_article_30,
        hipaa_164_312_b,
        iso_27001_8_15,
        pci_dss_4_req_10,
        soc_2_cc_7_2,
    )
    return {
        "eu-ai-act-article-12": eu_ai_act_article_12.validate,
        "gdpr-article-30": gdpr_article_30.validate,
        "hipaa-164-312-b": hipaa_164_312_b.validate,
        "iso-27001-8-15": iso_27001_8_15.validate,
        "soc-2-cc-7-2": soc_2_cc_7_2.validate,
        "pci-dss-4-req-10": pci_dss_4_req_10.validate,
    }


def cmd_compliance_check(args: argparse.Namespace) -> int:
    if args.regime not in _COMPLIANCE_REGIMES:
        print(
            f"sum: unknown regime {args.regime!r}. Known: "
            f"{sorted(_COMPLIANCE_REGIMES)}",
            file=sys.stderr,
        )
        return 2

    if args.audit_log == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(args.audit_log, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            print(f"sum: cannot read --audit-log {args.audit_log!r}: {e}", file=sys.stderr)
            return 2

    rows: list[dict] = []
    parse_errors: list[tuple[int, str]] = []
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            parse_errors.append((i, str(e)))

    validators = _compliance_validators()
    try:
        validate = validators[args.regime]
    except KeyError:
        # Defensive — _COMPLIANCE_REGIMES gate above should have caught this.
        # Reaching here means a regime is registered in _COMPLIANCE_REGIMES
        # but missing from _compliance_validators() — a wiring drift.
        print(
            f"sum: regime {args.regime!r} listed but not wired "
            f"(internal: missing from _compliance_validators dispatch)",
            file=sys.stderr,
        )
        return 2
    report = validate(rows)

    out = report.to_dict()
    if parse_errors:
        # Surface parse errors alongside rule violations — both are
        # compliance-relevant. A malformed JSONL line is itself a
        # traceability defect.
        out["parse_errors"] = [
            {"line_index": idx, "error": msg} for idx, msg in parse_errors
        ]

    json.dump(out, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0 if (report.ok and not parse_errors) else 1


# ─── transform — generic transform-registry dispatch ────────────────
#
# Closes the audit's "no CLI integration" gap. Every registered
# transform in sum_engine_internal.transforms becomes shell-invokable
# via `sum transform <verb>`. Output is JSON on stdout; receipts are
# embedded in the JSON when signing keys are configured via env
# vars (SUM_TRANSFORM_SIGNING_JWK, SUM_TRANSFORM_SIGNING_KID).


def cmd_transform_list(args: argparse.Namespace) -> int:
    """List registered transforms. Emits sum.transform_registry.v1."""
    from sum_engine_internal.transforms import get_transform, list_transforms

    out = {
        "schema": "sum.transform_registry.v1",
        "transforms": [
            {
                "id": name,
                "requires_llm": get_transform(name).requires_llm,
                "digital_source_type": get_transform(name).digital_source_type,
            }
            for name in list_transforms()
        ],
    }
    json.dump(out, sys.stdout, indent=2 if getattr(args, "pretty", False) else None)
    sys.stdout.write("\n")
    return 0


def cmd_transform_apply(args: argparse.Namespace) -> int:
    """Run a transform with input from stdin or --input <file>. Emits
    a JSON envelope with the output + optional signed receipt."""
    import asyncio

    from sum_engine_internal.transforms import (
        TransformEnv,
        get_transform,
        list_transforms,
    )
    from sum_engine_internal.transform_receipt import (
        build_payload,
        canonical_hash,
        compute_source_chain_hash,
        sign_transform_receipt,
    )

    try:
        transform = get_transform(args.transform_name)
    except KeyError:
        print(
            f"sum: unknown transform {args.transform_name!r}; "
            f"known: {list_transforms()}",
            file=sys.stderr,
        )
        return 2

    # Read input + parameters from stdin / files.
    if args.input == "-":
        raw_input = json.load(sys.stdin)
    else:
        try:
            with open(args.input, "r", encoding="utf-8") as f:
                raw_input = json.load(f)
        except OSError as e:
            print(f"sum: cannot read --input {args.input!r}: {e}", file=sys.stderr)
            return 2
        except json.JSONDecodeError as e:
            print(f"sum: --input is not valid JSON: {e}", file=sys.stderr)
            return 2

    parameters: dict = {}
    if args.parameters:
        try:
            parameters = json.loads(args.parameters)
        except json.JSONDecodeError as e:
            print(f"sum: --parameters is not valid JSON: {e}", file=sys.stderr)
            return 2
        if not isinstance(parameters, dict):
            print("sum: --parameters must be a JSON object", file=sys.stderr)
            return 2

    # T4 wiring: parse + validate --source-chain upfront so usage
    # errors (missing file, non-list) surface as rc=2 (usage error)
    # rather than rc=1 (transform error). Hash computation happens
    # after transform.apply runs.
    source_chain_data = None
    if getattr(args, "source_chain", None):
        try:
            with open(args.source_chain, "r", encoding="utf-8") as f:
                source_chain_data = json.load(f)
        except OSError as e:
            print(f"sum: cannot read --source-chain {args.source_chain!r}: {e}", file=sys.stderr)
            return 2
        except json.JSONDecodeError as e:
            print(f"sum: --source-chain is not valid JSON: {e}", file=sys.stderr)
            return 2
        if not isinstance(source_chain_data, list):
            print(
                "sum: --source-chain must be a JSON array of EvidenceLink "
                "records (each {claim, provenance: {source_uri, byte_start, "
                "byte_end}})",
                file=sys.stderr,
            )
            return 2

    # Build the TransformEnv from env vars (LLM keys + signing JWK +
    # routed-model selector). SUM_TRANSFORM_MODEL is the BYO-keys / free-
    # provider escape valve — set it to e.g.
    # 'meta-llama/Llama-3.3-70B-Instruct' (+ HF_TOKEN) to route through
    # Hugging Face Inference Providers, or 'ollama:llama3.1' for a free
    # local Ollama install. Full matrix: docs/BYOK_AND_FREE_PROVIDERS.md.
    env = TransformEnv(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        cf_ai_gateway_base=os.environ.get("CF_AI_GATEWAY_BASE"),
        model=os.environ.get("SUM_TRANSFORM_MODEL"),
    )
    signing_jwk_raw = os.environ.get("SUM_TRANSFORM_SIGNING_JWK")
    signing_kid = os.environ.get("SUM_TRANSFORM_SIGNING_KID")
    if signing_jwk_raw and signing_kid:
        try:
            env.private_jwk = json.loads(signing_jwk_raw)
            env.kid = signing_kid
        except json.JSONDecodeError:
            print(
                "sum: SUM_TRANSFORM_SIGNING_JWK is not valid JSON; "
                "receipt will be omitted.",
                file=sys.stderr,
            )

    try:
        result = asyncio.run(transform.apply(raw_input, parameters, env))
    except Exception as e:  # noqa: BLE001 — surface as a clean CLI error
        print(f"sum: transform {args.transform_name!r} failed: {e}", file=sys.stderr)
        return 1

    # Compute hashes for the receipt payload.
    parameters_hash = canonical_hash(transform.canonicalize_parameters(parameters))
    input_hash = canonical_hash(transform.canonicalize_input(raw_input))
    output_hash = canonical_hash(transform.canonicalize_output(result.output))

    # T4: compute source_chain_hash now that source_chain_data was
    # parsed + validated upfront (above, before transform.apply).
    source_chain_hash = None
    if source_chain_data is not None:
        source_chain_hash = compute_source_chain_hash(source_chain_data)

    envelope = {
        "output": result.output,
        "model": result.model,
        "provider": result.provider,
        "digital_source_type": result.digital_source_type,
        "llm_calls_made": result.llm_calls_made,
        "extra": result.extra,
    }
    if env.private_jwk and env.kid:
        payload = build_payload(
            transform=args.transform_name,
            parameters_hash=parameters_hash,
            input_hash=input_hash,
            output_hash=output_hash,
            model=result.model,
            provider=result.provider,
            digital_source_type=result.digital_source_type,
            source_chain_hash=source_chain_hash,
        )
        try:
            envelope["transform_receipt"] = sign_transform_receipt(payload, private_jwk=env.private_jwk, kid=env.kid)
        except ValueError as e:
            from sum_cli._signing import size_refusal
            if size_refusal(e) is None:
                raise
            print(f"sum: cannot sign: {e}", file=sys.stderr)
            return 2
    else:
        # No signing config — still surface the hashes so callers can
        # cross-check application-layer integrity without a receipt.
        envelope["parameters_hash"] = parameters_hash
        envelope["input_hash"] = input_hash
        envelope["output_hash"] = output_hash
        if source_chain_hash:
            envelope["source_chain_hash"] = source_chain_hash

    json.dump(envelope, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0


def cmd_compliance_regimes(args: argparse.Namespace) -> int:
    out = {
        "schema": "sum.compliance_regimes.v1",
        "regimes": [
            {"id": rid, "description": desc}
            for rid, desc in sorted(_COMPLIANCE_REGIMES.items())
        ],
    }
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _read_text_arg(path: str) -> Optional[str]:
    """Read a text/code file ('-' for stdin) as UTF-8. Prints a usage
    error and returns None on failure (caller returns rc=2)."""
    if path == "-":
        return sys.stdin.read()
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        print(f"sum: cannot read {path!r}: {e}", file=sys.stderr)
        return None


def _load_meaning_scorer(name: str):
    """Load a meaning scorer by name → (scorer, None) or (None, error_msg).
    Mirrors `sum frontier`'s entailment-judge selection."""
    from sum_engine_internal.research.meaning.meaning_loss import (
        LexicalCoverageScorer,
    )
    if name == "lexical":
        return LexicalCoverageScorer(), None
    if name in ("embedding", "nli"):
        try:
            from sum_engine_internal.research.meaning.local_judge import (
                embedding_entailment_scorer,
                nli_entailment_scorer,
            )
        except ImportError as e:
            return None, (
                f"--scorer {name} needs the [judge] extra "
                f"(pip install 'sum-engine[judge]'): {e}"
            )
        return (
            embedding_entailment_scorer() if name == "embedding"
            else nli_entailment_scorer()
        ), None
    return None, f"unknown scorer {name!r}"


def cmd_meaning_diff(args: argparse.Namespace) -> int:
    """Per-document meaning readout — what a transform KEPT, DROPPED, and ADDED
    between a source and a rendering, under a named entailment judge. The #1
    thing real users ask for ("what changed in MY text?"). A per-document
    MEASUREMENT, honestly labelled — NOT a certified bound (that's a
    meaning_risk receipt over a corpus). The readout's `loss` is exactly the
    per-pair loss such a certificate is built from, decomposed to claims."""
    try:
        from sum_engine_internal.research.meaning.meaning_loss import (
            EntailmentScorer,
        )
    except ImportError as e:
        print(
            f"sum: meaning-diff needs the [research] extra "
            f"(pip install 'sum-engine[research]'): {e}",
            file=sys.stderr,
        )
        return 2
    source = _read_text_arg(args.source)
    rendering = _read_text_arg(args.rendering)
    if source is None or rendering is None:
        return 2
    scorer, err = _load_meaning_scorer(args.scorer)
    if err:
        print(f"sum: {err}", file=sys.stderr)
        return 2
    if not isinstance(scorer, EntailmentScorer):  # belt-and-suspenders vs lexical
        print(
            "sum: meaning-diff needs an entailment judge (--scorer nli or "
            "embedding); the 'lexical' scorer has no per-claim entailment.",
            file=sys.stderr,
        )
        return 2
    if args.scorer == "embedding":
        print(
            "sum: note — the embedding judge is brittle at the claim level "
            "(a claim merged into a longer sentence can be falsely flagged "
            "dropped). For a trustworthy per-claim readout use --scorer nli.",
            file=sys.stderr,
        )
    r = scorer.explain(source, rendering)

    if args.json:
        print(json.dumps({
            "loss": round(r.loss, 6),
            "preservation": round(r.preservation, 6),
            "source_claims": r.source_claims,
            "preserved_claims": r.preserved_claims,
            "dropped_claims": list(r.dropped_claims),
            "added_unsupported_claims": list(r.unsupported_claims),
            "judge": r.judge,
            "judge_version": r.judge_version,
            "scope": r.scope,
            "inspection": r.inspection,
            "scorer_instrument": scorer.instrument,
        }, ensure_ascii=False))
        return 0

    pct = round(r.preservation * 100)
    print("Meaning readout — measured for THIS document (not a certified bound)")
    print(f"  judge: {r.judge} v{r.judge_version}")
    print(f"  preservation: {pct}%   (loss {r.loss:.3f})")
    if r.inspection and r.inspection.get("status") == "partial":
        print("  review incomplete: the judge truncated one or more inputs; inspect the source manually.")
    if r.dropped_claims:
        print(
            f"  source claims: {r.source_claims} — {r.preserved_claims} "
            f"preserved, {len(r.dropped_claims)} DROPPED:"
        )
        for s in r.dropped_claims:
            print(f"     ✗ {s}")
    else:
        print(f"  source claims: {r.source_claims} — all preserved ✓")
    if r.unsupported_claims:
        print(f"  added / unsupported claims: {len(r.unsupported_claims)}:")
        for t in r.unsupported_claims:
            print(f"     ! {t}")
    else:
        print("  added / unsupported claims: none ✓")
    print()
    if not r.dropped_claims and not r.unsupported_claims:
        print("  → no dropped or unsupported claims detected by this proxy; inspect coverage before relying on it.")
    else:
        bits = []
        if r.dropped_claims:
            bits.append(f"{len(r.dropped_claims)} dropped")
        if r.unsupported_claims:
            bits.append(f"{len(r.unsupported_claims)} unsupported")
        print(
            f"  → {', '.join(bits)} — review before relying on this "
            f"rendering."
        )
    print(f"  ({r.scope}.)")
    return 0


def cmd_depth_diff(args: argparse.Namespace) -> int:
    """Semantic depth diff — kept/dropped/added at EACH rung of the faithful→
    compressed path, plus the local loss-per-compression slope. `sum meaning-diff`
    is one rung; this is the whole frontier with the rate of change. A per-document
    MEASUREMENT under a named entailment judge, NOT a certified bound."""
    try:
        from sum_engine_internal.research.frontier import RenderFrontier
        from sum_engine_internal.research.meaning.meaning_loss import (
            EntailmentScorer,
        )
    except ImportError as e:
        print(
            f"sum: depth-diff needs the [research] extra "
            f"(pip install 'sum-engine[research]'): {e}",
            file=sys.stderr,
        )
        return 2
    source = _read_text_arg(args.source)
    if source is None:
        return 2
    if not args.version:
        print(
            "sum: depth-diff needs at least one --version rendering "
            "(repeat --version, most-faithful first).",
            file=sys.stderr,
        )
        return 2
    scorer, err = _load_meaning_scorer(args.scorer)
    if err:
        print(f"sum: {err}", file=sys.stderr)
        return 2
    if not isinstance(scorer, EntailmentScorer):  # belt-and-suspenders vs lexical
        print(
            "sum: depth-diff needs an entailment judge (--scorer nli or "
            "embedding); the 'lexical' scorer has no per-claim entailment.",
            file=sys.stderr,
        )
        return 2
    if args.scorer == "embedding":
        print(
            "sum: note — the embedding judge is brittle at the claim level; "
            "for a trustworthy per-claim readout use --scorer nli.",
            file=sys.stderr,
        )
    renderings: list[tuple[str, dict, str]] = []
    for i, vpath in enumerate(args.version):
        text = _read_text_arg(vpath)
        if text is None:
            return 2
        label = os.path.basename(vpath) or f"v{i}"
        renderings.append((label, {}, text))

    frontier = RenderFrontier.from_renderings(source, renderings, scorer)
    rungs = frontier.depth_diff(scorer)

    scope = (
        "per-document MEASUREMENT under the named judge; not a certified bound. "
        "Proxy is blind to arrangement, sound, connotation, implicature. For a "
        "(1-δ) distribution-free bound use a sum.meaning_risk_receipt.v1 over a "
        "named corpus."
    )
    if args.json:
        print(json.dumps({
            "source_words": len(source.split()),
            "scorer": frontier.scorer_name,
            "scorer_version": frontier.scorer_version,
            "scope": scope,
            "rungs": [r.as_dict() for r in rungs],
        }, ensure_ascii=False))
        return 0

    print("Semantic depth diff — measured for THIS document (not a certified bound)")
    print(f"  judge: {frontier.scorer_name} v{frontier.scorer_version}")
    print("  proxy is blind to arrangement, sound, connotation, implicature;")
    print("  for a (1-δ) bound use a meaning_risk receipt over a named corpus.")
    print()
    print(f"  {'rung':<14}{'compress':>9}{'loss':>7}{'Δloss/Δcompress':>18}  kept/drop/unsup")
    for r in rungs:
        comp = f"{(1.0 - r.compression_ratio) * 100:4.0f}%"
        lpc = "      --" if r.loss_per_compression is None else f"{r.loss_per_compression:+.3f}"
        kda = f"{r.preserved_claims}/{len(r.dropped_claims)}/{len(r.added_claims)}"
        print(f"  {r.label:<14}{comp:>9}{r.meaning_loss:>7.3f}{lpc:>18}  {kda}")
        for d in r.dropped_claims:
            print(f"       ✗ dropped: {d}")
        for a in r.added_claims:
            print(f"       ! unsupported: {a}")
    print()
    print("  Δloss/Δcompress = local change in measured loss per unit compression")
    print("  (a finite difference, sign meaningful; NOT a rate-distortion derivative).")
    print("  meaning_loss is a directed proxy loss to source — not a metric, not certified.")
    return 0


def cmd_drift_budget(args: argparse.Namespace) -> int:
    """Multi-hop drift budget — meaning-loss composed across a CHAIN of
    transforms (x0 → x1 → … → xN). Prints each hop's measured loss, the
    additive budget Σ Lᵢ (drift consumed hop-by-hop), the directly-measured
    end-to-end loss, and the slack between them. A per-document MEASUREMENT,
    NOT a certified bound — and honest about the additive↔end-to-end gap:
    the additive budget is not assumed to bound end-to-end drift (the slack
    sign is reported, never assumed). For corpus-level bound arithmetic on
    cumulative EXPECTED per-hop loss (descriptive unless every hop's sampling
    assumptions hold), compose per-hop meaning_risk receipts
    (`compose_drift_budget` / the signed `sum.chain_receipt.v1` minted by
    `sum mint-chain`)."""
    try:
        from sum_engine_internal.research.meaning.drift_budget import (
            measure_chain_drift,
        )
    except ImportError as e:
        print(
            f"sum: drift-budget needs the [research] extra "
            f"(pip install 'sum-engine[research]'): {e}",
            file=sys.stderr,
        )
        return 2

    if len(args.texts) < 2:
        print(
            "sum: drift-budget needs at least 2 chain texts (one hop): "
            "sum drift-budget x0.txt x1.txt [x2.txt ...]",
            file=sys.stderr,
        )
        return 2
    texts = [_read_text_arg(p) for p in args.texts]
    if any(t is None for t in texts):
        return 2
    scorer, err = _load_meaning_scorer(args.scorer)
    if err:
        print(f"sum: {err}", file=sys.stderr)
        return 2
    if args.scorer == "embedding":
        print(
            "sum: note — the embedding judge is brittle at the claim level; "
            "for a trustworthy chain readout use --scorer nli.",
            file=sys.stderr,
        )

    r = measure_chain_drift(texts, scorer)
    expensive = r.most_expensive_hop()

    if args.json:
        print(json.dumps({
            "judge": r.judge,
            "judge_version": r.judge_version,
            "n_hops": r.n_hops,
            "hops": [{"hop": h.index, "loss": round(h.loss, 6)} for h in r.hops],
            "additive_budget": round(r.additive_budget, 6),
            "end_to_end_loss": round(r.end_to_end_loss, 6),
            "slack": round(r.slack, 6),
            "additive_is_conservative": r.additive_is_conservative,
            "most_expensive_hop": expensive.index,
            "end_to_end_dropped_claims": list(r.end_to_end_dropped),
            "scope": r.scope,
        }, ensure_ascii=False))
        return 0

    print("Drift budget — measured for THIS chain (not a certified bound)")
    print(f"  judge: {r.judge} v{r.judge_version}")
    print(f"  hops: {r.n_hops}")
    for h in r.hops:
        tag = "  ← most expensive" if h.index == expensive.index and r.n_hops > 1 else ""
        print(f"     hop {h.index}: loss {h.loss:.3f}   (x{h.index - 1} → x{h.index}){tag}")
    print(f"  additive budget (Σ Lᵢ): {r.additive_budget:.3f}  — drift consumed hop-by-hop")
    print(f"  end-to-end loss (x0 → x{r.n_hops}): {r.end_to_end_loss:.3f}  — measured directly")
    if r.additive_is_conservative:
        print(
            f"  slack: +{r.slack:.3f} — additive is CONSERVATIVE here "
            f"(it did not miss end-to-end drift)"
        )
    else:
        print(
            f"  slack: {r.slack:.3f} — additive UNDER-counts: the chain "
            f"drifted MORE end-to-end than the per-hop losses sum to "
            f"(compounding the judge missed per hop)"
        )
    if r.end_to_end_dropped:
        print(f"  end-to-end DROPPED claims ({len(r.end_to_end_dropped)}):")
        for s in r.end_to_end_dropped:
            print(f"     ✗ {s}")
    print(f"  ({r.scope}.)")
    return 0


def cmd_exchangeability(args: argparse.Namespace) -> int:
    """Exchangeability advisory — is a meaning-risk bound applicable to YOUR
    text? Embeds a calibration corpus and a deployment batch with a named
    embedder and runs the in-repo MMD two-sample test. A significant result
    is EVIDENCE AGAINST exchangeability → the certified bound may not apply
    to this deployment. ADVISORY, never gating: it does not change or
    re-sign any bound. Prints a `sum.exchangeability_advisory.v1` report."""
    try:
        from sum_engine_internal.research.meaning.exchangeability import (
            advisory_report,
            assess_exchangeability,
            embed_texts,
        )
    except ImportError as e:
        print(
            f"sum: exchangeability needs the [research] + [judge] extras "
            f"(pip install 'sum-engine[research,judge]'): {e}",
            file=sys.stderr,
        )
        return 2

    def _read_texts(path):
        raw = _read_text_arg(path)
        if raw is None:
            return None
        raw = raw.strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for k in ("texts", "pairs", "sources", "documents"):
                    if k in obj and isinstance(obj[k], list):
                        obj = obj[k]
                        break
            if isinstance(obj, list):
                # accept [str, ...] or [[src, ...], ...] (take first element)
                return [x[0] if isinstance(x, (list, tuple)) else str(x) for x in obj]
        except json.JSONDecodeError:
            pass
        # fall back: one document per non-empty line
        return [ln for ln in raw.splitlines() if ln.strip()]

    cal = _read_texts(args.calibration)
    dep = _read_texts(args.deployment)
    if cal is None or dep is None:
        return 2
    if len(cal) < 2 or len(dep) < 2:
        print("sum: exchangeability needs ≥2 documents in each batch", file=sys.stderr)
        return 2

    try:
        from sum_engine_internal.research.meaning.local_judge import EmbeddingJudge
        judge = EmbeddingJudge(model_id=args.model)
        cal_emb = embed_texts(cal, judge)
        dep_emb = embed_texts(dep, judge)
    except ImportError as e:
        print(f"sum: exchangeability needs the [judge] extra: {e}", file=sys.stderr)
        return 2

    advisory = assess_exchangeability(
        cal_emb, dep_emb,
        calibration_corpus_id=args.corpus_id,
        judge=f"embedding[{args.model}]",
        alpha=args.alpha, n_permutations=args.n_perm,
    )
    report = advisory_report(advisory)

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return 0

    print("Exchangeability advisory — measured (ADVISORY, never gating)")
    print(f"  calibration corpus: {advisory.calibration_corpus_id}  (n={advisory.n_calibration})")
    print(f"  deployment batch:   n={advisory.n_deployment}   judge: {advisory.judge}")
    print(f"  MMD² = {advisory.mmd2:.5f}   p = {advisory.p_value:.4f}   (α={advisory.alpha}, {advisory.n_permutations} permutations)")
    if advisory.distinguishable:
        print(f"  → SHIFT DETECTED — the bound for {advisory.calibration_corpus_id} may be OUT-OF-SCOPE here; do not quote it.")
    else:
        print("  → no shift detected — consistent with exchangeability (NOT proof of it).")
    print(f"  ({advisory.scope}.)")
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    """Build a render frontier over a source and one or more rendered
    versions, score each, and cycle through them.

    The versions (``--version`` files, text or code) are given
    most-faithful first — that ordering is the compression control. Each
    version's meaning-loss is *measured* against the source by a named
    proxy (lexical, offline). With ``--scrub T`` (T in [0,1]) the command
    prints only the single version at that position on the
    faithful→compressed path — the cycler. Without it, it emits a
    ``sum.render_frontier.v1`` JSON overview with the measured numbers.

    Honest boundary: the per-version ``meaning_loss`` is a per-document
    *measurement*, not a guarantee; the marginal distribution-free
    guarantee is a separate ``sum.meaning_risk_receipt.v1`` over a named
    corpus. The emitted JSON carries that note.
    """
    try:
        from sum_engine_internal.research.frontier import RenderFrontier
        from sum_engine_internal.research.meaning.meaning_loss import (
            LexicalCoverageScorer,
        )
    except ImportError as e:
        print(
            f"sum: `sum frontier` needs the [research] extra "
            f"(pip install 'sum-engine[research]'): {e}",
            file=sys.stderr,
        )
        return 2

    if args.scorer == "lexical":
        scorer = LexicalCoverageScorer()
        # F18 (dogfood 2026-06-06): the lexical scorer measures word-overlap,
        # so it MISRANKS paraphrase — a faithful reword scores as higher loss
        # than a crude word-trim (even than a near-empty tag). Warn loudly so
        # the number can't steer a writer wrong. stderr, so --scrub output
        # stays pipeable. See docs/DOGFOOD_FINDINGS_2026-06-06.md.
        print(
            "sum: note — the 'lexical' scorer measures word overlap and "
            "MISRANKS paraphrase (a faithful reword scores as high loss). "
            "Trustworthy only for extractive compression; for paraphrase use "
            "--scorer embedding (a local, zero-$ judge; needs the [judge] "
            "extra). See docs/DOGFOOD_FINDINGS_2026-06-06.md.",
            file=sys.stderr,
        )
    elif args.scorer == "embedding":
        # F18 fix: a local sentence-embedding judge is paraphrase-aware,
        # deterministic, and offline (no $). Lazy-imported behind [judge].
        try:
            from sum_engine_internal.research.meaning.local_judge import (
                embedding_entailment_scorer,
            )
            scorer = embedding_entailment_scorer()
        except ImportError as e:
            print(
                f"sum: --scorer embedding needs the [judge] extra "
                f"(pip install 'sum-engine[judge]'): {e}",
                file=sys.stderr,
            )
            return 2
    elif args.scorer == "nli":
        # The strict upgrade: a local NLI cross-encoder — directional
        # entailment, so it credits a faithful paraphrase AND catches a
        # fluent on-topic contradiction (which the embedding judge waves
        # through). Deterministic, offline. Lazy-imported behind [judge].
        try:
            from sum_engine_internal.research.meaning.local_judge import (
                nli_entailment_scorer,
            )
            scorer = nli_entailment_scorer()
        except ImportError as e:
            print(
                f"sum: --scorer nli needs the [judge] extra "
                f"(pip install 'sum-engine[judge]'): {e}",
                file=sys.stderr,
            )
            return 2
    else:
        print(f"sum: unknown scorer {args.scorer!r}", file=sys.stderr)
        return 2

    source = _read_text_arg(args.source)
    if source is None:
        return 2

    renderings: list[tuple[str, dict, str]] = []
    if getattr(args, "distill", False):
        # --distill: generate the faithful→compressed path from the source
        # itself, fully offline and zero-$ — deterministic sieve extraction
        # (text → triples) → SliderTransform canonical path at descending
        # density. No LLM, no network. The capability already lives in the
        # transform registry; this wires it into the frontier so the
        # distiller dream is demoable from a clean install (no pre-made
        # --version files needed). See docs/PRODUCT_VISION.md.
        if args.version:
            print(
                "sum: --distill generates the versions itself; do not also "
                "pass --version",
                file=sys.stderr,
            )
            return 2
        try:
            from sum_engine_internal.transforms import TransformEnv, get_transform
            from sum_engine_internal.transforms._base import run_sync
        except ImportError as e:
            print(
                f"sum: `--distill` needs the [research] extra "
                f"(pip install 'sum-engine[research]'): {e}",
                file=sys.stderr,
            )
            return 2

        steps = max(2, int(args.steps))
        floor = float(args.density_floor)
        if not (0.0 <= floor < 1.0):
            print("sum: --density-floor must be in [0, 1)", file=sys.stderr)
            return 2

        env = TransformEnv()  # no keys → the deterministic, offline path
        extract = get_transform("extract")
        slider = get_transform("slider")
        try:
            ext = run_sync(
                extract.apply({"text": source}, {"extractor": "sieve"}, env)
            )
        except ImportError as e:
            print(
                f"sum: `--distill` extraction needs the [sieve] extra "
                f"(pip install 'sum-engine[sieve]'): {e}",
                file=sys.stderr,
            )
            return 2
        triples = ext.output
        if not triples:
            print(
                "sum: --distill extracted 0 triples from the source — nothing "
                "to distill (the deterministic sieve found no subject-verb-"
                "object structure). Try a longer/declarative source, or pass "
                "pre-made --version files instead.",
                file=sys.stderr,
            )
            return 2

        for i in range(steps):
            # Most-faithful first: density 1.0 (keep all triples) → floor.
            density = (
                1.0 if steps == 1 else 1.0 - (1.0 - floor) * (i / (steps - 1))
            )
            params = {
                "density": density,
                "length": 0.5,
                "formality": 0.5,
                "audience": 0.5,
                "perspective": 0.5,
            }
            res = run_sync(slider.apply({"triples": triples}, params, env))
            renderings.append(
                (f"density={density:.3f}", {"density": round(density, 6)}, res.output)
            )
    else:
        if not args.version:
            print(
                "sum: pass --distill (generate the path offline from --source) "
                "or at least one --version (score pre-made versions)",
                file=sys.stderr,
            )
            return 2
        for path in args.version:
            text = _read_text_arg(path)
            if text is None:
                return 2
            label = os.path.basename(path) or path
            renderings.append((label, {"file": path}, text))

    try:
        frontier = RenderFrontier.from_renderings(source, renderings, scorer)
    except ValueError as e:
        print(f"sum: {e}", file=sys.stderr)
        return 2

    # --scrub T: print just the version at position T (the cycler).
    if args.scrub is not None:
        point = frontier.scrub(args.scrub)
        sys.stdout.write(point.rendering)
        if not point.rendering.endswith("\n"):
            sys.stdout.write("\n")
        return 0

    out = {"schema": "sum.render_frontier.v1", **frontier.as_dict()}
    json.dump(out, sys.stdout, indent=2 if getattr(args, "pretty", False) else None)
    sys.stdout.write("\n")
    return 0


def _gather_corpus_paths(args: argparse.Namespace) -> list[str] | None:
    """Resolve --corpus DIR (sorted glob of common text files) + repeated
    --doc FILE into an ordered, de-duplicated path list. Returns None (after
    printing) on an empty or unreadable selection."""
    paths: list[str] = []
    if getattr(args, "corpus", None):
        import glob as _glob
        if not os.path.isdir(args.corpus):
            print(f"sum: --corpus {args.corpus!r} is not a directory", file=sys.stderr)
            return None
        for ext in ("*.txt", "*.md", "*.text"):
            paths.extend(sorted(_glob.glob(os.path.join(args.corpus, "**", ext),
                                           recursive=True)))
    paths.extend(getattr(args, "doc", None) or [])
    # de-dup, preserve order
    seen: set[str] = set()
    ordered = [p for p in paths if not (p in seen or seen.add(p))]
    if not ordered:
        print(
            "sum: no documents — pass --corpus DIR (globs *.txt/*.md/*.text) "
            "and/or one or more --doc FILE",
            file=sys.stderr,
        )
        return None
    return ordered


def cmd_study(args: argparse.Namespace) -> int:
    """Study a corpus into a *verifiable cheatsheet* — machine-studying
    over documents (Li, https://jacobxli.com/blog/2026/machine-studying).

    Composes substrate SUM already owns: ``extract`` each document →
    ``compose`` the bundles (LCM-union of triples → one SUM-of-SUMs) →
    ``slider``-render the merged bundle down a faithful→compressed density
    path (the study notes). It scores each point's meaning-loss under a
    named proxy, reports SUM's native **expertise** scalar (weighted AUC of
    fidelity vs. consultation budget, favouring the cheap end), and — with
    --certify --research + a signing key — signs a ``sum.meaning_risk_receipt.v1``
    over the per-document loss of consulting the cheatsheet.

    Honest boundary: expertise and the frontier losses are per-run
    MEASUREMENTS under the named scorer (an analogy to studying-expertise,
    NOT a task-accuracy metric). The embedded receipt is IN-SAMPLE: the same
    documents are studied and measured, so it is a descriptive measurement of
    this corpus, not a bound on other documents. Offline + zero-$ on the
    default (sieve) path. Emits a sum.study_artifact.v1 JSON. Needs [research].
    """
    if args.certify and not args.research:
        print("sum: --certify is research-only; pass --research to acknowledge "
              "that the same documents are studied and measured, so the receipt "
              "is an in-sample descriptive measurement", file=sys.stderr)
        return 2
    try:
        from sum_engine_internal.research.study import StudyArtifact, expertise
        from sum_engine_internal.research.frontier import RenderFrontier
        from sum_engine_internal.transforms import get_transform
        from sum_engine_internal.transforms._base import TransformEnv, run_sync
    except ImportError as e:
        print(
            f"sum: `sum study` needs the [research] extra "
            f"(pip install 'sum-engine[research]'): {e}",
            file=sys.stderr,
        )
        return 2

    paths = _gather_corpus_paths(args)
    if paths is None:
        return 2

    scorer, err = _load_meaning_scorer(args.scorer)
    if err:
        print(f"sum: {err}", file=sys.stderr)
        return 2
    if args.scorer == "lexical":
        # Same F18 caveat as `sum frontier`: word-overlap MISRANKS paraphrase.
        print(
            "sum: note — the 'lexical' scorer measures word overlap and "
            "MISRANKS paraphrase; trustworthy only for extractive compression. "
            "For a corpus you will usually want --scorer nli (needs [judge]).",
            file=sys.stderr,
        )

    steps = max(2, int(args.steps))
    floor = float(args.density_floor)
    if not (0.0 <= floor < 1.0):
        print("sum: --density-floor must be in [0, 1)", file=sys.stderr)
        return 2

    docs: list[tuple[str, str]] = []
    for path in paths:
        text = _read_text_arg(path)
        if text is None:
            return 2
        docs.append((os.path.basename(path) or path, text))

    env = TransformEnv()  # no keys → the deterministic, offline path
    extract = get_transform("extract")
    compose = get_transform("compose")
    slider = get_transform("slider")

    # 1. extract each document → a per-doc bundle of triples (offline sieve).
    bundles: list[dict] = []
    used_docs: list[tuple[str, str]] = []
    for label, text in docs:
        try:
            ext = run_sync(extract.apply({"text": text}, {"extractor": "sieve"}, env))
        except ImportError as e:
            print(
                f"sum: `sum study` extraction needs the [sieve] extra "
                f"(pip install 'sum-engine[sieve]'): {e}",
                file=sys.stderr,
            )
            return 2
        triples = ext.output
        if not triples:
            print(
                f"sum: note — {label}: 0 triples extracted (no subject-verb-"
                f"object structure found); skipping it.",
                file=sys.stderr,
            )
            continue
        bundles.append({"triples": triples})
        used_docs.append((label, text))
    if not bundles:
        print(
            "sum: no document yielded any triples — nothing to study. Try "
            "longer/declarative sources.",
            file=sys.stderr,
        )
        return 2

    # 2. compose the bundles → one SUM-of-SUMs (the corpus knowledge base).
    merged = run_sync(compose.apply({"bundles": bundles}, {"merge_strategy": "lcm"}, env))
    merged_axioms = merged.output["axioms"]
    state_integer = int(merged.output["state_integer"])

    # 3. render the merged bundle down a faithful→compressed density path.
    renderings: list[tuple[str, dict, str]] = []
    for i in range(steps):
        density = 1.0 if steps == 1 else 1.0 - (1.0 - floor) * (i / (steps - 1))
        params = {
            "density": density, "length": 0.5, "formality": 0.5,
            "audience": 0.5, "perspective": 0.5,
        }
        res = run_sync(slider.apply({"triples": merged_axioms}, params, env))
        renderings.append(
            (f"density={density:.3f}", {"density": round(density, 6)}, res.output)
        )

    # The corpus "source" the notes are scored against = the joined corpus.
    corpus_source = "\n\n".join(text for _, text in used_docs)
    try:
        frontier = RenderFrontier.from_renderings(corpus_source, renderings, scorer)
    except ValueError as e:
        print(f"sum: {e}", file=sys.stderr)
        return 2

    positions = [p.position for p in frontier.points]
    fidelities = [1.0 - p.meaning_loss for p in frontier.points]
    score = expertise(positions, fidelities)

    # 4. pick the study cheatsheet — the rendering nearest --study-density
    # (default = the floor: the smallest, cheapest-to-consult note).
    study_density = floor if args.study_density is None else float(args.study_density)
    best = min(renderings, key=lambda r: abs(r[1]["density"] - study_density))
    cheatsheet = best[2]
    actual_density = best[1]["density"]

    # 5. optional --certify --research: sign a meaning-risk receipt over the
    # per-document loss of consulting the cheatsheet. IN-SAMPLE: the notes were
    # built from these same documents, so the result describes this corpus only.
    receipt = None
    if args.certify:
        print("sum: WARNING: in-sample measurement: the cheatsheet was studied "
              "from these same documents, so the receipt is descriptive of this "
              "corpus only, not a bound on other documents.", file=sys.stderr)
        if not (args.signing_jwk and args.kid):
            print("sum: --certify needs --signing-jwk FILE and --kid", file=sys.stderr)
            return 2
        try:
            from sum_engine_internal.research.meaning.conformal_meaning import (
                certify_meaning_risk,
            )
            from sum_engine_internal.research.meaning.receipt import (
                build_payload as build_meaning_payload,
                sign_meaning_risk_receipt,
            )
        except ImportError as e:
            print(f"sum: --certify needs the [research] extra: {e}", file=sys.stderr)
            return 2
        try:
            private_jwk = json.loads(_read_text_arg(args.signing_jwk) or "")
        except json.JSONDecodeError:
            print(f"sum: --signing-jwk {args.signing_jwk!r} is not valid JSON",
                  file=sys.stderr)
            return 2
        losses = [float(scorer.loss(text, cheatsheet)) for _, text in used_docs]
        try:
            guarantee = certify_meaning_risk(
                losses,
                scorer_name=scorer.name,
                scorer_version=scorer.version,
                delta=float(args.alpha),
                method=args.method,
            )
            payload = build_meaning_payload(
                guarantee=guarantee,
                losses=losses,
                corpus_id=args.corpus_id,
                transform=f"study:density={actual_density:.3f}",
                alpha_target=float(args.alpha),
                loss_definition=(
                    f"{scorer.name} v{scorer.version}: per-document "
                    f"meaning-loss of consulting the corpus cheatsheet "
                    f"in place of the source document (1 = fully lost)"
                ),
            )
            receipt = sign_meaning_risk_receipt(
                payload, private_jwk=private_jwk, kid=args.kid,
            )
        except (ValueError, KeyError) as e:
            print(f"sum: --certify failed: {e}", file=sys.stderr)
            return 2

    artifact = StudyArtifact(
        corpus_id=args.corpus_id,
        doc_count=len(used_docs),
        state_integer=state_integer,
        axiom_count=len(merged_axioms),
        cheatsheet=cheatsheet,
        study_density=actual_density,
        expertise=score,
        scorer_name=frontier.scorer_name,
        scorer_version=frontier.scorer_version,
        frontier=frontier.as_dict(),
        receipt=receipt,
    )

    out_text = json.dumps(
        artifact.as_dict(),
        indent=2 if getattr(args, "pretty", False) else None,
        ensure_ascii=False,
    )
    if getattr(args, "out", None):
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(out_text + "\n")
        except OSError as e:
            print(f"sum: could not write --out {args.out!r}: {e}", file=sys.stderr)
            return 2
        print(
            f"sum: wrote study artifact ({len(used_docs)} docs, "
            f"expertise={score:.3f}) → {args.out}",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(out_text + "\n")
    return 0


def _b64u_nopad(b: bytes) -> str:
    """base64url without padding — the JWK byte encoding (RFC 7515 §2)."""
    import base64

    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def _load_issuer_private_jwk(path: str, default_kid: str):
    """Load an Ed25519 private key for receipt signing from ``path`` — either
    a PKCS8 PEM (the ``scripts.generate_did_web`` output ``sum attest``
    already accepts) or a private OKP JWK JSON file (the shape
    ``sum study --signing-jwk`` takes). Returns ``(private_jwk, None)`` or
    ``(None, error_message)``. Never prints key material."""
    from pathlib import Path

    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        return None, f"cannot read --ed25519-key {path!r}: {e}"

    # A private-JWK JSON file is accepted as-is.
    try:
        jwk = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        jwk = None
    if isinstance(jwk, dict):
        if jwk.get("kty") == "OKP" and jwk.get("crv") == "Ed25519" and "d" in jwk:
            jwk.setdefault("kid", default_kid)
            return jwk, None
        return None, (
            f"--ed25519-key {path!r} parses as JSON but is not an Ed25519 "
            f"private JWK (need kty=OKP, crv=Ed25519, and 'd')"
        )

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )

    try:
        sk = serialization.load_pem_private_key(raw, password=None)
    except (ValueError, TypeError) as e:
        return None, (
            f"--ed25519-key {path!r} is neither an Ed25519 private JWK nor "
            f"a readable PEM private key: {e}"
        )
    if not isinstance(sk, Ed25519PrivateKey):
        return None, (
            f"--ed25519-key {path!r} is not an Ed25519 key (receipt signing "
            f"is Ed25519-only; generate one with "
            f"`python -m scripts.generate_did_web`)"
        )
    seed = sk.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    x = _b64u_nopad(
        sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    )
    return {
        "kty": "OKP", "crv": "Ed25519", "d": _b64u_nopad(seed), "x": x,
        "kid": default_kid, "alg": "EdDSA", "use": "sig",
    }, None


def _gen_issuer_keypair(dir_path: str, kid: str):
    """Generate a fresh Ed25519 issuance keypair into ``dir_path``:
    ``private_jwk.json`` (mode 0600; REFUSED if it already exists — a mint
    must never silently clobber a signing key) and ``jwks.json`` (the
    public half — the file you share). Same JWK shape as
    ``examples/issue_meaning_receipt.py``. Returns
    ``(private_jwk, private_path, jwks_default_path, None)`` or
    ``(None, None, None, error_message)``. Never prints key material."""
    from pathlib import Path

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )

    out = Path(dir_path)
    private_path = out / "private_jwk.json"
    if private_path.exists():
        return None, None, None, (
            f"refusing to overwrite existing private key {private_path} — "
            f"pass it via --ed25519-key to reuse it, or point --gen-key at "
            f"an empty directory"
        )
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return None, None, None, f"cannot create --gen-key dir {dir_path!r}: {e}"

    sk = Ed25519PrivateKey.generate()
    seed = sk.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    x = _b64u_nopad(
        sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    )
    private_jwk = {
        "kty": "OKP", "crv": "Ed25519", "d": _b64u_nopad(seed), "x": x,
        "kid": kid, "alg": "EdDSA", "use": "sig",
    }
    try:
        # O_EXCL + 0600: never clobber, never world-readable.
        fd = os.open(
            private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(private_jwk, fh, indent=2)
            fh.write("\n")
    except OSError as e:
        return None, None, None, f"cannot write {private_path}: {e}"
    return private_jwk, str(private_path), str(out / "jwks.json"), None


def _read_mint_pairs(args: argparse.Namespace):
    """Resolve mint-meaning's pair inputs → (list[(source, rendering)], None)
    or (None, error_message)."""
    if args.pairs:
        pairs = []
        try:
            with open(args.pairs, "r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if (
                        not isinstance(rec, dict)
                        or not isinstance(rec.get("source"), str)
                        or not isinstance(rec.get("rendering"), str)
                    ):
                        return None, (
                            f"--pairs {args.pairs!r} line {lineno}: each "
                            f'line must be {{"source": "...", '
                            f'"rendering": "..."}}'
                        )
                    pairs.append((rec["source"], rec["rendering"]))
        except OSError as e:
            return None, f"cannot read --pairs {args.pairs!r}: {e}"
        except json.JSONDecodeError as e:
            return None, f"--pairs {args.pairs!r} is not valid JSONL: {e}"
        if not pairs:
            return None, f"--pairs {args.pairs!r} contains no pairs"
        return pairs, None

    if len(args.source) != len(args.rendering):
        return None, (
            f"--source and --rendering must come in pairs "
            f"(got {len(args.source)} source(s), "
            f"{len(args.rendering)} rendering(s))"
        )
    pairs = []
    for src_path, ren_path in zip(args.source, args.rendering):
        src = _read_text_arg(src_path)
        ren = _read_text_arg(ren_path)
        if src is None or ren is None:
            return None, None  # _read_text_arg already printed the error
        pairs.append((src, ren))
    return pairs, None


def _read_mint_losses(path: str):
    """Read a --losses file → (list[float], None) or (None, error_message).
    Accepts a bare JSON array or the metadata-wrapped ``{"losses": [..]}``
    shape the committed fixtures use (same tolerance as verify-meaning).
    Every element must be a finite number in [0, 1]."""
    import math

    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
    except OSError as e:
        return None, f"cannot read --losses {path!r}: {e}"
    except json.JSONDecodeError as e:
        return None, f"--losses {path!r} is not valid JSON: {e}"
    if isinstance(obj, dict) and isinstance(obj.get("losses"), list):
        obj = obj["losses"]
    if not isinstance(obj, list):
        return None, (
            f"--losses {path!r} must be a JSON array of numbers in [0, 1] "
            f'(or {{"losses": [..]}}); got {type(obj).__name__}'
        )
    if not obj:
        return None, f"--losses {path!r} is empty — need at least one loss"
    for i, x in enumerate(obj):
        if (
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            or not (0.0 <= float(x) <= 1.0)
        ):
            return None, (
                f"--losses {path!r}[{i}] must be a finite number in [0, 1]; "
                f"got {x!r}"
            )
    return [float(x) for x in obj], None


def cmd_mint_meaning(args: argparse.Namespace) -> int:
    """Mint (issue + sign + self-verify) a ``sum.meaning_risk_receipt.v1``
    over YOUR OWN (source, rendering) pairs or pre-computed losses — the
    issuer half of the trust loop, productizing
    ``examples/issue_meaning_receipt.py``. Scores the pairs under a named
    judge, computes the conditional upper-bound arithmetic over them (a
    descriptive batch measurement), signs it with YOUR Ed25519 key, writes the
    envelope, then IMMEDIATELY re-verifies it through the same verifier
    ``sum verify-meaning`` dispatches to (signature + replay). Verdict JSON
    on stdout; narration on stderr. Exit 0 = minted AND verified, 1 = the
    minted receipt failed self-verification, 2 = usage / malformed input."""
    try:
        from sum_engine_internal.research.meaning.conformal_meaning import (
            certify_meaning_risk,
        )
        from sum_engine_internal.research.meaning.meaning_loss import (
            score_pairs,
        )
        from sum_engine_internal.research.meaning.receipt import (
            build_payload,
            sign_meaning_risk_receipt,
            verify_meaning_risk_receipt,
        )
    except ImportError as e:
        print(
            f"sum: mint-meaning needs the [research] + [receipt-verify] "
            f"extras (pip install 'sum-engine[research,receipt-verify]'): {e}",
            file=sys.stderr,
        )
        return 2

    # ---- input mode: pairs (scored here) XOR losses (bring-your-own) ----
    pair_mode = bool(args.pairs or args.source or args.rendering)
    if pair_mode and args.losses:
        print(
            "sum: --losses is mutually exclusive with --pairs / "
            "--source/--rendering (score pairs OR bring your own losses)",
            file=sys.stderr,
        )
        return 2
    if args.pairs and (args.source or args.rendering):
        print(
            "sum: use either --pairs JSONL or repeated --source/--rendering "
            "file pairs, not both",
            file=sys.stderr,
        )
        return 2
    if not pair_mode and not args.losses:
        print(
            "sum: nothing to mint over — give (source, rendering) pairs "
            "(--source A --rendering B, repeatable; or --pairs pairs.jsonl) "
            "or pre-computed per-pair losses (--losses losses.json)",
            file=sys.stderr,
        )
        return 2

    # ---- signing key: exactly one of --ed25519-key / --gen-key ----
    if bool(args.ed25519_key) == bool(args.gen_key):
        print(
            "sum: need exactly one of --ed25519-key FILE (existing key) or "
            "--gen-key DIR (generate a fresh keypair + JWKS there)",
            file=sys.stderr,
        )
        return 2

    # ---- alpha_target: refuse before scoring, keys or files (the builders re-check) ----
    if args.alpha_target is not None and not 0.0 <= args.alpha_target <= 1.0:
        print(f"sum: cannot certify: alpha_target must be a number in [0, 1]; got {args.alpha_target!r}", file=sys.stderr)
        return 2
    # ---- score or load the per-pair losses ----
    evaluation_manifest = None
    if pair_mode:
        pairs, err = _read_mint_pairs(args)
        if pairs is None:
            if err:
                print(f"sum: {err}", file=sys.stderr)
            return 2
        scorer, err = _load_meaning_scorer(args.scorer)
        if err:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        print(
            f"sum: scoring {len(pairs)} pair(s) under {scorer.name} "
            f"v{scorer.version} …",
            file=sys.stderr,
        )
        losses = [float(x) for x in score_pairs(pairs, scorer)]
        from sum_engine_internal.research.meaning.evidence import build_evaluation_manifest
        evaluation_manifest = build_evaluation_manifest(
            pairs, scorer, transform_configuration={"description": args.transform,
                                                    "generation_provenance": "caller_supplied_outputs"},
        )
        scorer_name, scorer_version = scorer.name, scorer.version
        loss_definition = args.loss_definition or (
            "bidirectional-entailment meaning-loss in [0,1]; "
            "0 = judge detects no loss"
        )
    else:
        losses, err = _read_mint_losses(args.losses)
        if losses is None:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        # Bring-your-own-proxy mode: the receipt certifies a NAMED proxy,
        # so the caller must name it — no default identity is fabricated.
        if not args.scorer_name or not args.loss_definition:
            print(
                "sum: --losses mode certifies YOUR proxy, so you must name "
                "it: --scorer-name (e.g. 'my-nli-judge') and "
                "--loss-definition (one line saying what your [0,1] number "
                "means) are required (--scorer-version recommended)",
                file=sys.stderr,
            )
            return 2
        scorer_name = args.scorer_name
        scorer_version = args.scorer_version
        loss_definition = args.loss_definition

    # ---- certify the distribution-free bound + assemble the payload ----
    try:
        guarantee = certify_meaning_risk(
            losses,
            scorer_name=scorer_name,
            scorer_version=scorer_version,
            delta=args.delta,
            method=args.method,
        )
        payload = build_payload(
            guarantee=guarantee,
            losses=losses,
            corpus_id=args.corpus_id,
            transform=args.transform,
            alpha_target=args.alpha_target,
            loss_definition=loss_definition,
            evaluation_manifest=evaluation_manifest,
        )
    except ValueError as e:
        print(f"sum: cannot certify: {e}", file=sys.stderr)
        return 2

    # ---- key material (a header or payload the signer refuses writes no key) ----
    from sum_cli._signing import dry_run_refusal, size_refusal
    private_path = None
    if args.gen_key and (err := dry_run_refusal(sign_meaning_risk_receipt, payload, args.kid)):
        print(f"sum: cannot sign: {err}", file=sys.stderr)
        return 2
    if args.gen_key:
        private_jwk, private_path, jwks_default, err = _gen_issuer_keypair(
            args.gen_key, args.kid
        )
        if private_jwk is None:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        jwks_path = args.jwks_out or jwks_default
    else:
        private_jwk, err = _load_issuer_private_jwk(args.ed25519_key, args.kid)
        if private_jwk is None:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        jwks_path = args.jwks_out
    jwks = {"keys": [{k: v for k, v in private_jwk.items() if k != "d"}]}

    # ---- sign + write ----
    try:
        envelope = sign_meaning_risk_receipt(payload, private_jwk=private_jwk, kid=private_jwk["kid"])
    except ValueError as e:
        if size_refusal(e) is None:
            raise
        print(f"sum: cannot sign: {e}", file=sys.stderr)
        return 2

    def _write_json(path, obj):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    losses_path = args.losses_out
    if losses_path is None and pair_mode:
        # Pair mode computed the losses here; without the side-band file a
        # third party could never replay the bound, so default it next to
        # the receipt. (Losses mode: the caller already has the file.)
        losses_path = args.out + ".losses.json"
    try:
        _write_json(args.out, envelope)
        if jwks_path:
            _write_json(jwks_path, jwks)
        if losses_path:
            _write_json(losses_path, {
                "judge": scorer_name,
                "judge_version": scorer_version,
                "note": "per-pair meaning-loss; side-band replay evidence",
                "losses": losses,
            })
    except OSError as e:
        print(f"sum: cannot write output: {e}", file=sys.stderr)
        return 2

    # ---- self-verify: the SAME verifier `sum verify-meaning` dispatches
    # to, over the BYTES just written (signature + replay against the
    # losses). A mint that does not verify exits 1 and says so. ----
    try:
        with open(args.out, "r", encoding="utf-8") as fh:
            written = json.load(fh)
        verified_payload = verify_meaning_risk_receipt(
            written, jwks, losses=losses
        )
    except Exception as e:  # noqa: BLE001 — any failure means: do not ship it
        print(
            json.dumps({
                "verified": False,
                "error": type(e).__name__,
                "detail": str(e),
            }),
            file=sys.stdout,
        )
        print(
            f"sum: MINT FAILED SELF-VERIFICATION — the receipt at "
            f"{args.out} does not verify ({type(e).__name__}); do not "
            f"distribute it",
            file=sys.stderr,
        )
        return 1

    # ---- narration (stderr) — mirrors examples/issue_meaning_receipt.py ----
    # It must match the SIGNED scope: without a sampling contract the payload
    # says descriptive_batch, so no confidence claim is narrated. The bound is
    # printed as signed (6 decimals), never rounded down.
    ub = payload["risk_upper_bound_micro"] / 1_000_000
    scope = payload.get("statistical_scope", "not_declared")
    print(
        f"Issued sum.meaning_risk_receipt.v1 over {len(losses)} pair(s) "
        f"under {scorer_name}\n  scope: {scope} (no sampling contract "
        f"supplied; a descriptive measurement of these pairs)\n  mean proxy "
        f"loss {guarantee.point_estimate:.4f}; conditional bound arithmetic "
        f"≤ {ub:.6f} at delta={args.delta} (n={guarantee.n}, "
        f"method={guarantee.method})",
        file=sys.stderr,
    )
    if args.alpha_target is not None:
        print(f"  controlled at alpha={args.alpha_target}: "
              f"{payload.get('controlled')}", file=sys.stderr)
    if ub >= 0.95 or payload.get("controlled") is False:
        ctrl = ("" if payload.get("controlled") is not False
                else ", and NOT controlled at your alpha")
        print(
            f"\n  ⚠️  WARNING: this bound is near-vacuous (≤ {ub:.6f}{ctrl}, "
            f"n={guarantee.n}). Small samples can produce a bound near 1.0. "
            f"More pairs alone do not establish independent sampling, "
            f"distribution match or a fixed policy.",
            file=sys.stderr,
        )
    wrote = [args.out]
    if jwks_path:
        wrote.append(jwks_path)
    if losses_path:
        wrote.append(losses_path)
    print(f"  wrote: {'  '.join(wrote)}", file=sys.stderr)
    if private_path:
        print(
            f"  wrote: {private_path} (SECRET — never share; mode 0600)",
            file=sys.stderr,
        )
    if not jwks_path:
        print(
            "  note: no public JWKS written (pass --jwks-out jwks.json) — "
            "verifiers need it",
            file=sys.stderr,
        )
    print(file=sys.stderr)
    print(
        "What this receipt does and does NOT prove: it proves the payload "
        f"was signed by the holder of the {private_jwk['kid']!r} private "
        "key, that the committed losses hash to the payload's losses_hash, "
        "and that re-running the named bound arithmetic on those losses "
        f"reproduces ≤ {ub:.6f} at delta={args.delta}. It does NOT prove "
        "that meaning was preserved: it is a descriptive batch measurement of "
        "a NAMED PROXY for meaning-loss over these pairs (an average, not "
        "per-document). A confidence reading about other documents needs "
        "independent draws from the target distribution, a fixed policy and "
        "no calibration reuse; exchangeability alone is insufficient. It does "
        "not cover arrangement, sound, connotation, or implicature.",
        file=sys.stderr,
    )
    print(file=sys.stderr)
    verify_cmd = f"sum verify-meaning {args.out}"
    if jwks_path:
        verify_cmd += f" --jwks {jwks_path}"
    replay_hint = losses_path or args.losses
    if replay_hint:
        verify_cmd += f" --losses {replay_hint}"
    print(f"Verify it (the consumer side):\n  {verify_cmd}", file=sys.stderr)

    # ---- verdict JSON (stdout) — same shape as `sum verify-meaning` ----
    from sum_verify._verdict import scope_fields
    verdict = {"verified": True, "schema": written.get("schema"), "replayed": True,
               "scorer": verified_payload.get("scorer"),
               "not_covered": verified_payload.get("not_covered"),
               **scope_fields(written.get("schema"), verified_payload, replayed=True)}
    json.dump(
        verdict, sys.stdout,
        indent=2 if getattr(args, "pretty", False) else None,
    )
    sys.stdout.write("\n")
    return 0


def cmd_mint_chain(args: argparse.Namespace) -> int:
    """Mint (issue + sign + self-verify) a ``sum.chain_receipt.v1`` from
    >= 2 ordered, already-minted meaning-risk receipts — the signed
    chain: ordered hop hashes + the integer-exact Bonferroni budget +
    optionally a directly measured end-to-end leg. Exit 0 = minted and
    self-verified, 1 = self-verification failed, 2 = usage error."""
    try:
        from sum_engine_internal.research.meaning.chain_receipt import (
            build_chain_payload,
            build_end_to_end_leg,
            sign_chain_receipt,
            verify_chain_receipt,
        )
    except ImportError:
        print(
            "sum: mint-chain needs the research + verify extras: "
            "pip install 'sum-engine[research,receipt-verify]'",
            file=sys.stderr,
        )
        return 2

    # ---- inputs ----
    if len(args.hop) < 2:
        print(
            "sum: a chain needs at least two --hop receipts (a 1-hop chain "
            "is just the hop receipt)",
            file=sys.stderr,
        )
        return 2
    hop_envelopes = []
    for path in args.hop:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                hop_envelopes.append(json.load(fh))
        except (OSError, ValueError) as e:
            print(f"sum: cannot read --hop {path!r}: {e}", file=sys.stderr)
            return 2

    end_to_end = None
    e2e_losses = None
    if args.end_to_end_losses:
        missing = [
            flag
            for flag, val in (
                ("--scorer-name", args.scorer_name),
                ("--loss-definition", args.loss_definition),
            )
            if not val
        ]
        if missing:
            print(
                f"sum: --end-to-end-losses needs {', '.join(missing)} (the "
                f"end-to-end leg must name its judge and loss)",
                file=sys.stderr,
            )
            return 2
        try:
            with open(args.end_to_end_losses, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            e2e_losses = raw["losses"] if isinstance(raw, dict) else raw
            end_to_end = build_end_to_end_leg(
                e2e_losses,
                scorer_name=args.scorer_name,
                scorer_version=args.scorer_version,
                loss_definition=args.loss_definition,
                delta=args.delta,
                method=args.method,
            )
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(
                f"sum: cannot build end-to-end leg from "
                f"{args.end_to_end_losses!r}: {e}",
                file=sys.stderr,
            )
            return 2

    try:
        payload = build_chain_payload(hop_envelopes, end_to_end=end_to_end)
    except ValueError as e:
        print(f"sum: {e}", file=sys.stderr)
        return 2

    # ---- key material (same contract as mint-meaning) ----
    if bool(args.gen_key) == bool(args.ed25519_key):
        print(
            "sum: pass exactly one of --ed25519-key FILE or --gen-key DIR",
            file=sys.stderr,
        )
        return 2
    from sum_cli._signing import dry_run_refusal, size_refusal
    if args.gen_key and (err := dry_run_refusal(sign_chain_receipt, payload, args.kid)):
        print(f"sum: cannot sign: {err}", file=sys.stderr)
        return 2
    if args.gen_key:
        private_jwk, _private_path, jwks_default, err = _gen_issuer_keypair(
            args.gen_key, args.kid
        )
        if private_jwk is None:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        jwks_path = args.jwks_out or jwks_default
    else:
        private_jwk, err = _load_issuer_private_jwk(args.ed25519_key, args.kid)
        if private_jwk is None:
            print(f"sum: {err}", file=sys.stderr)
            return 2
        jwks_path = args.jwks_out
    jwks = {"keys": [{k: v for k, v in private_jwk.items() if k != "d"}]}
    if args.hops_jwks:
        # Hops signed by other issuers: merge their public keys so the
        # self-verify below can verify every hop signature too.
        try:
            with open(args.hops_jwks, "r", encoding="utf-8") as fh:
                hops_jwks = json.load(fh)
            jwks = {"keys": list(jwks["keys"]) + list(hops_jwks.get("keys", []))}
        except (OSError, ValueError) as e:
            print(f"sum: cannot read --hops-jwks: {e}", file=sys.stderr)
            return 2

    try:
        envelope = sign_chain_receipt(payload, private_jwk=private_jwk, kid=private_jwk["kid"])
    except ValueError as e:
        if size_refusal(e) is None:
            raise
        print(f"sum: cannot sign: {e}", file=sys.stderr)
        return 2

    def _write_json(path, obj):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    try:
        _write_json(args.out, envelope)
        if jwks_path:
            _write_json(jwks_path, jwks)
    except OSError as e:
        print(f"sum: cannot write output: {e}", file=sys.stderr)
        return 2

    # ---- self-verify the WRITTEN bytes through the consumer verifier,
    # full side-band: every hop hash + signature + mirror, and the
    # end-to-end replay when present. ----
    try:
        with open(args.out, "r", encoding="utf-8") as fh:
            written = json.load(fh)
        verified = verify_chain_receipt(
            written, jwks, hop_envelopes=hop_envelopes,
            end_to_end_losses=e2e_losses,
        )
    except Exception as e:  # noqa: BLE001 — any failure means: do not ship it
        print(
            json.dumps(
                {"verified": False, "error": type(e).__name__, "detail": str(e)}
            )
        )
        print(
            f"sum: MINT FAILED SELF-VERIFICATION — the chain receipt at "
            f"{args.out} does not verify ({type(e).__name__}); do not "
            f"distribute it. If the hops were signed by another issuer, "
            f"pass their public keys via --hops-jwks.",
            file=sys.stderr,
        )
        return 1

    joint_delta = verified["joint_delta_micro"] / 1_000_000
    print(
        f"sum: chain minted — {verified['n_hops']} hops, budget "
        f"{verified['budget_micro'] / 1_000_000:.6f} at joint delta "
        f"{joint_delta:g} (descriptive: the sum of the per-hop bound values; "
        f"reading it as a joint bound needs every hop's sampling assumptions: "
        f"independent draws, a fixed policy, no calibration reuse).",
        file=sys.stderr,
    )
    if joint_delta >= 0.5:
        print("sum: WARNING — joint_delta >= 0.5: even under those assumptions "
              "the joint reading is weak-to-vacuous. Fewer hops or smaller "
              "per-hop deltas.", file=sys.stderr)
    print(
        "sum: SCOPE — the budget is the sum of the per-hop bound values "
        "(Bonferroni). It does NOT bound end-to-end loss; the "
        "end_to_end leg (if minted) is a separate direct measurement.",
        file=sys.stderr,
    )
    from sum_verify._verdict import scope_fields
    verdict = {"verified": True, "schema": written.get("schema"),
               "replayed": e2e_losses is not None, "hop_envelopes_checked": True,
               "end_to_end_replayed": e2e_losses is not None,
               "n_hops": verified["n_hops"], "chain_id": verified["chain_id"],
               **scope_fields(written.get("schema"), verified, replayed=False)}
    json.dump(
        verdict, sys.stdout,
        indent=2 if getattr(args, "pretty", False) else None,
    )
    sys.stdout.write("\n")
    return 0


def cmd_verify_meaning(args: argparse.Namespace) -> int:
    """Verify a meaning-risk OR perspective receipt as an external party —
    the on-ramp F21 (dogfood 2026-06-07) flagged as missing. Reads the
    receipt + JWKS from files, dispatches on the schema, and (with
    --losses / --group-ids side-band) replays the bound. Prints a verdict
    JSON; exit 0 = verified, 1 = rejected, 2 = usage error."""
    try:
        from sum_engine_internal.research.meaning import (
            PERSPECTIVE_SCHEMA,
            verify_meaning_risk_receipt,
            verify_perspective_risk_receipt,
        )
        from sum_engine_internal.research.meaning.receipt import (
            SUPPORTED_SCHEMA as MEANING_RISK_SCHEMA,
        )
    except ImportError as e:
        print(
            f"sum: verify-meaning needs the [research] + [receipt-verify] "
            f"extras (pip install 'sum-engine[research,receipt-verify]'): {e}",
            file=sys.stderr,
        )
        return 2

    def _read_json(path):
        if path == "-":
            return json.load(sys.stdin)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _unwrap_loss_vector(obj):
        # Accept BOTH a bare ``[..]`` vector and the metadata-wrapped shape the
        # committed fixtures use (``{"losses": [..], "judge": ..., "note": ..}``)
        # so ``--losses <committed losses file>`` replays the golden out of the
        # box. The wrapper carries useful provenance (the judge id + machine-pin
        # note); reading the ``losses`` key beats rejecting the file.
        if isinstance(obj, dict):
            for key in ("losses", "group_ids", "values"):
                if key in obj and isinstance(obj[key], list):
                    return obj[key]
        return obj

    try:
        receipt = _read_json(args.receipt)
        jwks = _read_json(args.jwks)
        losses = _unwrap_loss_vector(_read_json(args.losses)) if args.losses else None
        group_ids = _unwrap_loss_vector(_read_json(args.group_ids)) if args.group_ids else None
    except (OSError, json.JSONDecodeError) as e:
        print(f"sum: cannot read input: {e}", file=sys.stderr)
        return 2

    if (rc := shape_error(receipt, "receipt")):
        return rc
    schema = receipt.get("schema")
    if schema == PERSPECTIVE_SCHEMA and (losses is None) != (group_ids is None):
        # A perspective replay needs BOTH side-band files; with only one the
        # verifier would check the signature alone, so refuse rather than
        # print a verdict that looks replayed.
        print("sum: replaying a perspective receipt needs both --losses and "
              "--group-ids", file=sys.stderr)
        return 2
    try:
        if schema == PERSPECTIVE_SCHEMA:
            payload = verify_perspective_risk_receipt(
                receipt, jwks, losses=losses, group_ids=group_ids
            )
        elif schema == MEANING_RISK_SCHEMA:
            payload = verify_meaning_risk_receipt(receipt, jwks, losses=losses)
        else:
            print(
                f"sum: verify-meaning handles "
                f"{MEANING_RISK_SCHEMA} / {PERSPECTIVE_SCHEMA}; "
                f"got schema {schema!r}",
                file=sys.stderr,
            )
            return 2
    except Exception as e:  # noqa: BLE001 — surface every failure as rc=1
        print(
            json.dumps({"verified": False, "error": type(e).__name__, "detail": str(e)}),
            file=sys.stdout,
        )
        return 1

    from sum_verify._verdict import scope_fields
    # Scope, n / method / delta, the bound (issuer-asserted unless the losses
    # were replayed; `controlled` / `controls_all` only ride a replayed bound)
    # and, for a meaning-risk receipt, the proxy_caveat (sum_verify._verdict).
    replayed = losses is not None
    verdict = {"verified": True, "schema": schema, "replayed": replayed,
               "scorer": payload.get("scorer"),
               "not_covered": payload.get("not_covered"),
               **scope_fields(schema, payload, replayed=replayed)}
    json.dump(verdict, sys.stdout, indent=2 if getattr(args, "pretty", False) else None)
    sys.stdout.write("\n")
    return 0


# ─── Argparse wiring ─────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sum",
        description=(
            "Signed, replayable receipts for what an AI transformation did to a "
            "text's meaning. Start with `sum meaning-diff` (per-document readout) "
            "and `sum verify-meaning` (replay a signed bound offline). The "
            "CanonicalBundle attest/verify path (Gödel state integer) is the "
            "older substrate and remains available."
        ),
        epilog=(
            "Examples:\n"
            "  echo 'Alice likes cats.' | sum attest > bundle.json\n"
            "  sum verify < bundle.json                  # structural only\n"
            "  sum render < bundle.json > tome.md        # inverse: bundle → prose\n"
            "  sum render --density 0.5 < bundle.json    # half the axioms, lex-prefix\n"
            "  sum render --length 0.9 --use-worker https://sum-demo.ototao.workers.dev < bundle.json --json\n"
            "  sum attest --ed25519-key keys/issuer.pem | sum verify --strict\n"
            "  sum attest --ledger akashic.db < prose.txt\n"
            "  sum resolve prov:abc123... --db akashic.db\n"
            "  sum ledger list --db akashic.db           # NDJSON of prov_ids\n"
            "  sum ledger stats --db akashic.db --pretty\n"
            "  sum inspect -i bundle.json --pretty       # no-crypto read (or: sum inspect < bundle.json)\n"
            "  sum schema bundle                         # JSON Schema stdout\n"
            "\n"
            "Attestation layers (all optional, compose freely):\n"
            "  state integer   — content-addressed integrity (always present)\n"
            "  --signing-key   — HMAC-SHA256 for shared-secret peers\n"
            "  --ed25519-key   — Ed25519 public-key attestation (W3C VC 2.0)\n"
            "  --ledger        — per-triple byte-level ProvenanceRecords\n"
            "\n"
            "For the full feature catalog, see "
            "https://github.com/OtotaO/SUM/blob/main/docs/FEATURE_CATALOG.md"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"sum {__version__}"
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True, metavar="<command>")

    # attest
    p_attest = subparsers.add_parser(
        "attest",
        help="Extract facts from stdin prose and emit a CanonicalBundle (optionally signed).",
        description=(
            "Reads prose from stdin (or --input), extracts (subject, predicate, "
            "object) triples, mints a prime per triple via sha256_64_v1, LCMs "
            "them into a Gödel state integer, and emits a CanonicalBundle as "
            "JSON on stdout. Signatures are OPT-IN: add --signing-key for HMAC "
            "or --ed25519-key for Ed25519 public-key attestation (the two "
            "compose). Without either flag the bundle is unsigned — the state "
            "integer still content-addresses the axiom set, so structural "
            "integrity is verifiable by anyone. Exit codes: 0 on success, 2 "
            "on malformed input, 3 when extraction yields zero triples (with "
            "diagnostic on stderr; stdout stays empty)."
        ),
    )
    p_attest.add_argument("--input", "-i", help="Read from this path instead of stdin ('-' for stdin).")
    p_attest.add_argument(
        "--extractor", choices=["sieve", "llm"],
        help="Override extractor selection. Default: auto-detect (sieve if spaCy installed, llm if OPENAI_API_KEY set).",
    )
    p_attest.add_argument(
        "--model",
        help="LLM model ID (pinned snapshot) for --extractor=llm. Default: gpt-4o-mini-2024-07-18.",
    )
    p_attest.add_argument("--source", help="Source URI for the bundle. Default: sha256: of input bytes.")
    p_attest.add_argument("--branch", default="main", help="Branch name for the bundle. Default: main.")
    p_attest.add_argument("--title", default="Attested Tome", help="Tome title. Default: 'Attested Tome'.")
    p_attest.add_argument(
        "--signing-key", default=None,
        help=(
            "HMAC signing key for the bundle signature. Default: unset — "
            "no HMAC is emitted. Set this only for shared-secret peers; "
            "for public-domain transport, rely on Ed25519 + did:web / "
            "did:key (see docs/DID_SETUP.md)."
        ),
    )
    p_attest.add_argument(
        "--ed25519-key", default=None, metavar="PEM",
        help=(
            "PATH to an Ed25519 PEM private key. When set, the emitted "
            "bundle carries public_signature + public_key, verifiable by "
            "`sum verify` or any W3C VC 2.0 verifier with no shared "
            "secret. Generate a key with: python -m scripts.generate_did_web "
            "(see docs/DID_SETUP.md)."
        ),
    )
    p_attest.add_argument(
        "--ledger", default=None, metavar="DB",
        help=(
            "PATH to a provenance-ledger SQLite file. When set, record per-"
            "triple byte-level ProvenanceRecords (source URI, byte range, "
            "sentence excerpt, extractor ID) and attach the resulting "
            "prov_ids to bundle.sum_cli.prov_ids. Later: `sum resolve "
            "<prov_id> --db <DB>` retrieves the evidence span. Requires "
            "--extractor=sieve (today's only provenance-producing extractor)."
        ),
    )
    p_attest.add_argument(
        "--format", choices=["auto", "raw"], default="auto",
        help=(
            "Input format routing. ``auto`` (default) uses the file "
            "extension to route through the omni-format pivot: PDF, "
            "HTML, DOCX, EPUB, .ipynb, .json are converted to markdown "
            "via markitdown (requires `pip install "
            "'sum-engine[omni-format]'`); plaintext / .md / .txt / "
            "stdin pass through unchanged. ``raw`` reads bytes as "
            "UTF-8 with no conversion (the original behaviour). "
            "Source URI is anchored to the original input bytes "
            "either way — a receipt for a PDF binds to the PDF, not "
            "to its markdown intermediate."
        ),
    )
    p_attest.add_argument("--pretty", action="store_true", help="Pretty-print output JSON.")
    p_attest.add_argument("--verbose", "-v", action="store_true", help="Emit diagnostics on stderr.")
    p_attest.set_defaults(func=cmd_attest)

    # attest-batch
    p_attest_batch = subparsers.add_parser(
        "attest-batch",
        help="Attest each input file independently; emit one bundle per line on stdout (JSONL).",
        description=(
            "Per-file batch attestation. Reads N file paths as positional "
            "args, extracts triples from each via the sieve, mints one "
            "CanonicalBundle per file, and emits the bundles as JSONL on "
            "stdout (one compact JSON per line, in input order). Per-file "
            "failures (read errors, zero triples, extraction errors) are "
            "reported on stderr in `sum: file=<path> error=<reason>` format "
            "and the run continues. Exit code is 0 if every file produced "
            "a bundle, 1 if any failed. Signatures (--ed25519-key, "
            "--signing-key) apply to every bundle in the batch. --ledger "
            "is unsupported here (use `sum attest --ledger` per file when "
            "byte-level provenance is required)."
        ),
    )
    p_attest_batch.add_argument("files", nargs="+", help="One or more input file paths.")
    p_attest_batch.add_argument(
        "--extractor", choices=["sieve", "llm"],
        help="Override extractor selection. Default: auto-detect.",
    )
    p_attest_batch.add_argument(
        "--model",
        help="LLM model ID (pinned snapshot) for --extractor=llm. Default: gpt-4o-mini-2024-07-18.",
    )
    p_attest_batch.add_argument("--branch", default="main", help="Branch name. Default: main.")
    p_attest_batch.add_argument("--title", default="Attested Tome", help="Tome title. Default: 'Attested Tome'.")
    p_attest_batch.add_argument(
        "--signing-key", default=None,
        help="HMAC signing key applied to every bundle in the batch. Default: unset.",
    )
    p_attest_batch.add_argument(
        "--ed25519-key", default=None, metavar="PEM",
        help="PATH to an Ed25519 PEM private key. Applied to every bundle in the batch.",
    )
    p_attest_batch.add_argument(
        "--format", choices=["auto", "raw"], default="auto",
        help=(
            "Input format routing. Same semantics as `sum attest --format`. "
            "Default `auto` routes by extension: PDF/HTML/DOCX/EPUB/etc. "
            "go through markitdown; plaintext/markdown pass through. "
            "`raw` disables conversion."
        ),
    )
    p_attest_batch.add_argument(
        "--dedup-threshold", type=float, default=None, metavar="J",
        help=(
            "Skip near-duplicate inputs whose Jaccard similarity to "
            "an earlier-accepted file equals or exceeds J (range "
            "(0.0, 1.0]). Each file is sketched with a 128-permutation "
            "MinHash over word 3-shingles; skipped files are reported "
            "on stderr in `sum: file=<path> dedup_skipped jaccard=<j> "
            "duplicate_of=<earlier_path>` form. Default: disabled. "
            "Recommended: 0.85 (catches near-dups without mistaking "
            "two docs about the same topic for the same doc)."
        ),
    )
    p_attest_batch.add_argument("--verbose", "-v", action="store_true", help="Emit diagnostics on stderr.")
    p_attest_batch.set_defaults(func=cmd_attest_batch)

    # verify
    p_verify = subparsers.add_parser(
        "verify",
        help="Verify a CanonicalBundle: signatures + state-integer reconstruction.",
        description=(
            "Reads a CanonicalBundle JSON from stdin (or --input FILE) and "
            "verifies, in order: "
            "(1) Ed25519 signature over the payload line, if present. "
            "Self-contained — the public key is embedded in the bundle. "
            "(2) HMAC-SHA256 signature, if --signing-key is supplied. "
            "Supplying the key makes the HMAC mandatory: a bundle without "
            "it is rejected. Without the key, a present HMAC is reported "
            "as 'skipped' (not a pass). "
            "(3) Canonical tome reconstruction — re-derive primes via "
            "sha256_64_v1, LCM them, compare to the claimed state_integer. "
            "Exits 0 on match, 1 on signature or state mismatch, 2 on "
            "malformed input. The JSON result on stdout reports which "
            "signatures were verified vs absent vs skipped."
        ),
    )
    p_verify.add_argument("--input", "-i", help="Read from this path instead of stdin ('-' for stdin).")
    p_verify.add_argument(
        "--signing-key", default=None,
        help=(
            "HMAC key to verify the bundle's 'signature' field against. "
            "When supplied, a bundle without that HMAC signature is "
            "rejected, and an empty value is a usage error (exit 2). "
            "Omit for Ed25519-only or unsigned bundles."
        ),
    )
    p_verify.add_argument(
        "--strict", action="store_true",
        help=(
            "Require at least one verifiable signature. Fail if a "
            "signature field is present but not verifiable "
            "(e.g. HMAC present without --signing-key), or if the bundle "
            "has no signatures at all."
        ),
    )
    p_verify.add_argument("--pretty", action="store_true", help="Pretty-print result JSON on stdout.")
    p_verify.add_argument(
        "--explain", action="store_true",
        help=(
            "Emit a layered per-dimension verification report "
            "(sum.verify_explained.v1) instead of the default summary. "
            "Productizes the proof-boundary discipline: each verification "
            "dimension (cryptographic integrity / canonical reconstruction / "
            "extraction provenance / source coverage / semantic preservation / "
            "truth of content) carries its own status + detail + epistemic-"
            "status tag. See docs/ZENITH_FRAMING_2026-05-16.md §5 for the "
            "destination design of this surface."
        ),
    )
    p_verify.set_defaults(func=cmd_verify)

    # render — bundle → tome under explicit slider control. Inverse of attest.
    p_render = subparsers.add_parser(
        "render",
        help="Render a bundle's axioms back into prose under explicit slider control.",
        description=(
            "Reads a CanonicalBundle from stdin (or --input), parses its "
            "axioms back from the canonical tome, and re-emits a tome "
            "under the supplied 5-axis slider position (density / length "
            "/ formality / audience / perspective). The local path is "
            "deterministic and actions only the density slider — "
            "non-neutral length / formality / audience / perspective "
            "values are LLM-gated and require --use-worker URL to "
            "produce. With --use-worker, posts to <URL>/api/render and "
            "returns the LLM-conditioned tome plus the signed "
            "render_receipt (sum.render_receipt.v1). "
            "Default stdout: the tome text. With --json: a structured "
            "envelope including the receipt when present. --output PATH "
            "writes the tome text to a file."
        ),
    )
    p_render.add_argument("--input", "-i", help="Read bundle from this path instead of stdin ('-' for stdin).")
    p_render.add_argument(
        "--density", type=float, default=1.0, metavar="F",
        help="Axiom-coverage slider in [0, 1]. 1.0 keeps all axioms (default); 0.0 keeps none.",
    )
    p_render.add_argument(
        "--length", type=float, default=0.5, metavar="F",
        help="Length slider in [0, 1]. 0.5 = neutral (default). Non-0.5 requires --use-worker.",
    )
    p_render.add_argument(
        "--formality", type=float, default=0.5, metavar="F",
        help="Formality slider in [0, 1]. 0.5 = neutral (default). Non-0.5 requires --use-worker.",
    )
    p_render.add_argument(
        "--audience", type=float, default=0.5, metavar="F",
        help="Audience slider in [0, 1]. 0.5 = neutral (default). Non-0.5 requires --use-worker.",
    )
    p_render.add_argument(
        "--perspective", type=float, default=0.5, metavar="F",
        help="Perspective slider in [0, 1]. 0.5 = neutral (default). Non-0.5 requires --use-worker.",
    )
    p_render.add_argument("--title", default="Rendered Tome", help="Tome title. Default: 'Rendered Tome'.")
    p_render.add_argument(
        "--output", "-o", metavar="PATH", default=None,
        help="Write tome text to this path. Without it, tome text goes to stdout.",
    )
    p_render.add_argument(
        "--use-worker", metavar="URL", default=None,
        help=(
            "POST triples + slider position to <URL>/api/render and "
            "return the LLM-conditioned tome + signed render_receipt. "
            "Required when any non-density slider is non-neutral. "
            "Hosted Worker: https://sum-demo.ototao.workers.dev."
        ),
    )
    p_render.add_argument(
        "--json", action="store_true",
        help="Emit a JSON envelope on stdout (tome, sliders, mode, render_receipt if from worker).",
    )
    p_render.add_argument("--pretty", action="store_true", help="Pretty-print --json output.")
    p_render.add_argument("--verbose", "-v", action="store_true", help="Emit diagnostics on stderr.")
    p_render.set_defaults(func=cmd_render)

    # resolve
    p_resolve = subparsers.add_parser(
        "resolve",
        help="Look up a ProvenanceRecord by prov_id in a local provenance ledger.",
        description=(
            "Opens the SQLite ledger at --db (default: ./akashic.db) and "
            "returns the ProvenanceRecord matching the given prov_id. Exits "
            "0 if found, 1 if not."
        ),
    )
    p_resolve.add_argument("prov_id", help="Content-addressable provenance id (e.g. 'prov:abc123...').")
    p_resolve.add_argument("--db", default="akashic.db", help="Path to the SQLite ledger. Default: ./akashic.db.")
    p_resolve.set_defaults(func=cmd_resolve)

    # ledger — introspect a provenance ledger without a prov_id in hand.
    p_ledger = subparsers.add_parser(
        "ledger",
        help="Introspect a provenance ledger (list prov_ids, stats, branch heads).",
        description=(
            "Agentic introspection for a provenance ledger (SQLite). Three subcommands: "
            "list (NDJSON rows, one per prov_id), stats (one-shot summary), "
            "head (current state integer per branch)."
        ),
    )
    p_ledger_sub = p_ledger.add_subparsers(dest="ledger_cmd", required=True, metavar="<ledger-cmd>")

    p_list = p_ledger_sub.add_parser(
        "list",
        help="Enumerate prov_ids in the ledger (NDJSON on stdout).",
        description=(
            "Emits one JSON object per line (NDJSON): {prov_id, axiom_key, "
            "source_uri, byte_start, byte_end, timestamp, extractor_id}. "
            "Filters compose with AND: --axiom (exact axiom_key match), "
            "--since (a date or date-time; record timestamp at or after it), --limit (max rows)."
        ),
    )
    p_list.add_argument("--db", default="akashic.db", help="SQLite ledger path. Default: ./akashic.db.")
    p_list.add_argument("--axiom", default=None, help="Filter to this exact axiom_key (e.g. 'alice||like||cat').")
    p_list.add_argument("--since", default=None, help="Only records at or after this date or date-time, for example 2026-11-25 or 2026-11-25T13:19:50-05:00 (no offset = UTC).")
    p_list.add_argument("--limit", type=int, default=0, help="Max rows to emit (0 = unlimited).")
    p_list.add_argument("--verbose", "-v", action="store_true", help="Print row count on stderr.")
    p_list.set_defaults(func=cmd_ledger_list)

    p_stats = p_ledger_sub.add_parser(
        "stats",
        help="One-shot summary of ledger state: totals, timestamp range, chain tip, branches.",
    )
    p_stats.add_argument("--db", default="akashic.db", help="SQLite ledger path. Default: ./akashic.db.")
    p_stats.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    p_stats.set_defaults(func=cmd_ledger_stats)

    p_head = p_ledger_sub.add_parser(
        "head",
        help="Current state integer for one branch (--branch) or all branches.",
    )
    p_head.add_argument("--db", default="akashic.db", help="SQLite ledger path. Default: ./akashic.db.")
    p_head.add_argument("--branch", default=None, help="Specific branch name. Default: all branches.")
    p_head.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    p_head.set_defaults(func=cmd_ledger_head)

    # inspect — structural read of a bundle, no crypto, no reconstruction.
    p_inspect = subparsers.add_parser(
        "inspect",
        help="Read bundle metadata without running verification (fast, offline).",
        description=(
            "Reads a CanonicalBundle JSON and emits structural metadata: "
            "axiom counts (claimed + parsed), state integer size in digits, "
            "signature fields present, bundle + format versions, timestamp, "
            "branch, sum_cli sidecar if present. Does NOT verify signatures "
            "or reconstruct the state integer — use `sum verify` for that. "
            "Useful when an agent wants to route a bundle by shape before "
            "paying the full verify cost."
        ),
    )
    p_inspect.add_argument("--input", "-i", help="Read from this path instead of stdin ('-' for stdin).")
    p_inspect.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    p_inspect.set_defaults(func=cmd_inspect)

    # schema — JSON Schema for each shape SUM emits.
    p_schema = subparsers.add_parser(
        "schema",
        help="Emit JSON Schema for one of SUM's output shapes.",
        description=(
            "Prints a JSON Schema (Draft 2020-12) for one of SUM's output "
            "shapes. Use this to validate agent output before trusting it. "
            "Shapes: bundle (CanonicalBundle), provenance (ProvenanceRecord), "
            "credential (W3C VC 2.0 eddsa-jcs-2022)."
        ),
    )
    p_schema.add_argument(
        "shape",
        choices=["bundle", "provenance", "credential"],
        help="Which output shape to emit the schema for.",
    )
    p_schema.set_defaults(func=cmd_schema)

    # compliance — regime validators consuming sum.audit_log.v1.
    p_compliance = subparsers.add_parser(
        "compliance",
        help="Validate a sum.audit_log.v1 stream against a compliance regime.",
        description=(
            "Apply a per-regime validator to a sum.audit_log.v1 JSONL stream "
            "and emit a sum.compliance_report.v1 verdict. The audit log is "
            "regime-agnostic substrate; this verb is the actionable layer "
            "that turns it into a compliance-grade pass/fail."
        ),
    )
    p_compliance_sub = p_compliance.add_subparsers(
        dest="compliance_cmd", required=True, metavar="<compliance-cmd>",
    )

    p_comp_check = p_compliance_sub.add_parser(
        "check",
        help="Validate an audit-log stream against a regime; emit a JSON report.",
        description=(
            "Read a sum.audit_log.v1 JSONL stream from --audit-log (or stdin "
            "if '-'), validate against the named regime, emit a "
            "sum.compliance_report.v1 JSON object on stdout. Exit code is "
            "0 when ok=true, 1 otherwise — pipe-friendly for CI gates."
        ),
    )
    p_comp_check.add_argument(
        "--regime",
        required=True,
        choices=sorted(_COMPLIANCE_REGIMES.keys()),
        help=(
            "Compliance regime to validate against. Six regimes are "
            "wired: EU AI Act Article 12, GDPR Article 30, HIPAA "
            "164.312(b), ISO 27001 Annex A.8.15, SOC 2 CC 7.2, PCI "
            "DSS 4.0 Requirement 10. Use `sum compliance regimes` "
            "to list the canonical regime identifiers."
        ),
    )
    p_comp_check.add_argument(
        "--audit-log",
        required=True,
        help="Path to a sum.audit_log.v1 JSONL file ('-' for stdin).",
    )
    p_comp_check.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print the report JSON.",
    )
    p_comp_check.set_defaults(func=cmd_compliance_check)

    p_comp_regimes = p_compliance_sub.add_parser(
        "regimes",
        help="List available compliance regimes.",
        description=(
            "Emit the set of regime identifiers this CLI can validate "
            "against. Adding a new regime appends to this list; "
            "existing identifiers are stable."
        ),
    )
    p_comp_regimes.set_defaults(func=cmd_compliance_regimes)

    # transform — generic transform-registry dispatch (T1c).
    p_transform = subparsers.add_parser(
        "transform",
        help="Run a registered transform (slider / extract / compose / …).",
        description=(
            "Generic dispatch surface for the transform registry. Every "
            "transform in sum_engine_internal.transforms is callable via "
            "`sum transform apply <name>`. Output is JSON on stdout; if "
            "SUM_TRANSFORM_SIGNING_JWK + SUM_TRANSFORM_SIGNING_KID are "
            "set, the response includes a signed sum.transform_receipt.v1 "
            "envelope. See docs/TRANSFORM_REGISTRY.md."
        ),
    )
    p_transform_sub = p_transform.add_subparsers(
        dest="transform_cmd", required=True, metavar="<transform-cmd>",
    )

    p_xf_list = p_transform_sub.add_parser(
        "list",
        help="List registered transforms.",
        description=(
            "Emit a sum.transform_registry.v1 JSON document listing every "
            "registered transform with its id, requires_llm flag, and "
            "digital_source_type."
        ),
    )
    p_xf_list.add_argument(
        "--pretty", action="store_true",
        help="Pretty-print the JSON.",
    )
    p_xf_list.set_defaults(func=cmd_transform_list)

    p_xf_apply = p_transform_sub.add_parser(
        "apply",
        help="Apply a transform to input from stdin / a file.",
        description=(
            "Run the named transform with input from --input <file> "
            "(or '-' for stdin) and --parameters <json>. Emits a JSON "
            "envelope with the transform's output, the model + provider "
            "that served it, and either a signed transform_receipt (if "
            "signing keys are configured via SUM_TRANSFORM_SIGNING_JWK + "
            "SUM_TRANSFORM_SIGNING_KID env vars) or the bare hash fields "
            "for application-layer integrity checks. Exit 0 on success, "
            "1 on transform error, 2 on usage error."
        ),
    )
    p_xf_apply.add_argument(
        "transform_name",
        help="Transform id — one of: slider / extract / compose. Use "
             "`sum transform list` for the full set.",
    )
    p_xf_apply.add_argument(
        "--input", required=True,
        help="Path to a JSON file with the transform's input shape, "
             "or '-' to read from stdin.",
    )
    p_xf_apply.add_argument(
        "--parameters", default="{}",
        help="JSON object with the transform's parameters (default '{}').",
    )
    p_xf_apply.add_argument(
        "--source-chain", default=None, metavar="PATH",
        help=(
            "Optional path to a JSON file containing a list of "
            "EvidenceLink-shaped records: "
            "[{\"claim\": \"s||p||o\", "
            "\"provenance\": {\"source_uri\": \"...\", "
            "\"byte_start\": N, \"byte_end\": M}}, ...]. "
            "When supplied, the canonical hash of this chain is "
            "bound to the receipt's `source_chain_hash` field, "
            "binding the receipt to specific byte ranges of source "
            "documents. See docs/TRANSFORM_RECEIPT_FORMAT.md §1.1."
        ),
    )
    p_xf_apply.add_argument(
        "--pretty", action="store_true",
        help="Pretty-print the JSON envelope.",
    )
    p_xf_apply.set_defaults(func=cmd_transform_apply)

    # frontier — cycle through versions of a text/code, each scored.
    p_mdiff = subparsers.add_parser(
        "meaning-diff",
        help="Per-document readout: what a transform kept / dropped / added.",
        description=(
            "Compare a SOURCE and a RENDERING and print, in plain language, "
            "what the transform PRESERVED, DROPPED, and ADDED — under a named "
            "entailment judge. A per-document MEASUREMENT (the readout a "
            "writer/editor actually wants), NOT a certified bound: for "
            "corpus-level bound arithmetic use a sum.meaning_risk_receipt "
            "over a corpus (`sum verify-meaning`). The readout's loss equals "
            "the per-pair loss such a certificate is built from. Needs the "
            "[research] + [judge] extras."
        ),
    )
    p_mdiff.add_argument("source", help="source text file ('-' for stdin)")
    p_mdiff.add_argument(
        "rendering", help="rendered / transformed text file ('-' for stdin)"
    )
    p_mdiff.add_argument(
        "--scorer", default="nli", choices=["nli", "embedding"],
        help="entailment judge (default: nli — the trustworthy per-claim "
             "judge; embedding is brittle at the claim level). Both need [judge].",
    )
    p_mdiff.add_argument(
        "--json", action="store_true", help="machine-readable JSON output"
    )
    p_mdiff.set_defaults(func=cmd_meaning_diff)

    # depth-diff — kept/dropped/added at EVERY rung of the frontier + the slope.
    p_ddiff = subparsers.add_parser(
        "depth-diff",
        help="Semantic depth diff: kept/dropped/added at every compression rung + the slope.",
        description=(
            "The whole faithful→compressed path made legible. For a SOURCE and "
            "an ordered list of renderings (--version, most-faithful first), "
            "print at EACH rung what the named entailment judge says was kept, "
            "DROPPED, and ADDED, plus the local Δloss/Δcompression slope (how "
            "fast meaning is changing per unit compression here). `sum meaning-"
            "diff` is one rung; this is the whole frontier with the rate of "
            "change. A per-document MEASUREMENT, NOT a certified bound: the "
            "slope is a finite difference over a named proxy, not a rate-"
            "distortion derivative, and meaning_loss is a directed proxy loss "
            "to source (not a metric). For a (1-δ) bound use a "
            "sum.meaning_risk_receipt over a corpus. Needs [research] + [judge]."
        ),
    )
    p_ddiff.add_argument(
        "--source", required=True,
        help="Path to the source text file ('-' for stdin).",
    )
    p_ddiff.add_argument(
        "--version", action="append", metavar="PATH", default=[],
        help="A rendered version file. Repeat, most-faithful first "
             "(that order is the compression control).",
    )
    p_ddiff.add_argument(
        "--scorer", default="nli", choices=["nli", "embedding"],
        help="entailment judge (default: nli — the trustworthy per-claim "
             "judge; embedding is brittle at the claim level). Both need [judge].",
    )
    p_ddiff.add_argument(
        "--json", action="store_true", help="machine-readable JSON output"
    )
    p_ddiff.set_defaults(func=cmd_depth_diff)

    # drift-budget — meaning-loss composed across a CHAIN of transforms.
    p_drift = subparsers.add_parser(
        "drift-budget",
        help="Multi-hop drift budget: meaning-loss composed across a chain.",
        description=(
            "Measure meaning drift along a CHAIN of texts x0 → x1 → … → xN "
            "(an editing pipeline or an autonomous transform loop). Prints "
            "each hop's measured loss, the additive budget Σ Lᵢ, the "
            "directly-measured end-to-end loss, and the slack between them. "
            "A per-document MEASUREMENT, not a certified bound — and honest "
            "about the gap: the additive budget is NOT assumed to bound "
            "end-to-end drift (the slack sign is reported). For corpus-level "
            "bound arithmetic on cumulative expected per-hop loss, compose "
            "per-hop sum.meaning_risk_receipt receipts; that is descriptive "
            "unless every hop's sampling assumptions hold (independent draws, "
            "a fixed policy, no calibration reuse). Needs [research] "
            "(+ [judge] for the nli/embedding scorers)."
        ),
    )
    p_drift.add_argument(
        "texts", nargs="+",
        help="the chain, in order: x0 x1 [x2 ...] — 2+ text files ('-' for stdin)",
    )
    p_drift.add_argument(
        "--scorer", default="nli", choices=["nli", "embedding", "lexical"],
        help="meaning-loss proxy (default: nli). 'lexical' is deterministic + "
             "dependency-free (numeric budget, no per-claim drop list).",
    )
    p_drift.add_argument(
        "--json", action="store_true", help="machine-readable JSON output"
    )
    p_drift.set_defaults(func=cmd_drift_budget)

    # exchangeability — is a meaning-risk bound applicable to YOUR text?
    p_exch = subparsers.add_parser(
        "exchangeability",
        help="Advisory: is a meaning-risk bound applicable to your deployment text?",
        description=(
            "Embed a CALIBRATION corpus and a DEPLOYMENT batch with a named "
            "embedder and run the in-repo MMD two-sample test between them. A "
            "SIGNIFICANT result is evidence AGAINST exchangeability — the "
            "certified meaning-risk bound for that corpus may be OUT-OF-SCOPE "
            "for this deployment and should not be quoted. ADVISORY, never "
            "gating: it does not change or re-sign any bound. Turns the "
            "exchangeability caveat (previously prose-only) into a measured "
            "signal. Needs [research] + [judge]."
        ),
    )
    p_exch.add_argument("calibration", help="calibration corpus: JSON list of texts (or one doc per line)")
    p_exch.add_argument("deployment", help="deployment batch: JSON list of texts (or one doc per line)")
    p_exch.add_argument("--corpus-id", required=True, help="the calibration corpus_id the bound is certified over")
    p_exch.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="embedding model for the distribution comparison")
    p_exch.add_argument("--alpha", type=float, default=0.05, help="significance level (default 0.05)")
    p_exch.add_argument("--n-perm", type=int, default=2000, dest="n_perm", help="permutations (default 2000)")
    p_exch.add_argument("--json", action="store_true", help="machine-readable JSON report")
    p_exch.set_defaults(func=cmd_exchangeability)

    p_frontier = subparsers.add_parser(
        "frontier",
        help="Build + cycle a render frontier over a source and its versions.",
        description=(
            "Score one or more rendered versions of a source (text or "
            "code) against it and cycle through them. Versions are given "
            "most-faithful first via repeated --version; that order is "
            "the compression control. With --scrub T (0..1) the command "
            "prints just the version at that position on the "
            "faithful→compressed path; otherwise it emits a "
            "sum.render_frontier.v1 JSON overview with each version's "
            "MEASURED meaning-loss (a per-document measurement under a "
            "named proxy — not a guarantee; the marginal distribution-"
            "free guarantee is a separate sum.meaning_risk_receipt.v1). "
            "With --distill the path is GENERATED from --source itself, "
            "fully offline (deterministic sieve extraction → density "
            "sweep) — no pre-made versions needed. "
            "Needs the [research] extra. See docs/PRODUCT_VISION.md."
        ),
    )
    p_frontier.add_argument(
        "--source", required=True,
        help="Path to the source text/code file ('-' for stdin).",
    )
    p_frontier.add_argument(
        "--version", action="append", metavar="PATH", default=[],
        help="A rendered version file. Repeat, most-faithful first. "
             "Omit when using --distill (which generates the versions).",
    )
    p_frontier.add_argument(
        "--distill", action="store_true",
        help="Generate the faithful→compressed path from --source itself, "
             "fully offline (deterministic sieve extraction → density "
             "sweep; no LLM, no network, no $). Mutually exclusive with "
             "--version.",
    )
    p_frontier.add_argument(
        "--steps", type=int, default=5, metavar="N",
        help="With --distill: number of points on the path (default 5).",
    )
    p_frontier.add_argument(
        "--density-floor", type=float, default=0.1, dest="density_floor",
        metavar="F",
        help="With --distill: density at the most-compressed end "
             "(default 0.1; the faithful end is always 1.0).",
    )
    p_frontier.add_argument(
        "--scrub", type=float, default=None, metavar="T",
        help="Position 0..1 on the faithful→compressed path; print just "
             "that version's text (the cycler). Omit for the JSON overview.",
    )
    p_frontier.add_argument(
        "--scorer", default="lexical", choices=["lexical", "embedding", "nli"],
        help="Meaning-loss proxy. 'lexical' (default): word-overlap, "
             "offline, but MISRANKS paraphrase (extractive-only). "
             "'embedding': a local sentence-embedding judge — "
             "paraphrase-aware, offline, zero-$. 'nli': a local NLI "
             "cross-encoder — directional entailment (credits paraphrase "
             "AND catches contradiction); the strongest, deterministic, "
             "offline. embedding/nli need the [judge] extra "
             "(transformers + torch [+ sentencepiece for nli]).",
    )
    p_frontier.add_argument(
        "--pretty", action="store_true",
        help="Pretty-print the JSON overview.",
    )
    p_frontier.set_defaults(func=cmd_frontier)

    # study — machine-studying: a corpus → a verifiable cheatsheet.
    p_study = subparsers.add_parser(
        "study",
        help="Study a corpus into a verifiable cheatsheet (machine-studying).",
        description=(
            "Study a corpus of documents into a reusable, optionally-signed "
            "CHEATSHEET, after Li's 'Machine Studying' "
            "(jacobxli.com/blog/2026/machine-studying). Composes substrate "
            "SUM already owns: extract each --doc/--corpus document → compose "
            "the bundles (LCM-union of triples → one SUM-of-SUMs) → render the "
            "merged bundle down a faithful→compressed density path (the "
            "notes). Reports SUM's native EXPERTISE scalar (weighted AUC of "
            "fidelity vs. consultation budget, favouring the cheap end) and, "
            "with --certify --research + a signing key, signs a "
            "sum.meaning_risk_receipt.v1 over the per-document loss of "
            "consulting the cheatsheet. Honest boundary: expertise + the "
            "frontier losses are per-run MEASUREMENTS under a named proxy (an "
            "analogy to studying-expertise, not a task-accuracy metric); the "
            "receipt is IN-SAMPLE (the same documents are studied and "
            "measured), a descriptive measurement. Offline + zero-$ on the "
            "default sieve path. Emits sum.study_artifact.v1 JSON. Needs the "
            "[research] (+ [sieve]) extra. See docs/MACHINE_STUDYING_"
            "APPLICABILITY.md."
        ),
    )
    p_study.add_argument(
        "--corpus", metavar="DIR",
        help="Directory to study; globs *.txt/*.md/*.text recursively.",
    )
    p_study.add_argument(
        "--doc", action="append", metavar="PATH", default=[],
        help="A single document to add to the corpus. Repeatable. "
             "Combine with --corpus or use on its own.",
    )
    p_study.add_argument(
        "--scorer", default="nli", choices=["lexical", "embedding", "nli"],
        help="Meaning-loss proxy (default 'nli', a local NLI cross-encoder; "
             "needs [judge]). 'lexical' is offline/word-overlap but MISRANKS "
             "paraphrase. 'embedding' is a local paraphrase-aware judge.",
    )
    p_study.add_argument(
        "--steps", type=int, default=5, metavar="N",
        help="Number of points on the faithful→compressed path (default 5).",
    )
    p_study.add_argument(
        "--density-floor", type=float, default=0.1, dest="density_floor",
        metavar="F",
        help="Density at the most-compressed end (default 0.1; faithful end "
             "is always 1.0).",
    )
    p_study.add_argument(
        "--study-density", type=float, default=None, dest="study_density",
        metavar="D",
        help="Density of the emitted cheatsheet (default = --density-floor, "
             "the smallest/cheapest note).",
    )
    p_study.add_argument(
        "--corpus-id", default="study-corpus-v0", dest="corpus_id",
        metavar="ID",
        help="Name of the studied corpus recorded by --certify "
             "(default 'study-corpus-v0').",
    )
    p_study.add_argument(
        "--certify", action="store_true",
        help="Research only (needs --research): sign an IN-SAMPLE "
             "sum.meaning_risk_receipt.v1 over the per-document loss of "
             "consulting the cheatsheet. Requires --signing-jwk + --kid.",
    )
    p_study.add_argument(
        "--research", action="store_true",
        help="Required with --certify: accept an in-sample, descriptive receipt.",
    )
    p_study.add_argument(
        "--signing-jwk", dest="signing_jwk", metavar="FILE",
        help="Ed25519 private JWK file used to sign the --certify receipt.",
    )
    p_study.add_argument("--kid", help="Key id for the --certify receipt.")
    p_study.add_argument(
        "--alpha", type=float, default=0.05, metavar="A",
        help="Delta for the --certify bound arithmetic (default 0.05).",
    )
    p_study.add_argument(
        "--method", default="hoeffding",
        choices=["auto", "hoeffding", "clopper_pearson", "empirical_bernstein"],
        help="Conformal bound method for --certify (default 'hoeffding').",
    )
    p_study.add_argument(
        "--out", metavar="FILE",
        help="Write the study artifact JSON here instead of stdout.",
    )
    p_study.add_argument(
        "--pretty", action="store_true", help="Pretty-print the JSON.",
    )
    p_study.set_defaults(func=cmd_study)

    # mint-meaning — the ISSUER on-ramp (twin of verify-meaning); productizes
    # examples/issue_meaning_receipt.py.
    p_mint = subparsers.add_parser(
        "mint-meaning",
        help="Mint a signed meaning-risk receipt over your own pairs or losses (issuer side).",
        description=(
            "Issue, sign, and immediately self-verify a "
            "sum.meaning_risk_receipt.v1 over YOUR OWN data — the issuer "
            "half of the trust loop (`sum verify-meaning` is the consumer "
            "half). Give (source, rendering) pairs to score locally under a "
            "named judge, or bring pre-computed per-pair losses in [0,1] "
            "from your own proxy. The receipt signs a descriptive batch "
            "measurement of the named proxy over your pairs plus conditional "
            "upper-bound arithmetic: an average, NOT per-document, NOT "
            "'meaning' itself. A confidence reading needs independent draws "
            "from the target distribution, a fixed policy and no calibration "
            "reuse (exchangeability alone is insufficient). After writing, the "
            "receipt is re-verified through the same verifier "
            "`sum verify-meaning` uses (signature + replay); a mint that "
            "does not verify exits 1. Verdict JSON on stdout, narration on "
            "stderr. Exit 0 = minted and verified, 1 = self-verification "
            "failed, 2 = usage error. Needs [research] + [receipt-verify] "
            "(+ [judge] for the embedding/nli scorers)."
        ),
    )
    p_mint.add_argument(
        "--source", action="append", metavar="FILE", default=[],
        help="A source text file ('-' for stdin). Repeat, paired in order "
             "with --rendering.",
    )
    p_mint.add_argument(
        "--rendering", action="append", metavar="FILE", default=[],
        help="The transformed/rendered version of the matching --source.",
    )
    p_mint.add_argument(
        "--pairs", metavar="JSONL", default=None,
        help='JSONL file, one {"source": "...", "rendering": "..."} per '
             "line — alternative to repeated --source/--rendering.",
    )
    p_mint.add_argument(
        "--losses", metavar="FILE", default=None,
        help="Bring-your-own-proxy mode: JSON array of per-pair losses in "
             '[0,1] (or {"losses": [..]}). Mutually exclusive with pairs; '
             "requires --scorer-name + --loss-definition.",
    )
    p_mint.add_argument(
        "--scorer", default="embedding", choices=["embedding", "nli"],
        help="Entailment judge for scoring pairs (default: embedding — "
             "local, paraphrase-aware; nli is the strongest). Both need "
             "the [judge] extra.",
    )
    p_mint.add_argument(
        "--scorer-name", dest="scorer_name", default=None,
        help="--losses mode: NAME of the proxy that produced your losses "
             "(required there — the receipt names the proxy it measures).",
    )
    p_mint.add_argument(
        "--scorer-version", dest="scorer_version", default="unversioned",
        help="--losses mode: version of your proxy (default 'unversioned').",
    )
    p_mint.add_argument(
        "--loss-definition", dest="loss_definition", default=None,
        help="One line saying what the [0,1] loss means. Required in "
             "--losses mode; defaults to the entailment-judge description "
             "in pairs mode.",
    )
    p_mint.add_argument(
        "--corpus-id", required=True,
        help="Names YOUR calibration corpus (the batch measured), e.g. "
             "'support-emails-v0' — the bound is meaningless without it.",
    )
    p_mint.add_argument(
        "--transform", required=True,
        help="Names what produced the renderings, e.g. 'summarize:gpt-4o' "
             "or 'translate:en-fr'.",
    )
    p_mint.add_argument(
        "--delta", type=float, default=0.05,
        help="Delta for the bound arithmetic (default 0.05); 1 - delta is a "
             "confidence level only with independent draws, a fixed policy "
             "and no calibration reuse.",
    )
    p_mint.add_argument(
        "--method", default="empirical_bernstein",
        choices=["auto", "hoeffding", "clopper_pearson", "empirical_bernstein"],
        help="Conformal bound (default empirical_bernstein — tightest for "
             "low-variance losses; clopper_pearson needs binary 0/1 losses).",
    )
    p_mint.add_argument(
        "--alpha-target", dest="alpha_target", type=float, default=None,
        help="Optional risk level you want controlled; the receipt records "
             "whether the bound met it (the `controlled` field).",
    )
    p_mint.add_argument(
        "--ed25519-key", dest="ed25519_key", metavar="FILE", default=None,
        help="Existing Ed25519 signing key: a PKCS8 PEM (as from "
             "`python -m scripts.generate_did_web`) or a private JWK JSON.",
    )
    p_mint.add_argument(
        "--gen-key", dest="gen_key", metavar="DIR", default=None,
        help="Generate a fresh Ed25519 keypair into DIR: private_jwk.json "
             "(SECRET, mode 0600, never overwritten) + jwks.json (public).",
    )
    p_mint.add_argument(
        "--kid", default="my-issuer-key-1",
        help="Key id stamped in the receipt + JWKS (default "
             "'my-issuer-key-1').",
    )
    p_mint.add_argument(
        "--out", required=True, metavar="FILE",
        help="Where to write the signed receipt envelope JSON.",
    )
    p_mint.add_argument(
        "--jwks-out", dest="jwks_out", metavar="FILE", default=None,
        help="Where to write the public JWKS (share this). Default: "
             "DIR/jwks.json with --gen-key; not written otherwise.",
    )
    p_mint.add_argument(
        "--losses-out", dest="losses_out", metavar="FILE", default=None,
        help="Where to write the per-pair losses (side-band replay "
             "evidence). Default in pairs mode: <out>.losses.json; not "
             "written in --losses mode (you already have the file).",
    )
    p_mint.add_argument(
        "--pretty", action="store_true", help="Pretty-print the verdict.",
    )
    p_mint.set_defaults(func=cmd_mint_meaning)

    # mint-chain — bind >= 2 minted meaning-risk receipts into a signed
    # chain (ordered hop hashes + Bonferroni budget + optional direct
    # end-to-end leg). The composed half of the drift-budget math.
    p_chain = subparsers.add_parser(
        "mint-chain",
        help=(
            "Mint a sum.chain_receipt.v1 binding ordered meaning-risk "
            "receipts + their composed additive budget (research)."
        ),
        description=(
            "Issue, sign, and immediately self-verify a signed chain "
            "over >= 2 already-minted sum.meaning_risk_receipt.v1 files "
            "(order matters: pass --hop in transformation order). The "
            "budget is the sum of the per-hop bound values (Bonferroni), "
            "descriptive unless every hop's sampling assumptions hold; it "
            "does NOT bound end-to-end loss — mint the "
            "optional --end-to-end-losses leg for the direct measurement. "
            "Exit 0 = minted and verified, 1 = self-verification failed, "
            "2 = usage error."
        ),
    )
    p_chain.add_argument(
        "--hop", action="append", required=True, metavar="RECEIPT",
        help="per-hop meaning-risk receipt file, repeated in chain order",
    )
    p_chain.add_argument(
        "--hops-jwks", metavar="FILE", default=None,
        help=(
            "public JWKS for hop issuers when the hops were signed by a "
            "different key than the chain (keys are merged for self-verify)"
        ),
    )
    p_chain.add_argument(
        "--end-to-end-losses", metavar="FILE", default=None,
        help=(
            "per-pair source->final losses (bare list or {'losses': [...]}) "
            "to compute the DIRECT end-to-end leg alongside the budget"
        ),
    )
    p_chain.add_argument(
        "--scorer-name", default=None,
        help="judge identity for the end-to-end leg (required with it)",
    )
    p_chain.add_argument("--scorer-version", default="1")
    p_chain.add_argument(
        "--loss-definition", default=None,
        help="loss definition for the end-to-end leg (required with it)",
    )
    p_chain.add_argument("--delta", type=float, default=0.05)
    p_chain.add_argument(
        "--method", default="hoeffding",
        choices=["auto", "hoeffding", "clopper_pearson", "empirical_bernstein"],
    )
    p_chain.add_argument(
        "--ed25519-key", dest="ed25519_key", metavar="FILE", default=None,
        help="issuer private key (OKP JWK JSON or PKCS8 PEM)",
    )
    p_chain.add_argument(
        "--gen-key", dest="gen_key", metavar="DIR", default=None,
        help="generate a fresh Ed25519 keypair into DIR (refuses overwrite)",
    )
    p_chain.add_argument("--kid", default="my-issuer-key-1")
    p_chain.add_argument("--out", required=True, metavar="FILE")
    p_chain.add_argument(
        "--jwks-out", dest="jwks_out", metavar="FILE", default=None
    )
    p_chain.add_argument("--pretty", action="store_true")
    p_chain.set_defaults(func=cmd_mint_chain)

    # verify-meaning — external-party on-ramp for the meaning receipt family.
    p_vm = subparsers.add_parser(
        "verify-meaning",
        help="Verify a meaning-risk or perspective receipt (as a third party).",
        description=(
            "Verify a sum.meaning_risk_receipt.v1 or "
            "sum.perspective_risk_receipt.v1 envelope against a JWKS — the "
            "external-party path (you did not issue it). Dispatches on the "
            "receipt's schema. With --losses (and --group-ids for a "
            "perspective receipt) supplied as JSON files, ALSO replays the "
            "bound. Prints a verdict JSON; exit 0 = verified, 1 = rejected, "
            "2 = usage error. Needs [research] + [receipt-verify]."
        ),
    )
    p_vm.add_argument("receipt", help="Path to the receipt JSON ('-' for stdin).")
    p_vm.add_argument("--jwks", required=True, help="Path to the public JWKS JSON.")
    p_vm.add_argument(
        "--losses", default=None,
        help="Optional path to a JSON array of per-pair losses (enables replay).",
    )
    p_vm.add_argument(
        "--group-ids", dest="group_ids", default=None,
        help="JSON array of cohort labels; a perspective replay needs it AND --losses.",
    )
    p_vm.add_argument("--pretty", action="store_true", help="Pretty-print the verdict.")
    p_vm.set_defaults(func=cmd_verify_meaning)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("sum: interrupted", file=sys.stderr)
        return 130
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 — CLI is the top-level boundary.
        print(f"sum: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
