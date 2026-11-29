# SUM — Claude Code repo notes

Instructions that Claude Code inherits every session in this repo. Keep this
short. Repo-wide engineering conventions live in `docs/`; this file is for
rules a Claude Code session needs to know that are not otherwise obvious from
the code.

## Onboarding a memory-less session

If this is your first turn in this repo, read these files in order and you
will have the full picture.

### Operational compass — READ FIRST

00. **[`docs/NORTH_STAR.md`](docs/NORTH_STAR.md)** — **the standing
   doctrine; read before everything else, including the rest of this
   file.** The destination, the falsifiable wager, seven invariants,
   the corrected trap definitions (each paid for at real cost), the
   mechanical session protocol, and the succession rule for
   disagreeing with it (measure, don't vibe). Where it conflicts with
   the charter or any handover below, NORTH_STAR wins — it encodes
   the corrections learned after they were written.

These planning artifacts are how the project actually operates.
The charter is the detailed map; the deliberation has the decision tree;
the zenith framing has the destination; the bench-hardening plan has
the empirical-discipline worktrail. **A session that skips these will
auto-pivot to substrate work and miss the standing direction.**

00a. **[`docs/CHARTER_2026-05-17.md`](docs/CHARTER_2026-05-17.md)** —
   operational charter. Intent, the Why (three layers), strategy
   (substrate first → adoption through writers → standards via
   real-customer pull → product-company only if a funder pays for
   it), objectives (short / medium / long term), success criteria
   (with explicit false-signals / auto-pivot-trap warnings),
   constraints (10 "won't do" rules), the operational loop
   (per-session / weekly / on-grant-signal / on-dogfood-finding /
   monthly / on-external-pull cadences). Supersedes scattered
   framing across this document and other memory entries for
   strategic-direction questions.

00b. **[`docs/PRODUCT_DELIBERATION_2026-05-14.md`](docs/PRODUCT_DELIBERATION_2026-05-14.md)**
   — tactical deferral artifact. Three-option analysis (writer's
   tool / standardization / omni-modal) + the grant-outcome
   decision tree (per-branch next-action so signal arrival doesn't
   trigger re-deliberation from scratch). Reference for the
   "scope-before-signal" rule that gates substrate work during
   grant-decision windows.

00c. **[`docs/ZENITH_FRAMING_2026-05-16.md`](docs/ZENITH_FRAMING_2026-05-16.md)**
   — destination framing. SUM as the chain-of-custody layer for
   AI-transformed knowledge. Three new concepts persisted from a
   cross-session deliberation: **Perspective Receipts** (rename
   the 5-axis sliders as named perspectives — novice / expert /
   regulator / etc.), **Trust Profiles** (`sum verify --profile
   <use-case>` bundling compliance regimes as product features),
   **Epistemic Nutrition Label** (per-artifact user-visible
   summary of the proof-boundary discipline). Plus the canonical
   one-sentence opener and the layered `sum verify --explain` v1
   output design.

00d. **[`docs/BENCH_HARDENING_FROM_QCVV.md`](docs/BENCH_HARDENING_FROM_QCVV.md)**
   — empirical-benchmark hardening plan distilled from Hashim et
   al., PRX Quantum 6, 030202 (2025). Five tasks (T5 negative-
   control corpus → T1 iterated round-trip → T4 drift-composition
   audit → T2 capability regions → T3 DKW worst-case bounds);
   recommended order T5 → T1 → T4 → T2 → T3. Hard rules: no use
   of "guarantee" downstream of this plan without a same-commit
   benchmark receipt; no quantum-vocabulary imports (Pauli, Choi,
   fidelity-as-alias). Three new schemas
   (`sum.iterated_round_trip_drift.v1`,
   `sum.slider_capability_region.v1`,
   `sum.slider_drift_bench.v2`).

### Historical research-arc handovers (retired 2026-09-02)

The nine `docs/SESSION_HANDOVER_*` documents (about 2,000 lines) were removed from the
working tree on 2026-09-02. They are preserved verbatim at the tag
[`archive-2026-09-02`](https://github.com/OtotaO/SUM/blob/archive-2026-09-02/docs), together with `docs/archive/`.
The doctrine (NORTH_STAR 4f) names handover-minting as the anti-pattern; the rolling
continuation state lives in the private memory that auto-loads each session, and
`CHANGELOG.md` is the in-repo narrative. Read those instead of re-creating this list.

1. **[`CHANGELOG.md`](CHANGELOG.md)** — release history. `[0.1.0]`
   was the first PyPI release (2026-04-22); `[0.2.0]` /`[0.2.1]`
   are hygiene fixes; `[0.3.0]` (2026-04-23) added the agentic
   introspection surface (`sum ledger`, `sum inspect`, `sum schema`).
   Versioned sections follow, up to the current release; `[Unreleased]`
   holds what merged after it.
2. **[`docs/PROOF_BOUNDARY.md`](docs/PROOF_BOUNDARY.md)** — proved-vs-
   measured discipline for every claim in the repo. Section 1.3.1 covers
   the cross-runtime Ed25519 trust triangle (Python ↔ Node ↔ Browser).
3. **[`docs/FEATURE_CATALOG.md`](docs/FEATURE_CATALOG.md)** — **170** numbered
   features (current at 2026-05-25; the post-0.7.0 catalog refresh added
   entries 169–170 — evidence-chain layer + T1 iterated round-trip runner;
   v3 / v3.1 / F3 diagnostic ship as research under the `[research]` extras
   flag, not as catalog features), each with a reproducible verification
   command. Summary at the bottom gives the Production / Scaffolded /
   Designed counts (currently 151 / 18 / 1). Counts are mechanically
   refreshed; treat them as authoritative over any prose in this file.
4. **[`Makefile`](Makefile)** — every dev command canonicalised. `make help`
   renders the full list. Common ones: `make install`, `make test`,
   `make xruntime`, `make smoke`.
5. **[`docs/NEXT_SESSION_PLAYBOOK.md`](docs/NEXT_SESSION_PLAYBOOK.md)**: the
   standing plan from 2026-09-25, with per-item status lines. Read its live contents;
   historical priority numbers and phase labels are not current authorization
   gates. The operator's explicit direction and measured defects determine the
   current work.
6. **[`docs/SLIDER_CONTRACT.md`](docs/SLIDER_CONTRACT.md)** — slider
   product contract. Five axes, per-axis drift formulas, fact-
   preservation thresholds, the v0.4 → v0.7 NLI-audit / scale-bench /
   prompt-hardening arc. Canonical source for the headline numbers
   (current render prompts, n=16 long docs, SUM's Python renderer with
   OpenAI gpt-4o-mini: median LLM-axis fact preservation = 1.000 in
   v0.7 and v0.8, min 0.700 and 0.545, up from 0.111 in v0.6, p10 0.750
   in v0.7; catastrophic outliers eliminated 2 → 0; the Worker's
   renders, Claude Haiku 4.5 by default, are not benchmarked). These
   are **measured, not same-commit-replayable** — the bench harness
   (`Tests/benchmarks/slider_drift_bench.py`) has an implemented execution loop, but no
   `sum.slider_drift_bench.v1` receipt is committed; closing that to a
   replayable guarantee is bench-hardening T2/T3 (per
   `docs/BENCH_HARDENING_FROM_QCVV.md` §6, "Median 1.000" is a
   marketing claim until the DKW bound lands). See the reproducibility
   note in the doc itself.
7. **[`docs/SLIDER_V02_RESEARCH.md`](docs/SLIDER_V02_RESEARCH.md)** —
   research/methodology behind the slider's v0.2+ substrate. Itself
   stale relative to the current head (pre-v0.7) but useful as
   context: which choices the survey validated as load-bearing
   (verifiable rewards, cycle-consistency, content-addressed
   provenance, IB Pareto frontier), MontageLie threat model,
   constrained-decoding rationale, NLI audit positioning.
8. **[`docs/RENDER_RECEIPT_FORMAT.md`](docs/RENDER_RECEIPT_FORMAT.md)** —
   wire spec for the trust loop. `sum.render_receipt.v1`: Ed25519
   (RFC 8032) over JCS-canonical bytes (RFC 8785), wrapped as
   detached JWS (RFC 7515 §A.5) with public keys distributed via
   JWKS (RFC 7517). Defines payload field semantics, six-step
   verifier algorithm, cross-runtime canonicalisation rule (the
   integer-vs-float-zero gotcha), trust scope (what a verified
   receipt does and does NOT prove), key rotation cadence, C2PA
   `digital_source_type` alignment. Source-of-truth for every
   receipt-related claim PR A or any future doc-pass writes.
9. **[`CHANGELOG.md`](CHANGELOG.md) `[0.4.0]`** — its Phase E.1
   v0.4 to v0.8 subsections; v0.9.A to v0.9.A.2 have no entry of their own. v0.4 NLI audit
   verified the slider product claim; v0.5 Worker render path + slider
   UI; v0.6 long-doc scale verification (n=16); v0.7 prompt hardening
   eliminated catastrophic outliers; v0.8 four-layer defence against
   `LengthFinishReasonError`; v0.9.A render receipts (signed JWS +
   JWKS); v0.9.A.1 review-pass triple-sort + doc-bytes regen; v0.9.A.2
   route `/.well-known/*` through Worker + keygen polish.
10. **[`docs/SHEAF_HALLUCINATION_DETECTOR.md`](docs/SHEAF_HALLUCINATION_DETECTOR.md)** —
    research direction (2026-05-01). Specifies a sheaf-Laplacian
    consistency score over signed render-receipt manifolds, grounded
    in Gebhart, Hansen & Schrater (2023, AISTATS, arXiv:2110.03789)
    and the sheaf-Laplacian theory of Hansen & Ghrist (2019). The
    SUM-to-Knowledge-Sheaves mapping is charted concretely (§2.3 of
    that doc); v1/v2/v3 procedures specified; falsifiable predictions
    named; bounded claims set. Code exists under the `[research]` extra
    (`sum_engine_internal/research/sheaf_laplacian*.py`, about 1,559 LOC, with
    tests); it is research, not a cataloged feature. This is the first artifact that
    grounds SUM's primitives inside the peer-reviewed categorical-AI
    conversation; read it before adding new research-flavoured
    directions to the project.

Shipping surface at the current HEAD: the `sum` binary. The version is
whatever `pyproject.toml` says; the published version is
`meta/repo_manifest.json` `release.pypi_published_version` (refreshed on
every release; the CI drift gate keeps it honest). Do not copy a version
number into this file. 0.8.0 published the `sum_verify` SDK + the
dependency-light `[verify]` extra (`pip install "sum-engine[verify]"` —
`cryptography` + `joserfc` + the base `sympy`, and no numpy/scipy/torch) and folded the
meaning-loss frontier arc into the release behind the `[research]` extra; see
`CHANGELOG.md`). **Shipped in 0.8.0 (the `[verify]` SDK is production; the rest
`[research]`-flagged):** the
meaning-loss frontier arc, now **matured into the closed arXiv Paper-1
binding gate** (PRs #270–#298; full detail in the 2026-06-09 handover
at tag `archive-2026-09-02`). `sum.meaning_risk_receipt.v1` + `sum.perspective_risk_receipt.v1`
(signed, replayable certificates over a *named meaning-loss proxy*;
float-free integer-micro wire; mean confidence bound requiring independent calibration sampling via Hoeffding /
Clopper–Pearson / **empirical-Bernstein**; group-conditional + Bonferroni
joint coverage), the cross-runtime JS verifier
(`single_file_demo/meaning_receipt_verifier.js`), the `sum verify-meaning`
CLI, `RenderFrontier` + `sum frontier`, the unified
`docs/RECEIPT_FAMILY_SPEC.md`, the **provenance-first** product vision
(`docs/PRODUCT_VISION.md` — "attest, don't detect"), and **two REAL
binding-gate receipts over real public benchmark corpora (BillSum, CC0;
opus-100, licence unspecified)**
(`fixtures/meaning_receipts_billsum/` CC0 ≤ 0.6455 at δ = 0.05;
`fixtures/meaning_receipts_translation/` opus-100 ≤ 0.4124 at δ = 0.05, 39/64
at zero loss; both descriptive: fixed-prefix samples, not independent draws,
so no 95% confidence reading applies) — both hardened by a 5-skeptic pre-publication audit. A
**final-form Paper-1 draft** merged in PR #298. Then the **adoption arc**
(PRs #300–#302; see that handover's §9): a 30-guest adoption
simulation found **the honesty IS the moat** (rigorous skeptics = warmest) and
ranked the demand; shipped the `verify-meaning` on-ramp fix (#300, the bug 8
guests hit on our own golden), `python -m sum_cli` (#301), and **`sum
meaning-diff`** (#302 — the per-document "what was kept/dropped/added" readout,
the #1 demand; built as the atomic unit a **multi-hop drift budget** will
compose = the convergent next move). This arc is
research/dream-layer; it is **not** cataloged in `FEATURE_CATALOG.md` (same
convention as v3/sheaf). The one non-research substrate change is the
**jcs RFC-8785 float-canonicalisation fix** (#297, cross-runtime signature
correctness). See `docs/MEANING_LOSS_FRONTIER.md` + `docs/PRODUCT_VISION.md`
+ `docs/RECEIPT_FAMILY_SPEC.md` + `docs/arxiv/PAPER1_DRAFT.md`. v0.7.0 closed the transform-
substrate arc — `sum.transform_receipt.v1` wire format, transform
registry (slider / extract / compose), `POST /api/transform` Worker
route, `sum transform` CLI subcommand, T4 source-chain binding, T5
ShareableRender, T6 multi-school extract, 20-fixture cross-runtime
K-matrix, Python LLM-axis slider dispatch, opt-in replay-defense
window check across all four verifier surfaces, multi-provider
cascade in `LiveLLMAdapter.from_model` (OpenAI / Anthropic-via-Worker
/ HF / NIM / Groq / Cerebras / Ollama / llama.cpp / `local:`), per-IP
rate limiter + BYO-key gate on public Worker LLM-axis routes, `sum
verify --explain` layered output (`sum.verify_explained.v1`), F1 / F7
fixes, T5 negative-control bench corpus. **Post-0.7.0 on main:** T1
iterated-round-trip CLOSED (PRs #248 + #250 — three K=10 receipts,
median drift unchanged on the tested corpora; some individual documents worsen); F4 attest-axioms-field fix
(#251 — Scenario A's `attest → compose` step unblocked); F12
v1/v2/v3 NIM rate-limit retry hardening (#246 / #247 / #249).
T4 drift-composition audit: PR #252 supplied historical analysis. The corrected
v2 reanalysis is descriptive; interval overlap does not establish equivalence
or a 95% composition-invariance guarantee. The Node verifier in `standalone_verifier/`, and the
browser demo in `single_file_demo/`, both verify Ed25519 on the same
bundle bytes — single_file_demo extended in PR #243 with cascade
BYO-keys + CLI-recipe builder. The cross-runtime harness (`make
xruntime` → K1 / K1-mw / K2 / K3 / K4, plus `make xruntime-adversarial`
→ A1–A8) checks Python ↔ Node on every PR; no browser engine runs in CI,
so the browser demo's verification is not CI-tested.

**Bench-hardening worktrail status** (per `docs/BENCH_HARDENING_FROM_QCVV.md`,
recommended order T5 → T1 → T4 → T2 → T3):
- T5 — negative-control corpus: **DONE** (`fixtures/bench_receipts/negative_control_2026-05-17.json`)
- T1 — iterated round-trip: **CLOSED 2026-05-21** (PRs #248 + #250; interpretation corrected 2026-09-09, see the plan doc)
- T4 — drift-composition audit: **CLOSED 2026-05-22** (PR #252, merged; descriptive analysis corrected 2026-09-09)
- T2 — volumetric capability regions for slider bench: **OPEN** (needs `sum.slider_drift_bench.v1` receipts)
- T3 — DKW worst-case bounds for render receipt trust scope: **OPEN** (needs `sum.slider_drift_bench.v1` receipts)

**Internal research surfaces (NOT shipping, but present in repo):**
- `api/quantum_router.py` + `quantum_main.py` — FastAPI surface with 26+ endpoints (`/state`, `/sync`, `/branch`, `/merge`, `/zk/prove`, `/zk/verify`, `/peers`, `/time-travel`, `/auth/token`, etc.). working code, 58/58 tests pass via pytest default discovery (`Tests/test_phase13_zenith.py`, `test_phase14_ouroboros.py`, `test_phase15_abi.py`, `test_browser_extension.py`). NOT in PyPI wheel (`pyproject.toml` excludes `api*`); NOT in live Worker; NOT in dogfood quickstart. Banners at top of both files explain. **Promote to a shipping `[api]` extra only if a named buyer or grant deliverable explicitly references one of the endpoint clusters.** Demoted 2026-05-30 per operator decision following deeper-audit triage; of the substrate it composes, `GodelStateAlgebra` and `AkashicLedger` are reachable from the shipping `sum_cli` entry point; `OuroborosVerifier`, `DivisibilityWitness` (renamed from `ZKSemanticProver`; not zero-knowledge), and `EpistemicMeshNetwork` are reached only by `api/`, bench runners, and tests (import-graph walk, 2026-09-02).

If you're about to make a change and want to know what's already deferred,
check the task list for items marked "deferred" (Wikidata QIDs SPARQL
disambiguation, `sha256_128_v2` activation, browser-bench perf numbers).

## Out of scope — do not cross-repo edit

- Anything under `~/SUMequities` or `github.com/OtotaO/SUMequities`. That
  is a personal-portfolio repo with its own Claude Code session; SUM the
  engine ships independently and does not maintain portfolio-narrative
  artifacts. If the portfolio needs a description of SUM, it authors one
  in its own repo or pulls from `README.md` via its own loader.
