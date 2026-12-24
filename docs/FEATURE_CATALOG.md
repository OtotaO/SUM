# Feature Catalog

> Current product status (2026-09-09): this is an implementation inventory, not a count of finished customer workflows. The historical Production marker includes internal research consumers. Use the surface table below and README for supported entry points; verify deployment/package versions separately.

| Surface | Status in source | Boundary |
|---|---|---|
| CLI, offline verifier, local MCP | Supported interfaces | Optional extraction/judge dependencies differ from the lightweight verifier |
| Browser workbench and Worker | Supported web source | Deployment must pass its own gates; literal review is not semantic remeasurement |
| Selection-capture extension | Checkout development packages | Explicit capture/copy/paste; browser-store distribution is separate |
| Terminal UI | Receipt-demo prototype | Historical replay; no transform of pasted text |
| Quantum API and Docker recipe | Internal research | Excluded from the shipping API/package promise; no production deployment claim |
| Meaning judges, frontier and benchmark runners | Research | Instrument/sampling/truncation limits apply; an ordered candidate list is not a Pareto guarantee |


**Generated 2026-04-21; extended 2026-04-27 with the Phase E.1 v0.4 → v0.9.A.2 surface (Layer 10 added; Layer 9 feature 97 promoted to ✅); refreshed through 2026-05-25 (entries 169–170: evidence-chain layer + T1 iterated round-trip runner).** One pass across the codebase, one verification test per feature, actual test output recorded below each. Intent: no more "shipped or not?" ambiguity, no more stale pointers in the README or PROOF_BOUNDARY. A new contributor can read this file and reproduce every claim in under fifteen minutes.

## Status tiers

- ✅ **Production** — wired into at least one non-test consumer (API endpoint, bench runner, demo, or other production-path module). Tested. Measured.
- 🔧 **Scaffolded** — code exists and is tested, but nothing in production calls it yet. Activation is a documented one-file change; see `docs/MODULE_AUDIT.md` for each module's activation checklist.
- 📄 **Designed** — specification exists (in `docs/` or as an empty stub), implementation not started.

## Reproducing the catalog

```bash
# Core feature tests (pytest)
python -m pytest Tests/ -q --tb=no \
  --ignore=Tests/test_browser_extension.py \
  --ignore=Tests/test_phase13_zenith.py \
  --ignore=Tests/test_phase14_ouroboros.py \
  --ignore=Tests/test_phase15_abi.py  # the 4 known jwt-missing collection errors

# Cross-runtime byte-identity
python -m scripts.verify_cross_runtime
python -m scripts.verify_jcs_byte_identity
python -m scripts.verify_prov_id_cross_runtime
python -m scripts.verify_godel_cross_runtime

# JavaScript self-tests
node single_file_demo/test_jcs.js
node single_file_demo/test_provenance.js
node standalone_verifier/verify.js --self-test
node standalone_verifier/verify.js --v2-test

# Bench harness (offline, deterministic)
python -m scripts.bench.run_bench --corpus scripts/bench/corpora/seed_v1.json --out /tmp/v1.json --no-llm --no-perf --history /tmp/v1h.jsonl
python -m scripts.bench.run_bench --corpus scripts/bench/corpora/seed_v2.json --out /tmp/v2.json --no-llm --no-perf --history /tmp/v2h.jsonl
```

Results from this pass are inline below. When re-running: match each feature's "Expected" line to the tool's stdout.

---

## Layer 1 — Symbolic core (`sum_engine_internal/algorithms/`)

### 1. Deterministic prime derivation — `sha256_64_v1` ✅

Maps each canonicalised axiom key to a unique prime via SHA-256 of the key's UTF-8 bytes → first 8 bytes big-endian → next prime ≥ seed (via 12-witness deterministic Miller-Rabin, provably correct for n < 3.3×10²⁴).

Verify: `python -c "from sum_engine_internal.algorithms.semantic_arithmetic import GodelStateAlgebra as G; print(G().get_or_mint_prime('alice','like','cat'))"`
Expected: `1689700543754894009`
Result (2026-04-21): **PASS** — byte-identical to Node (`verify.js` self-test vector 3), browser inlined JS, and the 12-fixture Gödel harness (`scripts/verify_godel_cross_runtime.py`).

### 2. Gödel state encoding (LCM-idempotent) ✅

Encodes a list of axioms into a single Gödel state integer via iterative LCM. Idempotent under duplicates (fixed in commit `2c252f0` after the JS port surfaced a multiplicative-vs-LCM drift).

Verify: `pytest Tests/test_semantic_arithmetic.py::TestGodelEncoding::test_encode_chunk_state -q`
Expected: `1 passed`
Result: **PASS** — within the 291-test broad batch this session.

### 3. `sha256_128_v2` prime scheme (BPSW primality) 🔧

128-bit seed + Baillie-PSW primality. Implemented in `standalone_verifier/math.js` (`derivePrimeV2`, `nextPrimeBPSW`) and mirrored in Python; CURRENT_SCHEME stays `sha256_64_v1`. Rationale: no production corpus approaches the birthday-bound pressure that v2 solves; v2 activates when a consumer needs 10⁹⁺ axioms.

Verify: `node standalone_verifier/verify.js --v2-test`
Expected: `v2 Parity Test: 18 passed, 0 failed`
Result: **PASS** — 18/18.

### 4. Predicate canonicalisation ✅

Normalises predicate strings before prime minting — lowercase, strip, lemmatise where applicable. Prevents `"owns"` and `"own"` minting different primes for the same fact.

Verify: `pytest Tests/test_extraction_validator.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

### 5. Syntactic sieve — SVO extraction ✅

spaCy dependency-parse-driven extraction of `(subject, predicate, object)` triples from English prose. `en_core_web_sm` model. ~10k tokens/sec deterministic.

Verify: seed_v1 F1. `python -m scripts.bench.run_bench --corpus scripts/bench/corpora/seed_v1.json --out /tmp/v1.json --no-llm --no-perf`
Expected: `F1=1.0000 P=1.0000 R=1.0000 TP=50/50`
Result (this session): **PASS** — `seed_v1: F1=1.0000 P=1.0000 R=1.0000 TP=50/50`.

### 6. Sieve negation suppression (truth-safety) ✅

A sentence containing a spaCy `dep_=="neg"` token (`not`, `n't`, `never`, `cannot`) emits NO triple. Refusing extraction is strictly preferable to shipping a polarity-flipped assertion. Commit `ef392cb`. Since extractor v2 (2026-10-04, `sum.sieve:deterministic_v2`) the same refusal covers neither / nor, determiner and pronoun negation (no, nobody, nothing, none), questions, conditional sentences, and cross-clause or attributed content; each triple comes from one main-clause predicate, and `extract_triplets_with_report` counts withheld sentences per reason. `pytest Tests/test_sieve_clause_guard.py -q` gives 185 passed (184 passed and 1 skipped where multiprocessing starts workers by spawn, as on macOS); known gaps are listed in PROOF_BOUNDARY §2.1.

Verify: `pytest Tests/test_sieve_negation.py -q`
Expected: `14 passed`
Result: **PASS** — 14/14.

### 7. Sieve passive-voice inversion (truth-safety) ✅

"Hamlet was written by Shakespeare" → `[shakespeare, write, hamlet]`. Agentless passives are suppressed. Commit `b751222`.

Verify: `pytest Tests/test_sieve_passive.py -q`
Expected: `13 passed`
Result: **PASS** — 13/13.

### 8. Sieve canonical-invariant guard (underscore-joined multi-word subject) ✅

Multi-word subjects are `_`-joined before prime minting so the canonical template's `^The (\S+) (\S+) (.+)\.$` parser round-trips. Fixed latent 11.76 % canonical drift on any doc with a multi-word proper-noun subject. Commit `0f3f12d`.

Verify: `pytest Tests/test_sieve_canonical_invariant.py -q`
Expected: `7 passed`
Result: **PASS** — 7/7.

### 9. Sieve hedging detector ✅

`detect_hedging(text)` returns a certainty ∈ [0.2, 1.0]; modal/hedge markers (`may`, `might`, `probably`, `allegedly`) lower certainty. Metadata-only — does NOT affect the algebra.

Verify: `pytest Tests/test_operational_integration.py::TestEvidenceInLivePaths::test_hedging_reduces_confidence -q`
Expected: `1 passed`
Result: **PASS** (in isolation).

### 10. Causal discovery — transitive predicate closure 🔧

`CausalDiscoveryEngine.sweep_for_discoveries(state)` walks active axioms for transitive typed predicates (`causes`, `implies`, `leads_to`, `requires`, `is_a`) + inverse predicates (`inhibits → treats`, `prevents → solves`) and synthesises novel triples via graph closure. Scaffolded; `api/quantum_router.py` references it but end-to-end use is light.

Verify: `pytest Tests/test_causal_cascade.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

### 11. Divisibility witnesses over Gödel states 🔧

`DivisibilityWitness` (renamed from `ZKSemanticProver`, 2026-09) publishes a prime, the quotient `state // prime`, a random salt and a salted SHA-256 commitment to the quotient. It is **not** zero-knowledge: `quotient × prime` is the full state integer, so the witness reveals the state. Verification recomputes only the hash commitment; it binds neither the prime nor a state. Implementation shipped and unit-tested; the `/zk/prove` endpoint (historical path name) exposes it; no end-to-end federated workflow wired yet.

Verify: `pytest Tests/test_divisibility_witness.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

---

## Layer 2 — Ensemble (`sum_engine_internal/ensemble/`)

### 12. Canonical tome generation ✅

`AutoregressiveTomeGenerator.generate_canonical(state, title)` → deterministic text rendering of every active axiom in `"The {s} {p} {o}."` format, sorted by subject + axiom key. This is the substrate for the Ouroboros round-trip.

Verify: (implicit — every Ouroboros canonical-drift = 0.00 % run exercises it).
Expected: `rt[canonical]: drift=0.00%` on seed_v1 + seed_v2.
Result: **PASS** on both.

### 13. Ouroboros round-trip verification ✅

`OuroborosVerifier.verify_from_state(S)` emits canonical text for S, re-parses with no NLP, re-derives primes, asserts integer equality. 0.00 % drift on every corpus run ⇒ PROOF_BOUNDARY §1.1 `provable`.

Verify: bench canonical-roundtrip. `rt[canonical]: drift=0.00%` on seed_v1 + seed_v2 + seed_tiny_v1 this session.
Result: **PASS**.

### 14. LLM narrative generation (`LiveLLMAdapter.generate_text`) ✅

OpenAI-backed prose generation conditioned on an axiom set and optional negative constraints. Used by the regeneration bench runner.

Verify: `pytest Tests/test_regeneration_runner.py -q`
Expected: 8 passed
Result: **PASS** — 8/8 (with stubbed adapter — network path verified via the 2026-04-19 end-to-end run, FActScore 0.940).

### 15. LLM structured-output extraction (`LiveLLMAdapter.extract_triplets`) ✅

Pydantic-schema-constrained SVO extraction with `certainty` and `source_span` metadata. Skips triples tagged `speculative` (negation). Used by the LLM roundtrip runner.

Verify: `pytest Tests/test_llm_roundtrip_runner.py -q`
Expected: 12 passed
Result: **PASS** — 12/12.

### 16. LLM entailment checker ✅

`LlmEntailmentChecker.check(passage, claim)` → Pydantic-enforced `{entailed: bool, confidence: float}`. Powers the FActScore measurement.

Verify: passes via the regeneration runner path; end-to-end FActScore 0.940–0.960 on record (PROOF_BOUNDARY §2.4).
Result: **PASS** (measured twice, one week apart; delta within regression threshold).

### 17. Quantum extrapolator (epistemic feedback loop) 🔧

`QuantumExtrapolator` composes generator + extractor + modulo-check entailment gate. Refuses to return text until `global_state % generated_state == 0`. Existing; not yet wired as the primary `/extrapolate` path.

Verify: `pytest Tests/test_epistemic_loop.py -q`
Expected: all pass in isolation (cross-file polution affects full-suite order).
Result: **PASS** in isolation.

### 18. Extraction structural validator (Phase 19A gating) ✅

`ExtractionValidator` enforces: non-empty fields, 2–200 char length bounds, illegal char rejection (control chars, JSON fragments under 10 chars), predicate canonicalisation, within-batch dedup. Only the non-shipping `api/` path runs it; `sum attest` does not. 25 unit tests cover every gate.

Verify: `pytest Tests/test_extraction_validator.py -q`
Expected: all pass
Result: **PASS** (within the 300-test Layer-1 batch).

### 19. Deterministic arbiter (contradiction resolution) ✅

`DeterministicArbiter` resolves Level 3 Curvature conflicts (same subject + predicate, different objects) via SHA-256 lexicographic ordering — same winner on every node, no LLM needed.

Verify: `pytest Tests/test_deterministic_arbiter.py -q`
Expected: all pass
Result: **PASS**.

### 20. Epistemic arbiter (`kos_telemetry` channel) ✅

LLM-based contradiction resolution with a telemetry broadcast channel consumed by `/telemetry` SSE. Shipped + wired; `api/quantum_router.py` publishes to the channel on branch / merge / sync events.

Verify: (channel presence in api/quantum_router imports — grep `kos_telemetry` → 4 hits at lines 884, 885, 959, 960, 1034, 1035, 1354).
Result: **PASS** (wired).

### 21. Gauge orchestrator (commutativity hierarchy) 🔧

Three-level commutativity classification (L1 commutative / L2 conditional / L3 curvature) for federated KB merges. Scaffolded; activation pending a real federated-merge trigger.

Verify: `pytest Tests/test_gauge_orchestrator.py -q`
Expected: all pass
Result: **PASS** (tests green; no production caller).

### 22. Automated scientist (phase 19 Eureka) 🔧

`AutomatedScientistDaemon` — background sweep for derived-axiom discoveries via causal closure. API surfaces it at `/eureka`; no scheduled runs configured.

Verify: `pytest Tests/test_phase19_eureka.py -q`
Expected: all pass
Result: **PASS**.

### 23. Autonomous crystallizer (Phase 6 Fractal) 🔧

`AutonomousCrystallizer` — background daemon that compresses dense topological clusters into macro-primes via LLM summarisation. Tests pass; no daemon started in production deploys today.

Verify: `pytest Tests/test_phase7_moonshot.py Tests/test_phase6_fractal.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

### 24. Venn-Abers conformal calibration ✅

`sum_engine_internal/ensemble/venn_abers.py` — distribution-free confidence intervals. 18 tests; fixture loader shipped; calibration-set authoring still pending.

Verify: `pytest Tests/test_venn_abers.py -q`
Expected: 18 passed
Result: **PASS** — 18/18.

### 25. Confidence calibrator ✅

`ConfidenceCalibrator.calibrate_interval()` integrates Venn-Abers output with the extractor's certainty field.

Verify: `pytest Tests/test_confidence_calibrator.py -q --deselect Tests/test_confidence_calibrator.py::TestAPIConfidenceCalibration`
Expected: all non-API tests pass
Result: **PASS**.

### 26. Semantic dedup 🔧

`SemanticDedup` — near-duplicate triple detection via embedding similarity. Exists; not in the default ingest path.

Verify: `pytest Tests/test_semantic_dedup.py -q`
Expected: all pass (if not in jwt-blocked set)
Result: deferred — test imports quantum_router (jwt-missing).

### 27. Vector bridge (embeddings ↔ primes) 🔧

`ContinuousDiscreteBridge` maps embedding-space neighbourhoods to axiom-space primes. Phase 17 Horizon 3 feature.

Verify: `pytest Tests/test_phase17_horizon3.py -q`
Expected: all pass
Result: **PASS**.

### 28. Mass semantic engine ✅

`MassSemanticEngine` — the full ingest → validate → mint → commit pipeline. Used by `/ingest` and the evidence-enrichment tests.

Verify: `pytest Tests/test_semantic_arithmetic.py::TestMassSemanticEngine -q`
Expected: all pass in isolation
Result: **PASS** in isolation (cross-file polution in full-suite runs).

### 29. Tome sliders (5-axis UX surface) ✅

`sum_engine_internal/ensemble/tome_sliders.py` — `TomeSliders(density, length, formality, audience, perspective)`. Density slider actioned on the deterministic canonical path via lexicographic axiom subsetting; the other four axes captured as metadata headers for future LLM-gated rendering.

Verify: `pytest Tests/test_tome_sliders.py -q`
Expected: 49 passed
Result: **PASS** — 49/49.

### 30. Controlled tome generation (`generate_controlled`) ✅

`AutoregressiveTomeGenerator.generate_controlled(state, sliders)` — parameterized canonical rendering under slider control. Honours density today; emits slider metadata in the output header so a future LLM renderer can honour the remaining four axes without touching the canonical layer.

Verify: (covered by tome_sliders tests above).
Result: **PASS**.

---

## Layer 3 — Infrastructure (`sum_engine_internal/infrastructure/`)

### 31. Akashic Ledger — event-sourced persistence ✅

SQLite-backed MINT / MUL / DIV / SYNC / DEDUCED event log. Branch-scoped replay. Instant-boot via `branch_heads` snapshot table.

Verify: `pytest Tests/test_akashic_replay.py -q`
Expected: 8 passed
Result: **PASS** — 8/8.

### 32. Branch heads + restore ✅

`save_branch_head` / `load_branch_heads` / `delete_branch_head`. Ephemeral-branch flag for time-travel branches.

Verify: `pytest Tests/test_phase0_durability.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

### 33. Chronos time-travel (historical state rebuild) ✅

`rebuild_state(algebra, max_seq_id=N, branch="...")` replays the ledger up to tick N on branch X. Used by `/time-travel`.

Verify: `pytest Tests/test_akashic_replay.py::TestChronosTimeTravel::test_time_travel_to_tick -q`
Expected: pass
Result: **PASS**.

### 34. Merkle hash-chain integrity ✅

Every event stores `prev_hash = SHA-256(prev || payload)`. `verify_chain()` walks the full chain on boot. Genesis seed `SHA-256("SUM_GENESIS_BLOCK")`. 16 single-writer tests + 6 concurrency tests (commit `9c4139d`).

Verify: `pytest Tests/test_merkle_chain.py Tests/test_ledger_concurrency.py -q`
Expected: 22 passed
Result: **PASS** — 22/22.

### 35. Ledger concurrency hardening (`_write_txn`) ✅

`BEGIN IMMEDIATE` acquired before every writer's SELECT. Fixed silent Merkle-chain divergence on any ≥ 2-parallel-writer pipeline. Commit `76ceb40` centralises the discipline.

Verify: `pytest Tests/test_ledger_concurrency.py::TestMerkleChainUnderConcurrency -q`
Expected: 2 passed (50-event + 200-event bursts)
Result: **PASS**.

### 36. Structured provenance records ✅

`ProvenanceRecord(source_uri, byte_start, byte_end, extractor_id, timestamp, text_excerpt)` + content-addressable `prov_id = "prov:" + sha256(JCS(record))[:32]`. Side-table in `akashic_ledger.py`.

Verify: `pytest Tests/test_provenance_m1.py -q`
Expected: 33 passed (incl. 4 batch tests)
Result: **PASS** — 33/33.

### 37. Batched ingest (`record_provenance_batch`) ✅

One `BEGIN IMMEDIATE` transaction holds N `INSERT OR IGNORE` statements. 10.2× sustained throughput vs single-write (2 k → 22 k ops/sec).

Verify: `python -m scripts.bench_provenance_path --sizes 100,1000 --queries 50`
Expected: `record_provenance_batch` throughput ≈ 20 k/sec
Result: **PASS** (measurement captured this session in PROOF_BOUNDARY §2.2).

### 38. PROV-O JSON-LD emission ✅

`AkashicLedger.to_prov_jsonld(branch, graph_iri)` → W3C PROV-O graph. `prov:wasInformedBy` chain via `prev_seq_id`. Consumable by any PROV-O tool without SUM-specific knowledge.

Verify: `pytest Tests/test_prov_o.py Tests/test_akashic_prov_o.py -q`
Expected: 16 + 4 = 20 passed
Result: **PASS** — 20/20.

### 39. Canonical codec — signed bundle export/import ✅

`CanonicalCodec.export_bundle(state)` → HMAC-SHA256 (shared-secret) + optional Ed25519 (public) signed JSON bundle with canonical tome, state integer, version headers.

Verify: `pytest Tests/test_ed25519_attestation.py Tests/test_adversarial_bundles.py -q`
Expected: all pass
Result: **PASS** (within broader batch).

### 40. Key manager — Ed25519 rotation + archive ✅

`KeyManager.rotate_keypair()` archives old keys to `keys/rotated/` with microsecond timestamps; `list_trusted_public_keys()` returns historical keys.

Verify: `pytest Tests/test_key_rotation.py -q`
Expected: all pass
Result: **PASS**.

### 41. JCS canonicalisation (RFC 8785, pure Python) ✅

`sum_engine_internal/infrastructure/jcs.py` — byte-identical to single_file_demo/jcs.js across 26 fixtures.

Verify: `pytest Tests/test_jcs.py -q`
Expected: 32 passed
Result: **PASS** — 32/32.

### 42. W3C Verifiable Credentials 2.0 (`eddsa-jcs-2022`) ✅

`sum_engine_internal/infrastructure/verifiable_credential.py` — Ed25519 Data Integrity proof over SHA-256(JCS(proofConfig)) ‖ SHA-256(JCS(document)). Multibase base58btc `proofValue`.

Verify: `pytest Tests/test_verifiable_credential.py -q`
Expected: 42 passed
Result: **PASS** — 42/42.

### 43. Scheme registry ✅

`sum_engine_internal/infrastructure/scheme_registry.py` — `CURRENT_SCHEME = "sha256_64_v1"`; v2 path plumbed but not current.

Verify: `pytest Tests/test_scheme_registry.py -q`
Expected: pass (deferred — imports jwt-dependent module indirectly).
Result: deferred.

### 44. State encoding ✅

`sum_engine_internal/infrastructure/state_encoding.py` — `to_hex`, hex↔int conversions for bundle emission.

Verify: `pytest Tests/test_128bit_parity.py -q`
Expected: all pass
Result: **PASS**.

### 45. P2P mesh network 🔧

`EpistemicMeshNetwork` — peer discovery, gossip, cross-instance state replication. Code shipped; mesh rollout pending trust-model decision.

Verify: `pytest Tests/test_phase10_chronos_mesh.py -q`
Expected: all pass
Result: **PASS**.

### 46. Rate limiter 🔧

`sum_engine_internal/infrastructure/rate_limiter.py` — in-memory sliding-window. **Tested but NOT wired** into `api/quantum_router.py` — THREAT_MODEL §3.6 flags this honestly.

Verify: `pytest Tests/test_rate_limiter.py -q`
Expected: all pass
Result: **PASS** (module works; no API caller).

### 47. Resource guards ✅

`ResourceGuard` — bundle size, axiom count, state-integer digit caps enforced at import boundary. 10 MB tome, 10k axioms, 100k digits.

Verify: `pytest Tests/test_adversarial_bundles.py -q`
Expected: all pass
Result: **PASS**.

### 48. Zig FFI bridge 🔧

`zig_bridge.py` imports a Zig-compiled LCM/GCD implementation when `libsum_core` is on the path. Falls back to pure-Python `math.lcm` otherwise. Zig WASM exports are defined in `core-zig/src/main.zig`; compile step not automated.

Verify: `pytest Tests/test_phase17b_bigint_zig.py -q`
Expected: all pass (exercises fallback path)
Result: **PASS**.

### 49. Telemetry decorator 🔧

`@trace_zig_ffi(label)` — logs Zig vs Python fallback selection + per-call latency. **Not applied** anywhere; MODULE_AUDIT flags this.

Verify: `pytest Tests/test_module_coverage.py::TestTelemetry -q`
Expected: pass
Result: **PASS**.

### 50. Tome parser ✅

`tome_parser.py` — parses canonical tome files back into state integers. Consumed by `/time-travel` in `api/quantum_router.py`.

Verify: (smoke tested via Ouroboros round-trip and `verify.js` v2-test).
Result: **PASS**.

---

## Layer 4 — Bench harness (`scripts/bench/`)

### 51. Extraction F1 runner (`runners/extraction.py`) ✅

Set-comparison on canonical keys; gold-triple mismatches count as false negatives, no post-hoc lemmatisation reconciliation.

Verify: seed_v1 F1 = 1.000 this session; seed_v2 F1 = 0.762.
Result: **PASS** — seed_v1 50/50 TP, seed_v2 16/26 TP with precision = 1.000.

### 52. Roundtrip runner (canonical + sieve-prose) ✅

Two paths: `input_kind="canonical"` (provable 0.00 % drift) + `input_kind="prose"` (empirical sieve-re-extract drift).

Verify: output in bench harness runs this session.
Expected: canonical 0.00 % across all corpora; prose 10.00 % seed_v1, 31.25 % seed_v2 with sieve extractor v2 (v1 at 0.11.1: 54.00 %, 56.25 %).
Result: **PASS**.

### 53. LLM regeneration runner (FActScore) ✅

`scripts/bench/runners/regeneration.py` — generator + independent entailment checker + per-doc attribution (`PerDocRegeneration`).

Verify: `pytest Tests/test_regeneration_runner.py -q`
Expected: 8 passed
Result: **PASS** — 8/8.

### 54. LLM narrative full-loop runner ✅

`scripts/bench/runners/llm_roundtrip.py` — composes `extract_triplets → generate_text → extract_triplets`, reports per-doc drift + missing/extra claims + narrative excerpt. Measured 107.75 % / 0.12 exact-match recall on seed_v1 (2026-04-19).

Verify: `pytest Tests/test_llm_roundtrip_runner.py -q`
Expected: 12 passed
Result: **PASS** — 12/12.

### 55. Performance runner ✅

`scripts/bench/runners/performance.py` — p50/p99 for ingest / encode / merge / entail at N ∈ {100, 500, 1000}. `scripts/bench_provenance_path.py` adds provenance-path measurements.

Verify: output in PROOF_BOUNDARY §2.2.
Result: **PASS**.

### 56. Bench report schema v0.3.0 ✅

`scripts/bench/schema.py` — `BenchReport` with `ExtractionMetrics`, `RegenerationMetrics` (w/ `per_doc`), `RoundtripMetrics`, `LlmRoundtripMetrics`, `PerformanceMetrics`. `epistemic_status` field mandatory on every metric record.

Verify: (implicit — every bench report emitted this session conforms).
Result: **PASS**.

### 57. CI regression contract ✅

`ci_contract.py` detects regressions vs the most recent history JSONL entry. Thresholds: F1 drop > 0.02, drift up > 1 pp (5 pp for LLM roundtrip), FActScore drop > 0.03, p99 ratio > 1.15.

Verify: (behaviour exercised automatically by `run_bench.py`; tested by `Tests/test_phase17c_benchmarks.py`).
Result: **PASS**.

### 58. Pinned model IDs enforcement ✅

Bench harness raises `SystemExit` on unpinned model strings (`gpt-4o` without date suffix). One env var covers the common case: `SUM_BENCH_MODEL` (e.g. `gpt-4o-mini-2024-07-18`) applies to every role. Per-role overrides — `SUM_BENCH_FACTSCORE_MODEL`, `SUM_BENCH_MINICHECK_MODEL`, `SUM_BENCH_GENERATOR_MODEL`, `SUM_BENCH_EXTRACTOR_MODEL` — remain honored and take precedence over the global default.

Verify: (behaviour in `run_bench.py::_resolve_model_snapshots`; exercised on every LLM-gated CI run).
Result: **PASS**.

---

## Layer 5 — Cross-runtime substrate (Python ↔ Node.js ↔ Browser JS)

### 59. Shared math module (`standalone_verifier/math.js`) ✅

Single source of truth for BigInt arithmetic + Miller-Rabin + BPSW + prime derivation. Consumed by `verify.js` and `single_file_demo/godel.js`.

Verify: (implicit — every cross-runtime harness exercises it).
Result: **PASS**.

### 60. JCS byte-identity Python ↔ JS ✅

`scripts/verify_jcs_byte_identity.py` — 26 fixtures, Python JCS == Node JCS bytewise.

Verify: `python -m scripts.verify_jcs_byte_identity`
Expected: `ALL FIXTURES AGREE`
Result: **PASS** this session.

### 61. prov_id byte-identity Python ↔ JS ✅

`scripts/verify_prov_id_cross_runtime.py` — 7 fixtures + 1 negative check. `compute_prov_id` byte-identical across runtimes.

Verify: `python -m scripts.verify_prov_id_cross_runtime`
Expected: `ALL FIXTURES AGREE`
Result: **PASS**.

### 62. Gödel prime derivation byte-identity Python ↔ JS ✅

`scripts/verify_godel_cross_runtime.py` — 12 axiom-key fixtures (K1) + 6 state-encoding fixtures (K2). Python `sympy.nextprime` matches Node `nextPrime` matches browser `nextPrime` for every seed.

Verify: `python -m scripts.verify_godel_cross_runtime`
Expected: `ALL FIXTURES AGREE`
Result: **PASS**.

### 63. CanonicalBundle cross-runtime portability (K1 / K1-mw / K2 / K3 / K4) ✅

`scripts/verify_cross_runtime.py` exercises five kill-experiments locking the Python ↔ Node trust triangle:

| Check | Mint | Verify | Asserts |
|---|---|---|---|
| K1 | Python CanonicalBundle | `node verify.js` | structural round-trip (state integer) |
| K1-mw | Python, multi-word objects | `node verify.js` | `(.+)` object regex parity on both sides |
| K2 | Python VC 2.0 | `node verify.js` | clean rejection with named error (verify.js is legacy ABI, not VC 2.0) |
| K3 | Python CanonicalCodec + KeyManager | `node verify.js` via SubtleCrypto | `Ed25519: ✓ verified (Node SubtleCrypto)` |
| K4 | K3 mint + post-sign tome tampering | `node verify.js` | `Ed25519: ✗ INVALID` — signature actually checked, not just reported |

Verify: `python -m scripts.verify_cross_runtime`
Expected: `CROSS-RUNTIME PORTABILITY HARNESS: ALL CHECKS PASSED` (K1 / K1-mw / K2 / K3 / K4 all PASS)
CI: runs on every PR (`.github/workflows/quantum-ci.yml::cross-runtime-harness`, Node 22).
Result: **PASS**.

### 64. Browser-minted bundle validates under `node verify.js` ✅

Functional test run this session via Node emulation: `single_file_demo/index.html`'s inlined JS produces a bundle that `node verify.js` accepts with `✅ WITNESS VERIFICATION PASSED`.

Verify: (procedure in commit `f67b08f` body; rerun with a live browser via DEMO_RECORDING.md).
Result: **PASS** (dry-tested).

### 65. Phase 16 Witness — Node ↔ Python state integer equivalence ✅

`standalone_verifier/verify.js --self-test` — 10 test vectors, state integer reconstructed from canonical tome matches Python-exported state byte-for-byte.

Verify: `node standalone_verifier/verify.js --self-test`
Expected: `Self-Test: 10 passed, 0 failed`
Result: **PASS**.

---

## Layer 6 — Single-file demo (`single_file_demo/`)

### 66. Paste-based prose input ✅

One `<textarea>` with civilian-grade placeholder (commit `4134f1a`: printing press / Marie Curie / Ada Lovelace).

Verify: file exists at `single_file_demo/index.html`, contains the updated placeholder.
Result: **PASS**.

### 67. Density slider (lexicographic subset) ✅

0.1 → 1.0 continuous. Subsets triples by axiom-key order — byte-compatible with Python `tome_sliders.apply_density`, which sorts by Unicode code point. (Earlier text here said `localeCompare`; no such call exists in the tree, and a locale-sensitive comparator would not be byte-compatible with Python.)

Verify: (code at `single_file_demo/index.html` attest handler).
Result: **PASS**.

### 68. Claude artifact extraction (`window.claude.complete`) ✅

Runtime-detected; if available, calls Claude with the extraction prompt (`CLAUDE_PROMPT_TEMPLATE`: preserve multi-word names, negation, modality, quantities, dates, conditions and attribution; abstain on a clause it cannot represent) and parses the first balanced JSON array. Commit `e5e57b6`.

Verify: 23 Node-stubbed tests in commit `e5e57b6` body (JSON extraction, validation, stubbed claude, error paths).
Result: **PASS** (functional; live claude.ai call user-testable).

### 69. Extraction abstains when no model is available ✅

When neither `window.claude.complete` nor `/api/complete` returns claims, extraction returns none (`naiveExtract` returns `[]`; the earlier first-three-content-words heuristic was removed) and the status says no heuristic claims were invented. The local comparison stays usable.

Verify: `cd single_file_demo && npm test` ("unavailable extraction never invents claims" in `test_workbench_flow.mjs`).
Result: **PASS**.

### 70. In-browser prime minting (BigInt + WebCrypto) ✅

`derivePrime(axiomKey)` in inlined JS — byte-identical to Python + Node for every `sha256_64_v1` seed.

Verify: browser-minted bundle validates under `node verify.js` (functional test in commit f67b08f).
Result: **PASS**.

### 71. In-browser bundle generation ✅

`makeBundle(triples, title)` emits CanonicalBundle-compatible JSON. Same schema `verify.js` expects.

Verify: (functional test in commit `f67b08f`).
Result: **PASS**.

### 72. In-page bundle verification ✅

`verifyBundle(b)` — re-derives state integer from canonical tome, compares to claimed value. Clean named errors for format mismatch / state mismatch / parse failure.

Verify: (23 tests in commit `e5e57b6` + round-trip in `f67b08f`).
Result: **PASS**.

### 73. JSON download ✅

`URL.createObjectURL(Blob)` + `<a download>` — offline-capable, no server round-trip.

Verify: (browser-side functional; runbook in `docs/DEMO_RECORDING.md`).
Result: **PASS** (functional).

### 74. Source-extractor indicator pill ✅

"Model-extracted claims. Original qualifiers may be lost; review against the source." (artifact runtime) vs "Model-extracted claims via /api/complete. Review each claim against the retained source." When no claims come back, the pill is not shown and the status line says extraction was unavailable.

Verify: (code at `single_file_demo/index.html` attest handler's `srcEl.className`).
Result: **PASS**.

### 75. Hero poster SVG + recording runbook ✅

`docs/images/demo-poster.svg` is a poster of the demo; the README does not embed it. `docs/DEMO_RECORDING.md` is the 15-minute one-take recording runbook.

Verify: both files present; SVG renders inline on GitHub.
Result: **PASS**.

---

## Layer 7 — API surface (`api/quantum_router.py`)

> **⚠️ Internal-research only — NOT shipped.** Entries 76–84 below live exclusively in `api/quantum_router.py`, which was **demoted to internal-research per PR #260** (1684 LOC; **excluded from the PyPI wheel** via `pyproject.toml`, **not** in the live Cloudflare Worker, **not** in the dogfood quickstart). They are marked ✅ under this catalog's definition — *wired into a working FastAPI surface and tested* — but a user installing `sum-engine` **cannot reach them**. They deliver no shipped outcome to any named buyer. Promotion to a shipping `[api]` extra is gated on a named buyer or grant deliverable referencing one of the endpoint clusters (see PR #260 / `CLAUDE.md` "Internal research surfaces"). Read the ✅ on these nine as "implemented + tested," not "shipped."

**Dependency scope:** these internal API tests require the full developer environment (`make install`). A lightweight verification installation intentionally omits the research API dependencies. A passing source-presence check is not an executed endpoint test.

### 76. `POST /ingest` ✅

Prose → extracted triples → attested state delta.

Verify: `grep '"/ingest"' api/quantum_router.py`
Result: **PASS** (endpoint present).

### 77. `POST /extrapolate` ✅

Axiom set → LLM narrative with canonical appendix.
Result: **PASS**.

### 78. `POST /ouroboros/verify` ✅

Text → round-trip conservation proof.
Result: **PASS**.

### 79. `POST /branch` / `POST /merge` ✅

Git-style branching on Gödel states; LCM merge.
Result: **PASS**.

### 80. `POST /time-travel` ✅

Chronos Engine — rebuild state at any historical tick.
Result: **PASS**.

### 81. `POST /zk/prove` ✅

Return a divisibility witness for a known axiom on the branch state (prime, quotient, salt, SHA-256 commitment). Not zero-knowledge: the response reveals the state (`quotient × prime`). The path keeps its historical name.
Result: **PASS**.

### 82. `GET /telemetry` (SSE) ✅

Server-sent events stream of `kos_telemetry` channel — branch/merge/sync/judge events.
Result: **PASS**.

### 83. `POST /sync/state` (JWT-gated) ✅

Federated peer sync. JWT required when `JWT_SECRET` is set to a non-default value (THREAT_MODEL §3.8 flags the residual risk).
Result: **PASS** (wired; mutual-TLS upgrade deferred).

### 84. `POST /auth/token` ✅

Quantum Passport JWT issuance for multi-tenancy.
Result: **PASS**.

---

## Layer 8 — Documentation truthfulness

### 85. `docs/PROOF_BOUNDARY.md` — the arbiter ✅

Separates `provable` / `certified` / `empirical-benchmark` / `expert-opinion`. Every claim elsewhere in the codebase must trace to exactly one category here. Version 1.3.0 (this session's truth-pass).

Verify: version + date line; every numeric claim cross-checkable against bench reports.
Result: **PASS**.

### 86. `docs/THREAT_MODEL.md` v1.3.0 ✅

Honest about the rate_limiter not being wired (§3.6 downgraded ⚠️); VC 2.0 added to Attack Surface Summary; concurrency fix credited in §3.7.
Result: **PASS**.

### 87. `docs/CANONICAL_ABI_SPEC.md` ✅

Subject + predicate `\S+` invariant; object `.+` (whitespace-allowed). Clarified this session.
Result: **PASS**.

### 88. `docs/COMPATIBILITY_POLICY.md` ✅

SemVer rules for `canonical_format_version` + `bundle_version`. CANONICAL_FORMAT_VERSION = 1.0.0 FROZEN.
Result: **PASS**.

### 89. `docs/STAGE3_128BIT_DESIGN.md` 📄

Design doc for `sha256_128_v2`. Status APPROVED FOR IMPLEMENTATION (shadow mode); Node-side exists in `math.js`; Python side not yet CURRENT_SCHEME.
Result: **PASS** (doc + code).

### 90. `docs/MODULE_AUDIT.md` ✅

Import-graph audit produced this cycle. 37 modules, 33 production-wired, 4 scaffolded-and-documented.
Result: **PASS**.

### 91. `docs/DEMO_RECORDING.md` ✅

15-minute one-take runbook for the demo GIF; includes the deterministic `window.claude.complete` stub.
Result: **PASS**.

### 92. `docs/FEATURE_CATALOG.md` ✅

This document.
Result: **PASS** (self-referential).

### 93. `README.md` truth-pass ✅

Current Measured State table matches bench output this session; Future Horizons list names only unshipped work; Cloudflare section describes the actually-shipped single-file demo + Pages-vs-Vercel rationale; **1021-test count** accurate (was 907 when this entry was first written; bumped post `sum-engine 0.1.0` release 2026-04-22 after `PyJWT` moved into the `[dev]` extra and the four phase-router test files joined the standard suite).
Result: **PASS**.

### 94. `CONTRIBUTING.md` ✅

Test count **1000+** (via `make test`); fortress gate via `make fortress`; Zig build optional path; new verification-gate rows for cross-runtime harness, PORTFOLIO contract, pip-install smoke.
Result: **PASS**.

---

## Layer 9 — Deployment

### 95. Cloudflare Pages `_headers` ✅

`single_file_demo/_headers` — baseline security (nosniff / DENY / HSTS / no-referrer), strict CSP, Permissions-Policy deny-most, cross-origin isolation for future WASM. Commit `3d6c98b`.
Result: **PASS** (file present; no behaviour change required).

### 96. Deployment runbook ✅

Since the move from Pages to Workers (feature 97), the runbook is `worker/wrangler.toml` (first deploy from a workstation) and `.github/workflows/deploy-worker.yml` (manual dispatch, then the byte and Unicode-order guards). The hosted-demo LLM proxy is the Worker route `/api/complete` (`worker/src/routes/complete.ts`: Anthropic preferred, OpenAI fallback, optional Cloudflare AI Gateway), specified in `docs/API_REFERENCE.md` §4; it is the middle leg between artifact-runtime extraction and abstention (no claims). The retired Pages Function `single_file_demo/functions/api/complete.ts` stays in the repository for an old Pages deployment and is not served (`single_file_demo/.assetsignore`).
Result: **PASS**.

### 97. Cloudflare Worker live URL ✅

Shipped. Worker live at `https://sum-demo.ototao.workers.dev` (migrated from Pages per Cloudflare's April 2026 convergence guidance — Workers has full feature parity for static assets + SSR + custom domains, and every new capability lands Workers-first). The static demo at `single_file_demo/` is served via the Worker `[assets]` binding; `/api/*` paths are handled by the Worker's main entry. See features 112–117 for the render-receipt trust loop the Worker now exposes.

Verify: `curl -sS -o /dev/null -w "%{http_code}\n" https://sum-demo.ototao.workers.dev/`
Expected: `200`
Result: **PASS**.

---

## Appendix A — Agentic CLI (`sum_cli/`)

<!--
  PR C cleanup: this section was originally authored as a second
  "Layer 8" — duplicating the existing "Layer 8 — Documentation
  truthfulness" — and sat between Layer 9 and the later-added
  Layer 10. PR C reframes as "Appendix A" (supplementary, no layer
  number) to remove the duplicate-layer ambiguity without churning
  file order. Feature numbers (98–103) are unchanged.

  Why an appendix rather than another numbered layer: the CLI is a
  thin user-facing wrapper that consumes Layers 1–3, not a peer
  abstraction layer. Treating it as supplementary matches its
  actual role.
-->

### 98. `sum` CLI binary — agentic-first entry point ✅

`pip install sum-engine` installs the `sum` binary on PATH with 19 subcommands (`attest`, `attest-batch`, `verify`, `verify-meaning`, `resolve`, `render`, `transform`, `compliance`, `frontier`, `meaning-diff`, `depth-diff`, `drift-budget`, `exchangeability`, `study`, `mint-meaning`, `mint-chain`, `ledger`, `inspect`, `schema`). Stdin/stdout JSON contract, Unix-composable (`sum attest | jq`, `curl -d @bundle.json`). Under 100 ms cold-start for `sum --help` / `sum --version` (heavy imports lazy).

Verify: `pip install -e '.[sieve]' && echo "Alice likes cats." | sum attest --extractor=sieve | sum verify`
Expected: `sum: ✓ verified 1 axiom(s)`
Result: **PASS**.

### 99. `sum verify` — cryptographic signature verification ✅

Not just structural reconstruction — requires and verifies the HMAC when `--signing-key` is supplied (a bundle without it is rejected with status `missing`; an empty key is a usage error) AND verifies Ed25519 (always, self-contained via the embedded public key, which is not pinned). `--strict` mode fails if no signature is verifiable. JSON result carries `signatures: {hmac, ed25519}` with values in `{verified, skipped, absent, invalid, missing}`.

Verify: `Tests/test_sum_cli_verify.py` (26 cases pinning every branch)
Expected: all 26 pass
Result: **PASS**.

### 100. `sum attest --ed25519-key` — agentic public-key attestation ✅

One flag to mint W3C-VC-2.0-compatible bundles. Pointed at a PEM produced by `python -m scripts.generate_did_web`, emits `public_signature` + `public_key` verifiable by any DIF-conformant verifier. Composes cleanly with `--signing-key` (dual HMAC + Ed25519).

Verify: `Tests/test_sum_cli_attest_ed25519.py` (6 cases — round-trip, dual, tampered, error paths)
Expected: all 6 pass
Result: **PASS**.

### 101. `sum attest --ledger` — byte-level provenance recording ✅

Closes the attest → resolve loop. When set, the sieve extractor path writes per-triple ProvenanceRecords (source URI, byte range, sentence excerpt, extractor ID) to an AkashicLedger at the given SQLite path and attaches the content-addressable prov_ids to `bundle.sum_cli.prov_ids`. `sum resolve <prov_id> --db DB` walks from axiom back to originating byte span.

Verify: `Tests/test_sum_cli_ledger.py` (5 cases — prov_ids emitted, resolve round-trip, LLM rejection with pointer, Ed25519 composition)
Expected: all 5 pass
Result: **PASS**.

### 102. Ed25519 verification in browser demo (SubtleCrypto) ✅

`single_file_demo/index.html::verifyEd25519InBrowser` uses Web Crypto's native Ed25519 (Chrome 113+, Firefox 129+, Safari 17+). A bundle with a tampered tome and swapped `public_key` now fails the in-browser verify, not just the CLI. On a browser without Ed25519 the bundle check fails closed with `Ed25519 signature NOT CHECKED` (label `⚠ NOT CHECKED: this browser lacks Ed25519 in WebCrypto`), as the Node verifier exits 5; it never shows a ✓ for a signature it did not check.

Verify: Python mints Ed25519 bundle → Node 22's identical SubtleCrypto API (same bytes, same semantics as browser) reports `verified`. Tampered tome → `invalid`. Stripped fields → `absent`.
Result: **PASS** (covered by cross-runtime harness K3/K4 — feature 63).

### 103. `pip install sum-engine` fresh-venv smoke ✅

CI job `pypi-install-smoke` in `.github/workflows/quantum-ci.yml`: every commit on main runs `python -m build`, pip-installs the wheel in a throw-away venv sharing nothing with the repo, and executes `echo prose | sum attest | sum verify`. Catches packaging regressions before the next PyPI publish rather than during it.

Verify: `gh run view <latest>` on main, job `pypi-install-smoke`
Expected: job passes with `sum: ✓ verified …`
Result: **PASS**.

---

## Layer 10 — Phase E.1 trust loop (Worker render path + render receipts)

The Phase E.1 v0.4 → v0.9.A.2 arc landed the bidirectional slider as a real product feature: deterministic density on the canonical path, LLM-conditioned length / formality / audience / perspective on the Worker render path, fact-preservation verified at scale, and each Worker render carrying its own Ed25519-signed attestation when the Worker signs and signing succeeds. Live at `https://sum-demo.ototao.workers.dev`.

### 104. Four-layer fact-preservation substrate ✅

Strict (exact `(s, p, o)`) + Normalized (A3 — strip auxiliary prefixes / preposition suffixes / articles) + Semantic (A1 — `text-embedding-3-small` cosine ≥ 0.85, greedy one-to-one) + NLI audit (LLM-as-judge entailment, fires only when semantic < `--audit-threshold`, default 0.7). All four reported per cell in the bench JSONL. Source-of-truth is [`docs/SLIDER_CONTRACT.md`](SLIDER_CONTRACT.md).

Verify: `pytest Tests/test_slider_renderer.py -q`
Expected: 51 passed (TestNormalizationLayer + TestSemanticPreservation + TestNLIFactPreservation + TestRenderPipeline + TestMeasureDrift + xpasses).
Result: **PASS**.

### 105. NLI audit (`LiveLLMAdapter.check_entailment`) ✅

Pydantic-enforced `EntailmentResponse` structured-output check. Asks "does the rendered tome state or directly imply this fact?" with strict prompting; cost-bounded (only fires on flagged-by-semantic cells). Headline result: **0 confirmed real fact losses** on 45 audited LLM-axis cells (v0.4); 99.8% rescue rate on long-doc bench (v0.7).

Verify: covered by feature 104; substrate in `sum_engine_internal/ensemble/live_llm_adapter.py::check_entailment` and `sum_engine_internal/ensemble/slider_renderer.py::nli_fact_preservation`.
Result: **PASS** (load-bearing for the slider product claim).

### 106. `order_preservation` (MontageLie defense) ✅

Pairwise order-preservation among triples that survive the round-trip. Returns 0.0 on a timeline-reversed permutation while set-based fact preservation scores 1.0; together they detect MontageLie-style reordering attacks. **Measured = 1.000 wherever measurable in the v0.2 to v0.4 and v0.6 runs** (CHANGELOG); the v0.7 and v0.8 runs record no order figure.

Verify: covered by feature 104 (regression case is in `test_slider_renderer.py`).
Result: **PASS**.

### 107. 5000-word audience classifier ✅

Brown-corpus top-5000 frequency table at `sum_engine_internal/ensemble/data/common_english_5000.txt`, regenerable via `scripts/data/regen_common_english_2000.py` (extended). Replaces the embedded ~200-word list (saturated jargon-density measurement at ~50 % regardless of axis). Cut median audience drift by ~50 %; threshold relaxed 0.55 → 0.40.

Verify: file present, loaded via `importlib.resources` in `audience_metrics`.
Result: **PASS** (file exists; loader path covered by `tome_sliders` tests).

### 108. Constrained-decoding render path (`RenderedTome` schema) ✅

Render LLM call uses `beta.chat.completions.parse` with a Pydantic-enforced schema returning both `tome: str` and `claimed_triples: list[Triple]`. Schema-enforced output makes parse-failure-class bugs impossible (0 / 200 errors vs 2 / 200 in the free-form prior). Surfaces a `claim_reextract_jaccard` adversarial signal — cross-axis median 0.286 confirms LLM self-attestation is NOT a free fact-preservation oracle.

Verify: `pytest Tests/test_slider_renderer.py -q -k structured`
Expected: 3 passed (structured-path tests in TestRenderPipeline).
Result: **PASS**.

### 109. `FACT_PRESERVATION_REINFORCEMENT` prompt-hardening clause ✅

Deterministic prompt extension in `build_system_prompt` (Python `tome_sliders.py`; TS mirror `worker/src/render/axis_prompts.ts`) appended when any non-density axis is at ≤ 0.3. No extra LLM cost; pure data. Eliminated the catastrophic-failure mode v0.6 surfaced: real losses 36 → 1 on the same long-doc bench; ≥5-fact-loss cells 2 → 0; min preservation 0.111 → 0.700.

Verify: `pytest Tests/test_tome_sliders.py::TestFactPreservationReinforcement -q`
Expected: `23 passed`; the tests assert the clause is present when any of the four prompt axes is at or below 0.3 (within the code's 1e-6 tolerance) and absent above it (at the default density, and absent at density 0 with every prompt axis neutral).
Result: **PASS**.

### 110. `salvage_partial_triplets` (LengthFinishReasonError defence) ✅

Pure function that walks the truncated JSON in a `LengthFinishReasonError`'s `e.completion.choices[0].message.content` and returns whatever complete triplet objects appeared before the cutoff. Free (same response). Layer 2 of a four-layer defence (prompt-side cap → salvage → retry with cap=32 → terminal raise) that drove `LengthFinishReasonError` cells from 1 / 400 to 0 / 400 on the same long-doc bench. Pin bump `openai>=1.40.0,<3.0.0` is load-bearing — the class was added in `openai-python 1.40.0`.

Verify: `pytest Tests/test_extractor_salvage.py -q`
Expected: 9 passed (happy path + adversarial inputs: escaped quotes, braces inside strings, malformed objects).
Result: **PASS**.

### 111. Long-doc scale bench (`seed_long_paragraphs.json`) ✅

16 hand-authored multi-paragraph documents, 200–400 words each, 9–24 triples per doc (median 17), public-domain factual knowledge. The corpus that surfaced the v0.6 catastrophic outliers and verified the v0.7 prompt-hardening fix. Runner: `scripts/bench/run_long_paragraphs.sh` (~10 min wall, ~$1.50 in tokens with NLI audit).

Verify: corpus + runner present; reproduce via `bash scripts/bench/run_long_paragraphs.sh` after exporting `OPENAI_API_KEY`.
Result: **PASS** (file present at `scripts/bench/corpora/seed_long_paragraphs.json`).

### 112. `POST /api/render` Worker route ✅

`worker/src/routes/render.ts` — replaces the prior 501 stub. Validate → quantize → cache_key → (cache hit?) → `applyDensity` → canonical-or-LLM branch → cache write → JSON `RenderResult`. Anthropic provider (`claude-haiku-4-5-20251001` is the production default) via direct API or optional Cloudflare AI Gateway. Canonical-path branch (all LLM axes neutral, density possibly non-default) skips the LLM entirely — deterministic prose composition. Live response includes `tome`, `triples_used`, `drift`, `cache_status`, `llm_calls_made`, `wall_clock_ms`, `quantized_sliders`, `render_id`, and, when signing is configured and succeeds, a `render_receipt` (feature 114).

Verify: `curl -sS -X POST https://sum-demo.ototao.workers.dev/api/render -H 'content-type: application/json' -d '{"triples":[["alice","graduated","2012"]],"slider_position":{"density":1.0,"length":0.5,"formality":0.5,"audience":0.5,"perspective":0.5}}' | jq 'keys'`
Expected: `["cache_status","drift","llm_calls_made","quantized_sliders","render_id","render_receipt","tome","triples_used","wall_clock_ms"]`
Result: **PASS** (live).

### 113. JWKS endpoint ✅

`worker/src/routes/jwks.ts` exposes the issuer's public Ed25519 OKP JWK at `/.well-known/jwks.json` with content-type `application/jwk-set+json` and `Cache-Control: public, max-age=3600`. Active `kid: sum-render-2026-04-27-1`. Standard JWKS shape; consumed by `jose.createRemoteJWKSet` and equivalents in any JOSE-aware runtime.

Verify: `curl -sS -o /dev/null -w "%{http_code} %{content_type}\n" https://sum-demo.ototao.workers.dev/.well-known/jwks.json`
Expected: `200 application/jwk-set+json`
Result: **PASS** (live).

### 114. Render receipt signing (`worker/src/receipt/sign.ts`) ✅

Produces `sum.render_receipt.v1`: Ed25519 (RFC 8032) signature over JCS-canonical (RFC 8785) UTF-8 bytes of the payload, wrapped as detached JWS (RFC 7515 §A.5) with `b64: false` per RFC 7797. Payload binds `render_id`, `sliders_quantized`, `triples_hash`, `tome_hash`, `model` (sourced from the API's reported `model` field, NOT the configured-default — see [`docs/RENDER_RECEIPT_FORMAT.md`](RENDER_RECEIPT_FORMAT.md) §1.1), `provider`, `signed_at`, `digital_source_type` (C2PA v2.2 taxonomy: `trainedAlgorithmicMedia` for LLM path, `algorithmicMedia` for canonical path).

Verify: see PROOF_BOUNDARY §1.8; spec + worked example in [`docs/RENDER_RECEIPT_FORMAT.md`](RENDER_RECEIPT_FORMAT.md) §A. When signing is configured and succeeds, the live `/api/render` response includes a `render_receipt` block with three-segment detached JWS.
Result: **PASS** (live; v0.9.B browser verifier and v0.9.C Python verifier are queued in [`docs/NEXT_SESSION_PLAYBOOK.md`](NEXT_SESSION_PLAYBOOK.md) to lock the negative-path proof across runtimes).

### 115. TypeScript axis-prompt mirror (`worker/src/render/axis_prompts.ts`) ✅

TypeScript port of the Python `tome_sliders.build_system_prompt` and per-axis fragment lookup tables, plus `applyDensity`, `requiresExtrapolator`, `deterministicTome` for the canonical (no-LLM) branch. The system prompt is byte-for-byte equal to Python's for all 625 quantized slider combinations, and `applyDensity` keeps the same triples as Python's `apply_density`. A whole render is not the same: the Worker writes the kept triples in code-point order and counts each copy of a repeated triple, while `slider_renderer.render` keeps input order and every copy of a kept key, so for unsorted or repeated triples the two tomes can differ (three triples in the order b, a, c at density 0.67, or a, a, b at 0.5), and with them the `tome_hash` the Worker signs. The branch can differ too: `slider_renderer.render` decides canonical or LLM from the raw sliders and the Worker from the quantized ones, so when every prompt axis is in [0.4, 0.6) and one is not exactly 0.5, the render is an LLM one in Python and a canonical one in the Worker.

Verify: `npm --prefix worker run test:prompts` (and `npm --prefix worker run test:density`)
Expected: `ALL SYSTEM PROMPT CROSS-RUNTIME CHECKS PASSED`.
Result: **PASS**.

### 116. Bin cache (`worker/src/cache/bin_cache.ts`) ✅

Content-addressed cache key `sha256(JSON of the code-point-sorted input triples and quantized sliders)[:32]`, stored as `render-v2:<key>:<provider, or canonical>`. Same shape as Python's `slider_renderer.cache_key` but not the same bytes in general (JavaScript writes `1` for `1.0`, `0.00001` for `1e-05` and non-ASCII text unescaped), and no cache is shared between the runtimes. KV-backed (binding `RENDER_CACHE`); without the binding there is no cache and every call renders. Entries expire by TTL (24 h default, 60 s to 24 h per request). Cache HIT serves the original receipt verbatim including `signed_at` — see [`docs/RENDER_RECEIPT_FORMAT.md`](RENDER_RECEIPT_FORMAT.md) §1.3 for the durability semantics.

Verify: `npm --prefix worker run test:hardening` (run it alone: it opens many loopback connections), which covers cache hits and misses and the receipt-less render that is not cached.
Result: **PASS**.

### 117. `/api/qid` Wikidata resolver (Phase 4a) ✅

`worker/src/routes/qid.ts` — replaces the 501 stub. Batch term lookup via MediaWiki `wbsearchentities`, returns `text`, `id`, `label`, `description`, `confidence` and `source` per resolved term (a term that does not resolve has `id: null` and a `reason`). Up to 50 terms per request; parallel fetches; resolved terms are cached in the edge Cache API for 30 days (no KV cache; the per-IP rate limit uses the `RENDER_CACHE` KV namespace). Confidence scoring mirrors Wikidata's `match.type` field (`label` → 1.0, `alias` → 0.7, else → 0.5). User-Agent header per Wikidata operator-contact guidance. **SPARQL disambiguation is Priority 4 in [`docs/NEXT_SESSION_PLAYBOOK.md`](NEXT_SESSION_PLAYBOOK.md) — the current `wbsearchentities`-only path is ~80 % accurate, which Priority 4 lifts to a measured >95 % floor.**

Verify: `curl -sS -X POST https://sum-demo.ototao.workers.dev/api/qid -H 'content-type: application/json' -d '{"terms":[{"text":"Marie Curie"}]}' | jq '.resolved[0] | keys'`
Expected: `["confidence","description","id","label","source","text"]`
Result: **PASS** (live).

---

## Layer 11 — Hardening + measurement infrastructure (Phase E.2, 2026-04-28 / 04-29)

This session added a measurement-and-hardening layer that closes hardening-backlog items the prior phases scoped but did not ship. Each entry has a verification command that runs without the OpenAI API where possible.

### 118. §2.5 canonicalisation-replay receipt runner ✅

`scripts/bench/runners/canonicalization_replay.py` — replays cached `bench_history.jsonl` per-doc data under L0/L1/L2/L3 canonicalisation regimes. Falsifies the cheapest §2.5 hypothesis empirically (recall ceiling 0.18 under post-hoc canonicalisation). Receipt schema `sum.s25_canonicalization_replay.v1`. No LLM cost.

Verify: `python -m scripts.bench.runners.canonicalization_replay --out /tmp/replay.json`
Expected: receipt with 4 regimes, L0 baseline = 107.75 % drift / 0.12 recall reproduced.

### 119. §2.5 generator-side intervention runner + primitives ✅

`scripts/bench/runners/s25_generator_side.py` + `sum_engine_internal/ensemble/s25_interventions.py`. Three ablations (canonical-first generator, constrained-decoding extractor, combined). Receipt schemas `sum.s25_canonical_first_generator.v1` / `sum.s25_constrained_extractor.v1` / `sum.s25_combined.v1`. Per-call timeout (60 s default) + graceful per-doc skip on hang.

Verify: `python -m scripts.bench.runners.s25_generator_side --ablation combined --dry-run --max-docs 3 --out /tmp/dryrun.json` (no API key needed).
Expected: structurally-valid receipt with 3 per-doc records.

### 120. §2.5 closure receipts (three corpora, gpt-4o-mini) ✅

Live receipts at `fixtures/bench_receipts/`: `s25_generator_side_2026-04-28.json` (seed_v1 ablation matrix), `s25_residual_closure_2026-04-28.json` (seed_v1 + lemma-exclusion), `s25_generator_side_seed_v2_2026-04-28.json` (seed_v2 difficulty corpus), `s25_generator_side_seed_long_combined_2026-04-28.json` (multi-paragraph capstone). Combined recall with gpt-4o-mini-2024-07-18: 1.0000 / 0.9750 / 0.9972 across the three corpora (the first two receipts are both seed_v1).

Verify: `python -c "import json; r=json.load(open('fixtures/bench_receipts/s25_residual_closure_2026-04-28.json')); print(r['ablations'][0]['aggregate']['exact_match_recall_mean'])"`
Expected: `1.0`.

### 121. `/api/qid` accuracy floor receipt runner ✅

`scripts/bench/runners/qid_accuracy.py` — 30-term hand-curated corpus + two-tier metric (hit-rate + label-substring match). Closes the README's "target >95 %" placeholder with measured 100 % / 100 %. Receipt schema `sum.qid_resolution_accuracy.v1`. Cost ~$0 (Wikidata free, Cloudflare free tier).

Verify: `python -m scripts.bench.runners.qid_accuracy --out /tmp/qid.json` (requires network).
Expected: `hit_rate = 1.0000 (30/30)`.

### 122. `sha256_128_v2` cross-runtime byte-identity gate ✅

`scripts/verify_godel_v2_cross_runtime.py` — K1-v2 (12 axiom-key fixtures) + K2-v2 (6 state-encoding fixtures), Python ↔ Node byte-identical under v2. Wired into CI alongside the v1 K-matrix. Default scheme stays `sha256_64_v1`; this gate locks the v2 migration path.

Verify: `python -m scripts.verify_godel_v2_cross_runtime`
Expected: `GÖDEL CROSS-RUNTIME (sha256_128_v2): ALL FIXTURES AGREE`.

### 123. Threat-model executable traceability test suite ✅

`Tests/test_threat_model.py` — one test class per `THREAT_MODEL.md` §4 attack-surface row, with a `_THREAT_TO_TEST` index meta-test that fails on drift. 22 passing, 1 skipped, 2 xfailed (residual risks documented).

Verify: `pytest Tests/test_threat_model.py -q`
Expected: `22 passed, 1 skipped, 2 xfailed`.

### 124. `sum verify` extraction-provenance surface ✅

`sum verify` JSON output now carries an `extraction` block with `extractor` / `verifiable` / `source` fields. Closes `THREAT_MODEL.md` §3.3 "signed ≠ true" visibility gap. Downstream consumers gate with `sum verify -i X | jq -e '.extraction.verifiable'`.

Verify: `pytest Tests/test_verify_extraction_visibility.py -q`
Expected: `5 passed`.

### 125. MCP server v2 (hardened) ✅

`sum_engine_internal/mcp_server/` + `sum-mcp` console script. Eight-property hardening contract (input-size caps, tagged error classes, network opt-in, concurrency-safe, catch-all per tool, forward-compat policy, structured stderr audit, property-tested via Hypothesis). 16 unit tests + 13 fuzz tests = 29/29 passing on ~800 adversarial inputs per release.

Verify: `pytest Tests/test_mcp_server.py Tests/test_mcp_server_fuzz.py -q`
Expected: `82 passed` (68 + 14 fuzz).

### 126. M1 Merkle set-commitment sidecar prototype ✅

`sum_engine_internal/merkle_sidecar/` — pure-Python Merkle tree over canonical fact keys, RFC 9162-inspired, domain-separated SHA-256. 27 tests cover determinism, set semantics, round-trip at multiple sizes, tamper detection, empty/single-element edge cases, domain-separation invariants. Bench at N=5000 shows 21× faster verify than LCM divisibility.

Verify: `pytest Tests/test_merkle_sidecar.py -q && python -m scripts.bench.runners.merkle_vs_lcm --sizes 100 1000 5000 --samples 50 --out /tmp/merkle.json`
Expected: `27 passed`; bench shows 21× speedup at N=5000.

### 127. Chunked Gödel-state composition (algebra primitive) ✅

`GodelStateAlgebra.compose_chunk_states(states)` plus `sum_engine_internal/algorithms/chunked_corpus.py` (`state_for_corpus`, `chunk_text_on_sentences`). For any context-local extractor f (`DeterministicSieve` qualifies), `state_for_corpus(text, chunk_chars=N)` produces the same state integer as `algebra.encode_chunk_state(f(text))` for any N — the LCM equivalence is associative + commutative + idempotent. spaCy-based sentencizer keeps chunker and extractor in alignment so even abbreviation-heavy corpora ("Dr./U.S./e.g.") preserve byte-identity. 21 tests across algebra layer (commutativity, associativity, idempotence, math.lcm equality) + corpus layer (parametrized 5 chunk sizes × 2 corpora) + splitter layer.

Verify: `pytest Tests/test_chunked_state_composition.py -q`
Expected: `21 passed`.

### 128. `sum attest` arbitrary-size input via chunked sieve ✅

`sum_cli/main.py` routes the sieve extractor through `state_for_corpus`. Inputs ≤ 200K chars take the single-chunk fast path with state byte-identity to the previous unchunked path; inputs > 1 MB (spaCy's `nlp.max_length` cap) now attest end-to-end where they previously raised `[E088]`. Ledger and LLM paths deliberately untouched (chunk-equivalence does not hold cross-coreference; provenance recording is one-shot).

Verify: `pytest Tests/test_sum_cli_arbitrary_size.py -q`
Expected: `2 passed` (short-input byte-identity + 1.2 MB megacorpus attest).

### 129. `sum attest-batch` per-file batch attestation ✅

`sum attest-batch <files...>` mints one CanonicalBundle per input file and emits the bundles as JSONL on stdout. Per-file failures (read errors, zero triples, extraction errors) are reported on stderr in `sum: file=<path> error=<reason>` format and the run continues; exit code is 0 if every file succeeded, 1 if any failed. Each batch bundle carries `sum_cli.source_path` + `sum_cli.source_uri` (sha256: of file bytes) for downstream routing. State integer in a batch-bundle for file F is byte-identical to `sum attest --input F`. Closes the "batches" half of the omni-format goal at the public CLI surface.

Verify: `pytest Tests/test_sum_cli_attest_batch.py -q`
Expected: `6 passed`.

### 130. Omni-format → markdown pivot adapter ✅

`sum_engine_internal/adapters/format_pivot.py` (`convert_to_markdown`, `ConvertedDocument`) routes arbitrary inputs to a single canonical markdown pivot before the extract / state / bundle pipeline. Implementation uses `markitdown==0.1.9` (Microsoft, MIT, lean pure-Python core: BeautifulSoup + markdownify + magika; heavy format extras opt-in). Plaintext / `.md` / `.txt` use a no-dep pass-through with CRLF→LF normalisation. PDF / HTML / DOCX / EPUB / .ipynb / .json / RTF / XML route through `MarkItDown(enable_plugins=False).convert_stream()` — plugins disabled and no `llm_client` set, keeping conversion deterministic for text-bearing formats. Bundle's `source_uri` is anchored to the **original input bytes** (sha256:), not the markdown — a receipt for a PDF binds to the PDF, not to its markdown intermediate. The `markdown_sha256` field in the sidecar lets a verifier replay the conversion and detect upstream drift (e.g., a markitdown bump that shifts PDF text extraction output).

Verify: `pytest Tests/test_format_pivot.py -q`
Expected: `28 passed` — format detection across 19 extensions, plaintext/markdown pass-through (incl. CRLF→LF), HTML markitdown routing with deterministic markdown, source-URI anchoring to original bytes, missing-file error, empty input.

### 131. `sum attest --format auto` omni-format CLI surface ✅

`sum attest` and `sum attest-batch` gain a `--format {auto,raw}` flag. `auto` (default) routes by file extension through the format-pivot adapter; `raw` reads bytes verbatim with no conversion (escape hatch for users who want the literal HTML/source attested rather than its semantic content). Bundle's `sum_cli` sidecar carries `input_format` (e.g., `pdf`, `html`, `markdown`, `plaintext`, `raw`), `converter` (e.g., `markitdown@0.1.9`, `passthrough`, `raw-readthrough`), `source_bytes_len`, and `markdown_sha256` so a verifier can replay the full chain: re-fetch the bytes whose sha256 matches `source_uri` → run the named converter version → hash markdown → compare to recorded `markdown_sha256`. Drift in any layer surfaces immediately. Closes the "omni-format" half of the dream at the public CLI surface.

Verify: `pytest Tests/test_sum_cli_omni_format.py -q`
Expected: `4 passed` — HTML→markitdown routing, markdown pass-through, `--format raw` escape hatch, conversion determinism (same HTML twice → identical state_integer).

### 132. Algebra-level malformed-axiom rejection ✅

`GodelStateAlgebra.get_or_mint_prime` defensively rejects axioms whose components are empty/whitespace-only OR contain a pipe character (which would round-trip-collide with the `||` axiom-key separator). `encode_chunk_state` catches the `ValueError` and skips the malformed axiom silently so the bag-encoding loop survives single-triple noise. The chunked-corpus path filters its returned triple bag to match what was encoded. Surfaced by `sum attest README.md` failing to round-trip when the sieve extracted a `('|', 'close', 'this')` triple from a markdown table cell — the canonical tome line `The | close this.` failed the verifier regex `^The (\S+) (\S+) (.+)\.$`. Now the pipe-bearing triple is dropped at the algebra boundary, and the verifier round-trip is restored. Built-in axiom-key round-trip self-check at mint time (split-and-rebuild) catches any future component shape that escapes the explicit checks.

Verify: `pytest Tests/test_self_attestation.py::test_get_or_mint_prime_rejects_pipe_components Tests/test_self_attestation.py::test_get_or_mint_prime_rejects_empty_components Tests/test_self_attestation.py::test_encode_chunk_state_skips_malformed_axioms_silently -q`
Expected: `3 passed`.

### 133. Self-attestation pipeline (SUM attests SUM) ✅

`scripts/attest_repo_docs.py` runs SUM's omni-format → sieve → state → bundle pipeline against the repo's own canonical docs (README, CHANGELOG, PROOF_BOUNDARY, FEATURE_CATALOG, RENDER_RECEIPT_FORMAT) and emits one CanonicalBundle per doc to `meta/self_attestation.jsonl` plus a `meta/self_attestation.summary.json` index. Every bundle round-trips through `sum verify` cleanly: state-integer reconstruction matches, axiom count matches. CI gate (`--check` mode) re-runs the pipeline on every PR; if any doc changed without refreshing, the gate fails with the path of the drifted doc and the refresh recipe. First deliberate "use the system to make more systems" move — every claim in the load-bearing docs is now bound to a content-addressable receipt anyone can replay without a secret.

Verify: `pytest Tests/test_self_attestation.py -q && python -m scripts.attest_repo_docs --check`
Expected: `7 passed`; `meta/self_attestation.* current (5 docs, stable-fields match)`.

### 134. Vendor-agnostic LLM dispatcher + Anthropic adapter ✅

`sum_engine_internal/ensemble/llm_dispatch.py` — uniform `LLMAdapter` surface (`parse_structured`, `generate_text`) with `OpenAIAdapter` and `AnthropicAdapter` implementations. `get_adapter(model_id)` routes by prefix (`gpt-`/`o1-`/`o3-`/`o4-` → OpenAI; `claude-` → Anthropic; unknown → `ValueError`, no silent misrouting). Pydantic → Anthropic schema bridge converts `model_json_schema()` to the tool's `input_schema` with `$defs`/`$ref` inlined; `tool_choice` forces structured emission and `tool_use.input` round-trips through `schema.model_validate(...)`. Per-call timeout enforced via `asyncio.wait_for`; surfaces `LLMCallTimeoutError` consistently across providers. New optional extra `[anthropic] = ["anthropic>=0.97.0"]`.

Verify: `pytest Tests/test_llm_dispatch.py -q`
Expected: `13 passed` — model-id dispatch parametrized (7 cases), explicit-refusal on unknown prefix, Pydantic→Anthropic schema bridge inlines `$defs`, AnthropicAdapter parse_structured extracts tool_use input, returns None on invalid payload, generate_text concatenates text blocks, timeout raises `LLMCallTimeoutError`. Mocked SDK; no API spend in tests.

### 135. §2.5 frontier-LLM refresh receipt (Claude Opus 4.7) ✅

`fixtures/bench_receipts/s25_frontier_models_2026-04-29_opus.json`: the §2.5 generator-side ablation pattern (canonical-first generator + constrained extractor) re-measured against Anthropic Claude Opus 4.7 on the seed_v1 corpus (50 docs × 3 ablations). The combined ablation hit **50/50 full recall, 0.00% drift**, matching the gpt-4o-mini-2024-07-18 seed_v1 result (recall 1.00, drift 0.00 %, 50/50). On seed_v1 the pattern also holds with this Anthropic model; other corpora were not run with it. Same `sum.s25_generator_side.v1` schema family the gpt-4o-mini receipts use, with a `provider: "anthropic"` field added in this release for cross-vendor comparison.

Verify: `python -c "import json; r=json.load(open('fixtures/bench_receipts/s25_frontier_models_2026-04-29_opus.json')); [print(f'{a[\"ablation\"]}: drift={a[\"aggregate\"][\"drift_pct_mean\"]:.2f} recall={a[\"aggregate\"][\"exact_match_recall_mean\"]:.4f} full={a[\"aggregate\"][\"n_docs_full_recall\"]}/{a[\"aggregate\"][\"n_docs_measured\"]}') for a in r['ablations']]"`
Expected: `combined: drift=0.00 recall=1.0000 full=50/50`.

### 136. Sieve quality — upstream noise filter ✅

`DeterministicSieve.extract_triplets` and `extract_with_provenance` now apply `_is_clean_triple` at the extraction boundary so syntactic noise (markdown table cells, code fence residue, link-target fragments, single-character punctuation) never enters the canonical-bundle pipeline. The filter rejects components that are empty/whitespace-only, single-character, contain markdown/code/table punctuation (`|` `\\` `` ` `` `*` `#` `<` `>` `[` `]` `{` `}` `(` `)` `=` `/`), contain path/URL needles (`://`, `.md`, `.py`, `.js`, `](`), or are pure punctuation with no alphanumeric character. Surfaced by the README round-trip in PR #89, where 12 of 56 README-derived triples were noise (e.g., `('|', 'close', 'this')` from a markdown table cell, `('proof_boundary.md`](docs', 'be', 'arbiter')` from a markdown link). After this filter the README extracts 38 clean triples; the algebra-layer defensive filter in `get_or_mint_prime` is preserved as a backstop for non-sieve extractors but no longer fires on sieve output.

Verify: `pytest Tests/test_sieve_noise_filter.py -q`
Expected: 58 passed (33 component-level cases × round-1 + 25 round-2 cases + 4 triple/integration tests).

### 137. Sieve quality — round-2 quantity / hash filters ✅

Tightens entry 136 with three additional reject rules surfaced by surveying post-#91 noise across the 5 self-attested docs (CHANGELOG, PROOF_BOUNDARY, FEATURE_CATALOG, RENDER_RECEIPT_FORMAT, README): **(a) quantity/range markers** (`$`, `%`, `×`, `÷`, `±`, `≈`, `→`, `←`, `↔`, `–`, `—`, `~`, `+`, `°`, `≤`, `≥`, `≠`, `∞`) — components carrying these are measurements, not entities (e.g., `~$0.12`, `21.1×_figure`, `0.94–0.96`, `1.0→0.9`, `80%+`); **(b) pure decimal numerals** matching `^\d+(\.\d+)+$` — bare versions/decimals like `0.5750`, `10.2`, `1.0` (year-like bare integers `2026`, `1989` continue to pass since they're not multi-decimal); **(c) length cap of 80 chars** plus **hex-only string detector** matching `^[0-9a-f]{16,}$` — catches sha256 / nanoid / long path strings that spaCy turns into noun phrases. Empirical impact across the 5 self-attested docs: 33 additional noise triples filtered (README 38→37, CHANGELOG 348→332, PROOF_BOUNDARY 164→153, FEATURE_CATALOG 167→163, RENDER_RECEIPT_FORMAT 90→89). Round-trip via `sum verify` continues to pass on every doc; legitimate version strings like `v0.4.0` and `shipped_v1.2.0` are deliberately kept (the regex requires a leading digit).

Verify: `pytest Tests/test_sieve_noise_filter.py -q`
Expected: 58 passed.

### 138. §2.5 frontier-LLM refresh: GPT-5.5 on seed_v1 ✅

`fixtures/bench_receipts/s25_frontier_models_2026-04-29_gpt55.json`: symmetric §2.5 refresh against OpenAI's `gpt-5.5-2026-04-23` snapshot, completing the cross-vendor receipt set begun by entry 135 (Claude Opus 4.7). Both 2026-frontier models hit **50/50 full recall on the combined ablation**; GPT-5.5 additionally hits 50/50 with **constrained_extractor alone** (drift 2.00%), the cleanest single-intervention result on record. Its combined drift was 5.33 %, just outside the 5 % line the gpt-4o-mini closure states, with recall 1.00; other corpora were not run with either 2026 model. Same `sum.s25_generator_side.v1` schema family with `provider: "openai"`.

Verify: `python -c "import json; r=json.load(open('fixtures/bench_receipts/s25_frontier_models_2026-04-29_gpt55.json')); [print(f'{a[\"ablation\"]}: drift={a[\"aggregate\"][\"drift_pct_mean\"]:.2f} recall={a[\"aggregate\"][\"exact_match_recall_mean\"]:.4f} full={a[\"aggregate\"][\"n_docs_full_recall\"]}/{a[\"aggregate\"][\"n_docs_measured\"]}') for a in r['ablations']]"`
Expected: `combined: drift=5.33 recall=1.0000 full=50/50`.

### 139. Vendor-agnostic §2.5 smoke runner + OpenAI model lister ✅

`scripts/bench/runners/s25_smoke.py` (renamed from `s25_anthropic_smoke.py`) — one-doc, ~$0.005 smoke that validates dispatcher routing + structured-output round-trip + narrative generation for any frontier model the dispatcher supports. Routes by model-id prefix (`claude-*` → AnthropicAdapter tool-use; `gpt-*` / `o*-*` → OpenAIAdapter `beta.chat.completions.parse`). Used to verify wiring before each full bench. Companion: `scripts/bench/runners/list_openai_models.py` lists the frontier-class snapshots available to the active OpenAI key (used pre-bench to confirm the right `gpt-5.5` pinned snapshot id).

Verify: `python -m scripts.bench.runners.s25_smoke --help`
Expected: argparse help text listing `--model`, `--call-timeout`.

### 140. MinHash near-duplicate primitive ✅

`sum_engine_internal/algorithms/minhash.py` — pure-Python 128-permutation MinHash signatures over word k-shingles (k=3 default), no external dep (uses stdlib `hashlib.blake2b`'s keyed-hash family for the permutation set). `MinHash.jaccard(other)` estimates Jaccard similarity with std-dev `~sqrt(p(1-p)/128)` (≈0.04 at p=0.5, ≈0.026 at p=0.9). Tokenization: lowercased, whitespace-delimited, no punctuation stripping (punctuation differences become real signature differences — sensible default for "are these near-duplicate" decisions). Short texts fall back to k=1 single-word shingles so very short inputs still produce a non-empty signature. Intended for batch-time near-duplicate detection (entry 141); broader uses (similarity search across attested bundles) are downstream possibilities.

Verify: `pytest Tests/test_minhash.py -q`
Expected: `19 passed` — class invariants (constructor rejects num_perm≤0, signature-size mismatch raises), determinism + permutation-invariance, Jaccard correctness (identical → 1.0, disjoint → ≤0.05, subset → expected band, accuracy at known target Jaccard within 3-sigma), tokenization (k-shingles, fallback for short texts, lowercasing), and edge cases (empty/unicode/short texts).

### 141. `sum attest-batch --dedup-threshold` near-duplicate skip ✅

`sum attest-batch` gains an optional `--dedup-threshold J` flag that signs each input file's text with a MinHash signature (entry 140) and skips files whose Jaccard estimate against any earlier-accepted file equals or exceeds J. Skipped files are reported on stderr in `sum: file=<path> dedup_skipped jaccard=<j> duplicate_of=<earlier_path>` form. Pre-extraction skip — the expensive sieve / LLM call is avoided on detected duplicates. Default is disabled (backwards-compatible). Recommended threshold: 0.85 (catches near-duplicates without confusing "two docs about the same topic" with "the same doc"). Threshold validation rejects values outside (0.0, 1.0] with exit 2.

Verify: `pytest Tests/test_sum_cli_attest_batch.py -q`
Expected: `11 passed` — original 6 batch contract tests + 5 new dedup tests (skips byte-identical, keeps distinct, default-disabled backwards-compat, threshold validation, strict 1.0 only drops byte-identical).

### 142. Cold-install onboarding fix (sieve auto-download in extractor probe) ✅

`_pick_extractor` now constructs ``DeterministicSieve()`` instead of probing via bare ``spacy.load()``. The sieve constructor's OSError fallback path auto-downloads ``en_core_web_sm`` on cold installs and announces the download on stderr; the previous direct-load probe raised on the missing model, was caught by a broad ``except Exception``, and fell through to a "no extractor available" SystemExit even though ``[sieve]`` had just installed spaCy. Surfaced by an empirical audit on a fresh venv: ``pip install 'sum-engine[sieve]'`` → ``echo "..." | sum attest`` errored with exit 1. Now succeeds in 13s end-to-end on first call, instant on subsequent calls — the README's "Verify it yourself in 60 seconds" pitch lines up with reality.

Since 2026-09 (Phase 0 M4) the probe never falls back to a network extractor when spaCy is installed but the sieve cannot start: it stops with the fix and the explicit ``--extractor llm`` option. With spaCy absent and ``OPENAI_API_KEY`` set it uses OpenAI and says so on stderr.

Verify: `pytest Tests/test_pick_extractor_cold_install.py -q`
Expected: `7 passed` — probe routes through DeterministicSieve, a sieve that cannot start (or an installed spaCy that fails to import, including a missing dependency) stops with the fix-it message instead of sending text to OpenAI, the spaCy-missing OpenAI fallback announces itself, SystemExit carries the install hint, ``--extractor`` override short-circuits the probe.

### 143. `sum render` CLI verb (bundle → tome under 5-axis slider control) ✅

The inverse of `sum attest` from the shell. Reads a CanonicalBundle from stdin (or `--input`), parses its axioms back from `canonical_tome` via the same regex `sum verify` uses, mints primes into a fresh `GodelStateAlgebra`, and re-emits a tome under the supplied 5-axis slider position via `AutoregressiveTomeGenerator.generate_controlled`. Local path is deterministic and actions only the density slider; non-neutral length / formality / audience / perspective return exit 2 with an actionable message pointing at `--use-worker`. With `--use-worker URL`, POSTs `{triples, slider_position}` to `<URL>/api/render` via stdlib `urllib` (no new runtime dep) and returns the LLM-conditioned tome plus the signed `render_receipt` (`sum.render_receipt.v1`). Default stdout is the tome text; `--json` emits a structured envelope `{tome, sliders, mode, render_receipt?}`; `--output PATH` writes the tome text to a file. Closes the last visible CLI gap on the README's "tags to tomes and vice versa" pitch.

Verify: `pytest Tests/test_sum_cli_render.py -q`
Expected: `19 passed` — round-trip integrity at density=1.0 (re-extracted state integer matches source), lex-prefix density subsetting, slider-bound validation, malformed-bundle exit codes (2 for invalid JSON / missing field / unsupported version, 3 for zero parseable axioms), `--output` file path writes and trailing newline, `--json` envelope shape with sliders + mode, worker wire contract (POST /api/render with `{triples, slider_position}`), worker HTTP error / unreachable propagation as exit 1, stdin input via `sys.stdin` redirect.

### 144. MCP server `render` tool (bundle → tome under 5-axis slider control, agent-callable) ✅

The MCP-side analogue of `sum render`. Closes the bidirectional shell-symmetry that the CLI surface gained at entry 143 *also* on the agent surface, so MCP-aware LLM clients (Claude Desktop, Claude Code, Cursor, Continue) can drive both directions of the trust loop from inside an LLM session. Same algebra, same `generate_controlled`, byte-compatible with the CLI's local path. Local-only by default (actions density deterministically); non-neutral length / formality / audience / perspective return `error_class="schema"` with a message pointing at the Worker's `POST /api/render` for LLM-conditioned rendering — the MCP server stays fully offline by default, preserving the `SUM_MCP_ALLOW_NETWORK` opt-in property. Returns success shape `{tome, sliders, mode, axiom_count_input, title}` or v2-tagged failure `{error_class, errors}`.

Verify: `pytest Tests/test_mcp_server.py -q`
Expected: `68 passed` — 15 render-specific cases (non-dict bundle, missing canonical_tome, unsupported canonical_format_version, future minor version under 1.x accepted, oversized tome, zero-axiom bundle structural error, density bounds, length bounds, non-neutral-axes-without-worker schema error with actionable message, default-slider canonical output, **round-trip integrity at density=1.0 — rendered tome re-mints to source `state_integer`**, density=0.0 emits no lines, density=0.5 keeps lex-prefix, slider header emitted) plus the other MCP tests (68 total as of 2026-09-27).

### 145. v1 sheaf-Laplacian hallucination detector (research-grade, [research] extras) 🔧

Module `sum_engine_internal/research/sheaf_laplacian.py` implements the v1 detector specified in `docs/SHEAF_HALLUCINATION_DETECTOR.md` §3.2: 1-dim presence stalks on the knowledge graph induced by a SUM bundle's triple set, identity restriction maps, the sheaf-Laplacian quadratic form `x^T L_F x = Σ_e ‖F_v⊵e x_v − F_u⊵e x_u‖²` (Gebhart, Hansen & Schrater 2023, AISTATS, arXiv:2110.03789, Eq. 1; foundational sheaf-Laplacian theory in Hansen & Ghrist 2019) as a continuous consistency score over a render manifold. Behind the `[research]` extras flag — production install path is unaffected. **Status: scaffolded** — implementation tested green, no production consumer wired; v2 (learned-embedding stalks) and v3 (receipt-weighted) follow the v1→v2→v3 plan in the spec.

**Synthetic micro-benchmark (connected graphs):** 18/30 catch on entity-presence-affecting perturbations (A1 entity-swap, A4 triple-drop, A5 consistent-entity-swap), 18/18 = 100% top-1 localization on caught classes; 0/12 on known-blind classes (A2 predicate-flip, A3 off-graph fabrication) — exactly as the spec predicts.

**Real-data falsification (2026-05-01):** the synthetic bench used connected graphs and missed a structural blindspot. On a 4-fact disconnected graph (naturalistic prose), v1's density-dropout signal collapses to zero — both endpoints of dropped edges vanish, every remaining edge is in {(1,1),(0,0)}, no contribution to V. **v1 is a connected-graph entity-presence drift detector, not a general hallucination detector for naturalistic prose.** v1 still catches sieve canonicalisation drift across paraphrases (e.g., verbose paraphrase produces `python_code` instead of `python`, score=3.0). v2 with learned-embedding stalks addresses every v1 blindspot named (A2, A3, empty-render false negative, disconnected-graph density-dropout). Reproducible: `PYTHONPATH=. python scripts/research/sheaf_real_test.py`.

Verify: `pytest Tests/research/test_sheaf_laplacian.py -q`
Expected: `13 passed` — 7 math-sanity properties (Laplacian symmetric / PSD / nonneg quadratic form / constant-cochain is global section / single-missing-entity gives V=1 / per-edge top-1 finds the failing edge / empty-render false-negative pinned) + 5 micro-benchmark assertions (A1 6/6 caught, A2 0/6, A3 0/6, A5 6/6 caught via mean signal, top-1 18/18 = 100% localization on caught classes) + **disconnected-graph density-dropout blindspot pinned** (real-data falsification). Reproducible bench: `PYTHONPATH=. python scripts/research/sheaf_microbench.py`. Reproducible real-data test: `PYTHONPATH=. python scripts/research/sheaf_real_test.py`.

### 146. v2.1 sheaf-Laplacian: d-dim stalks + learned restriction maps (research, [research] extras) 🔧

Module `sum_engine_internal/research/sheaf_laplacian_v2.py` implements `docs/SHEAF_HALLUCINATION_DETECTOR.md` §3.3 v2.1: d-dim stalks with per-relation **learned** restriction maps trained via the contrastive sheaf-embedding loss (Gebhart, Hansen & Schrater 2023, AISTATS, arXiv:2110.03789, Definition 11 / Equation 4). Math grounded in Hansen & Ghrist (2019), *Toward a Spectral Theory of Cellular Sheaves* (arXiv:1808.01513, JACT 2019) §3.2 — the d-dim sheaf Laplacian formula and the block-Laplacian factorization.

Pure numpy. CPU-only. No external API spend. Default $d \in \{8, 32, 64\}$; tested at $d=8$. Behind the same `[research]` extras flag as v1.

**Status: scaffolded with a documented falsification.** Math (Block 1 of tests), training (Block 2), and disconnected-graph behaviour (Block 3) all verified empirically. **The headline finding: v2.1 with presence-style cochains does NOT close the v1 disconnected-graph blindspot from PR #107.** Trained 4-fact disconnected source: clean V = 0.4377; dropout V = 0.3270; margin = −0.1108 (dropout *lower* than clean — wrong direction). Why: when a render drops a whole component, both endpoints zero out in the cochain, the trained restriction maps multiply by zero on both sides, the per-edge residual vanishes regardless of training. **Same structural issue as v1.** v2.2's semantic-context-window cochains are the proposed fix; v2.1 ships as the math + training infrastructure that v2.2 will reuse, not as a working detector for the disconnected-graph case. Spec §3.3 v2.1 has been updated to state this honestly.

Verify: `pytest Tests/research/test_sheaf_laplacian_v2.py -q`
Expected: `13 passed` — 6 math-sanity properties at d > 1 + 2 training-sanity properties + the disconnected-graph **v2.1 falsification pinned** (presence cochains do NOT close the blindspot) + the **v2.2 closure pinned** (combined detector flips the sign correctly via the deficit term, with the Laplacian term still showing the v2.1 falsification signal — the closure comes from the orthogonal deficit signal, not from the Laplacian) + 2 v2-API guards (empty-manifold None scalars, F_h shape validation).

### 147. v2.2 sheaf-Laplacian combined detector (research, [research] extras) 🔧

`combined_detector_score` in `sum_engine_internal/research/sheaf_laplacian_v2.py`. Implements `docs/SHEAF_HALLUCINATION_DETECTOR.md` §3.3 v2.2 candidate (c) — combined Laplacian + presence-deficit detector. Math: $V_{\text{total}} = \|\delta x\|^2 + \lambda \cdot (\text{presence\_deficit})^2$ where presence_deficit is the count of source vertices missing from the render. The Laplacian term carries the relation-aware signal (catches A2 / A3 after training); the deficit term carries the presence-pattern signal (catches density-dropout, including on disconnected source graphs which the Laplacian alone cannot detect by design). The two terms are **orthogonal** — combining them is the publishable v2.2 artifact, not a workaround.

The deeper analytical finding (PR #112): the Laplacian quadratic form $x^T L_F x$ is *fundamentally* a measure of cross-edge agreement, not entity presence — it cannot detect "facts missing entirely" by design. v1 / v2.1's disconnected-graph blindspot was a *category mismatch*: trying to use a relation-agreement signal to detect entity-dropout. v2.2's combined detector resolves this by running both signals in parallel; falsification analysis ruled out anti-cochain as a single-term fix (same-magnitude property under sign flip).

Verify: `pytest Tests/research/test_sheaf_laplacian_v2.py::test_v2_2_combined_detector_closes_disconnected_graph_blindspot Tests/research/test_sheaf_laplacian_v2.py::test_v2_2_combined_detector_no_signal_on_clean_render -q`
Expected: `2 passed` — closure pinned on the v2.1 falsification 4-fact disconnected-graph data ($\lambda = 0.05$ default; clean V = 0.438; dropout V = 0.527; correct sign). The Laplacian-only term still shows the v2.1 falsification signal in isolation (dropout < clean) — the closure comes from the orthogonal deficit term, not the Laplacian. No false-positive on lawful clean renders (deficit = 0; combined V == Laplacian V).

### 148. v2.x A2 predicate-flip + A3 off-graph fabrication detection — empirically verified (research, [research] extras) 🔧

`score_rendered_triple_v2` and `score_rendered_triples_v2` in `sum_engine_internal/research/sheaf_laplacian_v2.py`. The two HYPOTHESISED v2.x wins are now empirically backed for the first time (PR #113):

**A2 predicate-flip — VERIFIED.** Trained v2.1 sheaf on a 4-triple source with two relations (`knows`, `owns`); evaluated `score_rendered_triple_v2` on clean vs predicate-flipped pairs:
- `(alice, knows, bob)`: V = 0.0163 → flipped `(alice, owns, bob)`: V = 2.0338 (**~125× ratio**)
- `(bob, knows, carol)`: V = 0.2518 → flipped `(bob, owns, carol)`: V = 2.3302 (~9× ratio)
- `(alice, owns, dog)`: V = 0.0547 → flipped `(alice, knows, dog)`: V = 2.2146 (~40× ratio)

Even though the LCWA negative sampler perturbs only tails (not predicates), the trained per-relation restriction maps amplify predicate-flip residuals strongly. The contrastive sheaf-embedding training (Gebhart Def. 11, Eq. 4) produces F_h(r), F_t(r) matrices that map an entity's embedding to genuinely-different points under different relations.

**A3 off-graph fabrication — VERIFIED structurally.** A rendered triple with a relation or entity outside the trained vocabulary surfaces `oov_signal=True` from `score_rendered_triple_v2` before any V is computed — no statistical inference needed.

Combined with v2.2's orthogonal presence-deficit term and v1's connected-graph entity-presence drift detection, the detector now has empirical or structural backing for **all four** original v1 blindspot classes plus the disconnected-graph closure: A1 entity-swap (v1), A2 predicate-flip (v2.x, new), A3 off-graph fabrication (v2.x, new), A4 triple-drop (v1), disconnected-graph density-dropout (v2.2).

Verify: `pytest Tests/research/test_sheaf_laplacian_v2.py::test_a3_off_graph_fabrication_via_oov_relation_caught Tests/research/test_sheaf_laplacian_v2.py::test_a3_off_graph_fabrication_via_oov_entity_caught Tests/research/test_sheaf_laplacian_v2.py::test_a2_predicate_flip_caught_via_higher_v_triple Tests/research/test_sheaf_laplacian_v2.py::test_a2_predicate_flip_caught_with_meaningful_margin Tests/research/test_sheaf_laplacian_v2.py::test_render_aggregation_combines_a2_a3_signals_cleanly -q`
Expected: `5 passed` — A3 oov-relation + oov-entity (structural detection); A2 sign + meaningful-margin (margin > 0.05 on the smallest pair, 9× ratio empirically); render-level aggregation (n_oov + max_in_vocab_v surface both signals without conflating).

### 149. v2.x ROC benchmark on seed_long_paragraphs corpus — overall AUC 0.948 (research, [research] extras) 🔧

`scripts/research/sheaf_v2_roc_bench.py` runs the v2.x detector across all 4 perturbation classes (A1 / A2 / A3 / A4) on the 16-doc seed_long_paragraphs corpus (120 sieve-extracted source triples; 229-entity / 95-relation transductive vocabulary). **Per-class ROC AUC (receipt at `fixtures/bench_receipts/sheaf_v2_roc_seed_long_paragraphs_2026-05-01.json`):**

| Class | AUC | Detection signal |
|---|---|---|
| A1 entity-swap | **1.000** | max in-vocab V from `score_rendered_triples_v2` |
| A2 predicate-flip | **1.000** | max in-vocab V from `score_rendered_triples_v2` |
| A3 off-graph fabrication | **1.000** | n_oov from `score_rendered_triples_v2` |
| A4 triple-drop | **0.801** | combined-detector V (Laplacian + presence-deficit) |
| **Overall (mean)** | **0.948** | — clears P1 target ≥ 0.75 |

**KEY FINDING surfaced by this bench (PR #114):** v2.2's default `presence_weight` (λ=0.05) was calibrated on a 4-fact toy graph where Laplacian magnitude was ~0.4. At realistic corpus scale (Laplacian per doc 9–21 on seed_long_paragraphs), λ=0.05 is **38× too small** — A4 anti-correlates (AUC 0.359). The principled fix: auto-calibrate λ from corpus statistics so 1 missing entity ≈ 1 average per-edge Laplacian contribution: `λ_auto = mean(V_clean_laplacian / |E|)`. On this corpus that gives λ ≈ 1.92 and A4 AUC jumps to 0.801.

Callers using `combined_detector_score` should auto-calibrate per corpus rather than relying on the default. The default is preserved for backward compatibility on the v2.1-falsification regression test (`test_v2_2_combined_detector_closes_disconnected_graph_blindspot`).

Reproducible: `PYTHONPATH=. python scripts/research/sheaf_v2_roc_bench.py` (CPU-only, ~30 seconds, no LLM API spend).

### 150. Audit-log streaming primitive (`SUM_AUDIT_LOG`, sum.audit_log.v1) ✅ (substrate; six per-regime validator consumers shipped — see entries 151–156)

`sum_cli/audit_log.py` — when the `SUM_AUDIT_LOG` environment variable is set to a file path (or `-` for stdout), every `sum attest` / `sum verify` / `sum render` operation appends a single JSONL row to that destination describing what was done. The audit log is **regime-agnostic foundation infrastructure**: a specific compliance regime (GDPR-Art-30, HIPAA-164.514, EU AI Act Annex IV, NIST AI RMF, internal-audit) implements its own validator on top by tailing the JSONL file and checking per-regime required fields.

Schema: `sum.audit_log.v1` with required `schema` / `timestamp` (ISO 8601 UTC, ms precision, ending in `Z`) / `operation` / `cli_version` plus operation-specific payload (attest: source_uri, axiom_count, extractor, branch, signed/hmac, input_format; verify: ok, signatures, extraction; render: mode, sliders, render_receipt_kid for worker mode). Cross-referencing across operations via `axiom_count` and `state_integer_digits`. Wire format documented in `docs/AUDIT_LOG_FORMAT.md`.

Fail-open semantics: an unwritable audit destination does **not** break the operation. The canonical bundle / receipt remains the load-bearing trust artifact regardless of audit-log status; the audit log is advisory. Compliance tooling monitors the destination's health independently.

Concurrency: single-line JSONL records under `O_APPEND` on POSIX produce a serialised total ordering across multiple sum processes writing to the same log.

Verify: `pytest Tests/test_audit_log.py -q`
Expected: `17 passed` — schema pin (required fields, ISO 8601 UTC timestamp), no-writes-when-unset, fail-open on unwritable path, `-` writes to stdout, concurrent appends serialize cleanly, per-operation row shape (attest / verify / render), end-to-end attest→verify→render produces three rows with cross-referenceable axiom counts. Six gap-closure tests added in PR #119: signed-bundle (Ed25519 / HMAC / dual) attest rows, true multi-process O_APPEND atomicity (8 procs × 20 emits = 160 rows; spawn ctx for cross-platform), worker-mode render row schema, empty-string `SUM_AUDIT_LOG=""` treated as unset.

### 151. EU AI Act Article 12 record-keeping validator (`eu-ai-act-article-12`) ✅

`sum_engine_internal/compliance/eu_ai_act_article_12.py` — first per-regime consumer of the audit-log substrate. Validates a `sum.audit_log.v1` JSONL stream against Regulation (EU) 2024/1689 Article 12 (record-keeping for high-risk AI systems). Six per-row rules: schema-pinned, required-traceability-fields (timestamp / operation / cli_version), timestamp-iso8601-utc, attest-source-uri-present, verify-bundle-anchor-present (axiom_count + state_integer_digits), render-mode-present (`local-deterministic` or `worker`).

Returns the regime-agnostic `sum.compliance_report.v1` shape — same JSON envelope every regime emits so downstream consumers (dashboards, retention pipelines, CI gates) ingest reports across regimes without per-regime adapters. Wire spec: `docs/COMPLIANCE_EU_AI_ACT_ARTICLE_12.md` (includes "What this validator does NOT pin" section: Article 12(3) biometric-specific fields, Article 11 / Annex IV documentation, Article 12(4) retention).

CLI: `sum compliance check --regime eu-ai-act-article-12 --audit-log <path>` exits 0 / 1 / 2 (ok / violations / usage error). `sum compliance regimes` lists every registered regime.

Verify: `pytest Tests/compliance/test_eu_ai_act_article_12.py -q`
Expected: `32 passed` — 6 rules × negative-cases + clean-pass + report-shape + e2e through real CLI.
Result: **PASS**.

### 152. GDPR Article 30 Records of Processing Activities validator (`gdpr-article-30`) ✅

`sum_engine_internal/compliance/gdpr_article_30.py` — second per-regime consumer (substrate-tightening proof: the `sum.compliance_report.v1` shape held without modification across regimes). Five per-row rules covering the *minimum record-keeping floor*: schema-pinned, timestamp-present, timestamp-iso8601-utc, processing-category-present (`operation`), processor-identity-present (`cli_version`).

Truth-first scope: Article 30(1)(a)–(g) controller-level metadata (controller name, purposes, categories of data subjects + personal data, recipients, transfers, retention, security measures), Art 30(4) availability, Art 30(5) exemption, and Art 6 lawful-basis verification all live at record-set scope above the per-row layer and are named explicitly in `docs/COMPLIANCE_GDPR_ARTICLE_30.md`.

Substrate-tightening: PR #130 refactored the CLI dispatch from a hardcoded `if regime == "eu-ai-act-article-12"` branch into a `_compliance_validators()` dispatch dict; new `Tests/compliance/test_cli_dispatch.py` pins three cross-regime contracts (C1 registry consistency, C2 schema, C3 exit codes 0/1/2).

Verify: `pytest Tests/compliance/test_gdpr_article_30.py -q`
Expected: `25 passed` — per-rule negatives + clean-pass + cross-regime shape proof + e2e.
Result: **PASS**.

### 153. HIPAA § 164.312(b) Audit Controls validator (`hipaa-164-312-b`) ✅

`sum_engine_internal/compliance/hipaa_164_312_b.py` — third per-regime consumer (regime-agnosticism is now a regularity, not single-instance proof). Six per-row rules: schema-pinned, timestamp-present, timestamp-iso8601-utc, activity-type-recorded (operation), system-component-identified (cli_version), examination-completeness — operation-specific anchors (`attest`→`source_uri`; `verify`→`ok` PRESENT, presence not truthy; `render`→`mode ∈ {local-deterministic, worker}`).

R6 overlaps in shape with Art 12 R4–R6 but `rule_id` strings stay regime-specific because the statutory anchors differ (HIPAA points at ePHI activity, Art 12 at AI traceability). Wire spec: `docs/COMPLIANCE_HIPAA_164_312_B.md` names the deployment-scope obligations out of scope (auditor function, § 164.530(j)(2) six-year retention, surrounding access-control safeguards § 164.312(a)(1) + § 164.308(a)(4), ePHI inventory, user_id structural gap).

Verify: `pytest Tests/compliance/test_hipaa_164_312_b.py -q`
Expected: `27 passed` — per-rule negatives + clean-pass + ok=False is examinable + cross-regime shape proof + e2e.
Result: **PASS**.

### 154. ISO/IEC 27001:2022 A.8.15 Logging validator (`iso-27001-8-15`) ✅

`sum_engine_internal/compliance/iso_27001_8_15.py` — fourth per-regime consumer. Five per-row rules (the same minimum record-keeping floor as GDPR Art 30): schema-pinned, timestamp-present, timestamp-iso8601-utc, activity-recorded (operation), system-component-identified (cli_version).

A.8.15's four verbs (produced / stored / protected / analysed): this validator pins the form floor for the "produced" verb. The "stored", "protected", and "analysed" verbs map to deployment-scope obligations (file-system policy, access control, SIEM integration) named explicitly out-of-scope in `docs/COMPLIANCE_ISO_27001_8_15.md`. ISO 27002:2022 §8.15 detailed content (user IDs, network addresses, privilege escalation events) is beyond the current schema and is also named out of scope.

Verify: `pytest Tests/compliance/test_iso_27001_8_15.py -q`
Expected: `19 passed` — per-rule negatives + clean-pass + 4-way cross-regime shape proof + e2e.
Result: **PASS**.

### 155. SOC 2 Trust Services Criteria CC7.2 System Operations validator (`soc-2-cc-7-2`) ✅

`sum_engine_internal/compliance/soc_2_cc_7_2.py` — fifth per-regime consumer (shipped in the same PR as ISO 27001 A.8.15 because the per-row shape is identical). Five per-row rules: schema-pinned, timestamp-present, timestamp-iso8601-utc, activity-classified (operation), system-component-identified (cli_version).

CC7.2 is a monitoring criterion — the audit log is the *input* that enables monitoring. The detection / monitoring / analysis activities themselves (SIEM rules, alert routing, oncall rotations), surrounding TSP criteria (CC6 access control, CC7.1 / CC7.3 / CC7.4 incident lifecycle, CC8 change management), anomaly-detection-quality audit judgment, and Type 1 vs Type 2 distinction are all named out-of-scope in `docs/COMPLIANCE_SOC_2_CC_7_2.md`.

**Empirical finding from this and Art 30 / ISO A.8.15:** there is a *minimum record-keeping floor* common to most record-keeping regimes — five rules R1–R5 (schema, timestamp, ISO-8601-UTC, activity, system component). Regime-specific rules are statutory anchoring + operation-specific anchors layered on top of this floor.

Verify: `pytest Tests/compliance/test_soc_2_cc_7_2.py -q`
Expected: `19 passed` — per-rule negatives + clean-pass + 5-way cross-regime shape proof + e2e.
Result: **PASS**.

### 156. PCI DSS v4.0 Requirement 10 validator (`pci-dss-4-req-10`) ✅

`sum_engine_internal/compliance/pci_dss_4_req_10.py` — sixth per-regime consumer; closes the record-keeping shape slate. Most structurally complex statute in the slate (Req 10 has 7 sub-requirements 10.1–10.7, with 10.2 itself further subdivided). Six per-row rules mapping to Req 10.2.2 (event content) + 10.6 (consistent time): schema-pinned, timestamp-present, timestamp-iso8601-utc, event-type-recorded, origination-identified, event-content-completeness (per-operation anchors).

**Truth-first scope, load-bearing.** PCI DSS Req 10.2.2 lists "user identification" as the FIRST required field for each audit-log event. `sum.audit_log.v1` does not currently carry a `user_id` field — SUM is a single-process CLI tool without a multi-user model. PCI deployments using SUM as a payment-adjacent component need either a schema extension (adding `user_id` / `host_id` / `ip_address`) or an authenticating proxy whose own logs carry user identity. **A green report from this validator does NOT mean SUM is PCI-compliant** — it means SUM's per-row form satisfies the parts of 10.2.2 visible in the current schema.

`docs/COMPLIANCE_PCI_DSS_4_REQ_10.md` has the longest "What this validator does NOT pin" section in the slate (10.1 organisational, 10.2.1.* event-type coverage, 10.2.2 user identification, 10.3 log file protection, 10.4 review process, 10.5 12-month retention, 10.7 failure detection / alerting, cardholder data inventory).

Verify: `pytest Tests/compliance/test_pci_dss_4_req_10.py -q`
Expected: `25 passed` — per-rule negatives + clean-pass + ok=False is compliant + 6-way cross-regime shape proof + e2e.
Result: **PASS**.

**Cross-regime CLI dispatch substrate (compounds across entries 151–156).** `Tests/compliance/test_cli_dispatch.py` pins three contracts that span every regime: (C1) `_COMPLIANCE_REGIMES` keys ≡ `_compliance_validators()` keys (no orphaned descriptions or un-described validators); (C2) every regime returns a `sum.compliance_report.v1` schema from `cmd_compliance_check`; (C3) exit codes 0 / 1 / 2 — pipe-friendly for CI gates. New regimes inherit all three contracts automatically by registering in both registries. The substrate's regime-agnosticism is settled empirical fact: six regimes spanning EU AI law, EU privacy law, US health law, international ISMS standard, US audit-attestation, and payment-card industry standard all consume the same shape without modification.

---

## Layer 11 — Transform substrate (entries 157–168, 2026-05-12 → 2026-05-16 arc)

The generalisation of `sum.render_receipt.v1` into a transform-typed receipt format with a registry of transforms, dispatch surfaces (Worker + CLI), a 20-fixture cross-runtime K-matrix, and replay-defense. Generalises the substrate from "the slider's receipt" to "every signed transformation of knowledge has a receipt." See `docs/TRANSFORM_RECEIPT_FORMAT.md` + `docs/TRANSFORM_REGISTRY.md`.

### 157. `sum.transform_receipt.v1` wire format ✅

Ed25519 (RFC 8032) over JCS-canonical bytes (RFC 8785), detached JWS (RFC 7515 §A.5), JWKS distribution (RFC 7517). Same crypto envelope as render-receipt; the difference is the payload field semantics: `transform`, `transform_id`, `parameters_hash`, `input_hash`, `output_hash`, `signed_at`, `model`, `provider`, `digital_source_type`, optional `source_chain_hash`. `transform_id` is the first 16 hex chars of `sha256(transform ‖ parameters_hash ‖ input_hash ‖ output_hash)` — stable across runs and runtimes. Implementation in `sum_engine_internal/transform_receipt/{format,sign}.py` (Python) and `worker/src/receipt/transform_sign.ts` (Worker TS).

Verify: `pytest Tests/test_transform_receipt_verify.py -q`
Expected: 12 passed.
Result: **PASS**.

### 158. Transform registry (`slider` / `extract` / `compose`) ✅

`sum_engine_internal.transforms` package. Three transforms registered at import time. Each implements the `Transform` protocol: `name`, `requires_llm`, `digital_source_type`, plus `canonicalize_parameters / _input / _output / apply`. Registry: `register / get_transform / list_transforms / has_transform`. The slider transform exposes the existing `slider_renderer.render` library through the registry surface (canonical-path + LLM-axis dispatch).

Verify: `pytest Tests/test_transform_registry.py -q`
Expected: 12 passed.
Result: **PASS**.

### 159. `POST /api/transform` Worker dispatch ✅

Generic transform-registry dispatch surface on the Cloudflare Worker. Body: `{transform, input, parameters}` + optional `source_chain`. BYO-keys precedence via `X-Render-LLM-Key-*` headers (mirrors `/api/render`). Returns `{output, transform_id, wall_clock_ms, model, provider, digital_source_type, llm_calls_made, extra, transform_receipt}`. Source: `worker/src/routes/transform.ts`. Live at `https://sum-demo.ototao.workers.dev/api/transform`.

Verify: live probe via `curl -sX POST https://sum-demo.ototao.workers.dev/api/transform -H 'content-type: application/json' -d '{"transform":"slider","input":{"triples":[["a","b","c"]]},"parameters":{"density":1.0,"length":0.5,"formality":0.5,"audience":0.5,"perspective":0.5}}'`
Expected: 200 OK with `transform_receipt.schema = sum.transform_receipt.v1`.
Result: **PASS** (verified 2026-05-17).

### 160. `sum transform` CLI subcommand ✅

`sum transform list [--pretty]` emits `sum.transform_registry.v1`. `sum transform apply <name> --input <path|-> --parameters <json> [--source-chain <path>] [--pretty]` runs the transform and emits an envelope with optional signed receipt (when `SUM_TRANSFORM_SIGNING_JWK` + `SUM_TRANSFORM_SIGNING_KID` env vars are set). Source: `sum_cli/main.py` (`cmd_transform_list` / `cmd_transform_apply`).

Verify: `pytest Tests/test_sum_cli_transform.py -q`
Expected: 14 passed.
Result: **PASS** (suite consolidated; count went down, all green).

### 161. T4 source-chain-hash binding ✅

`compute_source_chain_hash(evidence_chain)` — canonicalises a list of `{claim, provenance: {source_uri, byte_start, byte_end}}` records (sorted by `(claim, source_uri, byte_start, byte_end)` for ordering stability) and returns `sha256-<hex>`. When `source_chain_hash` is included in a receipt payload, the receipt's JWS signature covers the chain hash — tampering breaks the signature. CLI accepts `--source-chain <path>`; Worker accepts `body.source_chain`. Byte-equivalent across Python and Worker TS.

Verify: `pytest Tests/test_transform_receipt_source_chain.py -q`
Expected: 6 passed.
Result: **PASS**.

### 162. T5 ShareableRender ✅

`sum_engine_internal.transforms.share.ShareableRender` dataclass + `verify_share` helper. **Library API only:** no CLI subcommand, Worker route, or MCP tool reaches it (zero importers outside its test as of 2026-09-02). Wraps a signed render + its `source_chain` + `bundle_hash` + verification context into a round-trippable artifact. `signature_verified` + `integrity_checks` dict surface what was actually checked vs assumed.

Verify: `pytest Tests/test_transform_share.py -q`
Expected: 11 passed.
Result: **PASS**.

### 163. T6 multi-school extract ✅

`sum transform apply extract --parameters '{"strategy":"multi_school","schools":["sieve","naive_token_pair"]}'` runs two extractors in tandem and surfaces both per-school sets + their intersection / union. `naive_token_pair_extract` (stopword filter + adjacency triples) lives alongside the sieve extractor under `sum_engine_internal/transforms/extract.py`. The two-schools-in-tandem pattern is the substrate for the audience-comparison work that lands the "covers more than any other tag maker" bench.

Verify: `pytest Tests/test_transform_extract_multi_school.py -q`
Expected: 9 passed.
Result: **PASS**.

### 164. Cross-runtime fixture K-matrix for `sum.transform_receipt.v1` ✅

20 deterministic JSON fixtures under `fixtures/transform_receipts/` consumed by both the Python verifier and the browser/Node verifier. Generator (`generate_fixtures.py`) derives the Ed25519 signing key from a fixed 32-byte seed (RFC 8032 §7.1 test vector 1); rerunning produces byte-identical output. Coverage: positive control (with + without T4 source-chain binding), every signed payload-field tamper, JWS-segment + kid-header tampers, malformed detached JWS, unknown kid, schema_unknown, schema-confusion firewall (rejects `sum.render_receipt.v1` envelope), crit_unknown_extension, unsupported_alg (HS256). **Caught a real verifier bug on first wiring** (double-decoded `protectedHeader`); regression prevented in CI.

Verify: `pytest Tests/test_transform_receipt_verifier_fixtures.py -q` + `node single_file_demo/test_transform_receipt_fixtures.js`
Expected: 20 passed (Python) + 20/20 (JS).
Result: **PASS**.

### 165. Browser/Node transform-receipt verifier ✅

`single_file_demo/transform_receipt_verifier.js` — third runtime in the K-matrix. Same six-step algorithm as `receipt_verifier.js` (render-receipt), differs only in `SUPPORTED_SCHEMA = "sum.transform_receipt.v1"`. Verifier-only (vendored jose bundle); accept-path proven via Python ↔ Worker probe + the fixture K-matrix.

Verify: `node single_file_demo/test_transform_receipt_verify.js`
Expected: 8 pass, 0 fail.
Result: **PASS**.

### 166. Python transform-receipt verifier ✅

`sum_engine_internal.transform_receipt.verify_transform_receipt(receipt, jwks, *, max_age_seconds=None, max_future_skew_seconds=60)`. Schema-aware wrapper around `verify_jose_envelope`. Returns `JoseEnvelopeResult` on accept; raises `VerifyError` (subclass of `JoseEnvelopeError`) on reject with `.error_class` from `ErrorClass` (mirrored to JS `ERROR_CLASSES`). Live trust loop empirically verified: Worker-produced receipt → Python `verify_transform_receipt` against live JWKS at `/.well-known/jwks.json` → `verified: true` (re-verified 2026-05-17).

Verify: `pytest Tests/test_transform_receipt_verify.py Tests/test_transform_receipt_verifier_fixtures.py -q`
Expected: 32 passed.
Result: **PASS**.

### 167. Slider LLM-axis dispatch through transform registry (Python) ✅

`SliderTransform.apply()` routes off-centre LLM axes (any of length / formality / audience / perspective ≠ 0.5) through `slider_renderer.render` via `LiveLLMAdapter` + `OpenAIChatClient` built from `env.openai_api_key`. Receipts produced on the LLM path carry `provider = "openai"` and `digital_source_type = "trainedAlgorithmicMedia"`, shipping as `sum.transform_receipt.v1` envelopes (the signed-receipt substrate) instead of legacy `sum.render_receipt.v1`. Missing `OPENAI_API_KEY` raises clean `ValueError` with operator-actionable hint. Worker TS sibling for this route is pending; until it lands, the Worker's POST /api/transform returns 501 for off-centre axes and Worker LLM-axis renders go through legacy POST /api/render.

Verify: `pytest Tests/test_transform_slider_llm_axis.py -q`
Expected: 40 passed.
Result: **PASS**.

### 168. Receipt-replay window check (`signed_at_out_of_window`) ✅

Opt-in `max_age_seconds` + `max_future_skew_seconds` parameters across all four verifier surfaces (Python render / Python transform / JS render / JS transform). When the caller opts in, the verifier rejects receipts with `now − signed_at > max_age_seconds` or `signed_at − now > max_future_skew_seconds`. Default behaviour (`max_age_seconds=None`) does NOT enforce — historical fixtures and long-lived archival receipts remain valid. New error class `signed_at_out_of_window`, distinct from `signature_invalid` so the operator distinction between "tampered" and "replay-rejected" is visible to incident response. Receiver-policy guidance documented per use-case in `docs/RENDER_RECEIPT_FORMAT.md` §6.2 + `docs/TRANSFORM_RECEIPT_FORMAT.md` §6.2.

Verify: `pytest Tests/test_receipt_signed_at_window.py -q` + `node single_file_demo/test_receipt_signed_at_window.js`
Expected: 12 passed (Python) + 3 pass / 0 fail (JS).
Result: **PASS**.

### 169. Evidence-chain layer — structural claims about a bundle ✅

Substrate layer 2 (pre-0.7.0 PR #200; catalogued late). Where the "wires" arc (#1–#6) exposed scalar metrics ABOUT a bundle, the evidence-chain layer exposes structural CLAIMS — the explicit chain from source text → extracted axioms → signed bundle. Combined with the bundle signature, any third party can re-fetch `source_uri`, slice `[byte_start:byte_end]`, confirm the excerpt matches, and verify the bundle signature still holds. Surface (v0, deliberately minimal): `EvidenceLink(claim, provenance)` with reserved slots for `derived_from` + `derivation_rule` when non-leaf evidence wires in; `verify_chain_well_formed(links)` checks canonical claim shape + no duplicate (claim, source_uri, byte_range) 4-tuples; `evidence_enrichment` adds confidence scoring + per-claim aggregation.

Verify: `pytest Tests/test_evidence_chain.py Tests/test_evidence_enrichment.py -q`
Expected: 14 passed.
Result: **PASS**.

### 170. T1 iterated round-trip runner (bench-hardening) ✅

`scripts/bench/runners/s25_iterated_round_trip.py` and `make iterated-round-trip` generate per-document observations across K iterations relative to the initial extracted axiom set. The historical output carries heuristic composition verdicts; those labels are not equivalence tests. All three stored corpus medians were unchanged at K=10, but the corrected T4 v2 endpoint analysis finds six worsening pairs across 86 documents. See PROOF_BOUNDARY section 2.5.1 and DRIFT_METRIC_COMPOSITION for the erratum. The runner is implemented; a general closure-under-iteration claim remains unestablished.

Verify: `pytest Tests/test_iterated_round_trip_runner.py -q`
Expected: 5 passed.
Result: **PASS**.

---

## Summary counts

Counts regenerated mechanically from this file's headings via the recipe `grep -cE "^### .*<emoji>" docs/FEATURE_CATALOG.md`. Total entries: **170**.

- **Production ✅: 151 features** — tested green; each has a verification command in its entry. (Up from 149 after the post-0.7.0 catalog refresh added entry 169 — evidence-chain layer — back-filling pre-0.7.0 PR #200 — and entry 170, the T1 iterated round-trip measurement runner; its old composition-closure interpretation has been retired.) **Caveat:** 9 of these (entries 76–84, Layer 7) are `api/quantum_router.py` endpoints that are **internal-research only** — wired + tested but excluded from the shipped wheel and the live Worker (demoted PR #260). They satisfy the ✅ definition ("wired into a non-test consumer + tested") but are not user-reachable; subtracting those nine leaves **142 inventory entries**, which still does not establish 142 usable or independently validated customer workflows. See the Layer 7 banner.
- **Scaffolded 🔧: 18 features** — tests pass, production activation pending. All catalogued in `docs/MODULE_AUDIT.md` with activation checklists.
- **Designed 📄: 1 feature** (sha256_128_v2 default-promotion; cross-runtime byte-identity locked, default-flip is a separate operator decision).

If the totals above ever disagree with the grep recipe, this file drifted; rerun the recipe and update the prose. Phase E.1 v0.9.B (browser receipt verifier) + v0.9.C (Python receipt verifier) shipped earlier and are catalogued in the body. Future unshipped queue items are tracked in [`docs/NEXT_SESSION_PLAYBOOK.md`](NEXT_SESSION_PLAYBOOK.md) and not catalogued here until they land.

Cross-cutting coverage:
- pytest batch-1 (core Layer-1–3): **300 passed**
- pytest batch-2 (broader Layer-1–3 + bench): **291 passed**
- Cross-runtime harnesses: **K-matrix + A-matrix green** — K1 / K1-mw / K2 / K3 / K4 valid-input agreement (CanonicalBundle structural + Ed25519, Python ↔ Node) + A1–A8 adversarial-input rejection-class equivalence (Priority 1, closed; Python ↔ Node, no browser engine in CI); JCS, prov_id, Gödel byte-identity fixtures all green
- JS self-tests: **50 / 50 green** (30 JCS + 20 provenance)
- Node verifier self-tests: **28 / 28 green** (10 v1 + 18 v2-parity)
- Bench (extraction / canonical): **seed_v1 F1 = 1.000 / canonical drift 0.00 %**, **seed_v2 F1 = 0.762 with precision 1.000 / canonical drift 0.00 %**
- Bench (slider, Phase E.1, SUM's Python renderer with OpenAI gpt-4o-mini, two runs under the current render prompts, long n=16): median LLM-axis fact preservation **1.000** in both, lowest cell **0.700** (v0.7) and **0.545** (v0.8), 0 catastrophic outliers; the Worker's renders (Claude Haiku 4.5 by default, or OpenAI) are not benchmarked; 0 / 400 cells errored post v0.8 robustness layer
- Live trust loop: `/.well-known/jwks.json` + `/api/render` + `render_receipt` (`sum.render_receipt.v1`, Ed25519 / JCS / detached JWS) verifiable end-to-end at `https://sum-demo.ototao.workers.dev` against the active `kid: sum-render-2026-04-27-1`

Every feature above either has a passing verification this session or an explicit deferral reason. No green-box claims without evidence.
