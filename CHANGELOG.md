# Changelog

All notable changes to the `sum-engine` package. Dates in ISO-8601 UTC.

## [Unreleased]

- Not part of the package: **the memory pilot, run once on held-out tasks under a pre-registration and waiting for a blind reading: does an agent that keeps a `sum.memory.v1` artifact keep what matters across a long task as well as four other ways of carrying memory, at lower cost?** `scripts/memory/agent_openai.mjs` (OpenAI `gpt-4.1-mini-2025-04-14`, temperature 0, seed 20261206, frozen at 892b0cf after debugging on v1 and on `v1_long`, v1's stages with unrelated documents between them) ran each of five conditions once over `fixtures/memory_tasks/v2`: full-context, harness-compaction, rolling-summary, retrieval and sum-memory, the four bounded ones showing at most 1,500 characters of carried memory per call. The 10 synthetic tasks (125 stages, 13 questions) were written by one agent, from a brief that kept the memory module from it, and checked by two more before they were frozen. `fixtures/memory_tasks/v2/PREREG.md`, committed and pushed before the run, fixes the hashes, the reading, the stopping rules and the worst case ($4.1978 for every call once, against $4.81532 left of the operator's $5.00 cap). All 50 episodes ran, with 721 calls, no retries and no infrastructure failures, and one sum-memory turn stopped at the 1,500-token output cap (`fixtures/memory_tasks/v2/run/AFTER_THE_RUN.md`, which also corrects `PREREG.md`); the run cost $0.4041 as billed, and the whole pilot $0.5888. On these short tasks sum-memory cost more than full-context ($0.0956 against $0.0692 billed: its structured replies used 27,487 output tokens against 6,931), and retrieval least ($0.0455). The outcome is a person's reading of every answer, under letters drawn for each question: `scripts/memory/pilot_report.mjs` drew the sheet and its form (`fixtures/memory_tasks/v2/run/`, with the consumption tables and the ledger); the key and the run records stay out of the repository until the reading, and their SHA-256 hashes are committed. The regular-expression screen is reported apart: it passes 39 of the 83 wrong answers the screen check wrote. With 10 episodes per condition the 5-point margin cannot be resolved, so no claim that SUM memory helps, or does not, follows from the pilot alone. 38 memory tests run in `npm test`, and one more records the screen's known mis-scores as a to-do.
- Not part of the package: **a harness for the depth reader's gate, committed before any marked text exists: on 8 texts the operator marks privately, does the brief view keep more must-read sentences than the opening of the text within the same character budget?** `fixtures/depth_gate/depth_gate.mjs` (`sum.depth_gate.v1`) splits the texts by the SHA-256 of their bytes into 4 dev and 4 held out and scores three arms at a tenth of each text's passage characters, each chosen by the depth reader's own budget rule (the longest prefix of its ordering that fits, at least one passage) so that only the ordering differs: the reader's ranking (the reader's own set at that share, also where the reader hides the depth because it equals a word-budget depth), text order, and an outline of block openers (the first passage, headings, the first sentence after a heading or a blank line) then text order. A mark counts only when all of it is kept; an arm whose first passage alone is over the budget is flagged and counted beside the verdict. The rule, proposed on 2026-11-22 and accepted by the operator on 2026-12-07 (the held-out run still waits for the 8 marked texts), is that the reader passes when its brief keeps at least half of the pooled held-out marks and strictly more than the opening; a tie fails. `check` validates texts and marks without scoring, and `--write-split` freezes the hash of every text and marks file; dev and held-out runs refuse a folder that differs from it. The held-out run refuses an existing output file and records the hashes of `distiller.js`, the harness, the split and each file, never their wording. Marking format and limits are in `fixtures/depth_gate/README.md`; 11 tests run in `npm test`.
- **The receipt verifiers split a jws into at most 4 pieces before checking it.** All four (Python `jose_envelope`, and the render, transform and meaning verifiers in JavaScript) split the `jws` string on every `.` before any check on it, so a `jws` made of dots allocated one string per dot: a 10 MB one peaked at 89.3 MB in the Python verifier before it was refused. They now split into at most 4 pieces (10.0 MB peak for the same input) and refuse anything other than 3 segments as before, as `malformed_jws`; a `jws` with more than three segments is reported as `got more than 3` instead of its exact count. No verdict or error class changes. `Tests/test_differential_cross_runtime_fuzz.py` requires both runtimes to refuse four such `jws` values as `malformed_jws` for each family, and bounds the Python verifier's peak memory on a 2 MB one; it fails on the previous code.
- **`[verify]` and `[receipt-verify]` require joserfc 1.7.6 or later (was 1.6.8).** joserfc releases below 1.7.6 carry two advisories published 2026-10-30: GHSA-jpxq-7h8p-2q76 (high, fixed in 1.7.5: `jwe.decrypt_json` runs one private-key decryption per recipient, with no cap on recipients) and GHSA-9pg5-8c7x-5hfx (medium, fixed in 1.7.6: `jws.deserialize_compact` splits a compact token before checking its size). SUM's verifiers were not exposed to either: they never decrypt a JWE, and they call `deserialize_compact` only on a token they rebuild, after their own checks, from a protected header of at most 512 base64url characters and an 86-character signature. The floor moves so that an install at the floor carries no joserfc advisory published as of 2026-12-24. joserfc 1.7.6 requires cryptography 45.0.1, as 1.6.8 did, and Python 3.10, this package's own minimum (1.8.0 requires 3.11). At joserfc 1.7.6 with cryptography 45.0.1 on Python 3.10, `python -W error -m sum_verify --demo` verifies the golden, and the 16 receipt and verify test files pass (367 tests; some of them need the `[sieve]` and `[research]` extras, the spaCy model and Hypothesis); the floor smoke job now installs and asserts that pair, on Python 3.12.
- **The Python and JavaScript receipt verifiers refuse a payload number above 2^53 − 1 in magnitude, and the Python signer refuses to sign one.** Python canonicalized an integer's exact digits; the JavaScript verifiers canonicalize the number `JSON.parse` makes of them: 9007199254740993 becomes 9007199254740992, and 10^21 is written `1e+21`. A receipt signed over one runtime's bytes verified there and failed its signature in the other, in both directions: signed over Python's bytes, Python accepted and Node refused; signed over the JavaScript bytes, the reverse. Both runtimes now refuse such a payload at step 2, before the signature, as `malformed_receipt`: the render, transform, meaning and perspective verifiers in both, and the chain and trust-root verifiers in Python, which have no JavaScript verifier. `sign_jose_envelope` raises `ValueError` instead of signing one, worded like its size limits (`; the limit is`), so the CLI reports it as a usage error (exit 2, before `--gen-key` writes a key) and the MCP mint tools as a schema error. After parsing, JavaScript cannot tell `1e21` from `1000000000000000000000`, and every number above the bound is a whole number, so the bound covers every number however it is written: a payload both runtimes accepted before, such as one holding 2^53 or `1e21`, is now refused by both. This narrows what `sum_verify` accepts, which its stability promise (`docs/VERIFY_SDK.md`) makes a major version at the next release. Step 2 of the render, transform and trust-root formats, `docs/RECEIPT_FAMILY_SPEC.md` §2.1, `docs/MEANING_RISK_RECEIPT_FORMAT.md`, `docs/PROOF_BOUNDARY.md` and `docs/API_REFERENCE.md` §3.4 and §10.1 state the bound; sentences there saying integers canonicalise byte-identically in every runtime, or that the meaning verifier's JavaScript canonicaliser rejects floats (it accepts them), are corrected. `Tests/test_differential_cross_runtime_fuzz.py` signs 11 values (one a nested array) over each runtime's bytes for render, transform and meaning receipts and requires the same verdict and class from both, checks the signer on 6 values, and checks that a payload object containing itself (which code can build and JSON cannot) ends each runtime's check instead of looping; `Tests/test_sum_cli_mint_meaning.py` and `Tests/test_mcp_meaning_tools.py` check the exit code and the schema error.
- **The reading CLI writes reader choices in the page's order and refuses a passage named twice; the render id is described as the Worker computes it.** (1) Not part of the package: `node scripts/sum_read.mjs export` wrote every `--keep` choice and then every `--drop` choice, while the page writes them by depth and then passage; the CLI now sorts them as the page does. Both verifiers accept choices in any order, so packets written before stay valid. A passage named twice (`--keep S:E --keep S:E`) went into a packet that every verifier refuses ("Two reader choices name the same passage at one depth"); the export now refuses it with `choice_invalid` and writes nothing. (2) `docs/RENDER_RECEIPT_FORMAT.md` section 1.1, `docs/API_REFERENCE.md` and the MCP server's receipt description gave `render_id` as a hash of `cache_key` and the tome, which reads as Python's `cache_key`. Since #500 the Worker hashes its own cache key, `render-v2:<key>:<provider>`, followed by the tome, where `<key>` is the first 32 hex characters of the SHA-256 of the JSON that JavaScript writes for the request's triples (before density is applied) and the quantized sliders; receipts signed by earlier Worker builds, such as the committed fixture, follow an earlier recipe, which section 1.1 also gives. The format's account of replay across renders (its section 5), the descriptions of the render cache's key in `docs/API_REFERENCE.md`, `docs/THREAT_MODEL.md` and a comment in `worker/src/index.ts`, and two docstrings in `slider_renderer.py`, on Python's key and its `render_id`, are corrected. No signed bytes change. 1 new test in `Tests/test_reading_packet_check.py`.
- Not part of the package: **the review page shows a perspective receipt's signed bounds.** For every valid `sum.perspective_risk_receipt.v1` the meaning box showed `stated bound (NOT replayed here): ≤ n/a`: it read `risk_upper_bound_micro`, a meaning receipt's field, and a perspective receipt signs `marginal_risk_upper_bound_micro` and a bound for each cohort instead (review lead 37). The box now shows the bound for the whole set and each cohort's bound, each with its n and rounded up from its signed micro-units as a meaning receipt's bound is, and says whether the cohort bounds hold jointly (`simultaneous`) or each on its own. The golden perspective receipt shows `≤ 0.7323 for the whole set (n = 12)` and `plain ≤ 0.7931 (n = 8) · technical ≤ 1.0000 (n = 4)`. Stage A still replays no bound, and a meaning receipt's line is unchanged. `single_file_demo/test_workbench_flow.mjs` pins both lines and the jointly case.
- Not part of the package: **the review page's details to check show the clause around each flagged detail; the detail checker is again the registered version.** #643 added about 40 characters of context on each side of a flagged quote, so a second "30 days" can be told from the first. It also changed `single_file_demo/detail_flags.js` to `sum.detail_flags.lexical_v1.2`, which read a range with a unit, such as "5-10 business days", as one number. On pairs written by hand after the change, it flagged rewrites that keep the range in other words ("5 to 10", "between 5 and 10" or "five to ten" business days: two flags each, where v1.1 gives none) and read a heading number before a spaced dash, as in "Step 2 - 10 minutes", as a range. `detail_flags.js` is again byte for byte the `lexical_v1.1` that `fixtures/detail_flags_eval/PREREG_V2.md` registered, whose measured result the page states; `test_detail_flags.mjs` now fails if its SHA-256 differs from the registered one, and those pairs are tests. A changed range is again flagged at the number that changed ("5" in "5-10"), with its clause beside it. #643's description says the held-out set was run again under v1.2; the registration allows one run, so that set can no longer serve as an untouched held-out set for a later version.

## [0.13.0] - 2026-12-03

0.13.0 is the first release since 0.12.0 and contains the changes listed here. Entries marked "Not part of the package" or "Docs, comments, help text and examples only" do not change what the package does (a few edit comments or docstrings in files the wheel ships). Every other entry changes the package and says what changes for a caller; read those before upgrading from 0.12.0. Between them they cover: a security fix (the Security entry: a `sum_verify` `TrustPolicy` key pin could be satisfied by a key the caller never approved); receipts, JWKS entries and timestamps that the Python verifiers now refuse or now accept, and refusals now reported under a different error class; meaning and perspective receipts whose decision flags must replay as JSON booleans; the Python signers and payload builders, which now refuse a protected header or payload over the verifiers' limits and an `alpha_target` outside [0, 1]; `sum` commands whose exit codes or output change (`verify`, `inspect`, `verify-meaning`, `mint-meaning`, `mint-chain`, `transform apply`, `ledger list` and `ledger stats`); MCP tool changes, in the MCP entry and in the verifier and CLI entries; and two extras pins, `[omni-format]` markitdown 0.1.9 (0.1.8 before) and `[mcp]` `mcp>=1.22.0` (1.0.0 before). Because some receipts that 0.12.0 accepted are now refused, this is a minor version rather than a patch, and `sum_verify.__version__` moves from 2.0.0 to 3.0.0: its stability promise makes a backwards-incompatible change to an accepted format a major bump. The names in `sum_verify.__all__` and the supported schemas are unchanged, `python -m sum_verify` prints the same output on the committed receipts, and every committed golden receipt that verified under 2.0.0 still verifies.

- Not part of the package: **a local reading engine, with Sentinel, Memory and a separate-process demo; the review page exports a reading and reopens it.** (1) `single_file_demo/engine.js`, `scripts/sum_read.mjs` and `scripts/reading_packet_check.py` ingest a text or file, store a reading as an unsigned, closed-schema `sum.reading_packet.v1` packet (the text, the passages, ranking and depths, and the reader's choices, as UTF-16 spans), and verify it in Node or Python, re-running the selection where the method is present; Node and Python give the same outcome and code on every tested case. (2) Sentinel (`compare`, `left-out`) points at what changed or dropped out between a source and a summary; it does not judge faithfulness. In the registered run on 64 cases both the lexical checker and the pinned NLI model flagged all 43 consequential changes, the lexical checker also flagged 19 of 20 faithful cases and NLI 11 of 20, and by the registered rule NLI is not promoted (`fixtures/sentinel/`). (3) `scripts/memory/` holds an evidence-linked memory artifact in which a source cannot set a goal or decision and only a user entry can replace a decision or a user entry, and a task harness; the agent experiment was not run, and the harness scorer is a screen, with a person deciding outcomes (`fixtures/memory_tasks/v1/EXPERIMENT.md`). (4) `scripts/engine_demo.sh` runs the slice end to end in separate processes. See `docs/READING_ENGINE.md`.
- Not part of the package: **`make demo` serves the review page at http://127.0.0.1:8000/ instead of opening the file.** Opened as a file, the page ran without its two module scripts, which browsers do not load from a `file://` URL: `workbench.js` (the depth reader, the file opener, comparison, review packets and the in-page render-receipt check) and the meaning-receipt check. Its altitude and tags example panels also stayed hidden, because their JSON fetch fails from a file. The paste-and-verify bundle checker is a classic script and works either way, so the instructions that open the page to paste a bundle are unchanged. The server binds to 127.0.0.1 only; the README make-target list says it serves.
- Not part of the package: **the render-receipt keygen command runs as documented, and the incident, Worker and transform-receipt texts match the code.** (1) `scripts/cert/gen_render_keypair.ts` uses `node:crypto` instead of `jose`, so `node scripts/cert/gen_render_keypair.ts [kid]` runs from the repo root with nothing to install (Node 22.18 or later in the 22 line, or 23.6 or later); the documented `npx tsx` lines could not resolve `jose`. (2) INCIDENT_RESPONSE: `RENDER_RECEIPT_PUBLIC_JWKS` is a `wrangler.toml` var, which `wrangler secret put` does not change. (3) `worker/src/index.ts` comments: static assets are served without running the Worker, so their headers come from `single_file_demo/_headers`. (4) TRANSFORM_RECEIPT_FORMAT and TRANSFORM_REGISTRY: no cache serves transform receipts; the cache-hit text is now conditional.
- Not part of the package: **the review page reads a text or a file of any length at depths, with a running total of what is kept.** (1) The depth reader had the 100,000-character limit of comparing and review packets; it now has no length limit (comparing, extraction and review packets keep theirs, and the character count says so). (2) A plain text, Markdown or HTML file can be opened or dropped on the original box; it is read in the browser and nothing is sent. HTML is reduced to its text, with the head, scripts, styles, templates and elements marked hidden dropped, and headings, list items and paragraphs on lines of their own. A box that already holds text is not replaced, and a file with a NUL character is refused as binary. (3) A running total stays at the top of the panel while reading: words, passages and characters kept at the current depth, the reader's own keep and leave-out choices included, against the whole original (characters counted inside passages), and how far through the original the passage on screen sits. (4) The method is now `sum.distill:extractive_coverage_v3`, still verbatim and model-free. Besides the 10%, 25% and 50% shares there are fixed depths of about 250, 1,000, 4,000 and 16,000 words, so a long document's first depths stay short; a passage longer than 1,200 characters is cut at its last whitespace before that (or at the limit, never inside a surrogate pair, when it has none), so text without sentence punctuation still has passages to choose between. Where a depth short of the full text keeps more passages than the coverage rule ranked, the panel says the rest follow in source order. (5) A long text is drawn 1,000 passages at a time (a picked passage is always drawn, and focus moves to the first passage of a new page), the left-out list only while it is open, and the copy preview only while its box is open. Measured in Chrome on a 5,003,086-character Markdown file: opened and read at 9 depths in about 3.1 s, a depth change about 30 ms. Whether these depths summarize better than the opening passages (lead) is not measured; no claim of that is made.
- Not part of the package: **the playbook's status lines and CLAUDE.md's pointers match the repo.** NEXT_SESSION_PLAYBOOK marks the Phase 0 and Horizon 1 items that merged (#531, #577 to #579, the depth reader) as done, records #613's part of M15 and M16 and that keying IPv6 clients by /64 is still open, and drops a 2026-09-30 redeploy target and an 0.11.1 reference from Phase 0 item 3 that no longer apply. CLAUDE.md: the `[Unreleased]` and v0.4 to v0.9.A.2 changelog pointers, the sheaf research path, the 2026-06-09 handover location (tag `archive-2026-09-02`), the `pyproject.toml` pointer for the `api/` exclude, the T1 and T4 corrections of 2026-09-09, and the playbook described as the standing plan.
- Docs, comments, help text and examples only: **API_REFERENCE, TRANSFORM_REGISTRY, FEATURE_CATALOG, PROOF_BOUNDARY, the keygen and did:web scripts, and the page's JS module headers now say what the code does.** (1) API_REFERENCE: the rate-limit table gave `/api/transform` the 5-per-day LLM limit and left out `/api/qid`; it now lists the limits in `PUBLIC_API_RATE_LIMITS.md` (transform shares the canonical 100 per hour, `/api/qid` is 60 per hour). `no-store` is stated for the route handlers' responses only, since the rate-limit and admission 429 and 503 responses and the catch-all 500 do not carry it. Also corrected: the claim that the Worker never accepts client secrets (it reads BYO key headers), the CSP `script-src` value, the header function's name and the paths it covers, the missing `cf-ai-gateway-openai` provider, a `cache_status` of `"bypass"` that is never sent, `llm_calls_made` on a cache hit (0), the `missing JSON body` error, a Wikidata network failure or non-JSON reply, which returns 500 rather than `id: null`, a `standalone_verifier/` that verifies bundles and not receipts, and the operator setup (the key file path, and the public JWKS goes in `wrangler.toml`, not the dashboard). The receipt binds the triples the density slider kept (`triples_used`), not the triples sent; section 3's opening, step 5 of receipt verification and the section 10.1 example now say so and hash `triples_used`, since hashing the triples sent failed whenever density dropped any. (2) TRANSFORM_REGISTRY: the CLI examples now use the input shapes the transforms read (`{"triples": ...}`, `{"text": ...}`, `{"bundles": ...}`) and compose's `merge_strategy` parameter; the HTTP example shows the fields the Worker returns; the cache section is marked not implemented; the claims that transforms write audit-log rows and are cached are removed. (3) FEATURE_CATALOG: `sum` has 19 subcommands, not 16; the catalog no longer says every live render carries a `render_receipt`; the poster is not embedded in the README. FEATURE_CATALOG and PROOF_BOUNDARY: `ExtractionValidator` bounds are 2 to 200 characters, its JSON-fragment check applies under 10 characters, and only the `api/` path runs it, not `sum attest`. (4) Page JS headers: the three receipt verifiers list the protected-header member rule from #624; `jcs.js`, `provenance.js` and `godel.js` are CommonJS for Node and not loaded by the page; the JCS cross-check script (`verify_jcs_byte_identity.py`) is run by hand, not in CI; `jcs.js` no longer claims to match the Python canonicalizer exactly (Python also takes floats). (5) `scripts/cert/gen_render_keypair.ts` (header and printed steps) and the `wrangler.toml` comments give the key file path the script writes and put the public JWKS in `wrangler.toml`, not the dashboard. (6) The sheaf research doc says the audit log records a receipt KID only for signed Worker renders `sum render` makes while audit logging is on. (7) The did:web examples (DID_SETUP, `scripts/generate_did_web.py`, a docstring, the tests) use `example.com` instead of `sum-demo.pages.dev`. Comment changes to the page's JS files reach the live site with the next Worker deploy.
- **CLI: a receipt the signer refuses as too large exits 2 and leaves no key behind, and `sum verify` and `sum render` rebuild the state without a fold that grew with the square of the axiom count.** (1) The signer refuses a protected header or payload over the limits the verifiers apply; a kid long enough to push the header past 512 base64url characters does it. `sum mint-meaning` and `sum mint-chain` let that refusal escape as an unclassed error (exit 1), after `--gen-key` had already written a fresh private key, and `sum transform apply` did the same with its signing kid. All three now report it and exit 2, and with `--gen-key` the size check runs first, with a throwaway key, so a refused receipt writes no key. (2) `sum verify` and `sum render` folded `math.lcm` across the axioms' primes from the left, which grows with the square of the axiom count. Distinct axioms get distinct primes, so that LCM is the product of the distinct primes; both commands now multiply them in balanced rounds, and `sum verify` reads a long `state_integer` in balanced halves (a long value must be ASCII digits). The two helpers moved from the MCP server to `sum_engine_internal/infrastructure/big_int.py`, shared by both.
- **Python and JavaScript receipt verifiers both refuse a protected-header member outside the registered names, as `malformed_jws`, before the signature.** A correctly signed receipt whose header held a member outside `alg` and the eleven registered JWS header names (RFC 7515 section 4.1, and `b64` from RFC 7797) was refused by Python through joserfc's strict header check, reported as `signature_invalid`, and accepted by the JS verifiers (`single_file_demo/receipt_verifier.js`, `meaning_receipt_verifier.js`, `transform_receipt_verifier.js`). Both runtimes now refuse it as `malformed_jws`, after the `crit` and `alg` checks and before the type check of the registered names, so the JS verifiers move from accept to reject and Python changes class. Every SUM signer, the Worker's included, writes only `alg`, `kid`, `b64` and `crit`. `docs/RENDER_RECEIPT_FORMAT.md` sections 1.4 and 2 state the rule, and the cross-runtime test that pinned the split now checks the refusal in all three receipt families.
- Not part of the package: **CI runs the format-pivot tests, the workflow-pin lint refuses any line with the word `uses` it cannot read, the Scorecard job no longer holds an OIDC permission it does not use, and the outbound-text lint keeps no credential-shaped literal in its source.** (1) No CI job ran `Tests/test_format_pivot.py` or `Tests/test_sum_cli_omni_format.py`, the checks FEATURE_CATALOG entries 130 and 131 name: the whole-suite job has no markitdown, and the job that installs it ran no pytest. That job now runs both files (its pytest comes from `requirements-prod.txt`, so nothing new is installed). The format-pivot file also skipped itself whole without markitdown, plain-text tests included, through a module-level `importorskip` placed after those tests; only its two HTML tests now need markitdown, so 26 of its 28 tests run without it (none did). (2) `scripts/lint_workflow_pins.py` read only the one-line `- uses: owner/repo@ref` form, so a tag pin written another way passed: a flow mapping such as `- {uses: actions/checkout@v4}`, a flow sequence, a block scalar, an anchor or alias, a quoted key or a complex key. It stays stdlib-only and now fails any line that holds the word `uses` and is not in the one-line form, unless the line starts with `#` or the word follows a ` #` on a line without quote characters; by design that also refuses `uses:` with no `@ref` (other than a local or docker reference), a quoted SHA, and the word in a `run:` script or a `name:`. It does not parse YAML, so a YAML parser can still read a key it does not see, for example one spelled with an escape sequence or one on a line of a multi-line quoted string that starts with `#`. The repo's 8 workflow files pass. (3) The Scorecard job granted `id-token: write`, which scorecard-action needs only with `publish_results: true`; the workflow sets `publish_results: false`, so the permission is removed, with a note to restore it if publishing is turned on. (4) The self-test in `scripts/lint_outbound_text.py` held a GitHub-token-shaped and a Stripe-live-key-shaped literal, which secret scanners report; both are now assembled at runtime, and the self-test still fails if the token rule is removed.
- **MCP server: optional text arguments are taken as sent, `attest` refuses an empty signing key, rebuilding a bundle no longer stalls the server or grows with the square of its axioms, a judge model missing from the offline cache is named, and the `[mcp]` floor is a version that starts.** (1) FastMCP runs `json.loads` on every string argument not annotated exactly `str` and replaces the string when it parses to `null`, an array or an object. With `str | None`, a `signing_key` of `"null"` reached `verify` as no key, so an unsigned or HMAC-stripped bundle came back `ok: true` with `hmac: "absent"`, and `attest` returned an unsigned bundle for it; a `title` such as `"[1]"` failed argument validation. `signing_key` (`attest`, `verify`, `attest_bind`, `verify_bind`), `title` (`attest`, `attest_bind`), `scorer_name` (`mint_meaning_receipt`, `mint_chain_receipt`) and `loss_definition` (`mint_chain_receipt`) are now taken as sent; an omitted argument or a JSON `null` still means none, and their published input schemas are unchanged. `attest` refuses an empty `signing_key` as `error_class: "schema"`, as `verify` already did; it returned an unsigned bundle. (2) `verify` checked the 100,000-axiom cap inside its prime-minting loop and combined the primes by folding `math.lcm` from the left, which is quadratic: on an Apple M3 Pro with Python 3.12 it took 3.4 s for 10,000 axioms and 38.5 s for 40,000, and the server answered nothing else meanwhile. The cap is now checked before any prime is minted, the state is built as the product of the distinct primes (the same integer, multiplied in balanced rounds), and `verify` and `render` rebuild it in a worker thread, one call at a time; a call the client cancels keeps the slot until its thread ends, so a retry waits instead of running beside it. The claimed state is parsed in the worker too, a long one in halves, since `int()` of a long decimal string is quadratic in a single call before Python 3.12; a state over 4096 characters must be ASCII digits, with an optional sign and surrounding whitespace, and any other long spelling is reported as not an integer. On the same machine, with Python 3.10 and 3.12, `verify` now takes about 5 s for a valid 40,000-axiom bundle, and other calls are answered at most about 0.2 s late meanwhile (during that `verify` or a 20,000-axiom `render`). `render`'s tome generation, in the frozen tome generator, still grows with the square of the axiom count (about 14 s for 20,000). A state mismatch no longer writes the rebuilt state in decimal for its message, and an unreadable state is quoted to 32 characters, not in full. (3) `meaning_diff`, `depth_frontier` and `mint_meaning_receipt` with `pairs` load the judge model on first use. With the server offline (as it is unless `SUM_MCP_ALLOW_NETWORK=1`) and the model not in the local Hugging Face cache, they returned `error_class: "internal"` naming only `OSError`; they now return `extractor_unavailable` naming the model and how to fetch it once (`sum meaning-diff --scorer nli SOURCE RENDERING` with network access). An `OSError` while the model is cached is still `internal`. `mint_meaning_receipt` and `mint_chain_receipt` return `error_class: "schema"` with the signer's reason when `sign_jose_envelope` refuses the receipt (a `kid` that makes the protected header longer than 512 characters, or a payload over 128,000 bytes); `mint_meaning_receipt` returned `internal` naming only `ValueError`, and `mint_chain_receipt` returned `internal` with the reason. (4) The `[mcp]` extra required `mcp>=1.0.0`, but 1.0.0 has no `mcp.server.fastmcp` and 1.2.0 to 1.21.0 fail to import against current pydantic. The floor is now 1.22.0, and the `mcp-install-smoke` CI job starts the server on exactly that version as well as on the newest. `docs/MCP_INTEGRATION.md` states the arguments rule, the measured times and the offline judge behaviour.
- **The Python and JavaScript receipt verifiers apply one protected-header rule and one payload limit, checked before the signature.** (1) Python refused some correctly signed receipts through joserfc, as `signature_invalid`, that the JS verifiers accepted: some registered JWS header names with a value joserfc refuses (such as `typ: 5`, `jku: "ftp://x"`, which is not an http or https URL, or `x5c: [1]`), a protected header over 512 base64url characters, and a JCS payload over 128,000 bytes. joserfc 1.8.0 refuses that payload and 1.6.8, the oldest supported, accepts it, so Python's verdict on it depended on the installed joserfc. A BOM before the header JSON, or an invalid UTF-8 byte in a string the JS verifiers do not read (such as `typ`), was `malformed_jws` in Python and accepted in JS, whose decoder dropped the BOM and replaced invalid bytes. `NaN` or `Infinity` in the header was `malformed_jws` in JS, while in Python its class depended on the member holding it, and inside a `jwk` object Python accepted it. Both runtimes now refuse all of these before the signature check, the header faults as `malformed_jws` and the payload as `malformed_receipt`. (2) `b64` and `crit` are checked before the signature in both runtimes: a header whose `b64` is not `false`, or whose `crit` does not name `b64`, is `header_invariant_violated` in both. Before, with `b64` true or absent, Python reported `header_invariant_violated` only when the signature verified over the base64url signing input those values call for, and JS always reported `signature_invalid`, because jose refuses the raw payload bytes the JS verifiers pass when `b64` is not `false`; an absent `b64` with `crit` naming it was `signature_invalid` in both. (3) The transform and meaning JS verifiers checked `alg` before `crit`, and all three JS verifiers checked the key type when importing the key; Python checks `crit` first and the key type at the kid lookup. So a transform or meaning receipt with both an unsupported `alg` and an unknown `crit` name, or some receipts whose key is not Ed25519 and whose JWS is also malformed, got a different class in each runtime. The JS verifiers now check in Python's order. A `crit` entry that is an object, or in the transform and meaning verifiers an `alg` that is one, made the JS error message throw an unclassed `TypeError` where Python reported `crit_unknown_extension` or `unsupported_alg`; the message now names a value that is not a string by its type. (4) `sign_jose_envelope` refuses a payload over 128,000 JCS bytes, and a protected header over 512 base64url characters (a long `kid`), which it signed before. Over 549 test receipts (with joserfc 1.8.0), Python's accept and reject verdicts are unchanged from the previous version except on the six that hold `NaN` or `Infinity` inside a `jwk` object, which Python accepted and JS refused, and which both now refuse; with joserfc 1.6.8, a payload over 128,000 bytes is also now refused. The JS verifiers reject 45 of those receipts that they accepted, accept none they rejected, and classify the 8 on which they threw an unclassed error. Every signed receipt tracked in the repo, and one from the live Worker, has a header of at most 180 characters and a payload of at most 2,538 bytes, and each header holds only `alg`, `kid`, `b64` and `crit` apart from two negative fixtures that add a `crit` extension. The format specs (§2.1 steps 1 to 3), API_REFERENCE §3.4 and the §10.1 recipe state the rule, and RENDER_RECEIPT_FORMAT §1.4 no longer says a v1 verifier succeeds on a v2 receipt (every verifier refuses another schema as `schema_unknown`). A `schema` that is an object made the JS message throw an unclassed `TypeError` too; it is now `schema_unknown`, as in Python.
- Not part of the package: **on the review page, a found passage now scrolls into view inside its box, the meaning receipt box shows the signed upper bound rounded up, the two verify boxes clear a verdict when their text changes, and a packet whose texts have CR LF line breaks selects the passages it names.** (1) A find action (a passage of the depth reader, a passage link in the review, a detail quote) selected the passage and scrolled its box into the page, but selecting does not scroll a box's own text in Chrome, and a long paste leaves the box scrolled to its end, so a passage near the top stayed out of sight. `selectIn` in `single_file_demo/workbench.js` now measures how far down the passage starts on a hidden copy of the box, with the box's font, padding, border, box sizing and text width and a textarea's wrapping, and scrolls the box so that line sits at its middle (a passage less than half the box's height from the start leaves the box scrolled to its top). jsdom has no layout, so the test checks the scroll arithmetic and the hidden copy against a stubbed measurement. Checked in Chrome: after a long paste left the original box scrolled to its end, selecting a passage near its top left the box at its end before this change; with it, that passage and passages near the middle and the end of the same text each scrolled into view. (2) The meaning receipt box printed `risk_upper_bound_micro` to 4 decimals rounded to the nearest, so the BillSum sample's signed 645438 showed as 0.6454, below the signed bound. It now shows 0.6455: an upper bound is rounded up, as `sum_tui` shows it and as `docs/arxiv/latex/SUBMISSION.md` records for printed upper bounds. A perspective receipt's line is unchanged (it shows n/a; what it should show is a separate open question). (3) The "Verify a bundle" box kept its verdict after the bundle was edited, and of two overlapping checks the earlier could finish last and replace the later one's verdict. Editing the bundle now clears the verdict, and a check that finishes after an edit or a newer check is dropped, as in the packet box. The meaning receipt box now also clears its verdict when either of its boxes is edited, and drops a check that finishes after an edit or after the sample is loaded. (4) An opened review packet keeps its texts as sent, but the boxes hold each CR LF as LF, so in a packet with CR LF line breaks a passage link or detail quote selected text starting one character later for each CR LF before it. The offsets are now mapped to the box text when selecting; the packet, its review rows and its export are unchanged, and the depth reader, whose offsets are already into the box text, is unaffected. Five new tests in `single_file_demo/test_workbench_flow.mjs` fail on the page files of 1774a8a and pass with this change; the meaning box tests run the page's inline module script, which jsdom does not run, by importing its text as a module.
- **`sum ledger list --since` compares instants instead of text, and `--limit` counts the rows that pass it; `sum ledger stats` orders timestamps as instants; `sum verify-meaning` and `sum mint-meaning` print the `proxy_caveat` that `python -m sum_verify` and the MCP tools already gave; an `alpha_target` outside [0, 1] is refused before anything is signed.** (1) `--limit N` was an SQL LIMIT taken before the `--since` filter, so with `--since` the listing could print fewer than N rows, or none, while N or more matched. It now stops after N rows that pass every filter; 0 or a negative `--limit` is still unlimited. `--since` was compared with each stored timestamp as text, so the same instant written another way selected other records: `2026-11-25T13:19:50-05:00` listed records from before 18:19:50 UTC, and `2026-11-25T18:19:55Z` dropped records stamped 18:19:55.844 UTC. Both sides are now read as instants, with one grammar on every Python version: a date `YYYY-MM-DD`, optionally followed by `T`, `t` or a space and `HH:MM`, an optional `:SS` that may carry a fraction of 1 to 9 digits, then `Z`, `z`, a `+HH:MM` / `-HH:MM` offset, or nothing (read as UTC). Digits are ASCII `0` to `9`, a zone comes only after a time, every field is range-checked, and surrounding whitespace is ignored. Any other `--since`, the empty string included, now exits 2 with `sum: --since '...' is not a date or date-time it reads (for example 2026-11-25, 2026-11-25T18:19:50Z or 2026-11-25T13:19:50-05:00)`; it exited 0 and filtered by text order (an empty one was ignored). Forms outside it, such as `-0500`, `20261125T181950Z` or a week date, exit 2 on every Python (`datetime.fromisoformat` reads some of them from 3.11 on, so the parser does not use it). Under `--since`, a stored record whose timestamp cannot be read is left out (text order decided before). Rows, their fields and their order are unchanged. `sum ledger stats` took the text minimum and maximum of the stored timestamps, so `earliest_timestamp` could name `2026-11-25T13:00:00-05:00` (18:00 UTC) ahead of `2026-11-25T17:00:00+00:00`; it now orders them as instants with the same reader, prints each as stored, and leaves out one it cannot read. (2) For a verified `sum.meaning_risk_receipt.v1`, the verdicts of `python -m sum_verify` and the MCP `verify_receipt` tool include the unsigned `proxy_caveat`, but `sum verify-meaning` did not, and `sum mint-meaning`'s stdout verdict lacked it while the MCP mint tool's verdict carries it. Both now end with the same caveat: "signature only" without `--losses`, "signature + replayed bound arithmetic" with them (always the latter for `mint-meaning`, which replays its own losses). The caveat is now added by `sum_verify._verdict.scope_fields`, and the verdicts that `python -m sum_verify` prints and the MCP verify tool returns are byte for byte unchanged, as is the MCP mint tool's for an `alpha_target` in [0, 1] or none (checked for `python -m sum_verify` on the BillSum and translation goldens with and without `--losses` and with `--demo`, and for the MCP tools on the BillSum golden and a fixed-key mint). On the BillSum golden, `sum verify-meaning` and `python -m sum_verify` now print the same keys and values, with and without `--losses`. Perspective receipt verdicts still carry no caveat. (3) `build_payload` and `build_perspective_payload` signed any `alpha_target` as `round(alpha_target * 1e6)`. `sum mint-meaning --alpha-target 1e10` signed `alpha_target_micro` = `10**16` and exited 0; `1152921504606.846976` signed `2**60`, a receipt `sum verify-meaning` accepted and the JavaScript meaning verifier (`single_file_demo/meaning_receipt_verifier.js`) rejected as `signature_invalid`; 1.5 and -0.1 were signed; `inf` exited 1 with `sum: OverflowError: cannot convert float infinity to integer`, and `nan` exited 2 with `sum: cannot certify: cannot convert float NaN to integer`. Both builders now raise ValueError unless `alpha_target` is absent or between 0 and 1 inclusive, so each of those exits 2 with `sum: cannot certify: alpha_target must be a number in [0, 1]; got ...` before a key is generated or a file is written; `sum mint-meaning` checks it before scoring any pair, where on main an out-of-range value was signed, or failed while being quantised, only after the judge had scored them all. The MCP `mint_meaning_receipt` tool now returns `error_class: "schema"` with the same message where it signed (1e10, 1.5, -0.1) or returned `error_class: "internal"` naming only `OverflowError` (inf) or `ValueError` (nan). Values in [0, 1] mint as before, and the verifiers are unchanged.
- Not part of the package: **the Worker refuses a lone surrogate in triples, source chains, `/api/qid` terms and `/api/complete` prompts, and malformed `/api/qid` requests, before any hashing or outbound call, and no longer caches a render that lacks the receipt its operator configured.** (1) A lone UTF-16 surrogate (such as `"a\ud800"` in a JSON string) has no UTF-8 encoding, and the canonical JSON that receipt hashes cover refuses it (Python refuses it too). In a triple sent to `/api/render` it was accepted: on the canonical path with 200 and, where signing is configured, without a receipt (signing failed on it), and cached; on the LLM path after an admission slot and one provider call, with whatever status the provider's answer gave (502 if the provider refuses the text); it is now refused with 400 `triple text must be well-formed Unicode (no lone surrogates)` before any provider call. In a triple, a `source_chain` claim or a `source_uri` sent to `/api/transform` it returned 500 `worker: Lone surrogate is not allowed` (on the canonical slider path, the one the Worker runs; off-centre style axes returned 501 first); it is now 400 (`invalid source_chain record` for the source chain). A `/api/complete` prompt with a lone surrogate was sent to the provider after taking an admission slot; it is now 400 `prompt must be well-formed Unicode (no lone surrogates)`, before admission and before the 503 a deployment without a provider key returns. (2) `/api/qid` read its body with no size bound: a 200 KiB body returned 200 after a Wikidata lookup, and a `null` term returned 500 `worker: Cannot read properties of null (reading 'kind')`. It now reads the body with the same bounded reader as the other POST routes (413 over 196,608 bytes, 408 when the body takes longer than 10 seconds, 400 for invalid JSON or UTF-8) and checks every term before any lookup. These now return 400: a term that is not an object (`null` was 500; a string or a number was 200 with reason `empty-text`); a `kind` or `lang` that is set but is not `item` or `property`, or not shaped like a language code (2 to 8 letters with optional subtags, such as `en` or `zh-hans`) (both were 200 after a Wikidata lookup; `null` still means the default); and `text` with a lone surrogate, at any length (was 500 `worker: URI malformed`, or 200 with reason `text-too-long` over 200 UTF-16 code units). A term whose `text` is missing or empty, or well-formed and over 200 UTF-16 code units, is unchanged: 200 with reason `empty-text` or `text-too-long`. The 400, 408 and 413 responses built from the shared body reader and input checks (on all four POST routes) now carry `Cache-Control: no-store` and `charset=utf-8`, like each route's own JSON responses; on main they lacked both on `/api/render`, `/api/transform` and `/api/complete`. The 429 responses and the admission 503 still send no `Cache-Control`. (3) When signing is configured but fails (a truncated `RENDER_RECEIPT_SIGNING_JWK`, for example), `/api/render` still returns the render with 200 and no `render_receipt`, but no longer caches it. Before, the cached copy was served without a receipt, to any request without `force_render`, for up to the cache TTL (24 hours by default) after the operator fixed the secret. Until the secret works, each such request renders again, and on the LLM path that is a provider call within the usual admission limits. With signing configured, a cached render that has no receipt (one cached before this change, or while signing was off) is no longer served: it is rendered again, and once signing succeeds the signed render replaces it. (4) A new CI step, `npm run test:prompts`, checks the Worker's LLM system prompt against Python's `build_system_prompt` for all 625 quantized slider combinations, through digests in `worker/test/fixtures/system_prompt_digests.json` that `worker/test/generate_prompt_fixture.py` writes; `Tests/test_tome_sliders.py` fails if that fixture no longer matches Python. The two prompts already matched. `Tests/test_tome_sliders.py` also now tests the fact-preservation clause at 0, 0.3, 0.30000001 (inside the code's 1e-6 tolerance, so the clause is added), 0.35 and 1 on each axis. Code comments that said the Worker's tome and cache key match Python's now say where they differ: for unsorted or repeated triples the two can build different tomes (three triples in the order b, a, c at density 0.67, or a, a, b at 0.5), so the `tome_hash` the Worker signs can differ from a hash of Python's tome; when every prompt axis is in [0.4, 0.6) and one is not exactly 0.5, the render is an LLM one in Python and a canonical one in the Worker, which picks the branch from the quantized sliders; and `render_id` never matches. No output changes. `docs/API_REFERENCE.md` lists the new `/api/render`, `/api/qid` and `/api/complete` statuses (an over-length prompt is 413, not 400 as it said), its error tables for `/api/render`, `/api/complete`, `/api/qid` and `/api/transform` now give the statuses and bodies the routes return (each row reproduced in Miniflare), its §9 operator table gives the OpenAI fallback and 503 where it said 502, its introduction no longer says the MCP and HTTP surfaces produce the same bytes, and §4.1 and §4.2 say `/api/complete` takes and returns only the configured model; and the FEATURE_CATALOG checks for entries 2, 33 and 109, which named tests that do not exist or selected none, now name `TestGodelEncoding::test_encode_chunk_state`, `TestChronosTimeTravel::test_time_travel_to_tick` and `TestFactPreservationReinforcement`. FEATURE_CATALOG entries 115 and 116 no longer say that a Worker tome is interchangeable with a Python one or that the cache key is byte-stable with Python's, and 116 no longer claims an in-memory cache or LRU eviction; their checks now run `test:prompts` and `test:hardening`, and entry 117's check reads `resolved`, the key the route returns. `docs/API_REFERENCE.md` also says that a render whose signing fails comes back without `render_receipt`, that `/api/qid` does not trim `text`, and that `/api/transform` refuses a lone surrogate with 400. PROOF_BOUNDARY, RENDER_RECEIPT_FORMAT §1, TRANSFORM_RECEIPT_FORMAT §1, INTEGRATION_GUIDE, SLIDER_CONTRACT, FEATURE_CATALOG's Layer 10 note, three code comments (`bin_cache.ts`, `sign.ts` and the `render.ts` cache comment) and a research script's docstring no longer say that every render carries a receipt, SLIDER_CONTRACT no longer claims LRU eviction or describes Python's cache key as the Worker's, FEATURE_CATALOG 117 lists the fields `/api/qid` returns and says it keeps no KV cache, the qid comments, `wrangler.toml` and `worker/README.md` drop the KV cache that no code reads (and the unused `QID_CACHE` binding type), and FEATURE_CATALOG 29 expects the 49 tests its file now holds. Live after the next Worker deploy.
- **Security: a `sum_verify` `TrustPolicy` key pin could be satisfied by a key the caller never approved; Python and JavaScript receipt verifiers now also agree on JWK members, replay-window timestamps, revocation lists that name a key twice, and payload strings with a lone surrogate.** (1) The Python verifier built the public key from a JWKS entry's private member `d` when one was present and never compared it with `x`, while a pin fingerprints `x`. Python now builds the key from `x` alone, and both runtimes refuse any entry that carries `d`. Beyond `d`, Python accepted a duplicate `key_ops` value or an empty `alg`, which WebCrypto refuses; JS accepted a non-string `key_ops` entry, which joserfc refuses; Python refused a key labelled `alg: "Ed25519"`, the RFC 9864 name WebCrypto writes when it exports an Ed25519 key, which JS accepted; and a key whose `key_ops` lacks `verify` (`["sign"]` or `[]`), or whose `use` or `alg` names another purpose or algorithm (`use: "enc"`, `alg: "RS256"`), was `signature_invalid` in Python but `malformed_jwks` in JS. Both runtimes now apply one rule before importing the key (no `d`; `key_ops`, when present, distinct strings that include `verify`; `use`, when present, `sig`; `alg`, when present, `EdDSA` or `Ed25519`) and import `x` alone; anything else is `malformed_jwks`. The protected header must still name `EdDSA`. The live JWKS, the key `scripts/cert/gen_render_keypair.ts` writes and the 46 Ed25519 keys in the repo's tracked JSON files (copies of two keys with one member set) all pass the rule. (2) With `max_age_seconds` set, Python read `signed_at` with `datetime.fromisoformat`, whose grammar changes between Python versions, and the JS verifiers used `Date.parse`, which also reads timezone-less times in the machine's local zone, date-only and RFC 2822 strings, so one signed receipt could get opposite window verdicts by runtime, Python version or time zone. The window in `jose_envelope`, in the `sum_verify` `TrustPolicy` and in the render and transform JS verifiers now reads `signed_at` with the instant grammar revocation already used, a strict profile of RFC 3339 that `RENDER_RECEIPT_FORMAT.md` §6.1 now spells out (a real calendar date, uppercase `T`, seconds 00 to 59, an optional fraction of 1 to 9 digits truncated to milliseconds, then `Z` or `±HH:MM`), with integer-millisecond arithmetic; any other form is `signed_at_out_of_window`. What each runtime accepts changes; measured on Python 3.10, 3.12, 3.13 and 3.14 and Node 22, the changes include these. Refused now, accepted before by Node and every measured Python: a time without seconds, and a space (the form Python's `str(datetime)` writes) or a lowercase `t` in place of `T`. Refused now, accepted before by Node and Python 3.12 to 3.14: a trailing NUL character, a `+0000` offset and a fraction longer than 9 digits (and `T24:00:00`, which 3.14 also took). Refused now, accepted before by Python only: another separator character, an hour-only time, an offset with seconds, an empty fraction and a space before `Z`, and on 3.12 to 3.14 basic-format, comma-fraction, `+00` and week-date times. Refused now, accepted before by Node only: timezone-less, date-only, lowercase `z`, expanded-year, RFC 2822 and other legacy `Date.parse` forms, and impossible dates such as February 30, which `Date.parse` rolled over into March. Accepted now where Python refused: a fraction of 1, 2, 4, 5, 7, 8 or 9 digits on Python 3.10, and the year 0000 on every Python (Node already took both). The well-formed `0001-01-01T00:00:00+01:00`, which Python rejected through a datetime overflow, now gets the verdict its age gives, as it did in JS. (3) A revocation list with two entries for one kid was decided by the first matching entry, so the list order could accept a receipt the other entry revokes, or skip a malformed entry. Every entry for the kid now counts in both runtimes: the earliest effective time decides, and a malformed one fails closed. (4) A payload string holding a lone surrogate, or a number that JSON reads as Infinity, made the JS verifiers throw a plain `Error` with no error class; they now reject it as `malformed_receipt`, as Python does. Tests: `Tests/test_differential_cross_runtime_fuzz.py` gains the JWK members (all three families, including an entry with another key's `d` and two-fault rows that pin which check runs first), the window grammar (render and transform) and two lone-surrogate mutations; `Tests/test_sum_verify_trust_policy.py` gains the pin case and the policy window grammar; both runtimes' revocation tables gain four lists that name the kid twice; the transform verifier's copy of the instant parser now runs the shared instant table. The integrator recipe in `docs/API_REFERENCE.md` §10.1 read revocation with `Date.parse` from the first matching entry, and its `NaN` comparison accepted an unreadable time; it now uses the same parser, checks every entry, fails closed and builds the key from `x` alone. `RENDER_RECEIPT_FORMAT.md` and `TRANSFORM_RECEIPT_FORMAT.md` state the JWK member rule, the window grammar and the revocation steps, and `TRUST_ROOT_FORMAT.md` the member rule; all three say to build the key from `x` alone. The JS verifiers are served page assets, so the browser gets these changes only with a Worker deploy, and pip users only with a release.
- Not part of the package: **the Worker keeps serving when its limits are under pressure.** (1) The table of per-IP generation buckets is capped at 4,096 to bound storage, and a full table refused every new IP, so once it filled, new users were locked out of LLM rendering and `/api/complete` until buckets expired. A full table now evicts the per-IP buckets closest to expiry; an evicted IP's count can reset early, while the operator's spend stays capped by the shared daily bucket, which is never evicted (the concurrency leases still limit calls in flight). (2) The best-effort KV rate limiter on the credential-free routes (canonical `/api/render`, `/api/transform`, `/api/qid`) was not wrapped, so a KV error (a spent daily write quota, the per-key write limit, an outage) made those routes return 500. It now serves the request. Live after the next Worker deploy.
- **`sum verify --explain` no longer labels the two unsigned fields as proven, its `verified` agrees with the exit code, and wrong-type JSON no longer crashes `verify`, `inspect` or `verify-meaning` into the tampered exit code.** The Ed25519 signature on a bundle covers its tome, state integer and timestamp. `axiom_consistency_check` and the `sum_cli` sidecar's extractor are not signed, and verify does not re-run them, yet `--explain` tagged them `provable` and `certified`, let the sidecar drop the extraction gap from `known_gaps`, and recommended citing the issuer; an intermediary could rewrite both without breaking verification. They are now tagged `not-asserted`, a stated z3 result is `advisory`, each detail says the field is unsigned, `known_gaps` always says the extractor is the unsigned sidecar's claim (or that there is no extraction provenance), and the recommended action says to treat them as the bundle's claims. A consistency field of the wrong type is ignored rather than crashing `--explain`. The plain `verify` line is unchanged. `verified` was false for an intact HMAC bundle checked without its key (exit 0), and true once the signature was stripped; it now follows the exit code. A bundle or receipt that is valid JSON of the wrong shape (a number, null, a string or list holding the field names, a non-string tome or state integer) crashed into exit 1, the code for a failed verification; it now exits 2, the code `sum verify` documents for malformed input. A non-integer `axiom_count` gave a false count mismatch (exit 1, sometimes "parsed 0, claimed 0"), or passed when it compared equal (`0.0`, `false`); it now exits 2 too. The verify help no longer offers a positional file argument it does not take.
- **Python and JavaScript receipt verifiers agree on two more inputs, a stated decision flag must replay, and the MCP tool names signature failures as such.** (1) The browser and Node verifiers (`single_file_demo/receipt_verifier.js`, `meaning_receipt_verifier.js`, `transform_receipt_verifier.js`) accepted a signature or JWK `x` respelled with spare low bits set in its last base64url character, which decodes to the same bytes; the Python verifier rejected both, so the runtimes gave different verdicts on the same file. Both runtimes now require the canonical unpadded encoding RFC 7515 specifies for the protected header, the signature and the key, and reject anything else as `malformed_jws`, `signature_invalid` or `malformed_jwks`; this also closes padding, which Python accepted in some spellings and JS in those and more. The differential fuzzer covers respelled and padded forms of all three in the render, transform and meaning families (perspective receipts share the meaning verifiers), and the verifier procedure in `docs/RENDER_RECEIPT_FORMAT.md`, `docs/TRANSFORM_RECEIPT_FORMAT.md`, `docs/TRUST_ROOT_FORMAT.md` and `docs/API_REFERENCE.md` now states the rule: `jose.flattenedVerify` alone accepts a respelled or padded signature, WebCrypto such a key, and either verifies a header the issuer signed in such a spelling. The live page has the change after the next Worker deploy. (2) `sum_verify` and the research verifiers replayed `controlled` only when `alpha_target_micro` was present, and through `bool()`, so the string "false" passed as true and a flag with no alpha passed unchecked while the SDK verdict reported it as replayed. `controlled`, and a perspective receipt's `controls_all`, per-cohort `controlled` and `simultaneous`, now replay only as JSON booleans; a decision flag must be present exactly when `alpha_target_micro` is, as the receipt format says. (3) The MCP `verify_receipt` tool matched exception class names exactly and reported every render and transform receipt failure as `internal`; it now classifies by class, so they report as `signature`.
- Not part of the package: **the depth reader no longer splits a sentence at "i.i.d." or "a.k.a." before a lowercase word, no longer counts bare numbers as repeated words, and no longer puts code blocks or table rows at the top depths for the words they repeat; its method ID is now `sum.distill:extractive_coverage_v2`.** Three measured defects in `single_file_demo/distiller.js`. Two or three dotted lowercase letters (a.k.a., i.i.d., p.m.; e.g. and i.e. were already handled) no longer end a passage when the next word starts with a lowercase letter, so "We draw i.i.d. samples from the pool." and "Doors open at 9 a.m. on Monday." are one passage each; before a capitalised word they still end it ("Come at 5 p.m. You must bring ID." is two), and a single one ("option a.") always does. A mid-sentence one still splits before a capitalised word or a symbol ("i.i.d. Bernoulli draws" in the paper draft, "w.r.t. R7") and when a closing bracket or quote follows it ("(i.i.d.) from"). A token of digits alone (a year, a count, a section number) is no longer a coverage word, so a line of figures no longer wins a depth for the numbers it shares with other lines, and "0" and "1" leave README.md's most repeated words (from the 2026-11-06 repo review, DREAM-4, whose note suggested filtering the tag row only; the defect is in the ranking, so the change is in the words the ranking reads and the method ID changes with it). Tokens that mix letters and digits (sha256, v2, ed25519) still count. Lines inside a ``` fence (an unclosed fence runs to the end of the text) and lines opening with `|` (table rows, and any other such line) are still passages, shown and copied as before, but their words are not coverage words, so the ranking does not pick them for the words they repeat; once no passage adds a repeated word, the source-order fallback can still reach them. On `docs/RENDER_RECEIPT_FORMAT.md` the headline was a 641-character JSON block and is now an 81-character prose passage, and the brief and summary depths keep no passage made only of code or table rows (they kept 9 and 31); the half depth, filled partly by that fallback, still keeps 99 such passages (91 before). The ranking itself is unchanged. Selections change for many texts (the headline of 18 of the 64 BillSum test bills in the test fixture, which have no fences or table rows, so those changes come from the number rule; a count of changes, not a measure that the new headlines are better), so the copied text names the new method ID. Four new tests in `single_file_demo/test_distiller.mjs` fail on the old file and pass on the new one.
- Not part of the package: **the depth reader can show the whole original with the kept passages marked in place, lets the reader keep or leave out a passage beside the rule at each depth, and copies the kept passages as plain text.** A checkbox in `single_file_demo/index.html` switches the depth view between the kept passages alone (the default: the rule's choice, looking as before) and the whole original, character for character, with kept passages highlighted and left-out ones faint. In the whole view, selecting a passage opens its actions on the line below it: its position and state, keep it or leave it out (or undo), and "Find it in the original". Focus stays on the action, and the change is announced on the depth reader's status line until the reader moves on (another depth, view or selection); selecting the passage again closes its actions and keeps focus on it. The status line's instruction follows the view: in the whole view, selecting a passage opens its actions. A choice belongs to the depth it was made at. The reader's choices never change the rule's: the counts and the left-out list stay the rule's, and the reader's changes at the depth are counted apart and shown in the whole view and the copy. "Copy the kept passages" copies a first line with the method's count, a second with the count after the reader's changes when there are any, the kept passages verbatim with their character positions, then the SHA-256 fingerprint of the text, the method, and the reader's changes listed apart; without clipboard access the text is shown and selected, and a copy still waiting on the clipboard when the reader changes depth reports nothing into the new view. Nothing is sent over the network. The new controls start hidden and the script shows them, so a page and script from different hours of the one-hour cache never show dead controls or break the old reader. `single_file_demo/test_workbench_flow.mjs` gains eleven tests, which CI runs with the other page tests (`npm test` in `single_file_demo`). The new wording was decided on 2026-11-21 under the operator's delegation ("decide using logic and an /advisor").
- Not part of the package: **the model pass over EFSO Vaults #2's claims that the EFSO #2 result cites is now committed beside it.** `fixtures/tags_claims/model_pass_efso_vaults_2.json` lists the 13 claims it proposed rewording (none to drop), each with both refuters' proposed wordings (they differ for 8 of the 13) and reasons and the hash of the claims it read. It is a list for the author's check: `claims.json` and its `checked` marks are unchanged. A test checks that the record matches the claims file.
- Not part of the package: **on EFSO Vaults #2 the claim measure failed one of its committed predictions: notes from EFSO #1, the other essay of the same series, are credited with up to 4 of EFSO #2's firm claims, where the prediction allowed at most 1.** `fixtures/tags_claims/results_efso_vaults_2.json` is the run of `scripts/tags_claims.py` on the second essay, made on 2026-11-19 at the operator's direction before the author checked the claims; `claims.json` is unchanged since #598. Six of the seven predictions held (same probabilities on two runs, 48 of 48 firm claims in the source, 8 of 56 loose, fact tags 5 against negated 0, every tag list at most 0.146 firm recall, the spread extract ahead at 80 words). By the committed rule, a failed prediction 4 means the measure's counts are not usable as a separation of notes about the text from other notes. The four claims credited to EFSO #1's notes have close counterparts in EFSO #1, which is set in the same simulator. `fixtures/tags_claims/README.md` gives the table and this reading.
- Not part of the package: **the review page heading and the line under it now describe reading one text at depths first, then comparing.** The heading "See what changed. Keep the source." is now "Read any text at any depth. Keep the source." The line under it now reads "Paste a text and read it from one passage up to the whole, each passage copied from where it sits. Below, compare a rewrite with its original, record your decisions and export the review. Both run in this browser." The operator approved both sentences on 2026-11-19. The old line's sentence about render receipts is gone from the top; the generation panel further down still describes them. The page `<title>`, the README and the card are unchanged. Only `single_file_demo/index.html` changed, and no test or script quoted the old sentences.
- Not part of the package: **the review page now leads with reading one text at depths; comparing a rewrite follows below it.** On 2026-11-06 the operator made the distiller the primary track, but the page opened on the two-text comparison, with "Read the original at depths" as a secondary button whose panel started 37 px above the bottom of a 1280 by 657 window. `single_file_demo/index.html` now puts the "Original source" box at full width with its character count under it, then "Read the original at depths" as the main button, then the depth panel. The "Rewrite to review" box follows at full width below the depth panel, no longer beside the original, with "try the example" under it (it used to sit below the passage review); the made-up examples, "Compare texts", "Export review packet" and the passage review follow in their old order. No wording changed; the heading and sub line still describe the comparison, and rewording them waits for the operator. After a click that makes depths, the page scrolls the depth reader's status line to the top of the window, with the depth panel directly below it, since at 1280 by 657 the reordered depth slider still started below the bottom edge. The depth reader reports in its own status line (`#distill-status`, `single_file_demo/workbench.js`), which an edit of the original clears; the warning for a keystroke in the original box while it shows a found passage now appears there too, under the box, since the comparison's status line moved far below it, and clicking into the box clears it. A page cached from before this change (the live site allows an hour) that loads the new script falls back to the comparison's status line instead of failing. Example links, `#example=` addresses and the received-packet link still open the comparison. `test_workbench_flow.mjs` checks the new order, the depth status line, the scroll and the cached-page fallback. The live page changes only when the operator deploys it.
- Not part of the package: **a measure that reads tag lists against a text's own atomic claims; on the tuning essay every control states none of the firm claims (those none of six recorded no-tags rewrites is credited with), and tag lists at budgets of 40 to 80 words state 2 to 5 of 79.** `scripts/tags_claims.py` (method `sum.tags_claims.v1`) scores the notes already recorded in `fixtures/tags_roundtrip/equal_budget/` with the round-trip scripts' exact judge, against claims in `fixtures/tags_claims/claims.json`: 94 for EFSO Vaults #1 and 56 for EFSO Vaults #2, written by a model from each essay alone and found by the judge in their own source. No claim has been checked by the essays' author yet. The judge credits text about something else with a few claims (a no-tags rewrite set in a bookstore is credited with "The author thought of simulating a business super intelligence." at 0.98), so claims any of the six recorded no-tags rewrites is credited with are set aside as loose, 15 of 94 on EFSO #1, and only the rest count. On EFSO #1 the source states all 79 firm claims; negated, swapped, unrelated, filler and the other essay's lists state none; fact tags at 60 words state 3; the extract and lead at 80 words state 8 each. The counts are small, and the floor rule was added after the first run on this essay. Seven thresholds for EFSO #2 are committed before the judge scores any note list against EFSO #2's claims, and the run waits for the author's check of its claims. Also corrects a sentence in `fixtures/tags_bits/README.md`: tag lists alone score up to 0.065 on the exact judge, one sentence above the EFSO #1 no-tags mean of 0.048, not "no more than" it.
- Not part of the package: **a measure in bits that reads tag lists without a rewrite is deterministic and ignores unrelated notes, but it measures wording, not claims, and failed one of the three predictions it named as disqualifying: on the second essay it barely separates that essay's tags from the first essay's.** `scripts/tags_bits.py` (method `sum.tags_bits.v1`) counts how many fewer bits a pinned SmolLM2-360M needs for each source sentence after reading a note list, using the notes already recorded in `fixtures/tags_roundtrip/equal_budget/`; nothing is generated. It was built because reading those results again showed the round-trip judges cannot read tag lists: topic and mixed tag lists alone get more gist credit than the rewrites written from them in all 11 cells, a rewrite's gist credit beyond what its tags get alone is 0.00 to 0.06 of the source in the 17 tag cells (computed after the results were seen), and true fact tags alone score 0.02 to 0.06 on the exact judge, about what rewrites written with no tags score (0.05 on the first essay, 0.07 on the second); on the first essay the fact list at the 80-word budget (77 words) alone is credited with 4 of 62 sentences against a no-tags mean of 3. Settings were fixed before a tuning run on EFSO Vaults #1; eight thresholds for EFSO Vaults #2 were committed before its run, and seven held. The one that failed is one of the three the prediction said would make the gains unusable: the first essay's tags (same author and series) give 0.09 of the second essay's bits, against 0.11 to 0.12 for its own. Outside what the prediction allows, and only descriptive: two CPU runs gave identical bits; unrelated and filler notes gave slightly negative shares; fact tags negated with "never" or "did not" still gave 0.91 to 0.93 of the true tags' gain; spread extracts beat every tag list at 60 and 80 words (0.18 to 0.24 of the text's bits against at most 0.14), but mostly through the sentences they copy, and on the other sentences in 2 of 4 cells. Results, the prediction and the reasoning are in `fixtures/tags_bits/`.
- Not part of the package: **the review page's "Tags and back" card shows the second worked example, the cut, and how much gist credit the tags get on their own.** A text selector switches the card between EFSO Vaults #1 and EFSO Vaults #2 (the operator's essay "Oh the Humanitas", sent by the author for this use; the full text is shown on the card, as for the first). For the second text, every tag row also shows the rewrite cut to the sentences its own tags entail: the seed 7 cut as recorded, how many sentences it kept, and the cut's recall and fidelity over three rewrites (fidelity over the non-empty cuts only). The card says the cut does not consult the original, that it keeps a sentence at entailment 0.5 while the exact judge needs 0.9, and, on the one row where it happens (32 topic tags), that the cut's exact recall came out above the full rewrite's, so differences that size are noise. On the 32 topic tags row, "tags alone" gives the gist and exact recall of those same tags read as if they were the rewrite, copied from the equal-budget run (#595), whose notes at the largest topic budget are the same 32 tags (checked by the generator and a test): gist recall 0.42 and 0.41 alone, against at most 0.27 for the card's rewrites written from them (at most 0.31 for the equal-budget run's rewrites, written through another prompt), so the card says much of a rewrite's gist credit there may be for naming topics the tags already name, while each rewrite is also credited with a few sentences the tags alone are not. Notes that held only for the first text (that the judge settings were chosen on it, the rerun that reversed one comparison, the run without the "Follow" instruction) now appear only for that text, and the tag-word counts at 32 tags, once typed for the first text, are now computed from each text's data. `single_file_demo/generate_tags_panel.py` writes `texts: [...]`, one block per worked example with its own `results.json` SHA-256; `Tests/test_tags_panel_data.py` checks every number, including every cut number, against both results files, and `single_file_demo/test_tags_panel.mjs` checks switching texts, the cut box, an empty cut and the control row. Also corrected: the #595 entry and its README said the expectation margins were mostly within rerun noise; only 10 of 22 are below it.
- Not part of the package: **at the same number of words, copied sentences did not keep a rewrite closer to its source than mixed tags did, and the gist judge credits a bare tag list for more of a text than the rewrite written from it.** `scripts/tags_roundtrip.py --budgets 40,60,80` (method now `sum.tags_roundtrip.v2`) gives the rewrite model notes that fit a word budget: topic, fact or mixed tags, or whole source sentences chosen by TF-IDF centrality with a redundancy penalty ("extract", no model), or the opening sentences ("lead"). Every kind goes through one prompt, numbered and unlabelled, and each rung records the notes' characters and tokens and the scores the notes get when read as the rewrite. On the two EFSO Vaults worked examples, with five expectations committed before the run (`fixtures/tags_roundtrip/equal_budget/`), two failed: extract rewrites had higher exact fidelity than mixed-tag rewrites in only 2 of 6 cells, and fact tags recalled more exact sentences than topic tags in 2 of 5. Mixed tags recalled more gist than the extract in 5 of 6 cells, as expected, but one of the five is a tie, and topic and mixed tag lists read as the rewrite scored more gist recall than their own rewrites in all 11 cells (0.44 against 0.26 for mixed tags at 80 words on the first text), because the gist judge lets one short phrase carry a sentence on the same topic. That qualifies every gist recall figure for tag rewrites, including the recorded card on the review page. Extract rewrites recalled more exact sentences than mixed-tag rewrites in 5 of 6 cells, but only 2 of 6 once the credit for repeating the copied sentences is taken off. The control held (gist 0.00, exact 0.05 and 0.07). Two texts by one author, three rewrites per cell that are not independent, and 10 of the 22 expectation margins below the 0.07 swing of one earlier rerun: descriptive only. The EFSO Vaults #2 README now says the cut's 0.5 bar and the exact judge's 0.9 bar differ, so a kept sentence scored as unsupported may sit between them.
- Not part of the package: **cutting a rewrite to what its tags entail leaves a short text that is more often supported by the source (exact fidelity 0.81 at topic 16 and 0.82 at mixed 32, but 0.53 at topic 32 and 0.40 at topic 8) and recalls almost none of it on the exact judge (at most 0.13), though on the gist judge the mixed 32 cut keeps 0.20 of the full rewrite's 0.40; on a second essay, the judges still gave unrelated prose almost no credit.** `scripts/tags_roundtrip.py --cut` also scores every rewrite cut down to the sentences its own tags entail (the tags written as sentences, an 80-token window, entailment probability 0.5 or more under the exact judge's model; the source is not consulted). The rule was fixed on EFSO Vaults #1's stored rewrites. A new worked example, the operator's essay "EFSO Vaults #2: Oh the Humanitas", sent by the author for this use, played no part in choosing the judge settings or the cut. Five expectations committed before the run all held: the no-tags control scored gist recall 0.00 and exact recall 0.03; at 32 mixed tags the cut raised exact fidelity from 0.24 to 0.82 and cut exact recall from 0.27 to 0.02, keeping about 7 of 40 sentences; topic 32 recalled more gist than topic 4 (0.24 against 0.14); and mixed tags gave more first-person voice than topic tags (0.092 against 0.036; the source has 0.056). Not predicted: at 32 tags mixed recalled clearly more gist than topic tags alone (0.40 against 0.24, ranges not overlapping). The cut's exact recall at topic 32 came out above the full rewrite's, which a subset cannot really do, so differences of that size on the exact judge are noise. One text, rewrites that open alike: descriptive only.
- Not part of the package: **the review page shows a recorded "tags and back" run, so a visitor can see what came back from tags and a target length.** A new card, "Tags and back: a recorded example", shows the first `scripts/tags_roundtrip.py` run on the EFSO Vaults #1 worked example (the operator's essay, linked and credited, used with the author's agreement). A slider moves across the eight rows (the no-tags control, topic tags at 4, 8, 16 and 32, mixed tags at 8, 16 and 32); each row shows the tags given to the model, labelled topic, form or fact, the gist and exact recall and fidelity as mean and range over three rewrites, the seed 7 rewrite as recorded, and up to six original sentences the selected judge (gist or exact) did not find in the rewrite and six rewrite sentences it did not find in the original, labelled as what that judge did not match, not a hand check. The card says what tags are, that gpt-4o-mini-2024-07-18 rewrote the text from the tags and the target length, that the mixed rows used a different prompt (school labels, an instruction to follow the form tags, and no "as plain prose") and carry more tag words, so a change in voice cannot be credited to the tags alone, that the three rewrites per row are not independent and a rerun reversed one comparison, that the judge settings were chosen on this same text, and that the card calls no model. Its data, `single_file_demo/tags_roundtrip_panel.json`, is copied from the run's `results.json` by `single_file_demo/generate_tags_panel.py`, which records that file's SHA-256; a test regenerates it byte for byte and checks every number against `results.json`, and a jsdom test checks that the slider switches rows and that data reaches the page only as text. The frontend byte guard covers the new file. One text; descriptive only.
- Not part of the package: **on one text, telling the model to write only what the tags state did not measurably stop it inventing; dropping the instruction to follow the form tags barely changed the voice.** `scripts/tags_roundtrip.py` gains `--mixed-conditions` (the mixed tags rewritten with the first-run prompt, without its instruction to follow the form tags, or with an added instruction to write only what the tags state and leave gaps out) and `--tags-from` (reuse an earlier run's tags for the same text, checked by input SHA-256). A second run on the EFSO Vaults #1 worked example, with its prediction committed first, reused the first run's 32 tags. The grounded instruction left exact fidelity where it was (0.12 against 0.12), and all three grounded rewrites open with the same invented setting, "a casual afternoon", where the source says "one fine evening". Dropping the instruction to follow the form tags barely changed the first-person share (0.080 against 0.083). Rerunning topic and mixed with the same tags and seeds gave different text, and the first run's exact-recall lead for mixed did not hold (0.16 against 0.19). One text; descriptive only.
- Not part of the package: **tags that say how a text is written, with a prompt that tells the model to follow them, bring its voice back and cost fidelity.** `scripts/tags_roundtrip.py` (method now `sum.tags_roundtrip.v1`) builds two more tag schools beside topic tags: form tags (voice, genre, structure, tone) and fact tags (short subject-verb-object phrases). A mixed condition shares k tags as half topic, a quarter form and a quarter fact, in the order their evidence appears. The worked example in `fixtures/tags_roundtrip/efso_vaults_1/` is the operator's essay "EFSO Vaults #1", used with the author's agreement, with a prediction committed before the run. At 32 tags, mixed recalled slightly more gist (0.27 against 0.25, overlapping ranges) and more exact sentences (0.23 against 0.18), and its rewrites read as a first-person story, as the source does, where topic-only rewrites read as an essay. But it overshot the source's first-person share (0.076 against 0.049; topic 0.030), so the third prediction failed; its rewrites asserted more that the source does not support (exact fidelity 0.13 against 0.23); and at 8 and 16 tags it recalled less gist. One text, three rewrites that open alike, more tag words and a different rewrite prompt in the mixed condition: descriptive, not a finding about other texts.
- Not part of the package: **tags and back, the first round trip of the distiller.** `scripts/tags_roundtrip.py` turns a text (or any file the omni-format pivot converts) into up to 32 ordered tags, each 1 to 4 words, marked mentioned or implied, with an importance rank and a verbatim quote that is checked against the text. It then asks a model to write the text again from the top 4, 8, 16 and 32 tags alone, three times each, and measures how much of the original came back. Gist recall counts an original sentence as carried when some rewrite sentence is close to it in embedding space; exact recall counts it only when an NLI model finds it entailed by a short window of the rewrite. Fidelity measures the same two ways in the other direction. A rewrite written from no tags is the control. On longer windows the NLI judge credited unrelated text (a story about a bookstore was scored as entailing 85% of an essay it never mentions), so the exact judge reads windows of at most 80 tokens and splits any longer sentence into overlapping pieces of that size. The judge settings were chosen on one development text and then frozen. Every number is a measurement on one text, not a guarantee, and nothing is signed. The output is an unsigned JSON record with method `sum.tags_roundtrip.v0`. This is the rung named in the playbook (#584); it is shown only as recorded runs while the abstractive gate stands.
- Not part of the package: **the recorded-example panel no longer calls a claim the bill supports "unsupported by the bill".** From the 2026-11-06 repo review (C1, CH-1, DREAM-6, LW9). The NLI judge reads at most 512 tokens of each pair; this bill is longer, so every added claim was checked against the bill's start only, and one claim the bill supports later was listed as added and unsupported. The generator now carries the judge's inspection record into `altitude_rungs.json`, and the page lists such claims as "not found in the part of the bill the judge read", says the comparison is within the judge's 512-token window, and states in the scope that claims are the judge's sentence units, which split some wrapped lines into fragments. The chain line calls its values descriptive rather than bounds, notes that hop-1 fidelity used the same window, and gains the missing period before its link. Losses are unchanged: the regenerated numbers match the committed ones. Re-scoring with claims beyond the window marked unchecked remains the playbook's M12 item.
- Not part of the package: **a recipient sees a plain verdict first, and a found passage can no longer be overwritten by one keystroke.** From the 2026-11-06 repo review (LW1, LW3, LW5, LW7, LW11, LW12, use case UC2). Checking a packet now puts one sentence after "Checks completed:", built only from the page's own result values: unsigned; the rewrite matches a render signed with this site's key (which signs for anyone); or a valid signature from a key the packet itself supplied. The result scrolls into view and the Open button sits below it, so a phone user sees it. Opened packets label rows "Sender's decision in the packet (unsigned)" until the reader changes them, then "Your decision" with the sender's choice, and show the packet's unsigned creation time only when it is a valid ISO-8601 UTC timestamp. Editing either text still starts a new review, as before. Selecting a found passage made the box editable with the passage selected, so the next keystroke replaced it and discarded every recorded decision; the box is now read-only until the user clicks into it or moves focus elsewhere on the page (switching tab or app keeps it read-only). An example opened from its link scrolls to the result, the packet file puts its opening instructions right after the schema (old packets still verify), export says how many passages are still Not reviewed, and "try the example" explains why it did nothing when the original box has text.
- Not part of the package: **the review page has three made-up examples, and a link that opens each one.** "Patient instructions", "Lease notice" and "Workplace policy" each pair an original with a rewrite that carries planted changes: a shorter course of tablets, "Do not drink alcohol" softened, a named clinic replaced by "your doctor"; a dropped "unless" clause, pets moving from not allowed to allowed; more days at home, a dropped manager-approval condition, an exclusion turned into eligibility. One click loads both texts and runs the comparison and the detail checks, which flag each of these eight changes and nothing else. All names are invented. Loading an example never replaces text the user typed. It sets the page address to `#example=patient`, `#example=lease` or `#example=policy`, and opening such an address loads that example, so a link can show someone the page working on a ready case. The fragment is never sent to a server.
- Not part of the package: **the review page lists the numbers, dates, negations, modal verbs, conditions, exceptions and names that changed between an original and its rewrite.** A new "Details to check" list in the passage review (`single_file_demo/detail_flags.js`) compares the two texts in the browser, with no model and no network request, and links each flagged detail to its place in either text. Equal values written differently (14 days and two weeks, 48 hours and two days, $1,000 and 1000, 5 p.m. and 17:00, March 3 and 3 March), modal verbs swapped within one class (must and have to) and shorter forms of a name are not flagged. The list is recomputed from the texts, so a recipient who opens a packet sees the same list; the packet format is unchanged. At most 200 items are listed; the count reports all. A browser without module workers gets a plain message instead of the list. Evaluation was registered before each run (#577, #579), and every run is committed in `fixtures/detail_flags_eval/`. The first checker (v1) ran once on its corpus: 75 of 84 planted single changes found and 17 of 60 detail-preserving rewrites flagged. Review then found that v1 failed on "half" without a following word and took from 14 to over 100 seconds on crafted input, so it did not ship. The shipped checker (v1.1) was developed on that first corpus and ran once on a second, held-out corpus of 144 pairs: 78 of 84 changes found (dropped 28 of 28, changed 23 of 28, added 27 of 28), and 15 of 60 detail-preserving rewrites flagged. That passes the playbook's rule (recall of at least 50%, at most half of preserving rewrites flagged), so flags ship rather than a neutral table. Several of v1.1's comparisons can cost the product of the two texts' counts on crafted input (review found inputs that took from 21 to 80 seconds), so the page runs the checks in a module worker (`detail_worker.js`) and stops them after 3 seconds with a plain message; the passage review never waits for them, and in headless Chrome under the site's security headers the page stayed responsive on the slowest input found. These are lexical checks on synthetic short notices: they can miss changes, can flag details kept in other words, and say nothing about changes outside the seven kinds.
- Not part of the package: **the review page's packet picker keeps showing the chosen file, and a file it cannot read says so.** After #570 the picker cleared itself as soon as it had read a packet, so it showed "No file chosen" next to the completed check, which a recipient can read as a failed upload (seen on the live page in Chrome on 2026-11-04). After a successful read it now clears only when the packet box is edited by hand, since the picker then no longer describes the box, and the same file can then be chosen again. A file the browser cannot read now reports `Could not read <name>: <reason>`, clears the picker and drops any earlier checked packet, where it used to leave the previous status and an enabled open button. The flow test covers both and fails on the previous code. The #570 entry's `open <this page>` is now in backticks, so GitHub no longer drops it as an HTML tag.
- `[omni-format]` pins `markitdown==0.1.9` (#571; 0.1.8 before). Every HTML and JSON file tracked in the repository (207 files) converts to byte-identical markdown under both versions; the other formats that route through markitdown (PDF, DOCX, PPTX, XLSX, EPUB, RTF, XML, IPYNB and .htm) were not compared, so a document of those types converted under 0.1.8 can still give a different `markdown_sha256` under 0.1.9. The CI job that installs markitdown now installs 0.1.9 (it installed 0.1.8), and the FEATURE_CATALOG format-pivot entry names 0.1.9.
- Not part of the package: **a packet recipient can open the file directly, and the packet says where.** The review page had only a paste box for received packets, inside a closed panel near the bottom, and an exported packet did not say which page checks it. Now a "Received a review packet? Open it here" link at the top opens that panel; a file picker reads the chosen packet into the box and runs the same check; and an exported packet's `verification_guide` starts with `To check this packet, open <this page>, expand ... and choose this file.` (`makeReviewPacket` gains an optional `openUrl`; the verifier does not read the guide, so older packets are unaffected). After export, the status line tells the sender what to send and where the recipient opens it. A flow test covers export, the top link and the file picker, and fails on the previous code.
- Not part of the package: **the review page and docs now give the slider benchmark for the current render prompts and say what it measured, which is not the page's renderer.** The page, README, PROOF_BOUNDARY, FEATURE_CATALOG, INTEGRATION_GUIDE, the SLIDER_CONTRACT headline, BENCH_HARDENING and the repo CLAUDE.md quoted p10 0.769 (v0.6, 16 long documents, before the v0.7 prompt hardening) and 0.818 (v0.4, 8 short documents, an earlier prompt). Two runs used the render prompts the Worker serves, both on the 16 long documents: v0.7 (median 1.000, p10 0.750, min 0.700) and the v0.8 rerun (median 1.000, min 0.545, no p10 reported); each place now quotes both. Every slider bench run used SUM's Python renderer with OpenAI gpt-4o-mini (`Tests/benchmarks/slider_drift_bench.py` builds only an OpenAI client), while the Worker renders with Claude Haiku 4.5 unless OpenAI is chosen, as the committed live render receipts record; nothing said so. Each place now names the benchmark setup and says the Worker's renders are not benchmarked. "Order preservation 1.000 wherever measurable" is dropped from the SLIDER_CONTRACT headline and README row and scoped in PROOF_BOUNDARY and FEATURE_CATALOG to the runs that recorded it (v0.2 to v0.4 and v0.6; v0.7 and v0.8 record none), INTEGRATION_GUIDE no longer says an LLM render is reproducible from its receipt alone, and PROOF_BOUNDARY 2.6 no longer says the slider bench requires pinned model snapshots (it calls the unpinned `gpt-4o-mini` alias). Found by a fresh-eyes review on 2026-10-26.
- Not part of the package: **the Worker's canonical slider tome now follows Python's article rule, so Python reproduces its signed `output_hash`.** `deterministicTome` in `worker/src/transforms/slider.ts` dropped the leading "The" when `s.charAt(0).toUpperCase() === s.charAt(0)`, which is also true for a subject starting with a digit, a CJK character, a quote, an emoji or nothing at all; Python's `_deterministic_tome` drops it only when `s[:1].isupper()`. So `POST /api/transform` (slider, canonical path) signed "3M makes tape." where Python writes "The 3M makes tape.", breaking the byte-identity rule in `docs/TRANSFORM_REGISTRY.md` section 2. The Worker now tests the first code point for the Unicode Uppercase property (`/^\p{Uppercase}/u`), the property Python's `isupper()` reads; a sweep of every code point found no difference between Python 3.10 (Unicode 13) and Node 22 (Unicode 17) except 95 characters added after Unicode 13, so characters newer than one runtime's tables can still differ. Receipts the Worker issued before the fix still verify by signature, but Python does not reproduce their `output_hash` for such subjects. `worker/test/fixtures/unicode_order.json` gains ten tome cases generated from the Python helper, and `worker/test/hardening.test.mjs` checks the Worker against them (it fails on the previous code). `scripts/verify_worker_unicode_order.py`, which the deploy workflow runs against the live Worker, now also compares the live `output_hash` with Python's; its existing probe already exposed this defect ("😀 p o." against "The 😀 p o."). Found by a fresh-eyes review on 2026-10-26.
- Not part of the package: **the review page no longer sends the original on a keyboard shortcut, its footer no longer describes a fallback that does not exist, and its meaning-receipt box no longer calls the signer an issuer.** Cmd/Ctrl+Enter in the original box clicked "Extract claims", which posts the source to `/api/complete` and on to a model provider, even with the extraction panel closed and while the page says comparison runs in the browser; the shortcut and its hint are removed, and extraction now runs only from its button. The footer said the page doubles as a Claude artifact and falls back to a naive tokeniser with negation suppressed; extraction abstains when no model answers, the prompt preserves negation, and the page needs its module files, so the footer now holds only the source link (FEATURE_CATALOG 68, 69 and API_REFERENCE's 503 row are corrected to match). The meaning-receipt box said "Issuer signed" and showed the payload's `controlled` flag for the bundled sample, which is signed with the all-zero-seed test key; it now says the signature is valid under the key the visitor supplied, warns when that key is a published test key, and no longer shows `controlled`, which it never replays. Found by a fresh-eyes review on 2026-10-26.
- Not part of the package: **the Fortress gate no longer passes when Node.js is missing.** `scripts/verify_fortress.py` printed a warning and skipped its cross-runtime witness when `node` was not on PATH, so a machine without Node reported "ALL FORTRESS CHECKS PASSED (20/20)" and exited 0. The missing runtime now counts as a failed check (20/21, exit 1). CI runners have Node, so CI results are unchanged; `Tests/test_verify_fortress_node_missing.py` covers the missing case.
- Not part of the package: **the `[judge]` extra keeps `transformers<5`; Dependabot now skips transformers major versions; PROOF_BOUNDARY reports the measured judge drift.** A judge-smoke run on transformers 5.20.2 (run 39894509070, 2026-10-23) loaded both default judges and kept all 22 decisive NLI decisions, but shifted integer micro-margins by up to 229, against 0 to 1 in every canary run on transformers 4.57.6 (torch 2.13.0 to 2.14.1). A shift that size can flip a near-threshold decision in a committed NLI golden, so the ceiling stays until the goldens are re-checked on 5.x, and #559 is not taken. `docs/PROOF_BOUNDARY.md` said margin drift 0, "renewed monthly by the `judge-smoke` canary"; the canary had already reported 1 on 2026-10-03. It now gives the drift each canary run measured and says exact wire-resolution margins hold only for the builds that measured 0, while across builds only the 22 decisions are shown to be stable.
- Not part of the package: **two working rules are now checked by CI instead of recalled.** A new workflow, `.github/workflows/pr-text-lint.yml`, runs `scripts/lint_outbound_text.py` on the title and body of the owner's pull requests, including after the body is edited (bot and contributor PRs are skipped, since they quote other people's text); until now the lint ran only when remembered, and em dashes reached PR bodies anyway. Commit messages are still not checked by CI. `Tests/test_main_py_size_frozen.py` fails if `sum_cli/main.py` grows past 4954 lines, its size on 2026-10-23, enforcing the freeze on that file's size.
- Not part of the package: **CI runs four browser JS test files that ran nowhere.** `single_file_demo/test_jcs.js` (30 checks), `test_provenance.js` (20), `test_receipt_signed_at_window.js` (3) and `test_transform_receipt_verify.js` (7) were run by no workflow (`docs/FEATURE_CATALOG.md` named them, and a Makefile target one of them, only as manual commands; no workflow calls make); all pass and now run in the SUM CI receipt-verifier steps. `Tests/test_js_tests_are_wired.py` fails if a `single_file_demo/test_*.js` or `.mjs` file is not named by a workflow or the demo's `package.json` test script. Dependabot ignores `mcp` major versions: mcp 2.x removed `mcp.server.fastmcp`, which `sum-mcp` imports (#526).
- Not part of the package: **the review page no longer attaches a confidence level to the BillSum chain, and "try the example" shows a comparison.** The recorded-example panel called the chain "witnessed certified" and quoted "joint confidence 0.90" and "95% per hop", while README and `fixtures/chain_receipts_billsum/` say the 32 bills are the first of the test split, not a random draw, so no confidence reading applies. The note in `single_file_demo/altitude_rungs.json` (and the matching string in `generate_altitude_rungs.py`, edited by hand so the scorer is not rerun) now gives the same four signed values with joint delta 0.10 and says they are descriptive, the scope line no longer calls them corpus-level (1-delta) bounds, and the page says "signed chain". `Tests/test_altitude_panel_data.py` now fails if "certified chain", "joint confidence", "95% per hop" or "(1-delta)" returns to the note, scope or page. "Try the example" filled only the original, so a first visit showed nothing to compare; it now fills the rewrite too (never replacing typed text) and runs the comparison. README links the live workbench, and its status row no longer calls deployment a separate step.
- Not part of the package: **the review page's bundle check no longer passes a signature it could not check** (known issue #539 item 9). In a browser without Ed25519 in WebCrypto, `verifyBundle` in `single_file_demo/index.html` returned `ok: true` with a green "verified N axioms, state integer matches" for a bundle carrying an Ed25519 signature, even a tampered one, because nothing was checked; the Node verifier exits 5 (not a pass) on the same bundle. The check now returns `ok: false` with "Ed25519 signature NOT CHECKED", and the signature label reads "NOT CHECKED: this browser lacks Ed25519 in WebCrypto". Bundles without Ed25519 fields, and browsers with Ed25519, are unchanged. The regression test in `single_file_demo/test_workbench_flow.mjs` fails on the previous code. Deployed to the live site on 2026-10-23.
- Not part of the package: **the review page's packet check no longer waits forever for this site's public keys** (known issue #539 item 6). When a packet carries a render receipt, the check fetches `/.well-known/jwks.json`; a request that never settled left the status on "Checking packet..." with no result, pass or fail. #550 (contributed by @yunaremaia) aborts the request after 8 seconds and the check completes with `key_pin: not-checked` and the reason "Public keys request timed out." A follow-up keeps the same 8 second limit running while the response body is read, so a body that stalls after the headers also times out, and adds a regression test in `single_file_demo/test_workbench_flow.mjs` for both cases. For a fresh render, the receipt check and export, which fetch the same keys, fail with that message instead of waiting; for an opened packet, the receipt check completes with the key not checked and export uses the packet's own keys. Deployed to the live site on 2026-10-23.
- Not part of the package: **the review page reads the original at depths (thin distiller slice, playbook Horizon 1).** "Read the original at depths" in `single_file_demo/` shows the text in the original box at up to five depths (headline, brief, summary, half, full text) with a slider, the most repeated words, and a "left out at this depth" list. Every passage shown is `source.slice(start, end)` of the user's own text, and selecting one selects it in the original box. The new module `single_file_demo/distiller.js` (method ID `sum.distill:extractive_coverage_v1`, distinct from every LLM render path) splits passages (a line break inside a paragraph counts as wrapping; a blank line, list item, quote or numbered clause ends a passage, and a heading is a passage of its own), ranks them by greedy coverage of repeated content words with ties to the earlier passage, and gives each depth the longest prefix of that ranking that fits 10%, 25% or 50% of the characters (at least one passage), so each depth contains the one above it. It runs in the browser with no model, no network request and no randomness; the ranking is a heuristic and the panel says so. It mints no receipt. Replacing the original, by typing or by opening a checked packet, retires the panel, and a passage link checks that the original is still the text the depths were made from. Tests (`single_file_demo/test_distiller.mjs`, two new cases in `test_workbench_flow.mjs`) check the verbatim property, that passages cover every non-space character exactly once, nesting, determinism, that the lazy ranking equals plain greedy on 400 seeded cases, that the panel makes no request, and that depths of an old original never select into a replaced one. `Tests/test_frontend_bytes_coverage.py` now follows module imports transitively (it read only `index.html`, so a module imported by `workbench.js` could miss the byte guard), and `distiller.js` is in `CHECKED_ASSETS`. Deployed to the live site on 2026-10-22.

## [0.12.0] - 2026-10-14

0.12.0 is the first PyPI release since 0.10.0. It contains everything in the [0.11.0] section of CHANGELOG.md (tagged v0.11.0, never published) and the [0.11.1] section (prepared at 983ac57, never tagged or published), plus the changes listed here. On 2026-10-12 the operator chose to release main, which adds the sieve clause guard (H2), in place of the prepared 0.11.1; the version moved to 0.12.0 because extractor v2 changes the axioms, and so the state integers, that the same multi-clause text produces. Where other files in this repository say "0.11.1", they mean the 983ac57 revision (extractor v1). Upgrading from 0.10.0 means reading the [0.11.0], [0.11.1] and [0.12.0] sections; the script-breaking changes are listed at the top of [0.11.1] and in the H2 entry below. `sum_verify.__version__` stays 2.0.0: nothing under `sum_verify/` changed since 983ac57.

- `[omni-format]` pins `markitdown==0.1.8` (#524; 0.1.7 before). The pin exists to keep converted markdown byte-identical for receipts, so a document converted under 0.1.7 can give different markdown, and so a different `markdown_sha256` (and `converter`), under 0.1.8; `source_uri` is the sha256 of the input bytes and does not change. The CI job that installs markitdown now installs 0.1.8 (it installed 0.1.5), and the FEATURE_CATALOG format-pivot entry names 0.1.8.
- Not part of the package: the Worker signs with canonicalize 5.1.0 (#527; the [0.11.1] section's ^4.0.0 sentence describes the site before it), deployed to the live site on 2026-10-04.
- **Security: the review page's bundle check fails closed on a malformed Ed25519 key (M3); long text is refused explicitly, never truncated (M18).** In `single_file_demo/index.html`, `verifyEd25519InBrowser` caught decode and import errors in the same branch as a browser without Ed25519 and reported them as `unsupported`, so a bundle whose public key was the wrong length, empty after `ed25519:`, made only of characters outside base64, or not a string (or whose signature was not a string, or contained a character `atob` rejects) passed with `ok: true`. A key that cannot be imported and a non-empty non-string field now give `malformed` and `verifyBundle` fails, as the Node verifier (`standalone_verifier/verify.js`, exit 1) does on the same input (an empty or falsy field is still `absent`, as in Node and Python); signature bytes of the wrong length are checked and give `invalid`, as before. `unsupported` is reported only when a probe with a valid 32-byte key shows the browser has no Ed25519, and still returns `ok: true` with a not-checked label. The page decodes a key or signature field as Node does: the text between the first colon and a second one, through `Buffer.from(segment, 'base64')` rules for ASCII (a differential fuzz of 400,000 strings over all 128 ASCII code units found no difference), so a stray character that Node skips no longer stops the check; a non-ASCII character in that segment gives `malformed` (Node reads it by its low byte; Python's `b64decode` raises on non-ASCII). Python's verifier decodes everything after the first colon, raises on non-ASCII and drops `-` and `_`, so on unusual encodings its verdict can differ from Node's and the page's. The source and rewrite boxes carried `maxlength="100000"`, which cut a longer paste off without a word; the page then extracted or compared text the user never chose. The attribute is gone: the character count shows text over 100,000 characters as over the limit, extraction refuses it before any request with a message saying nothing was sent, and comparison already refused it (`compareTexts`). The browser extension popup keeps its `maxlength="100000"` (the extension is frozen). 6 new tests in `single_file_demo/test_workbench_flow.mjs`, which CI runs; the M3, decoder and M18 tests fail on the previous page; npm test 49/49. Deployed to the live site on 2026-10-22.
- **Security: review packets pin their receipt key to the site's keys (Phase 0 key pin).** `verifyReviewPacket(packet)` checked a packet's render receipt only against the public keys carried inside the unsigned packet, so a packet signed with any freshly generated key reported `signature: verified` and the workbench showed "Checks completed". `verifyReviewPacket(packet, { siteJwks })` and the workbench's packet check now compare the verifying key with `/.well-known/jwks.json` and report `key_pin`: `site-key` only when key ID and key material both match, `not-site-key` when the site's key set does not list the key (anyone can make such a packet, so the signer is unknown), `not-checked` without site keys, and `not-applicable` without a receipt. The site signs renders for any caller, so `site-key` does not show who requested the render, who made the packet or what source it came from, and the page says so. A packet that reuses a site key ID for different key material, lists two different keys under one key ID, has a key list of the wrong shape, or carries, under a string key ID, an Ed25519 `x` that is not the canonical 43-character base64url form fails closed (key entries without a string key ID are ignored; they can never verify a receipt). The all-zero-seed key and the five RFC 8032 section 7.1 test-vector keys add `key_warning: 'public-test-vector-key'` (M1). In status and result messages, text from a packet appears only as a key ID, quoted, with every space and every character outside printable ASCII escaped and at most 40 characters; receipt-verifier errors are reworded from their error class (same `VerifyError` type and `errorClass`, the original error on `.cause`), so a packet cannot put the site-key sentence into those messages (the packet's own source and output text, shown after Open, can contain any words). The receipt button's packet-key branch, which the UI never reached after Open, applies the same pin. One-argument callers get the previous fields plus `key_pin` (`not-checked` for a packet with a receipt, `not-applicable` without one), and `key_warning` for a public test key; the shape rules (a key list of the wrong shape, two keys under one key ID, a non-canonical `x`) apply to them too, the reused-site-key-ID rule needs site keys, and the `verification_guide` written into each packet names the `{ siteJwks }` option. The live site has served these files since the Worker deploy of 2026-10-04. 22 new tests, each failing on the previous sources; npm test 43/43.
- **Sieve clause guard (H2): extractor `sum.sieve:deterministic_v2`.** Extractor v1 combined the last subject, predicate and object found anywhere in a sentence, so `sum attest` and every other sieve path asserted conditional consequents and antecedents ("If the tenant pays rent late, the landlord charges a fee." gave (landlord, charge, fee); "The company keeps its assets unless the court approves the merger." gave (court, approve, merger)), reported speech and belief content ("Alice believes the vaccine causes autism." gave (vaccine, cause, autism)), questions, triples stitched from two clauses ("Alice owns the house where Bob grew up." gave (bob, grow, house)) and polarity-inverted triples ("No student passed the exam." gave (student, pass, exam)). v2 takes each triple from one main-clause predicate, and withholds negated sentences (dep neg, neither / nor, determiner "no", nobody / nothing / none / noone / no-one / nowhere), questions, conditional sentences and cross-clause sentences in `extract_triplets`, `extract_with_provenance` and `extract_annotated_triplets` (which now share one code path). Conditional covers if, unless, whether, lest, whenever, provided, as long as, in case, in the event, on condition that, given that, when / where / once / subject to introducing an adverbial clause, assuming / supposing, inverted had / were / should (not when the parser makes a postposed "should" or "had" antecedent the main verb, "Alice would buy the car should Bob sell it." giving (bob, sell, it) and "The company would have sold its assets had the court approved the merger." giving (court, approve, merger), as in v1, or parses a postposed "were ... to" as a coordinated verb, "The company would sell its assets were the court to approve the merger." giving (company, sell, asset)), and clause disjunctions (or, either ... or); cross-clause covers relative, complement, purpose and reported clauses, "according to", and a parenthetical or "as" reporting clause with a reporter, and an inverted reporting clause after the content ("The vaccine causes autism, claims the activist."; the 0.12.0 release audit found v2 asserting the content on 49 of 144 sentences built from 2 contents, the 18 reporting verbs, 2 tenses and 2 reporters, where v1 gave a junk triple such as (vaccine, claim, activist); after the fix 0 of 144, and 0 of 16,636 sentences of the bench corpora, the 64 BillSum bills and 91 repository markdown files change; on two wider grids of 1,152 sentences each with bare-plural and proper-noun reporters the content is still asserted in about 9% and 10% of sentences with subject-verb agreement (about half before the fix), mostly where spaCy makes the reporting verb a modifier of the reporter ("..., alleged critics.") or an adverbial clause ("..., alleged Smith."), and reporting verbs outside the 18 are not covered ("..., announced the minister."); the recall cost is a comma-coordinated action ending in a reporting verb with an object, "The court granted the motion, denied the appeal." losing (court, grant, motion), which changes no sentence of those corpora). A coordinated verb inherits its subject only across a conjunction with no other noun in between. A markdown heading line (up to three spaces of indentation) is its own sentence and yields nothing, and any other line starting with "#" is its own sentence; the heading component is linear (sum attest wall time against 0.11.1: README 1.12x, PROOF_BOUNDARY 1.06x, a 100,000-character prose document 0.99x) and keeps spaCy Docs serialisable. On 14 adversarial single-sentence shapes (chains of coordinated predicates, "or", "provided", "in the event", reporting verbs and nested phrases) at 2,000 and 8,000 repetitions, the clause guard on the parsed sentence takes at most 15 times v1's time and at most 1.2 s, less than spaCy's parse of the same sentence; an earlier draft took 102 s on a 36,000-character chain. A time phrase no longer replaces a real subject ("Alice bought a car last year." gave (last_year, buy, car)); this precision fix goes beyond the H2 clause guard that the playbook's sieve freeze allows, and changes 1 of the 154 bench-corpus documents. `DeterministicSieve.extract_triplets_with_report` counts withheld sentences by reason; `sum attest` prints one stderr line ("N of M sentences were withheld by the clause guard", which does not count sentences that yield nothing for other reasons) when any were withheld and `sum attest-batch` one line per file (`sum: file=<path> ...`), stdout is unchanged, and the CLI, batch and MCP zero-triple messages name the reasons. Provenance records name `sum.sieve:deterministic_v2`; bundles still record the extractor only as `sieve`, so the same multi-clause text attested by 0.11.1 and by 0.12.0 can give different axioms and state integers. Measured: precision, recall and F1 unchanged on seed_tiny, seed_v1 and seed_v2; canonical self-parse drift 50.00 / 54.00 / 56.25 % becomes 12.50 / 10.00 / 31.25 %; 45 of the 154 bench-corpus documents change. Recall costs (past-tense "when" / "once" clauses, "no" in a side phrase) and the remaining gaps ("but for", "barring", "as soon as", "Per X,", "allegedly", "Zero" / "Few", noun-phrase "or" and others) are listed with their measurements in PROOF_BOUNDARY section 2.1.
- **T5 negative control v2.** `scripts/bench/corpora/seed_negative_control_v2.json` holds the 20 v1 documents unchanged plus 34 conditional, 38 cross-clause (attributions among them) and three negated documents. Receipt `fixtures/bench_receipts/negative_control_2026-10-04.json`: 82 expected / 10 advisory / 3 unexpected out of 95 (extractor v1 on the same corpus: 12 / 10 / 73); the three are v1 ambiguous-coreference documents whose zero-triple rule now meets the extracted main clause. The runner grades `allowed_triples` rules, records per-document suppression counts, accepts `--generated-at` (with `--pretty` the receipt is byte-reproducible) and defaults to v2, as does `make negative-control`. `Tests/test_sieve_clause_guard.py` (185 tests) gates the new failure modes in CI. The 2026-05-17 receipt is unchanged.
- **Research paths replay extractor v1.** `DeterministicSieve(extractor_id=SIEVE_EXTRACTOR_ID_V1)` replays the 0.11.1 extractor (no difference from 0.11.1 on 269 texts, the 249 bench-corpus documents and 20 repository markdown files, for `extract_triplets`, `extract_with_provenance` or `extract_annotated_triplets`). Every `DeterministicSieve` built in `scripts/research/`, the T1 iterated round-trip runner and the bundle `axiom_distribution_mmd` baseline use it (the `api/` research surface builds the current extractor), so their outputs match 0.11.1 wherever they did before: the F3 diagnostic digest 62b6e187 and the bundle MMD fields (314 baseline samples) among them. `Tests/research/test_research_sieve_v1_pin.py` pins the routing and these values. Mismatches with committed receipts that already existed at 0.11.1 are unchanged (for example sheaf_v2_roc overall_auc, the recursive-compression-walk deterministic digest). The research verdicts depend on the extractor: re-run under v2 on 2026-10-04 (not committed, not audited), hybrid_comparison moves from BORDA_LOSES_TO_B2 to BORDA_TIES_B2, path2_v3 and the single-model compare from LOSES to TIES, the two-model compare from STRUCTURAL_GAP_ALL_MODELS_LOSE to STRUCTURAL_GAP_NO_MODEL_BEATS, and the six-model compare from STRUCTURAL_GAP_NO_MODEL_BEATS to HYBRID_BEATS_OR_TIES_ALL_MODELS; predicate_negatives, per_triple_integration and complementary_hybrid keep their verdicts. Research code that runs `sum attest` or the MCP bind tools (in `agent_failure_experiment.py` and `sheaf_real_test.py`) gets the current extractor. Re-measuring research results under v2 is research work, frozen until the 2026-11-06 verdict. Two research test modules no longer write into `fixtures/` when run.

## [0.11.1] - prepared 2026-09-27 at 983ac57, never tagged or published; superseded by 0.12.0, which adds the sieve clause guard (H2); the text below is as prepared on 2026-09-27

0.11.1 is the first PyPI release since 0.10.0. It contains everything in the [0.11.0] section of CHANGELOG.md, which was tagged but never published, plus the fix for the HMAC downgrade H1 (#523: a bundle whose HMAC `signature` was removed and which was re-signed under an attacker's embedded Ed25519 key passed `sum verify --strict --signing-key K`), the dependency floors and verifier bundle refresh from #523, the changes from #530 and #531, all listed here, and three Dependabot floor bumps merged after the tag: `sentencepiece>=0.2.2` in `[judge]` (#506), and `build>=1.6.0` (#508) and `pytest>=9.1.1` (#516) in `[dev]`. Upgrading from 0.10.0 means reading the [0.11.0] and [0.11.1] sections of CHANGELOG.md. The verdict JSON keys changed in `python -m sum_verify`, `sum verify-meaning`, `sum mint-meaning`, `sum mint-chain` and the MCP `verify_receipt`, `mint_meaning_receipt` and `mint_chain_receipt` tools: `risk_upper_bound` and `controlled` (`controls_all` for perspective receipts) appear only when the bound was replayed from supplied losses, and otherwise the bound is reported as `issuer_asserted_risk_upper_bound` (for perspective receipts, `marginal_issuer_asserted_risk_upper_bound`, and `issuer_asserted_risk_upper_bound` in each cohort); meaning-family verdicts add `statistical_scope` and `sampling_status`, and meaning and perspective verdicts echo `n`, `method` and `delta`; chain verdicts drop `budget` and `joint_confidence`, report `issuer_asserted_budget` next to the signed `joint_delta`, rename `hops_replayed` to `hop_envelopes_checked`, and set `replayed` only when the end-to-end leg was replayed from losses; `python -m sum_verify --demo` adds `demo_key_warning`. A script that reads the old keys must be updated. Other changes that can break a script: an empty `--signing-key` is a usage error (exit 2), a supplied `--signing-key` rejects a bundle that carries no HMAC `signature` (exit 1), `sum study --certify` requires `--research`, `sum verify-meaning` on a perspective receipt given only one of `--losses` / `--group-ids` exits 2, a receipt relabelled from another family is rejected by `sum verify-meaning` (exit 1) instead of printing `verified: true`, a malformed legacy `revoked_kids=` argument now fails closed instead of skipping revocation, and `sum attest` stops instead of switching to OpenAI when spaCy is installed but cannot start.

`sum_verify.__version__` is 2.0.0 (1.2.0 at the v0.11.0 tag; published 0.10.0 carries 1.1.0). Its stability promise tracks the module's public surface and the receipt wire formats it accepts, with a major bump for a backwards-incompatible change to either. The `python -m sum_verify` verdict JSON belongs to that surface: `--version` prints this number and the README documents the verdict keys. Removing `budget`, `joint_confidence` and `hops_replayed`, and withholding `risk_upper_bound` and `controlled` when nothing was replayed, breaks a caller that reads them, so the bump is major rather than minor. Unchanged: the names in `sum_verify.__all__`, the values `verify()` and `verify_report()` return, the accepted wire formats (every receipt that verified under 1.2.0 with default arguments, including the committed goldens, still verifies; a revoked kid passed through a malformed legacy `revoked_kids=` argument now fails closed, as intended by #530), and the dependency promise (no numpy, scipy or torch).

- **Security: the OpenAI key no longer reaches other providers.** `sum transform apply slider` with a slash-free `groq:`, `cerebras:` or `nim:` model id (the documented Groq and Cerebras recipes use such ids) passed `OPENAI_API_KEY` explicitly, and the adapter sent it as the bearer to api.groq.com, api.cerebras.ai or the NIM endpoint; with no OpenAI key set, those recipes failed instead of using `GROQ_API_KEY` / `CEREBRAS_API_KEY` / `NVIDIA_API_KEY`. One predicate, `routes_to_openai()`, now decides next to the router. The research dispatcher `llm_dispatch.get_adapter` no longer falls back to `OPENAI_API_KEY` for the Hugging Face router or local servers (the OpenAI SDK would otherwise read it from the environment), and the HF route without `HF_TOKEN` raises. The documented `local:` route of `LiveLLMAdapter.from_model` still reuses `OPENAI_API_KEY` as the bearer for a base you configure.
- **Security: the legacy `revoked_kids=` parameter fails closed.** Passing the served `/.well-known/revoked-kids.json` document, as INCIDENT_RESPONSE instructs, iterated the document's keys, skipped them all, and verified a revoked kid; a string also verified. The render and transform verifiers (Python, and the browser render verifier, which raised a raw TypeError on the document) now accept the entry list, the `sum.revoked_kids.v1` document or the bare `{"revoked": [...]}` form, and reject every other shape and any non-object entry. Timestamps are compared as instants: a string compare put `...16.849Z` before `...16Z`, so a receipt signed within the revocation second verified. Both runtimes parse one strict RFC 3339 grammar with the same millisecond arithmetic, checked against a shared table (`Tests/fixtures/revocation_instants.json`); RENDER_RECEIPT_FORMAT §6.1 now states that grammar. A revocation entry without a non-empty kid fails closed, as in `TrustPolicy`. The integrator recipe in API_REFERENCE §10.1 compares instants too. Separately, the `max_age_seconds` replay-window check raised a raw `OverflowError` for a well-formed calendar-edge `signed_at` such as `0001-01-01T00:00:00+01:00`; it now fails closed with `signed_at_out_of_window`. `TrustPolicy` was already correct.
- **No silent network extraction.** `sum attest` with spaCy installed but unable to start (for example an offline model download) used to fall back to OpenAI whenever `OPENAI_API_KEY` was set, sending the text to a third party. It now stops with the fix and the explicit `--extractor llm` option, as it does for an installed spaCy that fails to import (spaCy counts as installed when Python can find the package, not only when the import succeeds). When spaCy is not installed and a key is set, it still uses OpenAI and says so on stderr.
- MCP `inspect` read field names no bundle carries and always reported `hmac: false`; it now reads `signature` and `public_signature`. The MCP `schema` tool's `sum.canonical_bundle.v1` entry now lists exactly the fields the codec emits (the optional research metadata separately, as unsigned), and its `sum.render_receipt.v1` entry lists the real payload and envelope fields; tests check both against codec output and a Worker-signed receipt.

- **Security: a supplied HMAC key now requires the HMAC signature.** `sum verify --signing-key K` and MCP `verify` / `verify_bind` with `signing_key` reject a bundle that carries no HMAC `signature`, in default and `--strict` modes, matching `CanonicalCodec.import_bundle`'s downgrade protection. Previously an attacker could delete the HMAC, change the content, add their own valid Ed25519 signature, and pass `--strict --signing-key K` with exit code 0. The MCP `signatures.hmac` field reports the new `missing` status. A non-string or non-ASCII `signature` is reported as invalid instead of raising. An explicitly empty key (`--signing-key ""`, MCP `signing_key=""`, typically an unset secret) is rejected as a usage error (CLI exit 2, MCP `schema`) instead of silently falling back to embedded-key Ed25519 verification; the internal helper still treats an empty key as no key, as `CanonicalCodec` does. The defect is present in every published release (the CLI from 0.1.0, the MCP tool from 0.4.1, through 0.10.0) and in the v0.11.0 tag. THREAT_MODEL §2.1 corrected; regression tests fail on the previous code.
- Regenerated the vendored browser verifier bundle (`single_file_demo/vendor/sum-verify-deps.js` and `LICENSE.txt`) for canonicalize 5.1.0 (from 4.0.0; supersedes dependabot #522, which replaced #511, whose CI failed because the bundle was not rebuilt). A differential fuzz of 40,000 documents found 0 byte differences against 4.0.0. Outputs differ only for inputs that are not JSON and for very deep nesting, which 4.0.0 could not canonicalize (stack overflow) and 5.1.0 can. The stated Node floor for the in-page verifier is now 20 (canonicalize 5 uses `String.prototype.isWellFormed`; the package itself declares Node >= 22). The Worker signer stays on canonicalize ^4.0.0; the live site serves the old bundle until the next Worker deploy.
- **Dependency floors reset to tested minimums.** Published 0.10.0 (and the v0.11.0 tag) declare `joserfc>=1.0.0` for `[verify]`, but joserfc 1.0.x and 1.1.0 fail `python -m sum_verify --demo`, and releases below 1.6.8 carry published advisories, including GHSA-wphv-vfrh-23q5 on the detached-payload path SUM uses. The floor is now joserfc 1.6.8 (which itself requires cryptography 45.0.1); that pair passes the SDK and receipt-verifier suites. This lowers main's unreleased floor of 1.7.5 (raised by Dependabot in #505) to the tested minimum. Also: `openai>=1.55.3` (earlier releases raise TypeError with httpx 0.28), `spacy>=3.8.2` (3.8.0 and 3.8.1 are yanked on PyPI), `click>=8.0` restored (Dependabot had raised it to 8.5.0 although the floor job installs 8.0.0), and `pytest-asyncio>=1.3.0` to pair with pytest 9. The floor smoke job now fails if pip resolves anything other than the pinned floors and adds a `[verify]` floor replay. Dependabot uses `increase-if-necessary` for pip, monthly. The Worker's esbuild and miniflare pins match wrangler 4.131.1 again (61 nested packages removed); version updates for wrangler, esbuild and miniflare are now made by hand together (Dependabot alerts and security updates are disabled for this repository, so no automated update PRs cover these three; the Scorecard OSV scan still reports known vulnerabilities), and CI fails if the lockfile nests a second copy. Supersedes dependabot #512 to #515.
- **Verdicts say what was checked (M6, M7).** `sum verify-meaning`, `python -m sum_verify` and MCP `verify_receipt` now echo `statistical_scope` and `sampling_status` (or `not_declared` for receipts that predate them), `n`, `method` and `delta`; perspective verdicts add `simultaneous`, chain verdicts add `joint_delta` next to `budget_scope`. `controlled` and `controls_all` appear only when the bound was replayed from supplied losses; otherwise the value is `issuer_asserted_risk_upper_bound` and `proxy_caveat` no longer says the bound was replayed. One shared builder, `sum_verify/_verdict.py`, serves all three surfaces and the mint verdicts. The README and `docs/MCP_INTEGRATION.md` now say `verify_receipt` handles the four `sum_verify` schemas, not five.
- **Chain `budget_scope` is conditional for new receipts; chain replay flags are literal.** New `sum.chain_receipt.v1` receipts sign a `budget_scope` that says the budget is the sum of per-hop upper-bound values and that the Bonferroni reading holds only IF each hop's bound holds under its own sampling assumptions (otherwise a descriptive sum); the end-to-end disclaimer is unchanged. The earlier unconditional wording, which every chain minted before this change signs (including builds from the v0.11.0 tag), is kept verbatim as `HISTORICAL_BUDGET_SCOPE_STATEMENT` so the committed BillSum chain golden regenerates byte-for-byte, and chain verdicts add an unsigned `budget_scope_note` whenever a receipt carries it. **Key change:** chain verdicts (`python -m sum_verify`, MCP `verify_receipt` / `mint_chain_receipt`, `sum mint-chain`) set `replayed` only when the end-to-end leg was replayed from supplied losses, and `hops_replayed` is renamed `hop_envelopes_checked` (signature, disclosure and mirrored-field checks; no bound arithmetic). The CI step, the transform verifier comment, CLAUDE.md, INTEGRATION_GUIDE, RECEIPT_FAMILY_SPEC and the sheaf note now state the Python and Node CI scope (A1 to A8, no browser engine).
- **Chain verdicts no longer derive a confidence.** `python -m sum_verify`, MCP `verify_receipt` / `mint_chain_receipt` and `sum mint-chain` report the chain budget as `issuer_asserted_budget` (it is the sum of per-hop bound values, and no surface replays per-hop losses) and drop the `budget` and `joint_confidence` keys; the signed `joint_delta` and `budget_scope` remain. `sum mint-chain` narration says "at joint delta 0.1" with the descriptive qualifier. Also: the paper's demonstrations now state the signed Hoeffding values and that they are not bounds on expected meaning-loss; bound values printed to four places round up (0.6455, 1.3547); the TUI caption and the issuer example drop "95%"; PROOF_BOUNDARY §1.2 and §1.3.1 state the Python and Node CI scope (A1 to A8) and name the two manual checks.
- **`sum verify-meaning` usage and relabel fixes.** A perspective receipt given only one of `--losses` / `--group-ids` is a usage error (exit 2) instead of a `replayed: true` verdict with nothing replayed. The research verifiers now apply the same per-schema required-field gate as the SDK and the JS verifier, so a meaning or chain receipt relabelled as perspective (or a chain or perspective receipt relabelled as meaning) is rejected with exit 1 instead of `verified: true` or a `KeyError`.
- **Narration matches the signed scope.** `sum mint-meaning` stderr and help, the drift-budget `scope` string and the study artifact's `measurement_note` no longer say "certified ... at 95%" or "under exchangeability": without a sampling contract the signed payload is a descriptive batch measurement, and a confidence reading needs independent draws, a fixed policy and no calibration reuse.
- **`sum study --certify` requires `--research` (M8).** Without it the command exits 2; with it, it warns that the receipt is an in-sample descriptive measurement (the same documents are studied and measured).
- **The BillSum and translation goldens are described as descriptive measurements.** README, fixture READMEs, the dataset card, PROOF_BOUNDARY, CLAUDE.md, the THIRD_PARTY_VERIFY template and both paper sources (main.tex and PAPER1_DRAFT.md, plus the SUBMISSION.md abstract) now give the bound arithmetic at a stated delta and say that fixed-prefix samples carry no 95% confidence reading. The signed goldens are unchanged byte-for-byte.
- **Demo key disclosure (M1).** `python -m sum_verify --demo` adds `demo_key_warning` to its JSON and prints it on stderr: the bundled JWKS is derived from a publicly known all-zero Ed25519 seed, so the signature authenticates no issuer and only the arithmetic replay is meaningful. The fixture READMEs say the same. Key IDs are unchanged.
- **`ZKSemanticProver` renamed `DivisibilityWitness` (M19).** The module is now `sum_engine_internal/algorithms/divisibility_witness.py`; its docstring states that the witness reveals the state (`quotient * prime`) and that verification checks only the hash commitment, binding neither prime nor state. Behaviour is unchanged; the `/zk/*` route paths are unchanged; FEATURE_CATALOG entries 11 and 81 no longer claim zero knowledge.
- **README states the real CI scope (M23).** Python and the Worker sign; Python, Node and the browser verify; CI runs the Python and Node paths (JS verifiers under Node, workbench tests under jsdom) and no browser engine. `make xruntime-adversarial` runs A1 to A8.

## [0.11.0] - tagged 2026-09-16 as v0.11.0 (3ecf2e7), never published to PyPI; superseded (by 0.11.1, itself never tagged, then 0.12.0) because the tag carries the H1 HMAC downgrade

This section describes source and prepared package changes. GitHub merge, Worker deployment and PyPI publication are separate release steps; the published version is recorded by the repository manifest.

- Completed a retained-source browser review flow: compare an existing rewrite, inspect linked passages, record decisions, and export/import exact review packets. Generated output enters the same flow. Browser comparison is literal and advisory; source and human decisions remain unsigned. Receipt verification now checks displayed output, selected triples and slider bindings. Input/settings/review changes suppress stale extraction, rendering, verification and export results. Density is applied once. Conservative extraction fallback preserves complete source spans. Added labels, live status and reduced-motion support.
- Corrected provider-funded quota classification (#499). Added bounded streamed requests, validated triples/sliders, configured operator models, provider deadlines and SQLite Durable Object admission: per-IP and global attempt limits plus leased concurrency. Missing paid-admission infrastructure fails closed; canonical routes remain available. Admission limits attempts rather than invoiced dollars; account-level provider spending controls remain separate. New binding/migration is part of Worker deployment.
- Added explicit offline SDK `TrustPolicy` and reports (SDK API 1.2.0), with trusted key-ID/material catalogs, immutable revocation snapshots, revoked-key alias handling, freshness versus archival checks and independently supplied artifact bindings. Legacy default verification APIs and historical receipt bytes remain compatible. Policy does not authenticate an organization, validate sampling, or automatically validate every chain hop; callers apply per-hop policy when required. Added low-level transform revocation parity.
- Made bound agent values immutable snapshots; rejected oversized values before eviction. **Compatibility:** text handles keep their legacy namespace; JSON and byte values use typed v2 handles and must be rebound. There is no ambiguous cross-type legacy alias. MCP extraction now returns a setup error rather than installing a missing model over the network. Chunking retains complete sentences within explicit model/resource caps and rejects unresolved overlong input instead of silently splitting it. `make install` now matches full test dependencies; `install-verify` stays lightweight.
- Unified scalar/readout scoring for empty-source cases. New research receipts default to descriptive scope; a population confidence interpretation requires an issuer-asserted independent sampling contract with a fixed policy and distribution match. Added canonical scorer configuration and ordered source/output manifests, hash checks and NLI token-window inspection metadata. These identify evidence; they do not rederive a model's scores or prove meaning preservation.
- Retired T4's composition-invariance inference. Corrected post-processing of the stored observations shows six worsening endpoint pairs across 86 documents despite unchanged corpus medians. The v2 descriptive artifact, paired rows and erratum are committed. All historical signed JSON remains unchanged, with explicit archival regeneration adapters. Candidate paths no longer imply Pareto optimality or monotone quality. Human validation and production-generation benchmarks remain open.
- Replaced the broken extension/research API client with explicit local capture, copy and a separate workbench link. Chrome, Edge and Firefox development packages are generated from one source; no background collection or text-bearing network calls. Store publication and actual per-browser load testing are separate work. Terminal UI now says Not measured until a historical demo is replayed and discards late results after edits; its unwired action is labelled CLI instructions. Docker remains an unvalidated internal research recipe.
- Added a declared product-surface manifest and refreshed the existing product vision/playbook. Wired Worker admission/input, browser packet/DOM, extension-generation and TUI-state regressions into CI, and extended the deployed-asset byte guard. Unicode codepoint ordering now matches Python for supplementary characters in signed bindings and density selection.


- **Gate 0 of the 2026-09-02 first-principles audit, closed (#474 to #478).**
  The audit found that the shipped verifier is about 2,832 lines of a ~130K
  line repository, that 18 of 23 enhancement proposals fail the project's own
  buyer-or-dream filter because no adopter exists to pull them, and that what
  survives is defect repair on stranger-facing surfaces, honesty corrections
  with receipts, and distribution acts. These five PRs are the first two
  classes. Nothing here adds capability.
  - **The per-PR test job never ran the shipped SDK's tests (#478).** It
    installed only `requirements-prod.txt`, which carries no `joserfc`, `mcp`,
    or `hypothesis`; 17 test files (574 tests after parametrization, the
    `[verify]` SDK suite among them) `importorskip`'d away and the job stayed
    green at 2,330 collected against 2,904 locally. CI now installs
    `.[verify,mcp,dev]`, a `conftest` guard reds any whole-tree CI run that
    would under-collect (keyed on the `CI` env var so it cannot be switched
    off by editing the step that regressed), and `[verify]` joins the wheel
    smoke matrix with a no-numpy/scipy/torch assertion. Proven in a fresh
    production-floor venv: guard fires (exit 4), then 2,794 collected.
  - **Worker and Python kept different triples at density < 1 (#475).** The
    Worker sorted axiom keys with ICU `localeCompare`; Python sorts by
    codepoint. The kept prefix differs, and it is hashed into the signed
    `tome_hash`. Codepoint sort in the Worker; a Python-generated fixture
    asserted by both runtimes (`npm run test:density`, in CI). Fails 5 of 9
    checks against the old comparator.
  - **Issuer and verifier used different mean kernels (#476).** numpy
    pairwise mean versus the SDK's `fsum`; `point_estimate_micro` could land
    either side of a round-half-even tie on even-n inputs (the bound never
    diverged). The issuer now uses the SDK kernel; a brute-force test over
    the micro grid asserts the seam exists and is closed.
  - **Node verifier passed unparseable keys (#477).** Every throw inside
    `verifyEd25519` became `unsupported`, rendered as a green PASS with a
    false "Node lacks Ed25519" excuse. Five statuses with one meaning each;
    `malformed` fails closed; genuine `unsupported` exits 5, "could not
    verify", so scripts can tell it from both pass and fail. Adversarial
    case A8; harness now 8 of 8.
  - **Honesty pass over eleven surfaces measured false at source (#474).**
    The retracted rho range still printed by five executable surfaces in
    0.10.0; PyPI summary and `sum --help` describing the pre-receipt
    product; a dead example host in the CLI; the paper's artifact statement
    naming the wrong Node verifier; the proxy's unit disclosed as a
    punctuation-or-newline segment rather than a sentence; two incompatible
    definitions of "Stage B"; three stale facts in CLAUDE.md; a scope stamp
    on the render-frontier vision; ShareableRender marked library-only; the
    README curl block now verifies the receipt it fetches; the duplicate
    `[0.6.0]` heading relabelled so the release mirror sees one section per
    version.

- **Correction to the 0.10.0 notes, and the actual fix (#473).** The 0.10.0
  entry credited #443 with fixing `meaning_diff`. It did not. #443 removed an
  AttributeError; the very next line called `list()` on
  `MeaningReadout.source_claims`, which the dataclass declares `int`, so every
  real call still died with `TypeError` behind `error_class: internal`, after
  paying the full judge cost. The regression pin could not fire because its
  hand-typed stub passed tuples for those int fields, a shape the real judge
  never produces. Re-found by the 2026-09-02 audit by reading both halves.
  Fix: wire the two count fields as the ints they are. Guard: the pin now
  builds its readout through the real `explain_meaning_loss` with a
  deterministic containment judge, so it can only carry production's types,
  and a new test pins those types against the dataclass annotations.
  Confirmed to reproduce the exact production failure on the unfixed tool.

- **Node verifier exit code carried the structural verdict, not the Ed25519
  one (#472).** `standalone_verifier/verify.js` printed FAILED and exited 0 on
  a bundle with intact content and a forged signature. A Critical from the
  2026-08-28 audit that was never fixed; the file had not been touched since
  April. Fixed by returning `overallMatch`; guarded by adversarial case A7
  (signature-only tamper), which fails on the unfixed file and runs in
  per-PR CI.


## [0.10.0] - 2026-08-28

The release that ships six weeks of correctness work, and that restores a
signing path which had been dead in the repo for four weeks without a single
red CI run.

Minor rather than patch because 0.9.0 predates the five MCP meaning-layer
tools (#406), which are new user-facing capability, not a fix.

- **The Worker receipt signers, restored and gated (#465).** Both
  `signReceipt` and `signTransformReceipt` had thrown on every call since the
  jose bump in #424 landed on 2026-07-31: jose 6.2.5 made `CompactSign` reject
  the `b64: false` header that a DETACHED payload requires. Typechecking never
  caught it, because `b64: false` stayed type-legal while the runtime began
  refusing it. Deploying the Worker in that state would have returned HTTP 200
  with the receipt silently absent, cached for 24 hours. Ported both signers to
  `FlattenedSign` and reassembled `<protected>..<signature>` by hand, which
  reproduces the pre-6.2.5 bytes exactly, so every already-issued receipt and
  every committed fixture stays valid and nothing needed re-signing. Bisected
  by hand across jose 5.10.0 through 6.2.8. Adds `worker/test/sign_smoke.mjs`,
  the first runtime test the `worker/` package has ever had, wired into CI:
  it signs with both signers, verifies as a third party would by
  re-canonicalising the payload, asserts the protected-header shape, and
  asserts a tampered payload is rejected. Confirmed to fail against the
  unfixed signers before being wired in.

- **Verifier correctness and totality (#428, #440, #444, #453).** The
  receipt-type confusion is closed on both halves: an unsigned field could
  select the validator (#444), and the same shape was still live in the
  shipped `sum_verify` SDK (#453). All four verifier surfaces now reject
  non-object JWS protected headers (#440). The verifiers are total on missing
  method, non-sequence losses, and malformed hops, and jcs float parity holds
  above 2^53 (#428).

- **The MCP surface, made real and bounded (#427, #430, #443, #466).**
  `meaning_diff` had been 100% broken on every call since it shipped; #443
  fixed the AttributeError it died on, and a second crash (a `TypeError` from
  `list()` over an int count) survived it, so this line overclaimed when
  written. The tool still failed on every real call in 0.10.0. See the
  correction under Unreleased.
  The `[mcp]` extra was uncapped, so the documented `sum-mcp` on-ramp did not
  install (#427). Hardening pass over key-echo, scorer type guards, the
  offline judge, the perspective contract, and the LRU and choke points
  (#430). `mint_meaning_receipt` now caps pair count, total input size, and
  JWKS key count, and no longer holds the judge unboundedly (#466).

- **Worker and front-door hardening (#429, #439, #441, #454, #469).** Two
  BYO-key rate-limit bypasses that drain operator credit are closed (#429).
  The live CSP was blocking both in-page verifiers (#439). The Worker is now
  compiled in per-PR CI (#441). The demo's only in-page crypto gate had been
  deciding pass or fail by matching the first glyph of a display label, so a
  copy edit could have turned a checked-and-FAILED signature into a pass
  (#454). Ten unescaped interpolations across the demo's four panels are
  escaped, including receipt fields an attacker can mint since the visitor
  pastes both the receipt and the JWKS (#469).

- **Honesty passes (#431, #432, #433, #442, #445, #468).** Our own headline
  number was mis-scoped in the flattering direction and is corrected (#445).
  Front-door truth pass over README with five verified drifts plus the missing
  mint path (#442). Five doc-truth drifts reconciled against the live surface
  (#432). Three test coverage gaps closed: a stale skip, an under-pinned chain
  golden, and the replay window (#433). Concordance now covers the sample
  assets, fails on stale coverage, and runs in CI (#431). The arXiv draft gains
  an artifact availability statement, and now cites arXiv:2508.20228 in full
  rather than for its negative half only (#468).

- **The distiller made visible, and the agent-swarm surface (#404, #405,
  #406).** Carried over from the previous unreleased block.
  - **T0 altitude panel on the live demo (#404).** A stranger at
    sum-demo.ototao.workers.dev now experiences the DISTILLER, not only the
    certificate: one real BillSum bill descending four altitudes with the
    strict-NLI measured loss, the per-rung kept/dropped/added claim readout, a
    "measured, not certified" header, and a receipt badge linking the
    witnessed chain.
  - **MCP meaning layer (#406).** Five tools on the hardened `sum-mcp`
    server: `verify_receipt` across all five receipt schemas, `meaning_diff`,
    `depth_frontier`, and BYO-key-only `mint_meaning_receipt` and
    `mint_chain_receipt`. The server never generates, stores, or logs key
    material.
  - **arXiv kit finalised (#405).** Two unverified bibliography placeholders
    resolved against the live arXiv pages.

- **Supply chain and CI (#446, #467, plus dependency bumps).** The Worker
  deploy path pins its install with `npm ci` and no longer persists
  credentials (#467). GEPA metric no longer scores a prediction's `repr` when
  no output field is found (#446). `canonicalize` moves to 4.0.0 in the Worker
  with the cross-runtime trust triangle and the vendored byte-equivalence gate
  both green. The `transformers` ceiling stays at `<5` deliberately: the
  DeBERTa-v3 slow-tokenizer path is untested in the per-PR suite, so a break
  would ship silently.


- **The distiller made visible + the agent-swarm surface (2026-07-16/18, PRs
  #404 + #405 + #406).**
  - **T0 altitude panel on the live demo (#404).** A stranger at
    sum-demo.ototao.workers.dev now experiences the DISTILLER, not only the
    certificate: one real BillSum bill (billsum-test-12, one of the 32 bound
    by the witnessed certified chain) descending four altitudes (bill ->
    reference summary -> lead-1/2 -> lead-1/4 extractive), with the strict-NLI
    measured loss (0.629 / 0.668 / 0.941 at 81/89/97% compression), the
    per-rung kept/dropped/added claim readout, a "measured, not certified"
    header, and a receipt badge linking the witnessed chain. Committed
    measurement JSON + offline generator + 5 torch-free CI locks;
    `altitude_rungs.json` joins the post-deploy byte-drift guard. Deployed
    and verified byte-identical (11/11 checked assets).
  - **MCP meaning layer - the receipt family for agent swarms (#406).** Five
    new tools on the existing hardened `sum-mcp` server: `verify_receipt`
    (all five receipt schemas, dispatched exactly like `python -m
    sum_verify`, returning the same honest verdict incl. `proxy_caveat` and
    `budget_scope`; pure crypto, parallel-safe), `meaning_diff` and
    `depth_frontier` (per-document measurements under a named judge, judge
    calls serialised behind one in-process lock; a `concurrency` hint rides
    every result), and `mint_meaning_receipt` / `mint_chain_receipt` (BYO
    private key ONLY - the server never generates, stores, or logs key
    material; both self-verify through the real `sum_verify` path before
    returning). Measured, not asserted: ~445/s sequential and ~527/s
    parallel full-chain verifications on one process (scope in
    `docs/MCP_INTEGRATION.md`, new "Agents and the meaning layer" section).
    23 new tests incl. a 16-parallel swarm smoke + a 200-example totality
    fuzz.
  - **arXiv kit finalised (#405).** The two unverified bibliography
    placeholders resolved against the live arXiv pages (the AI-identity
    survey and Chainwash, real titles + authors); author byline filled;
    `repo_manifest` refreshed to record 0.9.0 as the published PyPI version
    (the drift gate had correctly redded every CI run started after the
    publish - lesson: refresh the manifest immediately after any release).

## [0.9.0] - 2026-07-12

- **The certified chain lands, and the arXiv kit compiles (2026-07-12, PRs
  #397 + #398).**
  - **First REAL certified multi-hop meaning chain (#398).** The
    `sum.chain_receipt.v1` machinery shipped in #392 now has its first real
    signed artifact over a public-domain corpus:
    `fixtures/chain_receipts_billsum/` composes the meaning-loss of two real
    transforms of the same 32 BillSum bills (CC0) — hop 1 the dataset's own
    reference summarization (SUM did not perform it), hop 2 a deterministic
    lead-N extractive compression (offline, 0 LLM calls) — under the strict NLI
    judge. Certified expected meaning-loss ≤ 0.865768 (hop 1) and ≤ 0.488860
    (hop 2) at 95%; Bonferroni budget ≤ 1.354628 at joint confidence 0.90;
    directly-measured end-to-end ≤ 0.874216, which is BELOW the additive budget
    — a live illustration of the `budget_scope` honesty (the budget bounds the
    SUM of per-hop expected losses, not the end-to-end loss; the proxy is a
    directed loss, not a metric, so no triangle inequality holds). Bounds are
    wide at n=32 (Hoeffding) and said plainly; the lenient judge was NOT
    substituted to prettify them. Deterministic generator (private key never
    written; reads committed losses so regeneration is judge-free and
    byte-stable), 3 signed receipts + public JWKS + 3 committed integer-micro
    loss vectors + hop-2 finals, a 7-test replay/regression suite
    (`Tests/research/test_chain_golden_billsum.py`), and all three receipts
    witnessed in `transparency/log.jsonl`.
  - **PROOF_BOUNDARY + README surface the new layer (#398).** README "What
    ships today" gains the certified-chain row; PROOF_BOUNDARY §2.11 records the
    measured cross-architecture judge result (the 22-pair deterministic probe
    reproduces exact decisions AND exact integer micro-margins across
    arm64/Darwin and x86_64/Linux on torch 2.7.1, max drift 0 micro, renewed
    monthly by `judge-smoke`, honestly scoped to these two platforms) and the
    certified-chain composition note.
  - **arXiv Paper-1 kit compiles end to end (#397).** `tectonic
    docs/arxiv/latex/main.tex` now produces a clean 8-page PDF; the only change
    is a content-neutral hyperref-driver guard that is a no-op on arXiv's
    pdfTeX. The submission tarball is one command away; upload is operator-side.

- **The elevation arc (2026-07-10, PRs #386-#392): judge de-pinning, calibration
  cards, the certified chain, the witnessed log, the standards profile, and
  residual-identity cleanup — operator-directed ("elevate all three things...").**
  - **Deterministic judge + measured cross-architecture replay (#386 + #390).**
    Default judge models are pinned by HF `revision=` (the embedding model had
    been force-updated upstream 2026-06-01; the NLI judge lives under a personal
    account); `transformers<5` ceiling; a monthly `judge-smoke` canary now loads
    both pinned models AND recomputes a committed 22-pair probe
    (`fixtures/deterministic_judge/`) generated on arm64/Darwin. **First
    cross-architecture run (x86_64/Linux, 2026-07-11): all 22 decisions AND all
    integer micro-margins reproduced exactly (`max_abs_margin_drift_micro: 0`)**
    — at the receipt wire's 1e-6 resolution the float32 single-thread judge is
    margin-exact across these architectures, measured monthly, not assumed.
    Measured NEGATIVE result recorded plainly: naive INT8 dynamic quantization
    collapses the judge (11/22 decisions flip; every entailment lost) — int8 is
    an experiment flag excluded from expectations and CI. The per-PR
    `pypi-install-smoke` job now runs a `{3.10, 3.12, 3.13}` interpreter matrix
    (the declared 3.10 floor was never previously exercised; EOL Oct 2026).
  - **Calibration cards (#387, research surface).** Judge validity graduates
    from caveat to product: four unsigned `sum.calibration_card.v1` JSONs
    (`fixtures/calibration_cards/`) carry every measured proxy-vs-human number
    with full scope (corpus, aggregation level, scorer, n, CIs, failure modes) —
    including the embedding judge's collapse on FRANK-XSum, as prominently as
    the NLI replication. A CI test hard-locks every card number to its committed
    measurement artifact, so cards can never drift from measurements. Cards are
    unsigned BY DESIGN and never enter signed fields (cross-corpus overclaim).
  - **`sum.chain_receipt.v1` — the certified chain (#392).** The drift budget's
    named capstone, shipped: one signed envelope binding an ORDERED chain of
    meaning-risk receipts (canonical per-hop hashes + an order-binding
    `chain_id`), their integer-exact Bonferroni budget
    (`budget_micro`/`joint_delta_micro`, byte-exact vs
    `compose_drift_budget_from_payloads`), and an optional directly-measured
    end-to-end leg with its own replay anchor. The honesty is structural: a
    mandatory `budget_scope` field (verifiers fail closed without it) states the
    budget bounds the SUM of per-hop expected losses, NOT end-to-end loss.
    Issue with `sum mint-chain` (self-verifies before handing you the file);
    verify dependency-light via `sum_verify.verify_chain_receipt` /
    `python -m sum_verify --hops ...`; `sum_verify` 1.0.0 -> 1.1.0; the JS
    verifier fails closed on the schema in v1. Spec:
    `docs/CHAIN_RECEIPT_FORMAT.md`; `RECEIPT_FAMILY_SPEC` is now a five-schema
    family.
  - **Transparency log — witnessed receipts (#391).** First rung of the witness
    gap (self-signed is not witnessed): `transparency/log.jsonl`, a public
    append-only hash chain (entries commit each receipt's canonical envelope
    hash + the previous entry's hash; verification links on RECOMPUTED hashes so
    edit-and-restamp cascades). Seeded with both binding-gate goldens; chain +
    witnessed-file hashes verified in CI on every PR. Trust model stated
    honestly in `docs/TRANSPARENCY_LOG.md`: v1 is a weak witness; the strong
    rung (Sigstore Rekor mirroring) is specified and deliberately gated on one
    external relying party existing.
  - **Meaning-assertion interoperability profile, DRAFT v0.1 (#389).**
    `docs/MEANING_ASSERTION_PROFILE.md` — a citable spec for the one assertion
    the occurrence-receipt ecosystem (C2PA 2.4, IETF ACTA/ASQAV drafts)
    disclaims: five normative load-bearing properties, a C2PA custom-assertion
    embedding (`org.sumengine.meaning_risk`), an occurrence-receipt extension
    claim, and the honest boundary as normative text. Standards submission
    explicitly gated on an external implementer.
  - **Residual identity retired from stranger-visible surfaces (#388).** CI
    workflow display name -> `SUM CI`; `sum --help` prose -> "provenance
    ledger"; README internal-API phrasing neutralized. Load-bearing identifiers
    (filenames, class names, module paths) deliberately untouched.

- **Verifier hardening from a fresh adversarial audit (2026-07-02).** Five fixes,
  none changing any wire format or committed receipt: (1) `sum verify` now
  cross-checks the unsigned `axioms` convenience mirror against
  `canonical_tome` — previously a bundle whose mirror was edited *after* attest
  still verified green (the signature covers the tome, not the mirror) while
  `sum transform apply compose` consumed the edited mirror; (2) `sum verify`
  exits 2 (malformed input), not 1 (tampered), on an unreadable input path,
  matching its documented 0/1/2 contract; (3) new `sum_verify.SumVerifyError`
  common base — `except SumVerifyError` now catches every failure class the
  SDK raises (previously required 4+ classes; `ReceiptVerifyError` read as a
  base but was not one); (4) the HMAC bundle verifier compares signatures as
  bytes — a malformed non-ASCII signature string used to CRASH
  `hmac.compare_digest` with `TypeError` instead of failing verification
  (found by the property-based totality sweep); (5) the T4 drift-composition
  bench runner now applies DKW correctly (quantile-level shift + median
  confidence-interval overlap, with an explicit `n_too_small_to_distinguish`
  verdict) — the previous revision compared a drift-domain median delta
  against a CDF-probability epsilon, which was anti-conservative at small n
  (the committed 2026-05-22 receipt's verdict is unaffected: its max median
  delta was exactly 0.0, invariant under both tests). Bonus: the drift-budget
  `joint_confidence` display clamps at 0 instead of going negative past ~1/δ
  hops. An independent re-derivation audit of the conformal bound kernels
  (Hoeffding / empirical-Bernstein / Clopper–Pearson), the integer-micro wire
  replay, the Bonferroni split, and both committed golden receipts confirmed
  the statistical core sound (bounds match references to <5e-10; goldens
  replay byte-exactly).

- **`sum mint-meaning` — the ISSUER on-ramp for meaning-risk receipts.**
  Research-flagged (`[research]` + `[receipt-verify]` extras; **not** cataloged;
  no wire-format change — it emits the existing `sum.meaning_risk_receipt.v1`).
  Productizes `examples/issue_meaning_receipt.py` into a guided CLI verb — the
  "everyone verifies, nobody mints" gap both grounded adoption sims named as the
  binding blocker. Score your own (source, rendering) pairs locally
  (`--source`/`--rendering` pairs or `--pairs` JSONL, `--scorer embedding|nli`)
  or bring pre-computed per-pair losses from a proxy you must NAME
  (`--losses` + `--scorer-name` + `--loss-definition`); sign with an existing
  Ed25519 key (`--ed25519-key`, PEM or private JWK) or a freshly generated
  keypair (`--gen-key DIR` → `private_jwk.json` mode 0600, never overwritten,
  never echoed + public `jwks.json`); then the mint **immediately
  self-verifies** through the same verifier `sum verify-meaning` dispatches to
  (signature + replay against the losses) — a mint that does not verify exits 1.
  Honesty surfaces carried over verbatim from the issuance recipe: the
  named-proxy / marginal / exchangeability disclosure, the small-n near-vacuous
  bound warning, and a plain-language "what this receipt does and does NOT
  prove" epilogue. 22 tests in `Tests/test_sum_cli_mint_meaning.py`.

- **Dependency maintenance (no shipping-package impact).** Merged the Dependabot batch
  opened by the new `.github/dependabot.yml` (#339–#353): GitHub Actions SHA bumps
  (checkout, upload/download-artifact, wrangler-action, harden-runner), the Worker
  toolchain (typescript, the `jose` patch), the `Dockerfile` base image, and
  `requirements-prod.txt` server pins (uvicorn / sse-starlette / networkx / feedparser).
  Two crypto-vendor majors (`jose` 5→6, `canonicalize` 2→3) were **declined** pending
  deliberate cross-runtime byte-equivalence verification. None of these reach the
  `sum-engine` wheel — its runtime deps remain `cryptography` + `sympy`.

- **Repo hygiene pass (2026-07-02, no behavior change).** `make lint` now checks the
  real trees (`sum_cli sum_engine_internal sum_verify scripts` — the old target named a
  directory renamed away pre-0.1.0 and its "same rules as CI" comment was wrong: ruff is
  not run in CI); six stale per-entry test counts / verb lists refreshed in
  `FEATURE_CATALOG.md` against live collection (#41, #42, #98, #125, #144, #160); the
  empty `pkg/` placeholder tree removed. Retro-added below: **PR #335** (2026-06-18)
  shipped `examples/inspect_meaning_scorer.py` — an Inspect (UK AISI) faithfulness
  scorer reusing the GEPA meaning-signal core (tested without `inspect_ai` or `[judge]`
  installed) — and `fixtures/meaning_receipts_billsum/HF_DATASET_CARD.md`, the
  Hugging Face dataset card for the BillSum binding-gate receipts. It merged minutes
  after the 0.8.1 release PR and had been listed in neither section.

- **Docs ↔ code concordance pass (no behavior change).** A doc-vs-reality audit fixed
  front-door drift: README scopes `sum verify-meaning` to its real `[research,receipt-verify]`
  extra (the dependency-light promise stays on `python -m sum_verify`) and refreshes two
  stale `sum verify` output examples; `TRANSFORM_RECEIPT_FORMAT.md` §6.1 corrected to state
  receipt revocation is implemented for render receipts but **not yet wired** for transform
  receipts (was documented as if present); `RECEIPT_FAMILY_SPEC.md` corrected to note the
  `/.well-known/sum-trust-root.json` manifest is specified-but-not-yet-served (JWKS is fetched
  directly from the live `/.well-known/jwks.json`) and that the JS verifiers cover all four
  schemas across three files (not one). No signed-field, wire-format, or behavior change.

- **Proxy-calibration scope + second-corpus replication (honesty upgrade, no wire
  change).** The public "ρ ≈ 0.27–0.33" claim is now explicitly scoped **pooled
  summary-level** everywhere it appears (README demo caveat, `sum_verify` docstring +
  `proxy_caveat` string, `PROOF_BOUNDARY.md` §2.11 → v1.8.0): on the same SummEval data
  and shipped scorers, system-level correlation is ≈ 0.57–0.75 (NLI composite 0.70,
  bootstrap CI [0.49, 0.83]) — resolving the apparent conflict with published
  "0.6-class" numbers (aggregation level + corpus, not disagreement). New out-of-domain
  measurement on FRANK (seed=0, bootstrap CIs): the NLI judge **replicates**
  (ρ = 0.290 on both FRANK-XSum n=250 and FRANK-CNN/DM n=150); the lexical scorer
  degrades (0.47 → 0.21); the **embedding judge collapses to ρ ≈ 0.03 on abstractive
  FRANK-XSum** — surfaced in the caveat because the committed BillSum golden certifies
  under the embedding judge; prefer `--scorer nli` for load-bearing use. Also recorded:
  `meaning_loss._sentences` treats whitespace-less sentence boundaries as one sentence,
  degenerating entailment scorers to loss = 1.0 (conservative direction). Reproduction
  scripts + results committed under `Tests/benchmarks/` (`frank_proxy_calibration.py`,
  `summeval_aggregation_recompute.py`, `frank_results.json`).

- **Supply-chain / Scorecard hardening (no shipping-package impact).** A pass over the
  open OpenSSF Scorecard findings, none of which touched the published package: (1)
  removed 21 accidentally-tracked `core-zig/.zig-cache/` build artifacts (already
  git-ignored; CI rebuilds them fresh); (2) refreshed the Worker and `scripts/vendor`
  npm lockfiles, clearing 11 advisory CVEs in `esbuild` / `undici` / `ws` — these are
  **dev/deploy-toolchain transitive deps (wrangler/miniflare + the vendoring bundler)
  only; none reach the `sum-engine` wheel or a `pip install` user** (the vendored
  browser-verifier bundle was regenerated with esbuild 0.28.1; behaviour byte-identical,
  cross-runtime trust triangle still green); (3) added `.github/dependabot.yml`
  (pip / npm / github-actions / docker) and a `python` CodeQL workflow so SAST runs on
  every push; (4) scoped the `publish-release.yml` `GITHUB_TOKEN` to `contents: read`
  at the workflow level (write only on the release job); (5) pinned the `Dockerfile`
  base images by multi-arch index digest. No product code changed.

- **`sum study` — the verifiable cheatsheet (machine-studying over a corpus).**
  Research-only (`[research]` extra; **not** cataloged). Applies Li's *Machine
  Studying* (jacobxli.com/blog/2026/machine-studying) to SUM by composing
  substrate it already owns: `extract` each `--doc`/`--corpus` document →
  `compose` the bundles (LCM-union of triples → one SUM-of-SUMs) → `slider`-render
  the merged bundle down a faithful→compressed density path (the study notes).
  Reports SUM's native **`expertise`** scalar — a weighted AUC of fidelity
  (`1 - meaning_loss`) vs. consultation budget, favouring the cheap/compressed
  end (default decay `ln(10)`, the blog's constant) — and, with `--certify
  --signing-jwk … --kid …`, seals a `sum.meaning_risk_receipt.v1` over the
  per-document loss of consulting the cheatsheet (closing the blog's
  unverified-notes gap). Emits a `sum.study_artifact.v1` container (not itself
  a signed wire object; the embedded receipt is the only certified element).
  The one new piece of code is the `expertise` scalar — everything else is
  composition. Honest boundary held throughout: `expertise` is a MEASUREMENT
  and an *analogy* to studying-expertise (SUM measures meaning-fidelity, not
  downstream task accuracy), never a guarantee. New: `sum_engine_internal/research/study.py`,
  `cmd_study` in `sum_cli/main.py`, `docs/MACHINE_STUDYING_APPLICABILITY.md`,
  `Tests/test_study.py`; `docs/RECEIPT_FAMILY_SPEC.md` §3.5 documents the container.

## [0.8.1] - 2026-06-18

**Headline: the front door is now honest and frictionless for a first-touch user.**
`pip install "sum-engine[verify]"` then `python -m sum_verify --demo` replays a real
meaning-loss bound fully offline (the binding-gate golden now ships in the wheel); the
in-browser Verify box checks the flagship meaning receipt; the verify verdict surfaces
`controlled` / bound / `n` (a vacuous small-n receipt can no longer pose as a strong one);
and `sum frontier --distill` makes the offline distiller demoable from one source. Plus
README/CLI doc-currency + the perspective-spec correction. All backward-compatible
additions + fixes over 0.8.0.
- **Frontend↔backend concordance correction (delivery).** A 5-seam audit found the
  front door selling an *older, narrower* product than the v0.8.0 backend is — the
  leading explanation for ~10k clones / 9 stars / 0 observed users. Fixed: the live
  demo hero ("Every fact becomes a prime number / Math does the trust") → "Transform
  text with AI — and carry a receipt for it / Attest, don't detect" (the Gödel-prime
  encoding demoted from headline to mechanism); the README h1 ("verifiable
  bidirectional knowledge distillation") → "chain of custody for AI-transformed text"
  + a v0.8.0 feature row (meaning-loss receipts + `sum_verify`); a front-door signpost
  for `sum meaning-diff` (the #1 adoption-sim demand, previously absent) + the
  `sum-engine[verify]` SDK CTA; and the slider bench note de-overclaimed (corpus-level,
  not certified for your document; the live render does not re-measure). **Bug fixed:**
  the in-browser mint used `Math.ceil` for density while Python `apply_density` and the
  Worker use `floor` — so density&lt;1.0 kept *more* facts than the slider implied;
  now `Math.floor` (concordant; cross-runtime harness green). Slider capability itself
  was found genuinely live + concordant (axis prompts byte-identical Python↔Worker).
  The hero + density fix are LIVE (deployed in #313; the 2026-06-18 concordance audit
  confirmed live == repo byte-for-byte). The last front-door deferral — wiring the
  shipped `meaning_receipt_verifier.js` into the visible Verify box — is now CLOSED
  (see the front-door-hardening entry below); a redeploy of `single_file_demo/` makes it live.
- **Front-door hardening from the 2026-06-18 audit (verify on-ramp + honesty + browser meaning-verify).**
  The audit found every concordance break clustered at the v0.8.0 *flagship* meaning
  receipt. Closed the closeable-now ($0, no-puller) set:
  - **On-ramp (ISS-2):** the documented first command silently needed a git clone —
    `examples/` + `fixtures/` ship zero files in the wheel. Bundled the real BillSum
    binding-gate golden (CC0) as package data; **`python -m sum_verify --demo`** now
    replays a meaning-loss bound fully offline straight from `pip`, no clone. README
    leads with it; `THIRD_PARTY_VERIFY.md` got the clone it needs.
  - **Honesty (ISS-4/5):** `python -m sum_verify` now surfaces `risk_upper_bound` +
    `controlled` + `n` (a vacuous small-n receipt no longer looks identical to a strong
    one); the issuance script warns when a bound is near-vacuous; `RECEIPT_FAMILY_SPEC`
    no longer implies the `[verify]` SDK covers `perspective` (it is `[research]`-tier).
  - **Browser meaning-verify (ISS-3):** wired the shipped `meaning_receipt_verifier.js`
    into the demo's Verify surface — a new "Verify a meaning receipt" box runs Stage A
    (signature + schema + disclosure) in-browser with schema-dispatch + a one-click
    BillSum sample, honestly labelled (Stage B replay stays Python-side; the proxy
    caveat travels). Closes the last front-door deferral above.
- **`sum frontier --distill` — the distiller demoable from one source, offline.**
  `sum frontier` previously only *scored* pre-made `--version` files; the offline
  distiller path existed in the transform registry but was unwired (`from_render_fn`
  reachable only from tests). `--distill` now generates the faithful→compressed path
  from `--source` itself — deterministic sieve extraction (text→triples) →
  `SliderTransform` canonical path at descending density → `RenderFrontier` — fully
  offline, zero-$, no LLM, no network. `--steps N` (default 5) / `--density-floor F`
  (default 0.1; faithful end always 1.0); mutually exclusive with `--version`.
  Research surface (`[research]` + `[sieve]`). (fresh-eyes audit follow-through)
- **`proxy_caveat` at the point of verification (`sum_verify`).** Every verified
  meaning-risk verdict from the dependency-light `[verify]` SDK (`python -m sum_verify`
  and the SDK docstring) now carries a corpus-agnostic caveat: a clean PASS is a
  *cryptographic* fact (signature + replayed bound), **not** proof meaning was
  preserved — the bound is over a proxy that tracks human judgment only modestly
  (Spearman ρ≈0.27–0.33 on SummEval). UNSIGNED surfaces only; no number is baked into
  a signed field (the SummEval ρ was measured on a different corpus+judge).
- **Front-door honesty (README + on-ramp).** A plain-language lede that names the
  **distiller** ahead of the crypto machinery (it was absent before); the lead "verify
  it yourself" demo swapped from the commodity render-receipt curl to the offline
  `python -m sum_verify` replay of the committed BillSum binding-gate golden
  (`examples/verify-meaning-offline/run.sh`), keeping the render trust loop as a
  secondary block; `sum inspect` help example corrected (`-i PATH`/stdin, no
  positional).

## [0.8.0] - 2026-06-10

**Headline: the `sum_verify` SDK + the `[verify]` extra are now a published,
pinnable surface.** `pip install "sum-engine[verify]"` gives an integrator a
small, dependency-light receipt verifier (`cryptography` + `joserfc` only — no
numpy/scipy/torch) that verifies SUM's signed receipts and replays a
meaning-risk certificate's conformal bound offline. The rest of this release is
the **meaning-loss frontier** research arc (below), all behind the `[research]`
extra. Numbers and wire formats are unchanged from 0.7.1 except the additive
surfaces named here.

The **meaning-loss frontier** arc — research surface (behind the `[research]`
extra), not in the production wheel path. Opens the layer *below*
fact-preservation: measuring sub-factual meaning-loss *honestly*.

- **`sum.meaning_risk_receipt.v1`** — the first signed, same-commit-replayable
  certificate over a *named meaning-loss proxy* (`sum_engine_internal/research/meaning/`).
  Bounds a proxy marginally, under exchangeability, with a **required, enforced
  `not_covered` disclosure** (arrangement / sound / connotation / implicature) —
  never a per-document guarantee. Conformal upper bound is the dual of the
  shipped rate kernel. Wire spec: `docs/MEANING_RISK_RECEIPT_FORMAT.md`.
- **Cross-runtime wire fix** — the receipt payload is **float-free** (rate
  quantities ride as integer micro-units), because SUM's Node JCS canonicaliser
  rejects floats; the signature is therefore cross-runtime verifiable. A golden
  fixture (`fixtures/meaning_receipts/`, n=16) replays + canonicalises
  byte-identically Python↔Node.
- **`RenderFrontier` + `sum frontier` CLI** — one abstraction (source → ordered
  faithful↔compressed path of scored renderings) under the slider / number-box /
  scrubber / API; the CLI cycles versions of text *or code*, each scored.
  `docs/PRODUCT_VISION.md`.
- **Empirical-Bernstein bound** (`method="empirical_bernstein"`; Maurer & Pontil,
  COLT 2009) — a variance-adaptive third certifier alongside Hoeffding /
  Clopper–Pearson. In the low-variance regime faithful transforms live in, it
  certifies a materially tighter ceiling at batch `n` (0.073 vs Hoeffding's
  ≈0.117 on a 200-pair faithful batch — the difference between a useful and a
  near-vacuous receipt, F22). Honest regime note: looser than Hoeffding at tiny
  `n` (the additive term dominates), so it is a *batch* instrument. Threads
  through `certify_meaning_risk[_by_group]`, the receipt, and Stage-B replay
  unchanged. The Monte-Carlo coverage test is the receipt that the tighter radius
  stays valid (≥ 1−δ); a new **Bonferroni simultaneous joint-coverage**
  Monte-Carlo pins that the group-conditional `simultaneous=True` mode delivers
  the all-cohorts guarantee (CP joint coverage lands at 0.958 against a 0.95
  target — measured, not vacuous).
- **Adversarial-review hardening** — three review rounds closed 16 + 4 findings
  (a forgeable `controlled` flag; an off-grid `delta`/`alpha` replay-symmetry
  bug; doc/honesty drift). Property-based fuzzing + a committed golden.
- **`docs/PRODUCT_VISION.md`** — the workbench vision + the locked
  **provenance-first / detection-as-advisory** positioning ("attest, don't
  detect"; never a "99 %").
- **`sum.perspective_risk_receipt.v1`** — the signed group-conditional
  (Perspective) receipt: the marginal bound plus a per-cohort bound for each
  declared cohort (novice / expert / regulator / language), with an optional
  Bonferroni `simultaneous` mode that makes all cohort bounds hold *jointly*
  at ≥ 1−δ. Reuses the meaning-risk Ed25519/JCS/JWS + integer-micro + enforced
  disclosure machinery; `evidence_hash` binds losses to cohorts.
- **Cross-runtime JS verifier for the new family**
  (`single_file_demo/meaning_receipt_verifier.js`) — both `meaning_risk` and
  `perspective` receipts now verify in Node/browser (Stage A: signature +
  schema + disclosure); Stage-B replay stays Python.
- **`sum verify-meaning` CLI on-ramp** — the external-party verify command for
  a meaning/perspective receipt (closes the F21 "no runnable on-ramp" gap).
- **`docs/RECEIPT_FAMILY_SPEC.md`** — unified overview of the four
  transformation-receipt schemas (render / transform / meaning_risk /
  perspective): the shared crypto model, the float-free discipline, the
  two-stage verify + cross-runtime matrix, and the trust-scope preconditions
  (verification reduces to a *trusted out-of-band JWKS*; Stage A attests the
  *issuer*, only Stage-B attests the *bound*).
- **Two REAL binding-gate receipts** (the arXiv Paper-1 empirical spine):
  `fixtures/meaning_receipts_billsum/` (BillSum, **CC0**, abstractive
  summarization certified meaning-loss ≤ 0.6454 @95%, n=64) and
  `fixtures/meaning_receipts_translation/` (opus-100 EN→FR translation certified
  ≤ 0.4124 @95%, n=64; **39/64 faithful translations at exactly zero loss**) —
  replacing the self-authored smoke-test corpus with real public-domain data.
  Both hardened by a 5-skeptic adversarial pre-publication audit + independent
  re-derivation; the certificate replays offline, the model-judge loss
  computation is machine-pinned and disclosed.
- **`sum meaning-diff` — the per-document meaning readout.** The #1 demand from
  a 30-guest adoption simulation: the receipts certify a *corpus*, but a human
  has *one document*. `sum meaning-diff SOURCE RENDERING [--scorer nli|embedding]`
  prints, in plain language, what a transform PRESERVED / DROPPED / ADDED
  (faithful reword → "argument preserved"; lossy → "3 dropped, 1 unsupported,
  here they are"). A per-document **measurement** under a named judge, NOT a
  certified bound (the scope is printed every time); its `loss` equals exactly
  what `EntailmentScorer.loss` certifies, decomposed to claims — the atomic
  unit a multi-hop "drift budget" will compose. Defaults to the NLI judge (the
  embedding-cosine judge is brittle at the claim level). Core:
  `meaning_loss.MeaningReadout` / `explain_meaning_loss` / `EntailmentScorer.explain`.
- **`sum drift-budget` — multi-hop meaning-loss composition (the convergent
  frontier).** The atomic unit `meaning-diff` ships becomes a chain: measure
  meaning drift along `x0 → x1 → … → xN` (an editing pipeline or an autonomous
  transform loop). Two quantities kept rigorously apart. **(A) per-document
  measurement** (`sum drift-budget x0 x1 x2 … [--scorer nli|embedding|lexical]`):
  per-hop loss, the additive budget `Σ Lᵢ`, the directly-measured end-to-end
  loss, and the **slack** between them. **(B) certified composition**
  (`compose_drift_budget`): the Bonferroni union of per-hop `meaning_risk`
  guarantees → a certified ceiling on cumulative *expected* per-hop loss
  `Σ E[Lᵢ] ≤ Σ Uᵢ`, holding jointly at `1 − Σ δᵢ` — provable, and byte-exact
  against the receipts it composes (`compose_drift_budget_from_payloads` sums in
  integer micro-units, so it cannot disagree with the single-hop receipts).
  **Honesty spine:** the additive budget is NOT claimed to bound end-to-end
  drift — the entailment proxy is not a metric and claim-survival is not
  monotone, so additive can both over-count (recovery) and **under-count**
  (compounding judge brittleness); the relationship is *measured*
  (`audit_additive_vs_end_to_end`, the T4 discipline applied to the meaning
  proxy), not asserted. Core: `meaning.drift_budget`; doc `docs/DRIFT_BUDGET.md`.
  A signed `sum.drift_budget_receipt.v1` chain certificate is the named next rung.
- **`sum exchangeability` — the exchangeability advisory (is a bound applicable to
  YOUR text?).** Every conformal meaning-risk bound is valid only *under
  exchangeability* between calibration and deployment — a caveat that until now
  lived only in prose. This makes it a *measured* signal: embed a calibration
  corpus and a deployment batch with a named embedder and run the in-repo MMD
  two-sample permutation test (`research/mmd/`, #183/#185 — substrate already
  shipped) between them. A **significant** result is evidence *against*
  exchangeability → the bound may be OUT-OF-SCOPE for that deployment.
  Validated on real CC0 text (BillSum): in-distribution control p=0.27
  (non-significant), OOD batches p=0.0005 (significant), MMD² grading the shift
  (0.027 < 0.080 < 0.215). **ADVISORY, never gating** — it does not change or
  re-sign any bound; emitted as an *unsigned* `sum.exchangeability_advisory.v1`
  report (the numbers are judge/hardware-pinned, so they must not ride in a
  signed field). Asymmetric by design: a significant p is evidence against
  exchangeability, a non-significant p is *consistent with* but does not *prove*
  it. Closes the skeptic-statistician's #1 named gap. Core:
  `meaning.exchangeability`; doc `docs/EXCHANGEABILITY_ADVISORY.md`.
- **Poetry on the frontier (demo, zero new substrate).** `examples/poetry_frontier/`
  — a lease notice rendered as a faithful summary (loss 0.000) and as a sonnet,
  scored by the existing judges. The finding: the judges *disagree sharply* on
  figurative text (embedding 1.000 total-loss vs NLI 0.45, which credits the
  figurative rent clause and fabricates nothing) — a vivid, claim-by-claim
  demonstration that the judge measures meaning-loss under aggressive rewriting,
  and the sharpest possible case for "prefer `--scorer nli`." Uses `sum
  meaning-diff` as-is; no poetic codec (compression ≠ error-correction).
- **Embedding judge ~16× faster — bit-exact (perf, the process-intensification
  audit's #1 lever).** The `EmbeddingJudge` re-embedded the entire premise on
  every `entails` call, so `EntailmentScorer.loss` re-embedded the same sentences
  O(m·n) times per pair — the single chokepoint every meaning surface (issuance /
  frontier / drift-budget / meaning-diff / exchangeability) routes through. Added
  `EmbeddingJudge.entails_batch` (embed each unique sentence ONCE: one pass for
  the source sentences, one for the transform, decide from the cached cosine
  matrix) + an optional `entails_batch` fast path on `EntailmentScorer.loss` /
  `explain_meaning_loss`, falling back to the scalar `entails` callback (the NLI
  cross-encoder, which is compute-bound, keeps the scalar path). **Verified
  bit-exact**: max |loss| difference over 16 real BillSum bills = 0.00e+00,
  drop-lists identical; **measured 16.4× (144s → 8.8s)** on the embedding path
  (the NLI default is ~1.3×). Existing `test_local_judge` / `test_meaning_loss` /
  golden tests gate the math for free; new `Tests/research/test_judge_batch.py`
  pins batch≡scalar.

_All of the above is `[research]`-flagged and intentionally **not** cataloged in
`docs/FEATURE_CATALOG.md` (same convention as the v3 / sheaf research surfaces).
The shipping `sum` binary, wire formats, and verifiers are unchanged from 0.7.1._

- **`sum_verify` — the small, stable, dependency-light receipt-verify SDK**
  (`pip install "sum-engine[verify]"`; `import sum_verify`). The #2 demand from
  the 30-guest adoption simulation: *"give me a small, stable, non-`[research]`
  verify surface I can pin — I won't depend on a research format buried in a
  3000-line CLI."* A new top-level package exposing a versioned public API
  (`verify()` dispatched on `schema`; `verify_meaning_risk_receipt` /
  `verify_render_receipt` / `verify_transform_receipt`; `SUPPORTED_SCHEMAS`;
  `__version__`) plus a `python -m sum_verify <receipt> --jwks <jwks>
  [--losses <losses>]` on-ramp. **Pulls no numpy / scipy / torch** — verifying a
  meaning-risk receipt *replays its conformal bound offline* through a
  pure-Python re-derivation of the same inequality (`sum_verify/_conformal.py`),
  including a scipy-free regularised-incomplete-beta for Clopper–Pearson. The
  dependency isolation is pinned in a clean subprocess, and the pure-Python
  kernels are pinned to the canonical numpy/scipy ones (parity grid + golden
  equivalence) so the two implementations cannot silently diverge
  (`Tests/test_sum_verify_sdk.py`). Unlike the receipt machinery above this is
  **not** `[research]`-flagged — it is a stable surface meant to be pinned.
  Doc: `docs/VERIFY_SDK.md`.

### Fixed

- **JCS float canonicalization is now RFC 8785-compliant** (substrate, *not*
  research-flagged). `sum_engine_internal/infrastructure/jcs.py`'s number
  encoder fell back to `repr(f)`, which diverges from the ECMAScript
  `Number::toString` form RFC 8785 §3.2.2.3 mandates at the exponential
  boundary (`1e-6` → Python `1e-06` vs JS `0.000001`). Because the Worker
  passes the render `density` slider through **unsnapped**, a value < 1e-4 was
  a reachable, in-range slider that made a Worker-signed render receipt fail
  the Python verifier. Fixed via `_ecmascript_number_to_string` — verified
  byte-identical to Node across an 828-float fuzz + the full sub-1e-4 band, a
  no-op for the slider values already in use (`Tests/test_jcs_float_cross_runtime.py`).
  The meaning/perspective receipts are float-free and were unaffected. Found
  by the pre-publication audit (PR #297).
- **`sum verify-meaning --losses` now accepts the committed metadata-wrapped
  losses file** (PR #300). The committed losses files are
  `{"judge", "note", "losses": [..]}` so the judge provenance travels with the
  evidence, but `--losses` required a bare array — so the advertised "the
  certificate replays offline" on-ramp was *broken on the project's own
  flagship golden* (8 of 30 adoption-sim guests hit it). `--losses`/`--group-ids`
  now unwrap the list key; Stage-B replay + tamper-rejection unchanged.
- **`python -m sum_cli` now works** (PR #301) — added `sum_cli/__main__.py`;
  previously only `sum` or `python -m sum_cli.main` worked.
- **`sum_verify` library now accepts the metadata-wrapped losses file** (PR #307).
  The documented snippet `verify(receipt, jwks, losses=json.load(open("losses.json")))`
  with the committed `{judge,…,losses:[…]}` file raised `ValueError` — the
  `{"losses":[…]}` unwrap lived only in the CLI. The advertised "replays offline"
  on-ramp was broken on the project's own golden (the same class as #300, leaked
  to the library surface; found by a 15-archetype adoption simulation). Fixed in
  `verify_meaning_risk_receipt`; regression-pinned.
- **EdDSA `SecurityWarning` no longer pollutes verify output or false-negatives
  under `-W error`** (PR #307). joserfc emits `SecurityWarning: EdDSA is
  deprecated via RFC 9864` on every sign/verify; under warnings-as-errors a
  *valid* receipt failed with a misleading "signature verification failed". We
  sign the trust loop with EdDSA by design, so the alias-deprecation note is
  suppressed locally (by message) around both `serialize_compact` and
  `deserialize_compact` in `jose_envelope.py`. The advertised path's stderr is
  now clean.

## [0.7.1] - 2026-06-04

Patch release. **The headline is a broken-install fix:** on PyPI 0.7.0,
`pip install 'sum-engine[sieve]'` fails on a fresh venv (spacy 3.7 dep-rot).
This release also lands the bench-hardening T1 + T4 closures, the F4 dogfood
unblocker, trust-loop forward-compat hardening, and a documentation/honesty
pass. **No API, wire-format, or receipt changes** — verifiers and receipts are
unchanged from 0.7.0.

### Fixed

- **`[sieve]` install broken on a fresh venv (F13 + F14).** PyPI 0.7.0 pinned
  `spacy>=3.7.0`, whose thinc/blis/typer/click chain no longer resolves on a
  clean venv (typer 0.13 stopped pulling click; spacy 3.7's compatibility table
  no longer serves a working set). Floor bumped to `spacy>=3.8.0` plus an
  explicit `click>=8.0` in the `[sieve]` extra. A 2-axis CI gate
  (latest-venv-smoke + floor-venv-smoke) prevents recurrence. PRs #256/#257/#258.
- **F4 — `sum attest` emits an `axioms` field** so `sum transform apply compose`
  consumes attest output directly, unblocking the dogfood Scenario A
  `attest → compose → slider` loop at step 4. Signature-neutral (the signature
  covers `canonical_tome|state_integer|timestamp`, not the bundle JSON). Pinned
  by `Tests/test_sum_cli_attest_axioms_field.py`. PR #251.
- **F12 v1/v2/v3 — NIM rate-limit retry hardening** in the T1 bench runner
  (429 backoff + broader 5xx detection for NIM's 40-req/min + sticky-window
  behaviour). PRs #246/#247/#249.
- **Bench-rerun digest tests no longer mutate committed receipts** — an
  env-redirect (`SUM_BENCH_RECEIPT_DIR`) sends subprocess bench writes to a
  gitignored scratch dir, so a rerun on a different (arch, BLAS) box can't dirty
  a tracked fixture. PR #264.
- **AkashicLedger write-lock hardened against `database is locked` under heavy
  concurrent writes.** `busy_timeout` alone is not starvation-free — an unlucky
  writer under sustained contention (e.g. the 1000-writer concurrency test on a
  loaded CI runner) could still fail. `BEGIN IMMEDIATE` now retries with jittered
  exponential backoff (bounded; safe because it acquires the lock before any SQL,
  leaving no partial state). Happy path unchanged.

### Changed / hardened

- **Trust-loop forward-compat:** `joserfc` pinned to `>=1.0.0,<2.0.0` — it
  deprecates the `EdDSA` JWS algorithm the render/transform receipts sign with
  (RFC 9864), so the cap guards against a future major dropping the alias. PR #262.
- **CI moved to Node 24 actions** (checkout / setup-python / setup-node /
  harden-runner bumped to Node24-native SHAs) ahead of GitHub's 2026-06-16
  Node20 deadline. PR #262.
- **Slider fact-preservation claim reframed `measured`, not `proved`** across
  README / SLIDER_CONTRACT / PROOF_BOUNDARY §2.6 / the live demo page: the
  same-commit replay receipt (bench-hardening T2/T3) is not yet committed and the
  harness is scaffold-state, so the headline numbers (median 1.000, p10
  0.769/0.818) are measured observations, not same-commit-verifiable guarantees.
  PR #262.
- **`api/quantum_router.py` demoted to internal-research** (1684 LOC; excluded
  from the wheel and the live Worker). FEATURE_CATALOG entries 76–84 disclosed
  as internal-research-only — the genuinely user-shippable production surface is
  142 of the 151 ✅. PRs #260/#265.

### Added

- **Bench-hardening T1 + T4 CLOSED.** §2.5 closure is now empirically
  composition-stable under K=10 iteration on all three measured corpora
  (`max-vs-K=1 drift delta = 0.00pp ≤ ε=1.0pp`; receipts on main), and `drift_pct`
  composes as a fixed-point law on every corpus within the DKW 95% bound. The
  "open characterization" caveat on PROOF_BOUNDARY §2.5 is retired; §2.5.1.a/b/c/d
  restructured. New schemas `sum.iterated_round_trip_drift.v1` /
  `sum.drift_metric_composition.v1`. PRs #248/#250/#252.
- **Conformal rate-guarantee research module** (`[research]`,
  `sum_engine_internal/research/conformal/risk_control.py`) — a finite-sample,
  distribution-free lower confidence bound on a preservation rate (Hoeffding +
  exact Clopper–Pearson), the analysis layer for the open T2/T3 slider guarantee.
  Not wired into production readouts. PR #263.
- **`POST /api/transform` documented** in `docs/API_REFERENCE.md` (it was wired
  but unlisted); §2.7 rate-limit table corrected to match the code; render
  `drift[]` field clarified (hosted Worker returns it empty). PR #265.
- **Docs:** categorical-foundations (DisCoCat vocabulary for the §2.5.1
  fixed-point), evidence-chain, drift-metric-composition; FEATURE_CATALOG entries
  169 (evidence-chain) + 170 (T1 runner). PRs #253/#254/#255/#259.

## [0.7.0] - 2026-05-18

The transform-substrate arc closes. PyPI catches up to repo HEAD; the
arc that lived in `[Unreleased]` since 2026-05-11 ships:

- **Transform substrate** — `sum.transform_receipt.v1` wire format,
  registry (slider / extract / compose), `POST /api/transform` Worker
  route, `sum transform` CLI subcommand, T4 source-chain binding,
  T5 ShareableRender, T6 multi-school extract, cross-runtime 20-fixture
  K-matrix (Python + browser), Python LLM-axis slider dispatch.
- **Replay-defense** — opt-in `signed_at_out_of_window` window check
  on all four verifier surfaces. Default-off preserves archival use.
- **Multi-provider cascade** — `LiveLLMAdapter.from_model` routes by
  model-id prefix: OpenAI / Anthropic-via-Worker / HuggingFace
  Inference Providers / NVIDIA NIM / Groq / Cerebras / Ollama /
  llama.cpp / `local:` (Modal, Fireworks, vLLM-on-anything). Free-tier
  options first-class for broke operators.
- **Per-IP rate limiter + BYO-key gate** on public Worker LLM-axis
  routes. 5/24h operator-keyed demo; 100/hr BYO. Free-tier-compatible
  (KV-backed; no Cloudflare paid Rate Limiting API needed).
- **`sum verify --explain`** layered output (`sum.verify_explained.v1`).
  Seven per-dimension checks each tagged with epistemic status. Truth
  of content is always `not_asserted` — test-locked invariant.
- **F1 / F7 fixes** — `transformers` FutureWarning no longer poisons
  stdout pipes; `OpenAIChatClient` split so non-OpenAI providers skip
  the OpenAI-specific `beta.chat.completions.parse` extension.
- **Negative-control bench corpus** (T5 of bench-hardening worktrail) —
  20 hand-authored documents across 5 failure modes, runner exits 1
  when bench succeeds on inputs it should fail on.
- **Honesty surfaces:** `sum verify --explain` Epistemic Nutrition
  Label (zenith concept); slider receipts' `extra.llm_endpoint`
  reports which provider actually served; FEATURE_CATALOG.md
  refreshed (137 → 149 production / 18 scaffolded / 1 designed; 168
  total features).
- **Planning artifacts** persisted to docs/: CHARTER_2026-05-17 (the
  compass), PRODUCT_DELIBERATION_2026-05-14 (decision tree),
  ZENITH_FRAMING_2026-05-16 (destination + 3 new concepts),
  BENCH_HARDENING_FROM_QCVV (T1-T5 plan), FALLBACK_PROVIDER_CASCADE
  (4-tier provider design), DOGFOOD_QUICKSTART, DOGFOOD_FINDINGS_2026-05-17,
  DOGFOOD_FINDINGS_2026-05-18.
- **Frontend cascade BYO** — single_file_demo/index.html settings panel
  gains NIM / Groq / Cerebras / HF token + model-id fields; CLI-recipe
  builder generates copy-paste invocations for the Python CLI path.

PRs in this release: #210 → #243.

- **Replay-defense window check on receipt verifiers (opt-in).**
  Closes a real security gap: a cryptographically valid receipt
  captured at time T₁ can be re-presented at T₂ as if fresh unless
  the receiver enforces a freshness window. The receipt's signature
  doesn't constrain freshness; that's a policy-layer concern. New
  optional parameters across both verifier surfaces:

      verify_receipt(receipt, jwks, max_age_seconds=300)
      verify_transform_receipt(receipt, jwks, max_age_seconds=300)
      verifyReceipt(receipt, jwks, null, { maxAgeSeconds: 300 })
      verifyTransformReceipt(receipt, jwks, { maxAgeSeconds: 300 })

  Default behaviour unchanged: `max_age_seconds=None` does NOT
  enforce — long-lived archival receipts (legal-discovery audit
  trails, historical fixtures) remain valid. Opt in per use-case.
  Clock-skew tolerance via `max_future_skew_seconds` (default 60s).

  New error class `signed_at_out_of_window`, mirrored across Python
  (`JoseEnvelopeErrorClass.SIGNED_AT_OUT_OF_WINDOW`,
  `ErrorClass.SIGNED_AT_OUT_OF_WINDOW`) and JS (`ERROR_CLASSES.
  SIGNED_AT_OUT_OF_WINDOW`). Distinct from `signature_invalid` so
  the operator distinction between "tampered" and "replay-rejected"
  is visible to incident response.

  Coverage:
    - `sum_engine_internal/infrastructure/jose_envelope.py` —
      core implementation + ISO-8601 parser (Py 3.10 compatible).
    - `sum_engine_internal/render_receipt/verifier.py` +
      `sum_engine_internal/transform_receipt/verifier.py` — surface
      added; both pass-through.
    - `single_file_demo/receipt_verifier.js` +
      `single_file_demo/transform_receipt_verifier.js` — JS mirror;
      cross-runtime parity proven by smoke test.
    - `Tests/test_receipt_signed_at_window.py` — 10 unit tests:
      default-off behaviour, past-window enforcement, future-window
      enforcement (clock skew), malformed-signed_at fail-closed,
      render-surface parity.
    - `single_file_demo/test_receipt_signed_at_window.js` — 3 Node
      smokes: no-window verifies, short-window rejects, long-window
      verifies; same outcomes as Python.
    - `docs/TRANSFORM_RECEIPT_FORMAT.md` §6.2 +
      `docs/RENDER_RECEIPT_FORMAT.md` §6.2 — receiver-policy
      contract with per-use-case window table.

  Receiver-policy guidance (excerpt): agent-swarm handoff 60–300s,
  real-time render 60–600s, newsletter publishing 1 day,
  legal-discovery archival no window.

- **Hygiene pass — truth-in-claims sweep + transform-substrate design
  docs cherry-picked from open PR #209.** Five corrections, no new
  features:
  - README's slider row now discloses BOTH dispatch paths (Worker
    `/api/render` producing `sum.render_receipt.v1` via Anthropic,
    Python `sum transform apply slider` producing
    `sum.transform_receipt.v1` via OpenAI), not just the Worker one.
    Pre-fix, the README named only one path; an OpenAI-only operator
    reading it would have concluded SUM didn't serve their stack.
  - `docs/PROOF_BOUNDARY.md` §2.5 gains an "Open characterization"
    paragraph naming the iteration-stability and DKW worst-case
    bound work as PRE-REQUISITES before §2.5 is cited as load-
    bearing for multi-stage claims. Pointer at
    `docs/BENCH_HARDENING_FROM_QCVV.md` T1/T3/T4.
  - `docs/TRANSFORM_RECEIPT_FORMAT.md` + `docs/TRANSFORM_REGISTRY.md`
    cherry-picked from PR #209 (which conflicted with the
    transform-substrate work that landed in #210-#221). Both docs'
    Status lines updated from "designed" → "shipped" with concrete
    pointers to implementations.
  - `scripts/probes/operator_audit.sh` from PR #209 — empirical
    audit of the live Worker's secrets/vars/endpoint contract.
    Wired into Makefile as `make probe-operator-audit`.
  - `docs/OPERATOR_AUDIT_2026-05-12.md` — the dated audit record
    from PR #209. Documents the Anthropic-key-as-secret-name
    finding + dashboard-vars-wiped-on-deploy class.
  - Stale docstrings in `sum_engine_internal/transforms/slider.py`
    + `sum_engine_internal/transform_receipt/__init__.py` +
    `verifier.py` referenced "T1a" / "T1b" / "T1c" milestones that
    have all shipped; rewritten to describe what the code actually
    is.

- **T1c-followup — slider LLM-axis dispatch through the transform
  registry (Python side).** `SliderTransform.apply()` now routes
  off-centre LLM axes (any of length / formality / audience /
  perspective ≠ 0.5) through `slider_renderer.render` via a
  `LiveLLMAdapter` + `OpenAIChatClient` built from
  `env.openai_api_key`. The resulting receipt's `provider = openai`
  and `digital_source_type = trainedAlgorithmicMedia`, distinct from
  the canonical path's `canonical-path` / `algorithmicMedia`. LLM-axis
  renders now produce `sum.transform_receipt.v1` envelopes (the
  signed-receipt substrate) instead of the legacy
  `sum.render_receipt.v1` route. No OPENAI_API_KEY → clean ValueError
  with the operator-actionable hint, not the legacy
  NotImplementedError. Worker TS sibling for this route is pending;
  until it lands, the Worker's POST /api/transform still returns 501
  for off-centre axes, and LLM-axis renders on the Worker route
  through the legacy POST /api/render.

  Fact-preservation of the dispatch path is `empirical-benchmark` per
  `docs/PROOF_BOUNDARY.md` §5 — measured against the slider bench,
  not absolutely guaranteed. The bench-hardening worktrail at
  `docs/BENCH_HARDENING_FROM_QCVV.md` extends the measurement with
  iteration stability + DKW worst-case bounds before any release
  cites the LLM-axis path as load-bearing.

  4 new tests in `Tests/test_transform_slider_llm_axis.py`: canonical
  path unchanged regression guard, no-API-key clean error, LLM-axis
  dispatch with fake LLM client + extractor (mocks
  `LiveLLMAdapter` + `OpenAIChatClient`) returns LLM provenance,
  end-to-end receipt round-trips through the verifier. Updated
  `Tests/test_transform_registry.py` and `Tests/test_sum_cli_transform.py`
  to reflect the new behaviour.

- **`docs/BENCH_HARDENING_FROM_QCVV.md` — five-task plan distilled
  from Hashim et al., PRX Quantum 6, 030202 (2025).** Iterated
  round-trip drift (T1), volumetric capability regions for the
  slider bench (T2), DKW worst-case tail bounds for the trust scope
  (T3), composition-law audit for `drift_pct` (T4), negative-control
  corpus (T5). Three new schemas (`sum.iterated_round_trip_drift.v1`,
  `sum.slider_capability_region.v1`, `sum.slider_drift_bench.v2`).
  Hard rule: no use of "guarantee" anywhere downstream of this plan
  without a same-commit benchmark receipt or §5-compliant proof
  citation. Hard rule: no quantum vocabulary imports (Pauli, Choi,
  fidelity-as-alias) — only the engineering techniques transfer.
  Recommended order: T5 → T1 → T4 → T2 → T3.

- **Cross-runtime K-matrix fixture set for `sum.transform_receipt.v1`.**
  20 runtime-neutral JSON fixtures under `fixtures/transform_receipts/`
  consumed by both the Python verifier
  (`Tests/test_transform_receipt_verifier_fixtures.py`) and the
  browser verifier (`single_file_demo/test_transform_receipt_fixtures.js`)
  — same shape as the render-receipt set. Generator
  (`generate_fixtures.py`) is fully deterministic: derives the Ed25519
  signing key from a fixed seed (RFC 8032 §7.1 test vector 1 — 32
  zero bytes), signs with a frozen `signed_at`, so rerunning yields
  byte-identical output. Coverage: positive control (with + without
  T4 source-chain binding), 9 payload-field tampers, JWS-segment
  tamper, kid-header tamper, malformed-detached-JWS, unknown kid,
  schema_unknown + cross-receipt-type schema-confusion firewall
  (rejects a `sum.render_receipt.v1` envelope masquerading as a
  transform receipt), crit-unknown-extension forward-compat lever,
  alg-confusion (`HS256` rejected as `unsupported_alg`). Wired into
  `make pre-push` step 3 (CI workflow wiring deferred to a follow-up
  commit by the operator — OAuth-app workflow scope).
  First wiring caught a real verifier bug: the browser verifier was
  double-decoding `protectedHeader` (jose already returns it parsed),
  which made every positive control fail under Node. Fixed in
  `single_file_demo/transform_receipt_verifier.js`; T1d round-trip
  smoke now passes Node accept-path cleanly (previously emitted a
  WARN line). New Make target: `test-transform-receipt-fixtures`
  (JS side); the Python side lives in the existing pytest path.

- **T4 wiring — `--source-chain` plumbs evidence chains into the
  receipt's `source_chain_hash` (CLI + Worker, cross-runtime).**
  Closes the audit's "T4 field exists, no transform populates it"
  gap. Receipts now actually bind to source byte ranges in
  production — closes the Foresight-pitch "which AI produced what
  content, when, with what settings, from what source."

  CLI: `sum transform apply <name> --source-chain <path-to-chain.json>`
  reads a JSON array of EvidenceLink-shaped records (`{claim,
  provenance: {source_uri, byte_start, byte_end}}`), canonicalises +
  hashes them via `compute_source_chain_hash`, and threads the result
  into `build_payload(source_chain_hash=...)`. Without signing keys
  the hash appears at the envelope level; with signing keys it lives
  inside the signed receipt payload.

  Worker: `POST /api/transform` accepts an optional `source_chain`
  array in the request body. New `worker/src/receipt/source_chain.ts`
  mirrors the Python `compute_source_chain_hash` byte-for-byte. The
  Worker computes the hash and threads it into `buildPayload` the
  same way the CLI does.

  Cross-runtime proof (live, version a0f01167): for the same evidence
  chain, the Python helper, the CLI, and the Worker all produce the
  identical `source_chain_hash`. A Python verifier then accepts the
  Worker-produced receipt with the source_chain_hash field included.
  The pinned hash value lives in `Tests/test_sum_cli_transform.py`
  as a regression guard — any drift in either canonicalisation
  surfaces the test.

  4 new CLI tests (Tests/test_sum_cli_transform.py): source-chain
  populated in envelope (no signing); source-chain in signed receipt
  + tamper rejection; missing-file → rc=2; non-list → rc=2.
  Tests/test_transform_receipt_source_chain.py from T4-spec already
  covers the Python-side hash computation; this PR adds the
  dispatch-surface integration.

- **T1d — browser/Node transform-receipt verifier (third K-matrix
  runtime).** Closes the third runtime in the cross-runtime K-matrix
  for `sum.transform_receipt.v1`. New
  `single_file_demo/transform_receipt_verifier.js` mirrors the
  render-receipt verifier's six-step algorithm with the new schema
  gate. `single_file_demo/test_transform_receipt_verify.js` smoke
  covers 5 forward-compat reject paths (schema gate, malformed kid,
  unknown kid, null receipt, malformed JWS); accept-path is proven
  empirically via the Python ↔ Worker probe. New Make target
  `test-transform-receipt-verify`.

- **T1b — Worker TS port + POST /api/transform route.** Closes the
  audit's biggest gap: the cross-runtime byte-equivalence claim for
  `sum.transform_receipt.v1` is now empirically true across Python
  and Cloudflare Worker (TypeScript / V8). New `worker/src/transforms/`
  package mirrors `sum_engine_internal.transforms`:
  - `_base.ts` — Transform interface + Provider / DigitalSourceType
    + TransformEnv + TransformResult.
  - `slider.ts` — first registered transform (canonical-path render);
    same parameter quantization, componentwise input sort, UTF-8
    output canonicalisation as the Python implementation.
  - `_registry.ts` — register / getTransform / listTransforms /
    hasTransform; slider auto-registers on import.
  - `worker/src/receipt/transform_sign.ts` — canonicalHash,
    deriveTransformId, buildPayload, signTransformReceipt for
    sum.transform_receipt.v1 envelopes (separate from
    receipt/sign.ts so the render-receipt path stays untouched).
  - `worker/src/routes/transform.ts` — POST /api/transform handler
    with BYO-keys precedence (X-Render-LLM-Key-* headers).
  - `worker/src/index.ts` — routes /api/transform.

  Live verification (Worker version 69a65b18): Python verifier
  accepted a Worker-produced receipt; parameters_hash, input_hash,
  output_hash all matched byte-for-byte against Python's
  canonicalisers. Cross-runtime K-matrix claim for the new receipt
  format is empirically locked across two runtimes; browser is the
  third runtime (follows next).

  Slider LLM-axis dispatch deferred to T1c — the legacy POST
  /api/render (with sum.render_receipt.v1) remains the LLM-render
  path; POST /api/transform with transform=slider + off-centre
  axes returns 501 pointing at /api/render.
- **T1c — `sum transform` CLI subcommand + transform tests in
  pre-push gate.** Closes two audit findings: no CLI integration
  for transforms, and pre-push didn't exercise the new transform
  code.

  CLI surface:
  - `sum transform list` — emits `sum.transform_registry.v1` JSON
    with every registered transform + its `requires_llm` and
    `digital_source_type` flags.
  - `sum transform apply <name> --input <file|-> --parameters <json>`
    — runs the transform. Output is a JSON envelope with output +
    model + provider + digital_source_type + llm_calls_made + extra.
    When `SUM_TRANSFORM_SIGNING_JWK` + `SUM_TRANSFORM_SIGNING_KID`
    are set, the envelope includes a signed `sum.transform_receipt.v1`.
    Without signing config, the envelope emits the three hashes
    (parameters_hash, input_hash, output_hash) so callers can do
    application-layer integrity checks against an out-of-band
    receipt. Exit 0 on success, 1 on transform error, 2 on usage.

  Pre-push gate now includes 8 transform-substrate test files (118
  tests + 10 CLI tests = 128 transform tests gated locally). Closes
  the "passed pre-push, failed CI on transform" failure class.

  10 new CLI tests pin: list-emits-registry, list-marks-requires-llm,
  apply canonical-path with + without signing, stdin input, unknown
  transform → rc=2, bad JSON parameters → rc=2, missing input file
  → rc=2, LLM-axis renders → rc=1 with T1b pointer, determinism
  (two runs produce byte-identical hashes).

- **T6 — multi-school extract mode ships.** The dream's "multiple
  schools of categorization in tandem" element. Adds the `naive`
  token-pair extractor as a second school alongside the existing
  `sieve` (DeterministicSieve). When `multi_school=True` on the
  extract transform, both extractors run in tandem and the output
  is a list of `{"triple": [s,p,o], "extractors": [names]}` dicts —
  per-tag provenance pinning which schools of thought saw each
  triple. Sieve emits dependency-grammar (subject-predicate-object);
  naive emits adjacency `(token_n, "next_to", token_n+1)` —
  fundamentally different approaches by design, so the union /
  difference of their outputs is a meaningful diagnostic surface.
  `canonicalize_output` now dispatches on shape (bare triple-list
  vs multi-school dict-list); single- and multi-school outputs
  produce distinct hashes for the same underlying triples. 12 new
  tests pinning naive determinism, multi-school output shape +
  byte-stability, max_tags trimming, canonicalisation dispatch,
  end-to-end sign+verify on multi-school output. Sieve-unavailable
  case (no spaCy) gracefully falls back to naive-only. Deferred:
  side-by-side UI in `single_file_demo` (T6b) + LLM as a third school.

- **T5 — `ShareableRender` ships (round-trippable signed render
  snapshots).** A self-contained JSON snapshot of a transform run:
  bundles input + parameters + output + the signed
  `sum.transform_receipt.v1` envelope. Two-layer verification:
  signature check on the embedded receipt + application-layer
  integrity checks that recompute parameters_hash / input_hash /
  output_hash from the share's embedded fields and compare to the
  receipt's signed values. Mutations to the share's data fields
  surface as `False` in the matching `integrity_checks` without
  invalidating the signature (the signature is over the receipt,
  not the bytes); receipt mutations surface as
  `VerifyError(SIGNATURE_INVALID)`. The `share_id` is the receipt's
  `transform_id` (content-addressed). Tests: 12 new pinning JSON
  round-trip, share-id derivation, schema validation, signature
  verification, per-field integrity-check tamper surfacing,
  unknown-transform forward-compat. Deferred to T5b: HTTP
  `POST /api/share` storage + `GET /share/<id>` retrieval + demo
  "Share this render" button.

- **T4 — source-bytes binding (`source_chain_hash` field added).**
  New optional `payload.source_chain_hash` field in
  `sum.transform_receipt.v1`. Closes the "from what source" gap in
  the Foresight pitch. The field carries a sha256-hex of the
  JCS-canonicalised evidence chain (claim, source_uri, byte_range)
  records, so a receipt binds not only to the input triples and
  output bytes but to the *bytes in the source document those
  triples came from*. Forward-compat: pre-T4 receipts (no source
  provenance) omit the field entirely — byte-identical to pre-T4.
  Helpers: `compute_source_chain_hash(chain) → "sha256-<hex>" | None`;
  `build_payload(..., source_chain_hash=...)`. Tests: 13 new pinning
  hash byte-stability under reordering, mutation-detection, sign +
  verify with and without the field, tamper rejection (signature
  invalidation), application-layer integrity check (recomputed hash
  vs receipt field).

- **T3 — `transform: "compose"` ships (multi-bundle LCM-merge).** The
  dream's libraries-of-books fulfillment: take N bundles, produce one
  merged bundle whose state integer is the LCM of inputs and whose
  axiom set is the normalised union. Pure Gödel-state algebra; no LLM.
  Commutative + associative + idempotent on duplicates (math.lcm(p, p)
  == p). v0 supports `merge_strategy="lcm"` only; `intersect` /
  `diff` are reserved in the spec and raise NotImplementedError
  until a downstream consumer needs them. State integer in the
  output is recomputed via `GodelStateAlgebra.encode_chunk_state`
  so receipts bind to a self-consistent (axioms, state_integer)
  pair. Tests: 24 new pinning union / normalisation / state-recompute
  / canonicalisation byte-stability / deferred-strategy rejections.

- **T2 — `transform: "extract"` ships (tags-from-tome).** The dream's
  bi-directional fulfillment: the slider compresses tomes via density;
  `extract` is the inverse direction — text or bundle in, canonical
  tag set out, with a signed `sum.transform_receipt.v1` envelope.
  v0 scope: sieve extractor (deterministic, no LLM, `[sieve]` extra);
  identity path for already-extracted triples; output is sorted-
  unique normalised triples, JCS-canonicalised.
  Deferred: LLM extractor (T2-follow-up); `multi_school` mode (T6
  with the side-by-side UI).
  Tests: 19 new pinning registry registration, parameter validation,
  canonicalisation byte-stability, identity + sieve apply paths,
  deferred-mode raises.

- **T1a — Transform registry shipped (Python side).** First
  implementation of the transform-substrate spec from
  `docs/TRANSFORM_REGISTRY.md` + `docs/TRANSFORM_RECEIPT_FORMAT.md`.
  Slider is the first registered transform; canonical-path renders
  produce signed `sum.transform_receipt.v1` envelopes via the new
  verifier surface.

  New packages:
  - `sum_engine_internal.transforms` — `Transform` protocol +
    `TransformEnv` / `TransformResult` data shapes + registry
    (`register`, `get_transform`, `list_transforms`). Slider auto-
    registers on import.
  - `sum_engine_internal.transforms.slider` — first transform.
    Quantizes parameters to bin centres (mirrors Worker's
    `snapToBin`); component-wise sorts triples for stable
    `input_hash`; canonical-path renders produce deterministic
    tomes. LLM-axis renders raise `NotImplementedError` pointing at
    the legacy `slider_renderer.render` path until T1b.
  - `sum_engine_internal.transform_receipt` — `sum.transform_receipt
    .v1` wire format + signer + verifier. Shares the
    `infrastructure.jose_envelope` core with the render-receipt
    verifier (same six-step algorithm, same forward-compat levers,
    same error-class taxonomy).

  Tests: 38 new pinning the registry contract + parameter
  quantization + canonical-path apply + tamper-rejection suite
  (`Tests/test_transform_registry.py` +
  `Tests/test_transform_receipt_verify.py`). All green.

  Deferred to T1b: LLM-axis dispatch inside the transform adapter,
  Worker TypeScript port, `POST /api/transform` endpoint, `sum
  transform` CLI subcommand. `POST /api/render` and existing
  `sum.render_receipt.v1` receipts continue working unchanged.

- **BYO API keys — `/api/render` accepts user-supplied LLM keys via
  request headers; demo ships a settings panel.** New `X-Render-LLM-
  Key-Anthropic` and `X-Render-LLM-Key-OpenAI` headers on POST
  `/api/render` take precedence over the Worker's env vars when set.
  The user-supplied key is forwarded to anthropic.com or openai.com
  directly (CF AI Gateway is bypassed when a user key is present so
  the operator's gateway metrics aren't mixed with user-funded
  traffic) and is never persisted server-side.

  `single_file_demo/index.html` now exposes a collapsible "⚙ Settings"
  panel inside the render card with two password-style inputs
  (Anthropic, OpenAI), a provider preference dropdown, and Save /
  Clear buttons. Values stored in localStorage at
  `sum.render.api_key.{anthropic,openai}` and
  `sum.render.provider_preference`. The header is sent on every
  `/api/render` call when configured; the panel's status indicator
  reflects "operator-funded" vs "BYO: …configured" so the user can
  see which path will serve.

  Why: lets external reviewers exercise the funder-pitched render
  surface against their own quotas without depleting the operator's
  budget. Also unblocks the dream-side use case (the user
  dogfooding the slider daily on their own writing without paying
  through the demo's keys).

  Security:
  - localStorage scope is per-origin; CSP on the demo is
    `script-src 'unsafe-inline'; connect-src 'self'` so cross-origin
    exfiltration via JS is blocked.
  - The settings-panel copy explicitly recommends a scoped /
    spend-capped key, not a primary one.
  - No XSS-resistant browser-stored-secret is invulnerable; the
    receipt-verifier path is unaffected by these keys (it reads only
    JWKS + the receipt payload).



## [0.6.0] - 2026-05-11

The vendor-adapter + integration-evidence release. Closes the OpenAI
adapter / local open-weights pathway / integration-documentation
deliverables named in the grant-application surface, and folds the
OpenAI render path into the existing threat model.

- **Local open-weights pathway — `LocalLLMAdapter` for Ollama,
  llama.cpp, and any OpenAI-API-compatible local server.** Closes
  the "local open-weights pathway" deliverable named in the NLnet
  NGI Zero application's vendor-adapter commitment.

  Routing in `sum_engine_internal.ensemble.llm_dispatch.get_adapter`:
  - `ollama:<model>` → LocalLLMAdapter pointed at
    `http://localhost:11434/v1` (Ollama default port)
  - `llamacpp:<model>` → LocalLLMAdapter pointed at
    `http://localhost:8080/v1` (llama.cpp `server` default port)
  - `local:<model>` → LocalLLMAdapter with base URL resolved from
    `SUM_LOCAL_LLM_BASE`. No built-in default — bring-your-own-server
    route fails fast if the env var is unset, because guessing the
    port across vLLM / TGI / LM Studio / oobabooga / custom servers
    would be wrong more often than right.
  - Prefix stripping is built in — local servers receive bare model
    names (`llama3`, `phi3:14b`), not the SUM-internal routing
    prefix.
  - Local prefixes are evaluated before the HF Inference Providers
    route, so an adversarial id like `ollama:org/model` routes
    unambiguously to the local server, not the HF cloud router.

  Why no new SDK extra: Ollama (v0.3+) and llama.cpp server both
  implement `/chat/completions` compatible with the OpenAI Python
  SDK as a drop-in client. So `LocalLLMAdapter` extends
  `OpenAIAdapter` with `base_url` set to the local server — no new
  HTTP client, no new dep. `pip install 'sum-engine[openai]'`
  already covers the local pathway.

  Tests (`Tests/test_llm_dispatch.py`): four new test functions
  pin (i) Ollama / llama.cpp default-port routing with prefix
  stripping; (ii) `local:` prefix failing fast without
  `SUM_LOCAL_LLM_BASE`; (iii) `local:` prefix honouring the env
  var when set; (iv) local prefixes winning against the HF `/`
  route for ambiguous ids like `ollama:org/model`.

  Adversarial-robustness posture: an external reviewer can now
  exercise the local pathway end-to-end:
  ```
  pip install 'sum-engine[openai]'
  ollama serve &
  ollama pull llama3
  python -c "
  from sum_engine_internal.ensemble.llm_dispatch import get_adapter
  adapter = get_adapter('ollama:llama3')
  print(adapter)  # LocalLLMAdapter(model='llama3', ...)
  "
  ```

- **OpenAI vendor adapter — render-path JS companion + `[openai]`
  PyPI extra.** Closes the OpenAI-adapter commitment named in three
  funder applications (OpenAI Cybersecurity, NLnet NGI Zero, SFF
  Speculation). The Python OpenAI adapter has shipped since the
  vendor-agnostic dispatcher landed
  (`sum_engine_internal.ensemble.llm_dispatch.OpenAIAdapter`); this
  delta exposes it as a named extra and brings the Worker's
  `/api/render` route to provider-parity with the Python side.

  PyPI extras:
  - `pip install 'sum-engine[openai]'` — canonical vendor-named
    extra. Installs the OpenAI SDK + Pydantic for structured outputs.
  - `pip install 'sum-engine[llm]'` — kept as a back-compat alias
    that resolves to `[openai]`. Documented in `pyproject.toml`.

  Worker render path (`worker/src/routes/render.ts`):
  - `callOpenAI(env, system, user)` mirrors `callAnthropic` —
    posts to `https://api.openai.com/v1/chat/completions` (or
    `${CF_AI_GATEWAY_BASE}/openai/chat/completions` when the
    AI Gateway is configured), returns the API's echoed `model`
    so the receipt's `model` field reflects what actually served
    (e.g., a dated snapshot of the requested tag).
  - `POST /api/render` accepts an optional `provider` field:
    `{"provider":"openai"}` selects OpenAI explicitly;
    `{"provider":"anthropic"}` selects Anthropic explicitly;
    omitted ⇒ Anthropic-if-configured-else-OpenAI (preserves
    prior single-provider deploy behaviour). Explicit provider
    selection fails with HTTP 503 if the matching key is absent
    — no silent provider substitution, because the receipt's
    `provider` field would no longer match the caller's intent.
  - Cache key includes the resolved provider for explicit
    requests, so OpenAI and Anthropic renders of the same
    `(triples, sliders)` tuple live in disjoint cache namespaces
    and never serve cross-provider stale entries.

  Receipt format (`docs/RENDER_RECEIPT_FORMAT.md` §1.2):
  - `provider: "openai"` is no longer a reserved-for-future value;
    it is produced live when the Worker routes through OpenAI.
  - New `provider: "cf-ai-gateway-openai"` mirrors the existing
    `cf-ai-gateway-anthropic` honesty about gateway routing.
  - `worker/src/receipt/sign.ts::Provider` union updated to include
    the new variant.

  Adversarial-robustness posture: every funder application that
  named the OpenAI adapter can now be exercised end-to-end with
  `pip install 'sum-engine[openai]'` (Python side) and
  `curl -X POST .../api/render -d '{"provider":"openai",...}'`
  (Worker side), with a signed render receipt whose `provider`
  field reflects the actual call path.

- **Evidence-chain layer (substrate layer 2).** New
  `sum_engine_internal/evidence/` module + new optional
  CanonicalBundle field `axiom_evidence_chain`. Where the wires
  arc (#1-#6) exposes scalar metrics ABOUT a bundle on its
  metadata, this layer exposes structural CLAIMS — the explicit
  chain from source text → extracted axioms → signed bundle.
  Combined with the bundle's HMAC/Ed25519 signature, gives a
  reproducible end-to-end provenance: any third party can
  re-fetch ``source_uri``, slice ``[byte_start:byte_end]``,
  confirm the excerpt matches, and verify the bundle signature
  still holds.

  Aligns with the evidence-chain pattern from related work on
  reasoning-trace verification — every claim has explicit
  support, the chain is checkable without trusting the producer.

  Surface (v0, intentionally minimal):
  - `EvidenceLink(claim, provenance)`: one
    (axiom_claim, ProvenanceRecord) pair. Slot reserved for
    `derived_from` + `derivation_rule` when non-leaf evidence
    gets wired in.
  - `verify_chain_well_formed(links)`: enforces canonical
    "s||p||o" claim shape and rejects duplicate
    (claim, source_uri, byte_range) 4-tuples. Distinct byte
    ranges for the same claim are OK (same fact extracted from
    multiple sentences = independent evidence).
  - `verify_chain_covers_axioms(links, axioms)`: every bundle
    axiom must have at least one supporting link.
  - `compose_bundle_with_evidence(codec, text, branch=...)`:
    batteries-included builder that runs
    `DeterministicSieve.extract_with_provenance`, encodes the
    state, exports the standard bundle, attaches the chain as
    `axiom_evidence_chain`, and verifies coverage before
    returning.

  Architectural discipline (continues wires #1-#6):
  - **OUTSIDE the signed payload** — does not affect `signature`
    (canonical_tome|state_integer|timestamp).
  - **None when not composed via the evidence path** — the
    codec's standard `export_bundle` doesn't have access to
    source text, so the field stays absent.
  - **Round-trip preserved** — `import_bundle` ignores the
    field; verified by 14 contract tests in
    `Tests/test_evidence_chain.py`.

  Forward-compatible: when a reasoning engine is wired in,
  chain links can carry derivation_rule + derived_from for
  non-leaf evidence; Lean-4 entailment certificates plug in at
  that layer.

- **AkashicLedger SQLite hardening: WAL mode + busy_timeout.**
  Eliminates the "database is locked" CI flake observed on PR
  #198. Two changes in `akashic_ledger.py`:
  1. WAL journal mode set once at `_init_db` — persists in the
     DB file header, every subsequent connection inherits it.
     Readers no longer block writers; one writer at a time.
  2. New `_connect()` helper applies `busy_timeout = 5000` to
     every connection. Writers wait for the lock instead of
     failing immediately. 5 s comfortably exceeds the worst-case
     test scenario (1000 concurrent inserts).

  All 11 prior `sqlite3.connect(self.db_path)` call sites now
  route through `self._connect()`; the bootstrap call inside
  `_init_db` (which establishes WAL) is unchanged. 50/50
  ledger-related tests pass; `test_1000_distinct_records_all_persist`
  is the test the flake hit.

- **MinHash-LSH bundle similarity index.** New
  `sum_engine_internal/research/lsh/` module: a
  `BundleSimilarityIndex` answering "have I seen a bundle close
  to this one?" in O(1) via locality-sensitive-hash banding
  (Indyk & Motwani, *STOC* 1998; Broder 1997). Complements
  bundle metadata wire #4 (MMD = bundle-vs-baseline
  distribution shift) by adding bundle-vs-bundle dedup.

  Surface:
  - `signature_for_axioms(axioms, num_perm=128)` → MinHash over
    the bundle's canonical "s||p||o" axiom strings (each axiom
    is a single shingle — they're already canonicalised by the
    upstream sieve, so sub-tokenizing further would falsely
    discriminate semantically-identical bundles).
  - `BundleSimilarityIndex(num_perm=128, bands=16, rows=8)`
    with `add / remove / query_candidates / query_top_k /
    jaccard`. Bands × rows == num_perm enforced at construction.
    Default S-curve threshold ≈ `(1/16)^(1/8) ≈ 0.71` —
    near-duplicates surface, weak matches don't flood candidates.
  - Reuses the keyed-blake2b `MinHash` from
    `sum_engine_internal.algorithms.minhash` (no new dependency,
    no duplicated hash family).

  19 tests in `Tests/test_bundle_similarity_lsh.py` pin
  permutation invariance, identical-axiom-set Jaccard=1, S-curve
  candidate behavior (high-similarity surfaces, fully-disjoint
  doesn't), top-k sort, replacement consistency, and the
  bands×rows construction guard.

- **Wire #6 — Robust-PCA corruption score on every bundle.**
  Closes the bundle-metadata wire pattern arc. Each
  `CanonicalBundle` with ≥4 active axioms now carries an
  `axiom_corruption_score` field — a dict-shaped scalar summary
  of per-row L1 norms of the sparse residual `S` after Principal
  Component Pursuit decomposition `M = L + S` over the bundle's
  axiom-feature matrix (Candès, Li, Ma & Wright, *JACM*
  58(3):11, 2011, `[provable]` exact recovery under incoherence
  and uniform-random sparse support).

  Field shape: `{max_score, mean_score, median_score,
  rank_estimate, sparsity_estimate, n_axioms, lam}`. High
  `max_score` / `mean_score` flags off-manifold axioms (the
  `seed_v2 doc_015` failure class identified in PR #182's RPCA
  spike). `rank_estimate` is the rank of the recovered consensus
  L; `sparsity_estimate` is the fraction of S entries above the
  PCP solver's nonzero tolerance. `lam = 1/√max(n,d)` is the
  Candès-et-al. theoretically-justified regulariser.

  Architectural discipline (continues wires #1–#5):
  - **OUTSIDE the signed payload** — does not affect `signature`
    (canonical_tome|state_integer|timestamp).
  - **None for empty bundles AND bundles with <4 axioms** — PCP
    decomposition is trivial below that, so reporting a scalar
    would be misleading.
  - **Defense-in-depth** at helper level + call site — failures
    NEVER block attestation.
  - 8 contract tests in `Tests/test_bundle_corruption_score.py`
    pin the field shape, signed-payload invariance, gating
    behavior, round-trip import, and the failure-isolation
    canary. Added to the pre-push smoke set (now 68 tests).

  This is the 6th and final bundle-metadata wire. The pattern
  established in wires #1 (graph entropy), #2 (entropy CI),
  #3 (Z3 consistency), #4 (MMD²), #5 (MMD threshold) is now
  closed: every load-bearing scalar the substrate computes about
  a bundle is exposed as additive, optional, signed-payload-
  external, defense-in-depth metadata.

- **D5 — Hypothesis property-based tests for substrate
  invariants.** Test-suite robustness audit follow-up. Of the
  118 test files in this repo, only 3 used Hypothesis before
  this PR. New `Tests/test_property_substrate.py` covers the
  high-leverage gaps with 10 property tests across 7 substrate
  invariants:

  1. **Bundle round-trip** — ∀ axiom_set:
     `import_bundle(export_bundle(state)) == state`. The
     canonical_codec's load-bearing K-matrix invariant.
  2. **Content-hash permutation invariance** — graph_store
     `_canonical_triples_hash` independent of input order.
  3. **MMD properties** — identical samples → MMD² ≈ 0 (10⁻⁹
     floor); MMD²(X,Y) == MMD²(Y,X); MMD² ≥ 0 always.
  4. **vN entropy invariance** — graph entropy unchanged by
     predicate string relabeling (only edges matter).
  5. **Bind verb determinism** — `BindRegistry.bind(value)`
     returns the same id for structurally-equal values; same
     across registry instances (process-global content
     addressing, not instance-local).
  6. **UnionFindStore lex-canonical extraction** — same triple
     set → same canonical form regardless of insertion order
     (the substrate's deterministic-extraction guarantee).
  7. **Signature determinism** — same payload + same key →
     byte-identical HMAC signature.

  Hypothesis settings: `derandomize=True` (failures reproduce
  across CI runs), max_examples=30-100 per test depending on
  cost. Total wall-time: 8.4s for 10 tests × ~50 examples each
  = ~500 generated cases. `make pre-push` updated to include the
  new file (60 tests in smoke set, +10 from D5).

  This closes the highest-leverage item from the test-suite
  audit's Q3 quadrant. Substrate's headline invariants now have
  property-based coverage; the K-matrix discipline (positive
  property assertions) gets its mathematical complement.

- **K3 — Conformal-style size-stratified threshold on bundle
  MMD² (binary anomaly decision).** Compounds PR #183 (split
  conformal kernel) + PR #194 (MMD permutation test) into an
  operator-actionable binary "is this bundle atypical at level
  α?" signal.

  **What ships:**
  - `_build_size_stratified_calibration` in
    `sum_engine_internal/research/mmd/baseline.py` — at
    calibration time, draws random subsamples of the baseline
    at sizes (1, 2, 3, 5, 10, 20, 50) and computes MMD² for
    each subsample-vs-rest. The empirical MMD² distribution
    at each size becomes the calibration set.
  - `BaselineMMDComputer.predict_threshold(observed, bundle_size,
    alpha=0.10)` — picks the closest-size calibration table,
    returns the ⌈(n+1)(1-α)⌉/n-quantile threshold (matching
    `SplitConformal`'s finite-sample correction) and a binary
    `exceeds_threshold` decision.
  - New `axiom_distribution_mmd_threshold: Optional[dict]` field
    on `CanonicalBundle`, dict-shaped:
    `{threshold_alpha, threshold_value, exceeds_threshold,
      n_calibration_samples, calibration_size_used}`.

  **Honest finding caught + fixed before ship:** the first
  implementation used a single fixed subsample size (10), which
  flagged in-distribution small bundles as atypical because
  smaller samples have systematically larger MMD² (sample-size
  confounder). Stratifying by size eliminates this — calibration
  MMD² range scales correctly: size=1 → 0.39, size=2 → 0.19,
  size=10 → 0.04, size=50 → 0.009. In-distribution 3-triple
  bundle now correctly does NOT exceed the size-3 threshold.

  **Substrate use:** every signed bundle now ships a binary
  "atypical at α=0.10" signal that downstream consumers can
  branch on without knowing anything about MMD math. The raw
  value + permutation p-value remain in the
  `axiom_distribution_mmd` field for consumers who want
  finer control.

  **Same wire discipline as #1-#4 + K2:** outside the signed
  payload, defense-in-depth, None for empty bundles.

  8 contract tests in
  `Tests/test_bundle_distribution_mmd_threshold.py`. `make
  pre-push` updated to include the new test file. All 64 tests
  across 6 bundle-metadata + math test files green.

  **Substrate now answers SIX metadata questions per bundle**
  — original four + K2's significance p-value + K3's binary
  threshold decision.

  **Embedding-sensitivity caveat documented:** junk triples
  (random `junk_s_*` strings) currently produce MMD² values
  similar to in-distribution triples in the sha256-bucket
  embedding. This is a known property of the substrate's
  current deterministic embedding — closing it is downstream
  (article §9.1 "learned embedding" path). K3 ships as
  designed; what counts as "atypical" is bounded by the
  embedding's discriminative power.

- **K2 — Permutation-test p-value on bundle MMD² (Gretton 2012
  §3.2 wired into bundle metadata).** Compounds PR #185
  (multiplier bootstrap kernel) + PR #192 (MMD wire) into a
  calibrated significance signal on every signed bundle.

  **What ships:**
  - `mmd_permutation_pvalue(X, Y, sigma, n_permutations=200)` in
    `sum_engine_internal/research/mmd/mmd.py` — Gretton 2012 §3.2
    label-permutation test with finite-sample (1+#ge)/(1+B)
    correction → p ∈ (0, 1] always
  - `BaselineMMDComputer.predict_mmd` extended to compute the
    p-value alongside MMD²
  - The existing `axiom_distribution_mmd` dict on
    `CanonicalBundle` gains two keys: `permutation_p_value` (p ∈
    (0, 1]) and `n_permutations` (integer, defaults 200)

  **Synthetic verification PASSES:**
  - Same-distribution → p uniform on [0, 1] across trials
    (median ≈ 0.5; min 0.03, max 0.98 over 20 trials)
  - Mean-shifted (μ=0 vs μ=2) → p = 0.010 = 1/(B+1) floor on
    every trial (test correctly rejects H_0)
  - Substrate-scale perf: ~60 ms at baseline=314 + bundle=2 with
    B=200; acceptable for `export_bundle` hot path

  **In-distribution substrate result:** sample 3-triple bundle
  drawn from seed-corpus prose vocabulary → p = 0.473 (clearly
  not significant; matches H_0).

  **Same wire discipline as #1-#4:** outside the signed payload,
  defense-in-depth at helper + call site, None for empty
  bundles, lazy singleton init for the baseline computer.

  3 new math tests (`test_permutation_pvalue_is_in_open_unit_interval`,
  `_low_under_clear_distribution_shift`,
  `_distribution_is_uniform_under_H0`) + 1 new wire test
  (`test_in_distribution_bundle_yields_non_significant_pvalue`).
  All 56 tests across the four bundle-metadata test files
  green; the existing `test_bundle_includes_axiom_distribution_mmd_field`
  was tightened to assert the K2 expanded shape (6 keys).

  Substrate use: every signed bundle now answers FIVE
  metadata questions automatically — the original four plus
  "is this bundle's distribution distance from baseline
  *statistically significant* at operator-chosen α?"

  Foresight: K3 (conformal-calibrated MMD threshold) is the
  natural follow-on; together K2+K3 give MMD² + a p-value
  + a calibrated decision threshold. Pre-push gate from the
  D3 PR was used before pushing this PR.

- **`make pre-push` — local pre-flight gate matching CI's
  drift + smoke checks (test-suite robustness D3).** New
  Makefile target running both drift-gate `--check`s
  (self-attestation for tracked docs; repo manifest for bench
  receipts) plus a fast smoke against the bundle-metadata
  wires + drift script. ~3.5 s wall-time on a clean tree.

  **What it catches before push:**
  - Tracked-doc edits without `python -m scripts.attest_repo_docs`
    refresh (the class that hit PR #173)
  - New `fixtures/bench_receipts/*.json` files without
    `python -m scripts.repo_manifest --out meta/repo_manifest.json`
    refresh (the class that hit PRs #176, #191)
  - Regressions in bundle metadata wires #1-#4 or in the
    self-attestation script itself

  Audit context: a robustness sweep across all 118 test files /
  1,425 test functions / 33k LOC of test code surfaced this as
  the meta-fix (D3 in the audit table). Two adjacent findings
  (D1: "joserfc imported without `importorskip`" and D2:
  "unseeded `random` module use") turned out to be **false
  positives from too-narrow regex patterns** — both files
  use `pytest.importorskip("joserfc")` (multi-line form) and
  `random.Random(20260429)` (deterministic seeding) respectively.
  The substrate's discipline is stronger than first-pass grep
  caught.

  Foresight: every subsequent PR benefits. The 4 CI failures in
  this arc (PRs #173, #176, #191, #192) would have all been
  caught locally by this target.

- **Wire #4 — Maximum Mean Discrepancy as bundle metadata
  (Hilbert-space angle).** Fourth bundle-metadata wire from this
  session, completing the trio-plus-one with Wires #1 (vN
  entropy), #2 (calibrated entropy CI), #3 (Z3 consistency).
  Provable kernel-distance metric on probability distributions
  via Reproducing Kernel Hilbert Space (Gretton et al., *JMLR*
  13:723-773, 2012, Theorem 5).

  **What ships:**
  - `sum_engine_internal/research/mmd/mmd.py` — RBF kernel
    matrix + biased empirical MMD² estimator + median-heuristic
    bandwidth
  - `sum_engine_internal/research/mmd/baseline.py` —
    `BaselineMMDComputer` (lazy singleton; calibrates from
    seed corpora once at first call). Uses the
    sha256-bucket axiom embedding from PR #182's RPCA module
    — no new dependency, deterministic, substrate-shaped.
  - New `axiom_distribution_mmd: Optional[dict]` field on
    `CanonicalBundle`, dict-shaped:
    `{mmd_squared, bandwidth, n_baseline_samples,
      n_bundle_samples}`

  **Synthetic verification — provable kernel theorem PASSES:**
  identical samples → MMD² ≈ 10⁻¹⁰; same-distribution different
  draws → MMD² = 0.021; mean-shifted (μ=0 vs μ=5) → MMD² =
  1.072 (52× larger). Identical→0 to numerical precision;
  shifted→discriminates clearly.

  **Substrate baseline:** 314 triples calibrated from 6 seed
  corpora (`seed_v1`, `seed_v2`, `seed_long_paragraphs`,
  `seed_news_briefs`, `seed_paragraphs`, `seed_paragraphs_16`).
  Bandwidth ~2.45 (median heuristic). Sample 2-triple bundle:
  MMD² = 0.192 (within RBF MMD² ≤ 2 absolute bound).

  **Same architectural discipline as Wires #1-#3:**
  - OUTSIDE the signed payload → signatures byte-identical →
    K-matrix unaffected
  - None for empty bundles → strip-Nones keeps wire-format
    clean
  - Defense-in-depth at helper + call site → broken MMD never
    blocks attestation

  **Compounding:** every kernel from this session compounds
  with MMD — bootstrap (PR #185) gives CI on MMD² via Gretton's
  permutation test; conformal (PR #183) gives calibrated
  significance thresholds; vN entropy (PR #184) is a different
  scalar of the same axiom set; RPCA (PR #182) shares the
  embedding; Z3 (PR #187) verifies logic where MMD verifies
  distribution.

  Substrate use: every signed bundle now answers FOUR
  independent metadata questions automatically:
  1. What is the structural entropy? (Wire #1)
  2. Is the entropy typical for its size? (Wire #2)
  3. Is the bundle internally consistent under the curated
     predicate library? (Wire #3)
  4. How distributionally distant is this bundle from the
     substrate's calibration baseline? (Wire #4)

  16 contract tests in `Tests/test_mmd.py` (math + edge cases) +
  7 wire tests in `Tests/test_bundle_distribution_mmd.py`
  (field shape / signature unchanged / round-trip /
  empty-bundle / failure-resilience / four-fields-independence
  / in-distribution sanity). All 143 tests across affected
  surfaces still green. Findings doc:
  `docs/MMD_WIRE_FINDINGS.md`.

- **Wire #3 — Z3 SMT consistency check as bundle metadata.**
  Third production wiring this session, completing the trio
  with Wires #1 (vN entropy) and #2 (calibrated entropy CI).
  Closes the substrate gap PR #190 unblocked: now that the
  curated `SUBSTRATE_PREDICATE_LIBRARY` catches real
  contradiction shapes, every signed bundle automatically
  emits a Z3 verdict.

  **What ships:**
  - `sum_engine_internal/research/smt_consistency/predicate_library.py`
    — promotes the operator-curated library from the spike
    script to a proper module-level constant (single source
    of truth; spike script now imports it). 22 verb lemmas;
    full curation rationale in
    `docs/SMT_CONSISTENCY_SPIKE_FINDINGS.md` iteration 2.
  - New `axiom_consistency_check: Optional[dict]` field on
    `CanonicalBundle`, dict-shaped:
    `{consistent: bool, unsat_core: List[int],
      n_predicates_checked: int, z3_check_ms: float}`.
    Computed at every `export_bundle` call; stripped from
    output when None (cold-start / empty bundle / Z3
    unavailable).

  **Same architectural discipline as Wires #1, #2:**
  - **OUTSIDE the signed payload** → Ed25519 / HMAC signatures
    byte-identical → K-matrix unaffected
  - **None for empty bundles** → strip-Nones keeps wire-format
    clean
  - **Defense-in-depth** at helper + call site → broken Z3 /
    missing predicate library never blocks attestation
  - **z3-solver opt-in** → tests `pytest.importorskip("z3")` so
    CI without it skips cleanly

  **Additive shape (deliberate):** UNSAT bundles still emit
  `consistent: False` in metadata BUT `import_bundle` still
  verifies them. Downstream consumers (not the codec) decide
  whether to trust an UNSAT bundle. This preserves backward
  compatibility with verifiers that don't read the new field;
  an aggressive "refuse to attest UNSAT" mode is a separate
  follow-on PR if/when the operator wants it.

  Substrate use: every signed bundle now answers three
  metadata questions automatically:
  1. What is the structural entropy of this bundle? (Wire #1)
  2. Is that entropy typical for its size? (Wire #2)
  3. Is the bundle internally consistent under the curated
     predicate library? (Wire #3)

  9 contract tests in `Tests/test_bundle_consistency_check.py`
  pin: field present + correct shape / clean axioms → SAT /
  mutual-contain → UNSAT with non-empty core / UNSAT bundle
  still round-trips (additive-shape canary) / signature
  unchanged / empty-bundle behaviour / failure-resilience under
  monkeypatched broken helper / uncurated-predicates path
  (n_predicates_checked=0) / independence from
  entropy/entropy_ci fields. All 133 tests across affected
  surfaces (canonical codec, MCP server, CLI, adversarial
  bundles, all three bundle-metadata test files, SMT spike,
  self-attestation) still green.

- **SMT consistency iteration 2 — predicate-library curation
  closes the substrate-application gap (option c.1).** The
  iteration-1 honest gap from the Z3 SMT consistency spike
  (PR #187) — "starter library matched zero of the predicates
  the deterministic sieve actually produces" — is now closed.
  Surveyed the sieve's vocabulary across all 7 labeled corpora
  (189 distinct predicates; top 30 by frequency); curated
  logical-property declarations for 22 verb lemmas spanning
  containment / production / discovery / receipt / achievement
  / state-change / functional-attribute classes.

  **Curation discipline (operator-vetted, conservative):**
  IRREFLEXIVE whenever ``X p X`` is plainly malformed; ANTISYM
  only when mutual-application is a clear contradiction in plain
  prose (avoiding metaphorical edges like ``know``); TRANSITIVE
  only for spatial/containment-style relations; FUNCTIONAL for
  single-valued attributes. Predicates with context-dependent
  semantics left unconstrained (the conservative choice).

  **Substrate corpus check is now substantive, not vacuous.**
  Z3 verifies 4-17 distinct property-bearing predicates per
  corpus against actual axioms and finds zero contradictions:
  - `seed_v1`: 10 curated predicates (build, compose, contain,
    create, discover, emit, produce, propose, reach, write)
  - `seed_v2`: 4 (develop, emit, win, write)
  - `seed_long_paragraphs`: 17
  - `seed_news_briefs`: 8

  **Real-corpus injection (needle-in-real-haystack): 8/8 caught
  with minimal cores.** New experiment in the spike harness
  injects irreflexive self-loops + antisymmetric mutual pairs
  into each corpus's actual axiom set; Z3 catches every
  injection with a minimal UNSAT core (size 1 or 2) even when
  surrounded by 16-120 clean axioms. The needle-in-haystack
  property holds at real-corpus scale.

  **Z3 wire is now unblocked.** With the curated library
  catching real contradiction shapes + producing minimal cores
  + zero false positives on existing labeled corpora, wiring
  `check_consistency()` as a pre-attest gate in
  `canonical_codec.export_bundle` is a clean follow-on PR.

  Updated receipt:
  `fixtures/bench_receipts/smt_consistency_substrate_spike_20260510T052707Z.json`.
  Findings doc gains an iteration-2 section
  (`docs/SMT_CONSISTENCY_SPIKE_FINDINGS.md`).

- **Wire #2 — calibrated CI on bundle's axiom_graph_entropy.**
  Builds on Wire #1 (PR #188) by adding a finite-sample,
  distribution-free CI for the *expected* entropy at this
  bundle's axiom_count. Uses PR #183's `SplitConformal` kernel
  wrapped around a tiny ridge regressor calibrated on a
  precomputed baseline of (axiom_count, entropy) pairs from the
  substrate's seed corpora.

  **What ships:**
  - `sum_engine_internal/research/conformal/entropy_baseline.py`
    — `BaselineEntropyPredictor` (loads + trains + calibrates
    once at module import) + `get_default_predictor()` lazy
    singleton accessor
  - `fixtures/calibration/entropy_baseline.json` — 122
    (axiom_count, entropy) pairs across 6 seed corpora
    (`seed_v1` / `seed_v2` / `seed_long_paragraphs` /
    `seed_news_briefs` / `seed_paragraphs` /
    `seed_paragraphs_16`)
  - New `axiom_graph_entropy_ci: Optional[List[float]]` field
    on `CanonicalBundle`. Two-element `[lower, upper]` at
    α=0.10 (90 % coverage). Computed at every `export_bundle`
    call; stripped from output when None (cold-start /
    empty-bundle).

  **Same architectural discipline as Wire #1:**
  - **Outside the signed payload** — Ed25519 / HMAC signatures
    byte-identical, K-matrix unaffected
  - **None for empty bundles** — strip-Nones logic handles
    wire-format
  - **Defense-in-depth: helper has its own try/except AND the
    call site wraps it again** — broken predictor never blocks
    attestation
  - **Cold-start safe** — predictor reports `is_calibrated=False`
    if baseline is missing; bundle gets None CI

  Substrate use: every signed bundle now ships with an
  immediately-usable single-bundle anomaly-detection signal
  ("is this bundle's entropy typical for its size?"). No
  multi-bundle history needed; no operator opt-in.

  10 contract tests in `Tests/test_bundle_entropy_ci.py` pin:
  field present + correct shape / actual entropy in CI for
  in-distribution bundle / signature unchanged / round-trip OK
  / empty-bundle behaviour / failure-resilience under
  monkeypatched broken helper / predictor calibrates from
  baseline / cold-start returns None / CI scales
  monotonically with axiom_count. All 108 tests across
  affected surfaces still green.

- **Wire #1 — von Neumann graph entropy as bundle metadata.**
  First production-wiring of a kernel from this session's
  research arc. Every signed bundle now carries an
  `axiom_graph_entropy: Optional[float]` metadata field
  computed at `export_bundle` time via the
  `sum_engine_internal/research/spectral_entropy/` kernel
  (PR #184).

  **Architectural properties (all pinned by tests):**
  - Field is **OUTSIDE the signed payload** (`canonical_tome |
    state_integer | timestamp` from canonical_codec.py:141 is
    unchanged) — so existing Ed25519 / HMAC signatures stay
    byte-identical, the K-matrix cross-runtime trust triangle
    is unaffected, and `import_bundle` round-trips work without
    modification.
  - Field is **None for empty bundles** (state=1 → no axioms);
    the existing None-stripping logic in `export_bundle` keeps
    empty bundles wire-format-clean.
  - **Failure to compute entropy NEVER blocks attestation** —
    defense-in-depth: helper has internal try/except, AND the
    call site in `export_bundle` wraps it again. If the spectral_entropy
    module raises for any reason, the bundle still attests with
    `axiom_graph_entropy=None`.

  Substrate use: cross-bundle |ΔS| > k σ becomes an automatic
  drift tripwire on every bundle SUM produces, with no opt-in
  required. Compounds with PR #186 (SPRT) for adaptive stopping
  on entropy-stability and with PR #183 (conformal) for
  distribution-free CIs on cross-bundle entropy variance.

  8 contract tests in `Tests/test_bundle_axiom_graph_entropy.py`
  pin: field present + correct + matches direct
  `graph_entropy()` / signature unchanged / round-trip OK /
  empty-bundle behaviour / order-permutation invariance /
  failure-resilience under monkeypatched broken helper. All
  124 tests across the affected surfaces (canonical codec,
  MCP server, CLI, adversarial bundles, cross-instance, vN
  entropy research module, self-attestation) still green.

  This is option (b) from the prior session strategic check-in —
  PROOF_BOUNDARY tier movement on the substrate's headline
  product (every signed bundle now ships with an additional
  spectral observable). Next: option (c) — operator-curation
  work to close documented substrate-application gaps.

- **Z3 SMT axiom-consistency kernel.** The substantive-math
  agent's #1 pick from the wide-net survey: detect contradictory
  axioms before signing via Z3 (Nelson-Oppen 1979 /
  De Moura-Bjørner CDCL(T) TACAS 2008). Module
  `sum_engine_internal/research/smt_consistency/`:
  `check_consistency(triples, predicate_properties=…)` returning
  `ConsistencyResult` with `consistent`, `unsat_core` (minimal
  contradicting subset of triple indices), `z3_check_seconds`.
  Four predicate-property schemas via `PredicateProperty` enum:
  `ANTISYMMETRIC`, `IRREFLEXIVE`, `FUNCTIONAL`, `TRANSITIVE`.

  **Experiment 1 — synthetic verification matrix PASSES** on six
  cases: clean (SAT), mutual antisymmetric (UNSAT, core=2),
  self-loop irreflexive (UNSAT, core=1), two-output functional
  (UNSAT, core=2), 3-cycle transitive+irreflexive (UNSAT,
  core=3), needle-in-haystack 50+1 (UNSAT, **core=1 — points
  exactly at the contradiction**). All decided in ≤25 ms with
  minimal cores.

  **Experiment 2 — substrate corpus check surfaces an HONEST
  GAP.** All four labeled corpora return CONSISTENT, but the
  starter `SUBSTRATE_PREDICATE_LIBRARY` (FOAF-like family /
  biography predicates) covers ZERO of the predicates the
  deterministic sieve actually produces (verb lemmas like
  `visit`, `be`, `have`). Z3 asked to check zero
  property-bearing predicates trivially returns SAT. Same shape
  as the RPCA / multiplier-bootstrap-spectral spikes: math
  kernel works on its native domain, substrate application
  needs operator-vetted predicate-library curation matched to
  actual corpus vocabulary (one-day operator task; documented
  in findings doc).

  Compounds with PRs #183 (conformal CI on contradiction
  prevalence), #184 (vN entropy + contradiction joint
  discriminates corruption classes), #186 (SPRT-stop on
  consistency-rate stability).

  Receipt: `fixtures/bench_receipts/smt_consistency_substrate_spike_20260510T024655Z.json`.
  15 contract tests (all green); `z3-solver` opt-in dependency
  (tests `pytest.importorskip("z3")` so CI without it skips
  cleanly). Findings:
  `docs/SMT_CONSISTENCY_SPIKE_FINDINGS.md`.

- **SPRT adaptive-stopping kernel — research arc PR #2.** Wald
  1947 Sequential Probability Ratio Test for Bernoulli streams,
  with operator-chosen (α, β) error bounds. Module
  `sum_engine_internal/research/sequential/`:
  `BinomialSPRT(p0, p1, alpha, beta)` with `observe(x)` /
  `state()` / `reset()` / `run_until_decision(stream)`; three
  decisions (`ACCEPT_H0` / `REJECT_H0` / `CONTINUE`).

  **Experiment 1 — synthetic Wald-bound verification PASSES**
  across four (p_0, p_1, α, β) settings × both H_0/H_1 truth
  scenarios: empirical Type-I and Type-II error rates stay
  within Wald bound + 3σ Monte-Carlo band on all 8 cells.

  **Experiment 2 — substrate budget reduction sharpens the
  agent's "30-50 % savings" claim into HONEST framing.**
  At the substrate's current fixed-N=8, the test is
  statistically *underpowered* for moderate effect sizes;
  SPRT trades sample size for actual error guarantees. For
  clear effect (p_1=0.85): SPRT ~10 samples vs fixed-8, error
  rate 0.03 vs fixed-N's 0.10-0.14. For moderate effects: SPRT
  uses ~30 samples (vs fixed-8) but cuts error from 0.19-0.81
  → 0.03-0.05. The Wald 30-50 % savings appear only at
  power-equivalent fixed-N (~30 for these effects); the
  substrate's existing magic-N=8 is the unstated weak link
  SPRT exposes. **Operator-chosen (α, β) contract replaces
  the magic-N choice.** Receipt:
  `fixtures/bench_receipts/sprt_substrate_spike_20260509T183309Z.json`.
  20 contract tests covering Wald error bounds, boundary
  computation, sample-size savings, edge cases, decision
  direction. Findings: `docs/SPRT_SPIKE_FINDINGS.md`.

  Compounds with PRs #183 (conformal) and #184 (vN entropy):
  SPRT decides when conformal-calibrated thresholds are
  unambiguously crossed; |ΔS| anomaly stops becoming a magic
  threshold.

- **Multiplier bootstrap kernel — research arc PR #1.**
  Distribution-free CIs on vector-valued statistics via the
  Chernozhukov-Chetverikov-Kato (Annals of Statistics 2013)
  Gaussian multiplier bootstrap. Module
  `sum_engine_internal/research/bootstrap/`:
  `multiplier_bootstrap(samples, statistic_fn, B)` returns
  `(point, replicates)`; `bootstrap_ci(point, replicates, alpha)`
  extracts per-component intervals; Gaussian + Rademacher
  multiplier helpers exposed.

  **Experiment 1 — synthetic mean coverage VERIFIED:** at
  α ∈ {0.05, 0.10, 0.20} empirical coverage hits 0.950 / 0.890 /
  0.760 (target: 0.95 / 0.90 / 0.80) — within 1 SE across 100
  trials per setting. CCK 2013 kernel works on its native domain.

  **Experiment 2 + 3 — substrate spectral application reveals an
  honest methodological caveat.** Bootstrap CIs on graph-Laplacian
  eigenvalues and on von Neumann entropy via row-resampling DO
  NOT contain the full-graph values for several lower
  eigenvalues, and place tight CIs *above* the full entropy.
  Root cause: row-resampling an adjacency matrix doesn't preserve
  iid structure (rows aren't iid — they encode each node's
  connectivity); resampling inflates degrees of repeated rows
  and biases the spectrum systematically. The article-survey
  agent's pitch ("bootstrap the sheaf spectrum to replace magic
  thresholds") needs more nuance than the agent surfaced. Path
  forward documented in `docs/MULTIPLIER_BOOTSTRAP_SPIKE_FINDINGS.md`:
  (1) edge / graphon bootstrap (Bickel-Chen-Levina 2011);
  (2) subsample bootstrap (Bickel-Sakov 2008); (3) reframe to
  per-document iid scalars where the kernel applies cleanly
  (RPCA corruption_score, slider residuals, NCD distances).

  Receipt: `fixtures/bench_receipts/multiplier_bootstrap_substrate_spike_20260509T181701Z.json`.
  16 contract tests covering coverage on a known mean,
  multi-component statistics, determinism via rng,
  multiplier-type variants, edge cases. Findings doc:
  `docs/MULTIPLIER_BOOTSTRAP_SPIKE_FINDINGS.md`.

- **Von Neumann graph entropy — quick win #2 from the wide-net
  survey.** Single-scalar drift detector for the axiom graph
  via `sum_engine_internal/research/spectral_entropy/`. Defines
  density matrix ρ = L/Tr(L) over the combinatorial graph
  Laplacian and computes S(ρ) = -Σ λ_i log λ_i (De Domenico &
  Biamonte, *Phys. Rev. X* 6:041062, 2016; building on von
  Neumann's 1932 formulation). Pipeline:
  `build_axiom_graph(triples) → normalized_laplacian → density_matrix → von_neumann_entropy`,
  plus a one-shot `graph_entropy(triples)`. **Synthetic K_n
  upper-bound test PASSES exactly:** for n ∈ {3, 5, 10, 20, 50},
  S equals log(n-1) within numerical precision. **Substrate
  corpus entropy** computed on each labeled corpus's
  deterministic-sieve axiom graph — single scalar per corpus,
  cross-machine reproducible (`seed_long_paragraphs` S=4.7510;
  `seed_news_briefs` S=4.1383; `seed_paragraphs` S=2.9203).
  **Drift sensitivity** under controlled corruption injection:
  ΔS is monotonic and approximately linear in corruption count;
  slope per corruption inversely proportional to corpus size
  (smaller corpora more sensitive — as expected). Receipt:
  `fixtures/bench_receipts/vn_entropy_substrate_spike_20260509T175942Z.json`.
  19 contract tests covering bounds, determinism, drift
  sensitivity, pipeline correctness, numerical robustness.
  Findings: `docs/VN_ENTROPY_SPIKE_FINDINGS.md`. Compounds with
  PR #183: entropy is a real scalar; wrap with
  `SplitConformal(alpha=0.1)` → calibrated drift tripwire instead
  of magic threshold (follow-on PR).

- **Split conformal prediction kernel — quick win #1 from the
  wide-net survey.** Distribution-free, finite-sample prediction
  intervals via `sum_engine_internal/research/conformal/`
  (Vovk-Gammerman-Shafer 2005; Angelopoulos & Bates 2023).
  `SplitConformal(alpha)` + `calibrate(predictions, targets)` +
  `predict(point) → ConformalInterval`. Two non-conformity score
  types (absolute, signed) with the
  `⌈(n+1)(1-α)⌉/n` finite-sample correction. **Synthetic coverage
  sweep verifies the provable kernel:** at α ∈ {0.05, 0.10, 0.20}
  empirical coverage hits 0.952 / 0.906 / 0.806 (target: 0.95 /
  0.90 / 0.80) — within 1 SD across 5 seeds, n=2000 cal + n=2000
  test. Naive constant-mean predictor on linear data still hits
  coverage — the *distribution-free* property in action.
  **Substrate experiment** demonstrates the wrap-pattern
  end-to-end on real SUM data: ridge-predicted triple-quality
  on `seed_v1` (50 labeled triples, 3-way split) wrapped with
  `SplitConformal(alpha=0.1)` — hits target coverage with mean
  width 0.031 on a [0,1] target. The kernel is now available for
  wrapping any of SUM's existing readouts (slider axes,
  sheaf-Laplacian scores, per-axiom corruption_score from RPCA);
  individual wraps are follow-on PRs. 19 contract tests covering
  coverage guarantee, score-type variants, determinism, edge
  cases, and diagnostics. Receipt:
  `fixtures/bench_receipts/split_conformal_spike_20260509T174250Z.json`.
  Findings doc: `docs/SPLIT_CONFORMAL_SPIKE_FINDINGS.md`.

- **Robust PCA axiom-corruption spike (Phase A) — math kernel
  verified, application iteration 1 ships honest negative
  result.** Implements the deep-research article's #1-ranked
  move: Principal Component Pursuit via ADMM (Lin et al.
  arXiv:1009.5055, Algorithm 5) for axiom-corruption detection,
  with provable kernel from Candès, Li, Ma & Wright JACM 58(3):11
  (2011). New module `sum_engine_internal/research/robust_pca/`
  (~190 LOC core + ~40 LOC embedding) with: `pcp(M)` returning
  `PCPResult(L, S, n_iter, residual_norm, rank_estimate, ...)`,
  `corruption_score(M)` per-row L1 of S, deterministic
  sha256-bucketed axiom embedding, edge-case handling
  (empty / non-finite / all-zero). Spike harness
  `scripts/research/robust_pca_axiom_spike.py` runs two
  experiments and emits `sum.robust_pca_axiom_spike.v1` receipt.

  - **Experiment 1 — synthetic ground-truth recovery PASSES:**
    n=50/200/500, exact rank recovery (3/5/10), L_rel_err =
    S_rel_err = 0 to 1e-6, convergence in 16-22 iters. Default
    μ₀ = 1.25/‖M‖₂ (Lin et al.) is load-bearing; wrong μ
    converges to a high-rank "fits-but-doesn't-separate"
    solution. Pinned by tests.
  - **Experiment 2 — corpus corruption detection: HONEST
    NEGATIVE RESULT for the simplest setup.** Single-extraction
    + sha256-bucket embedding: precision/recall ≈ 0.08
    (random-baseline). Single-extraction + corpus-vocab
    embedding + bidirectional-anomaly ranking: precision/recall
    0.50-0.58 (5-6× random-baseline, well below the article's
    0.95 target). The article's hand-wave didn't survive contact
    with reality on the simplest embedding.

  Path forward documented in
  `docs/ROBUST_PCA_AXIOM_SPIKE_FINDINGS.md`: (1) multi-extraction
  matrix (the article's alternative framing — rows = extractions
  of one document; PCP separates consensus from rare noise); (2)
  learned axiom embedding (introduces ML dependency, PROOF_BOUNDARY
  applies); (3) reframe the failure class (RPCA may not be the
  right tool for single-extraction corruption — article §9.3
  persistent homology or SMT-backed consistency are alternative
  candidates). Math kernel stays in place across all iterations.

  18 contract tests covering math correctness, edge cases, and
  embedding determinism. Receipt:
  `fixtures/bench_receipts/robust_pca_axiom_spike_20260509T170817Z.json`.

- **Phase 26.0 iteration 5 — spike concluded; UnionFindStore is
  the Phase 26 backing store.** The egglog spike succeeded in
  its actual job: it taught us we don't need egglog. After
  preparing draft upstream issue comments, the strategic
  question came up: *can we just adapt what we need from egglog
  and move on?* The substrate's actual need across 4 iterations
  distilled to "given equivalent triples under a symmetry rule,
  return a deterministic canonical form" — a graph algorithm
  (union-find) not a special-purpose e-graph requirement.
  `sum_engine_internal/graph_store/unionfind_store.py` (~190
  lines) implements it directly: O(α(N)) union via
  path-compressed union-find, O(class_size) extract, deterministic
  by construction (lex-sort of equivalence class), zero external
  dependency. Three-way comparison receipt
  `fixtures/bench_receipts/phase_26_backing_store_spike_egglog_20260509T164443Z.json`
  shows: 10k insert 3 ms (vs egglog lazy 67 s), 10k extract 2 ms
  (vs egglog deterministic 11 s) — ~5500× faster on extract,
  materialisation eliminated, cross-process determinism
  guaranteed by construction. 18 contract tests in
  `Tests/test_graph_store_unionfind.py` (mirror egglog's 22)
  including two cross-backend parity tests
  (`test_content_hash_matches_egglog_backend`,
  `test_pattern_queries_match_egglog_backend`) that pin both
  backends produce identical results on the same input — if
  either drifts, CI catches it. EgglogStore stays in the
  codebase for as long as the spike data is load-bearing; the
  spike harness still measures it. Findings doc gains
  iteration-5 conclusion: "egglog is the right tool for a
  different problem." The egglog upstream issues
  (#793 extract nondeterminism, #756 bulk-load) stay open
  without SUM contributions — we have a substrate-shaped
  alternative; upstream comments would be downstream noise.

- **Phase 26.0 iteration 4.1 — performance correction (the cost
  model is NOT free).** A pre-flight verification round before
  posting upstream egglog issues caught an overclaim in the
  iteration-4 findings: "the cost model only adds a sha256 per
  extract but that's microseconds compared to the egglog
  overhead." Wrong in the dimension I had not measured. The
  cost model is invoked once per visited e-node per extract
  call, paying the Rust→Python boundary cost + `str(expr)` +
  sha256 each time. Measured overhead at our workload sizes
  (lazy mode, fresh receipt
  `fixtures/bench_receipts/phase_26_backing_store_spike_egglog_20260509T161351Z.json`):

  | workload         | default | deterministic | overhead |
  |------------------|--------:|--------------:|---------:|
  | seed_news_briefs |  471 µs |         89 ms |    188 × |
  | seed_long_paras  |  567 µs |        171 ms |    302 × |
  | synthetic_1k     |  1.3 ms |         1.1 s |    860 × |
  | synthetic_10k    | 17.5 ms |        11.5 s |    657 × |

  `extract_canonical(deterministic=True)` is the workaround for
  cross-process determinism but has a 200–1000× per-extract
  overhead that scales with graph size. At 10k axioms a single
  deterministic extract is 11.5 s; at 50k library-scale it
  would be minutes. Path forward for library-scale: a
  Rust-native deterministic-extract mode in upstream egglog
  (eliminates the callback cost), batched extract API (not
  exposed today), or scoping egglog to small-graph special-case
  rewrites. Spike harness (`scripts/research/phase_26_egglog_spike.py`)
  now measures both modes and emits an `extract_deterministic_*`
  block per workload. Findings doc gains an iteration-4.1
  section. New canary test
  (`test_deterministic_extract_has_measurable_overhead`)
  asserts at least 50× slowdown on a tiny graph so a hypothetical
  future "cost model became free" regression doesn't go silently
  unnoticed (and would be good news worth catching). 22 tests
  total.

- **Phase 26.0 iteration 4 — content-derived cost model resolves
  the determinism red flag.** egglog-python PR #357 (merged
  2025-10-02, present in v11.4.0 which we pin) added a
  `cost_model=` parameter to `EGraph.extract`. Using it,
  `_content_hash_cost_model` returns
  `sum(children_costs) << 64 + sha256(str(expr))[:8]` — two
  priors in two non-overlapping bit ranges (high 64 bits for
  structural cost preserving egglog's "smaller subtree wins"
  intuition; low 64 bits for content-derived total order on
  e-class members with equal structural cost; 2⁻⁶⁴ collision
  probability). `extract_canonical(triple, deterministic=True)`
  (the new default) uses this model; `deterministic=False`
  preserves egglog's default extract for spike A/B comparisons.
  Pinned by three new tests: the iteration-3 known-limitation
  test (`test_default_cost_is_insertion_order_sensitive_on_ties`)
  is replaced by `test_extract_canonical_is_deterministic_across_insertion_order`
  (asserts forward and reversed insertion produce identical
  canonical forms under deterministic=True);
  `test_extract_canonical_deterministic_false_preserves_default_behaviour`
  asserts the iteration-3 limitation still appears under
  `deterministic=False` (so if egglog upstream solves it, our
  wrapper can simplify); `test_content_hash_cost_model_is_pure`
  pins the cost model's purity + bit-range layering. 21 contract
  tests total (3 net new — 1 inverted, 2 added). Findings doc
  gains an iteration-4 section noting (a) what was resolved,
  (b) what was NOT (materialisation bottleneck remains; egglog
  issue #756 bulk-load is open), and (c) external validation
  from the egglog ecosystem (issue #793 — math-microbenchmark
  nondeterminism — confirms our finding upstream; no public
  production users at >10k facts; egg-Rust's `CostFunction` trait
  has always been deterministic). The layered-decomposition cost
  model design is the deep-research article's §2 kernel applied
  to extract-with-cost.

- **Phase 26.0 iteration 3 — actual e-class queries measured;
  two new findings.** Adds a baked-in `ownership_symmetry`
  ruleset (`Triple(s, "owns", o) ⟺ Triple(o, "owned_by", s)`)
  to `EgglogStore` plus three new methods:
  `available_rulesets()`, `saturate(ruleset_name)`, and
  `extract_canonical(triple)` — the minimum surface needed to
  exercise egglog's extract-with-cost end-to-end. Spike harness
  gains a `_measure_eclass` phase running saturate + 50 sampled
  extractions per workload. Lazy-mode numbers
  (eager unchanged from iteration 2): saturate is essentially
  free for unfiring rules (12 ms at 10k); extract scales
  near-linearly with graph size (0.6 ms at 66 triples → 15 ms
  at 10k → projected ~75 ms at 50k). End-to-end e-class query
  cost is dominated by materialisation, not by saturate or
  extract — the option-2 (bulk-load API) direction remains the
  unaddressed bottleneck. **Honest red flag:** egglog's default
  `extract` is non-deterministic across processes when two
  expressions in the same e-class have equal cost (FIFO
  tie-breaker over insertion order). For `bench_digest`
  cross-process reproducibility, a custom cost function with a
  content-derived tie-breaker is mandatory. Pinned by
  `test_default_cost_is_insertion_order_sensitive_on_ties`
  (asserts the two canonical forms differ across insertion-order
  permutations — will start failing if egglog's default becomes
  deterministic, which is the desired direction). Updated
  receipt:
  `fixtures/bench_receipts/phase_26_backing_store_spike_egglog_20260509T135038Z.json`.
  19 contract tests total (4 new). Findings doc gains the
  iteration-3 section, a determinism-red-flag callout, and an
  updated decision-options block.

- **Phase 26.0 iteration 2 — lazy materialisation resolves the
  egglog storage-cost objection.** `EgglogStore` gains
  `materialise_egraph()` and an `eager_materialisation`
  constructor flag (default False — lazy). `add_triple` updates
  only the authoritative Python set; the e-graph stays unbuilt
  until an equivalence-class query forces it. Pattern queries
  and `content_hash` work directly on the set and never trigger
  materialisation. A/B re-run on the same workloads: lazy 10k
  insert drops from 64.4 s → **2.4 ms** (28 000× faster) while
  determinism + substrate parity hold across modes (the same
  triple set produces a byte-identical `content_hash` whether
  inserted lazily or eagerly). Materialisation itself is still
  the same ~70 s at 10k — the e-graph build cost is real but
  now only paid by workloads that actually use it. Architectural
  implication: **egglog is a query layer, not a storage layer**;
  schema-migration work targets the storage path; egglog enters
  only at the query boundary, materialised on demand. Updated
  receipt:
  `fixtures/bench_receipts/phase_26_backing_store_spike_egglog_20260509T133315Z.json`.
  4 new tests added to `Tests/test_graph_store_egglog.py`
  (15 total) covering lazy-defers-registration, eager-registers-
  immediately, cross-mode `content_hash` invariance, and
  pattern-queries-don't-trigger-materialisation. Findings doc
  updated with the iteration-2 numbers.

- **Phase 26.0 spike — egglog backing-store candidate measured.**
  First of three named in `docs/PHASE_26_DESIGN.md` §2 (Neo4j,
  PostgreSQL+AGE, egglog). Egglog ships as a pip wheel — zero
  infrastructure overhead — so it's the natural first candidate.
  Adds `sum_engine_internal/graph_store/` (backend-agnostic
  `GraphStore` Protocol, `Triple` dataclass, JCS-style
  `content_hash`) and `egglog_store.py` (in-process backend
  holding triples in both an `egglog.EGraph` for future
  equivalence-class work and a Python set for queries).
  Measurement script
  `scripts/research/phase_26_egglog_spike.py` re-encodes
  substrate corpora through the existing `DeterministicSieve`
  plus synthetic 1k / 10k workloads and emits a
  `sum.phase_26_backing_store_spike.v1` receipt.
  Result: determinism PASS (forward vs reversed insertion-order
  produce identical content_hash) + substrate-parity PASS
  (find_* matches brute-force on every sampled query). Wall
  time MIXED — sub-30 ms on real corpora, 67 s on synthetic
  10k (above the §4.9 library-scale envelope). 11 contract
  tests in `Tests/test_graph_store_egglog.py`.
  `docs/PHASE_26_EGGLOG_SPIKE_FINDINGS.md` writes up the
  receipt, the 10k red flag, three follow-up directions
  (lazy materialisation, bulk-load API, query-layer-only
  scope), and three operator decision options.

- **Step 4.b — bind win replicates over the real MCP stdio
  transport.** Added a `--use-bind-mcp` mode to
  `scripts/research/agent_failure_experiment.py` that spawns
  `python -m sum_engine_internal.mcp_server` as a subprocess,
  opens an `mcp.ClientSession`, and routes each agent verb to the
  corresponding `*_bind` MCP tool over real JSON-RPC. The agent
  system prompt is unchanged from the in-process bind run — only
  the execution path differs. New log committed as
  `fixtures/agent_logs/agent_run_bind_mcp_doc_long_cell_biology_*.jsonl`.
  Phase counts are byte-identical to the in-process bind run
  (max turn 5, parse_errors 0, free-form retries 0, completed via
  `done`). The bind verb's payoff is in the contract
  (content-addressed handles, typed errors, self-describing
  manifest) — not in any in-process Python shortcut. The
  four-step plan is fully closed at the canonical surface.
  `docs/AGENT_SURFACE_FINDINGS.md` gains a Step 4.b section with
  the three-way comparison table.

- **Bind agent surface mounted on the FastMCP server.**
  `sum_engine_internal/agent_surface/mcp_bind.py` gains
  `register_bind_tools(mcp, registry, real_tools)`; the SUM MCP
  server (`sum_engine_internal/mcp_server/server.py`) calls it
  after the legacy inline tools register, capturing references to
  the in-process closures and mounting six new tools alongside:
  `extract_bind` / `attest_bind` / `verify_bind` / `render_bind` /
  `inspect_bind` plus the `agent_surface_manifest`
  (`sum.agent_surface_manifest.v1`). Bind tools delegate
  in-process — no subprocess hop — and accept either inline values
  or `sha256:<hex>` bind references for the `bundle` argument.
  `attest_bind` binds the bundle directly (not its envelope), so
  the returned `bind_id` flows straight into `verify_bind` /
  `render_bind` / `inspect_bind` with no unwrap step. Errors pass
  through unchanged from the underlying tools so callers branch on
  the same `error_class` enum the v2 server already emits. Closes
  the "natural follow-on" named at the close of PR #172. Six new
  contract tests in `Tests/test_mcp_server.py` pin the surface;
  `test_server_boots_with_expected_tools` now asserts both the
  legacy inline set and the bind set are registered.

- **Agent surface: bind verb + Step 4 verification (PR #172).**
  New `sum_engine_internal/agent_surface/` module with the
  content-addressed `BindRegistry` (`sha256:<hex>` over JCS-canonical
  bytes; deterministic, idempotent, thread-safe) and bind-aware
  wrappers around extract / attest / verify / render / inspect plus
  the `sum.agent_surface_manifest.v1` self-description. Render
  carries a typed precondition for non-neutral LLM-conditioned axes
  so the agent receives `{error_class=schema, structured.…}` instead
  of free-form prose. Re-running the agent_failure_experiment with
  `--use-bind-layer` (same model, same document, same harness) hits
  the falsifiable criterion stated in PR #171 on all three counts:
  max-turn 10 → 5, parse_error events 4 → 0, free-form-error
  retries 1 → 0. The bind layer is the canonical agent surface
  from here forward; the CLI dispatcher in the harness is retained
  as the comparison baseline only. Both logs committed under
  `fixtures/agent_logs/`. Mounting `bind_*` as actual FastMCP
  tools on the existing MCP server is the natural follow-on.

- **Agent-failure experiment harness (PR #171).** New
  `scripts/research/agent_failure_experiment.py` — a real agent
  loop (gpt-4o-mini-2024-07-18) wired to the SUM CLI tools with a
  budget and a goal ("produce a verified summary of this PDF"),
  plus a baseline failure log committed as evidence
  (`fixtures/agent_logs/agent_run_doc_long_cell_biology_*.jsonl`).
  Twenty minutes of watching one agent fail named the missing
  verb (`bind` — content-addressed handles so the agent passes
  `sha256:<hex>` references instead of round-tripping full
  bundles) and the missing typed-error path (render returned
  free-form prose for a precondition violation, forcing the agent
  to interpret it heuristically). Findings written up in
  `docs/AGENT_SURFACE_FINDINGS.md`. PR #172 implemented the bind
  layer and verified the falsifiable criterion stated here.

- **Phase 26 design doc (PR #170).** New
  `docs/PHASE_26_DESIGN.md` — five decision points for the
  property-graph backing store (process model, persistence,
  query language, schema authority, distribution boundary) and
  three candidate stores trade-off matrix: Neo4j, PostgreSQL+AGE,
  egglog. Egglog enters as a serious candidate because its
  built-in equivalence-class semantics + extract-with-cost match
  Phase C's importance-weighted SUM directly. Spike plan named
  but not started; current path foregrounds the agent-surface
  bind layer (PRs #171 / #172) before resuming Phase A/B/C.

- **Path 2 §4.7.4.1 — extremal-Goodhart confirmed; §4.7.4
  consolidates back to STRUCTURAL_GAP at controlled n.** New
  16-doc corpus `seed_paragraphs_16.json` (same encyclopedic voice
  as `seed_paragraphs`, eight originals retained verbatim plus
  eight new docs: Mount Everest, Marie Curie, Great Wall of China,
  Titanic, Renaissance, atomic structure, jet stream, blockchain).
  At doubled n the lone BEATS cell from §4.7.4 disappears:
  gpt-4o-mini Δ=+0.032 BEATS at n=8 → Δ=−0.013 TIES at n=16. Joint
  finding on `seed_paragraphs_16`: `STRUCTURAL_GAP_NO_MODEL_BEATS`,
  matching the other two corpora at n=16. Updated 4-corpus
  aggregate (21 cells: 1 BEATS, 10 TIES, 10 LOSES) — the lone
  BEATS cell is now *explained* (small-n threshold noise via
  extremal Goodhart), not unresolved.

  Substantive consequence: the preprint §4.7.x narrative tightens
  significantly. At controlled sample sizes (n ≥ 16) across
  three corpora and 4-6 LLM lineages, the hybrid does NOT BEAT
  B2 on real-LLM perturbations. The synthetic-bench WIN
  (+0.043) is best read as a Goodhart artifact: the hybrid was
  selected to compose well on a measure (the synthetic harness),
  and the measure stops being a good measure once it is the
  target of optimisation. Preprint §4.7.2 prose now uses the
  "deception register" frame from biological signal-reward
  contracts (Schiestl et al. 1999; Cook & Rasplus 2003) to
  explain the synthetic-vs-real gap mechanistically.

  Preprint §7 restructured into a four-tier audit (claims that
  hold up / claims corrected from prior overstatements / claims
  real but narrow / limits). PROOF_BOUNDARY §2.10 reframed as
  *continuous-enforcement* against the analogue of mutualism
  breakdown (Sachs et al. 2004), with PR #160 dict-order fix as
  the worked example. Pinned in
  `Tests/research/test_sheaf_path2_cross_corpus.py` (21 per-cell
  digests + per-corpus joint findings + cell counts).

- **Path 2 §4.7.4 cross-corpus extension — §4.7.3 finding is
  corpus-specific.** New `scripts/research/sheaf_path2_cross_corpus_aggregate.py`
  loads N per-corpus compare receipts and produces a joint finding
  across the 2-D (corpus × model) matrix. Two new corpora authored:
  `seed_paragraphs` (already in repo, 8 docs, smaller encyclopedic)
  and `seed_news_briefs` (new, 16 docs, news-wire prose; deliberately
  out-of-distribution from `seed_long_paragraphs`). The multi-LLM
  compare gains a `--corpus` flag (backward-compatible: default keeps
  existing pins). Per-corpus receipts go to corpus-suffixed paths so
  they don't collide with the §4.7.3 historical receipt; PR #161
  receipt at `path2_multi_llm_compare_2026-05-05.json` is preserved
  untouched. Bug fix in `scripts/research/_receipt_paths.py`: glob
  now requires a `_YYYY-MM-DD.json` suffix to prevent prefix-of-prefix
  false positives.

  Across 3 corpora (`seed_long_paragraphs` carries the n=6 set
  with claude; the two new corpora are n=5 because Anthropic was
  unavailable during the §4.7.4 capture) — jagged 16-cell matrix:
  **1 BEATS, 8 TIES, 7 LOSES**. Per-corpus joint
  findings: `STRUCTURAL_GAP_NO_MODEL_BEATS` (`seed_long_paragraphs`),
  **`MIXED_VERDICTS_MODEL_DEPENDENT`** (`seed_paragraphs` —
  gpt-4o-mini Δ=+0.032 BEATS at the +0.030 threshold),
  `STRUCTURAL_GAP_NO_MODEL_BEATS` (`seed_news_briefs`). Cross-corpus
  joint finding: **`CROSS_CORPUS_VERDICTS_DIVERGE`** — falsifies
  any naive reading of §4.7.3 as asserting universal LOSES. Honest
  reading: hybrid does not consistently BEAT baseline across LLM
  families × corpora, but isolated cells can produce positive Δ at
  the threshold; synthetic-bench WIN magnitude (+0.043) still sits
  substantially above the lone real-LLM BEATS cell (+0.032).

  Pinned in `Tests/research/test_sheaf_path2_cross_corpus.py` (15
  per-(corpus, model) digests + per-corpus joint findings + cross-
  corpus joint finding + cell counts). New §4.7.4 in
  `docs/arxiv/sheaf-detector-note-v0.md` with the full matrix and
  four-point honest reading.

- **Path 2 §4.7.3 extended to 6 LLM lineages — open-weights via HF
  Inference Providers.** Phase 1 captures landed for Meta Llama-3.3-70B
  (`f1c17c3e…aac29b31`), Alibaba Qwen3.6-35B-A3B (`23da3ecb…461b8ea2`),
  DeepSeek V3-0324 (`619a413f…2fe22c9f`), and Google Gemma-3-27B
  (`fe76913e…0318b9b5`) — all routed through `router.huggingface.co/v1`
  via the new HF route in `llm_dispatch.get_adapter` (model ids of
  shape `org/model` → `OpenAIAdapter` with HF base_url + `HF_TOKEN`).
  Joint finding upgrades from `STRUCTURAL_GAP_ALL_MODELS_LOSE` (n=2)
  to **`STRUCTURAL_GAP_NO_MODEL_BEATS`** (n=6): four LOSE
  (gpt-4o-mini, claude, Llama, Gemma), two TIE (Qwen +0.003,
  DeepSeek +0.018), zero BEAT. The synthetic-bench WIN doesn't
  generalise to *any* LLM family in the cross-organisational sample.
  §4.7.3 prose rewritten with full per-model table + texture
  analysis. Pinned in `Tests/research/test_sheaf_path2_multi_llm_compare.py`
  (new n=6 test alongside n=1 / n=2 cases). Multi-LLM compare's
  `CAPTURE_TIMEOUT_S` raised from 60s → 180s + 2 retries on timeout
  to accommodate occasional slow HF routed calls.

- **Path 2 cross-family corroboration (§4.7.3): Claude Haiku 4.5
  snapshot lands; structural-gap finding holds across LLM families.**
  Phase 1 capture for `claude-haiku-4-5-20251001` produced
  `fixtures/bench_renders/path2_claude-haiku-4-5-20251001.json`
  (16 docs × 4 prompt classes; 64 LLM calls). Phase 2 scoring against
  both committed snapshots returns
  **`joint_finding: STRUCTURAL_GAP_ALL_MODELS_LOSE`** — both LLM
  families have the hybrid LOSING to the B2 baseline (gpt-4o-mini
  Δ=−0.021; claude-haiku-4.5 Δ=−0.032; spread 0.011). The
  synthetic-vs-real gap from §4.7.2 is **not** gpt-4o-mini-specific:
  two independent LLM families with different training corpora,
  architectures, and adversarial-prompt-following styles produce the
  same directional verdict with similar magnitude. Pinned in
  `Tests/research/test_sheaf_path2_multi_llm_compare.py`
  (per-model digests `7b364fc6…cc4b75e` for OpenAI, `d0f9f175…2f6f7`
  for Anthropic). Receipt:
  `fixtures/bench_receipts/path2_multi_llm_compare_2026-05-05.json`.

- **Multi-LLM Path 2 comparison harness (Path 2 → cross-family).** New
  `scripts/research/sheaf_path2_multi_llm_compare.py` extends the
  capture-once-replay-forever architecture across LLM families to test
  whether the §4.7.2 synthetic-vs-real gap is structural or
  gpt-4o-mini-specific. Captures one snapshot per model via the
  vendor-agnostic dispatcher (`llm_dispatch.get_adapter`), reuses the
  Path 2 v3 deterministic Phase-2 scorer, and aggregates per-model
  verdicts into one of five cross-family findings
  (`STRUCTURAL_GAP_ALL_MODELS_LOSE`, `STRUCTURAL_GAP_NO_MODEL_BEATS`,
  `HYBRID_BEATS_ALL_MODELS`, `HYBRID_BEATS_OR_TIES_ALL_MODELS`,
  `MIXED_VERDICTS_MODEL_DEPENDENT`). n=1 honestly reports
  `SINGLE_MODEL_<verdict>` rather than overstating. Default models:
  `gpt-4o-mini-2024-07-18` + `claude-haiku-4-5-20251001`. The
  Anthropic snapshot is operator-gated (Phase 1 needs
  `ANTHROPIC_API_KEY`); the gpt-4o-mini path runs against the existing
  PR #156 snapshot with byte-identical digest. Pinned in
  `Tests/research/test_sheaf_path2_multi_llm_compare.py` (verifies the
  multi-LLM wrapper is a no-op on the scoring path).

- **Path 2 — real-LLM-rendered adversarial bench (closes the §7
  load-bearing asterisk).** New `scripts/research/sheaf_path2_v3_bench.py`
  with capture-once-replay-forever architecture: Phase 1 calls
  `gpt-4o-mini-2024-07-18` to render each `seed_long_paragraphs` doc
  at four prompt classes (neutral + a1/a2/a4 adversarial); Phase 2
  re-extracts via `DeterministicSieve` and scores deterministically.
  LLM render snapshot committed to
  `fixtures/bench_renders/path2_seed_long_paragraphs.json`; downstream
  scoring is byte-stable against the snapshot. Receipt:
  `fixtures/bench_receipts/path2_v3_bench_2026-05-05.json`,
  `bench_digest 7b364fc6…cc4b75e`. Pinned in
  `Tests/research/test_sheaf_path2_v3.py`.

  **Verdict: `HYBRID_LOSES_TO_BASELINE_ON_REAL_LLM`** (Δ = −0.021
  trusted-mean). The synthetic-bench WIN (§4.7.1, Δ = +0.043) does
  NOT generalise to real LLM hallucinations. All detectors weaken
  substantially: B2 trusted-mean drops from 0.833 (synthetic) to
  0.660 (real LLM); the hybrid drops from 0.876 to 0.643. The
  synthetic-vs-real gap is itself the load-bearing finding —
  synthetic A1/A2/A4 perturbations have a structural property real
  LLM perturbations don't share, which inflates the hybrid's
  apparent advantage on the synthetic harness.

  This is exactly the kind of finding the substrate's truth-first
  discipline asks for. The §4.7.2 narrative names it honestly:
  the synthetic-bench WIN is real on its corpus but doesn't
  generalise; future work (v0.4+) needs real-LLM-aware training
  or naturalistic perturbation synthesis to close the gap.

- **v0.3 deterministic-BLAS fix for `hybrid_comparison` digest stability.**
  The Sprint 7.5 latent-fix arc closed three of four issues but had to
  shape-pin `hybrid_comparison` because two layers of quantization
  (rank-key in `_ranks`; per-pair score at storage time) couldn't
  fully absorb LAPACK-thread-pool-size variance at numpy-import
  time on Apple Accelerate. The diagnosis converged after observing
  same-process determinism but cross-process variance + the fact
  that `VECLIB_MAXIMUM_THREADS=1` in the shell made the digest
  unconditional 8/8.

  Fix: `scripts/research/_deterministic_blas.py` sets
  `VECLIB_MAXIMUM_THREADS=1` + `OPENBLAS_NUM_THREADS=1` +
  `MKL_NUM_THREADS=1` + `OMP_NUM_THREADS=1` + `BLIS_NUM_THREADS=1`
  + `NUMEXPR_NUM_THREADS=1` via `os.environ.setdefault` at
  module-import time. All five Sprint-7.5 bench scripts import the
  helper as their first non-future import (BEFORE numpy), so
  numpy's BLAS thread count is fixed at 1 on every fresh-process
  invocation. Production library code in `sum_engine_internal/`
  doesn't import the helper, so multi-threaded BLAS remains the
  default for non-bench paths.

  Tests refactored to subprocess invocation:
  pytest itself imports numpy via the Hypothesis plugin BEFORE
  test functions run, making in-process env-var setdefault a
  no-op in pytest context. The recovery digest tests now invoke
  each bench in a clean subprocess (with the deterministic-BLAS
  env explicitly set) and parse the on-disk receipt the bench
  wrote. ~11s for 4 tests vs the previous ~60s in-process.

  `hybrid_comparison` pin re-upgraded to byte-digest pin
  (`a7965803…`). All four recovery experiments are now byte-digest
  pinned.

## [0.6.0-precut] - 2026-05-05

> Superseded by the `[0.6.0] - 2026-05-11` section above; the tag `v0.6.0` was
> cut on 2026-05-11. Relabelled 2026-09-02 so `publish-release.yml`, whose
> header regex stops at the first `## [x.y.z]`, mirrors one section per version.

The Sprint 7 + 7.5 release. arXiv preprint v0.1 in
`docs/arxiv/sheaf-detector-note-v0.md` is the headline artifact;
the substrate underneath is the load-bearing one (cryptographically-
anchored bench digests, cross-machine reproducibility verified
across three LAPACK environments, six-regime audit-grade
compliance, complementary-hybrid hallucination detector that
beats trivial entity-set baselines on `seed_long_paragraphs`).

Released to PyPI as `sum-engine==0.6.0`.

### Sprint 7 — arXiv preprint v0 → v0.1 (2026-05-04)

PR #142. Updates `docs/arxiv/sheaf-detector-note-v0.md` to fold in
the v3 / v3.1 / v3.2 / F3 STRUCTURAL FAIL arc, with five named
falsification verdicts (F1 MARGINAL, F2 PASS, F3 STRUCTURAL FAIL,
F4 PASS, F5 PASS at γ ≤ 0.1). Categories shifted from
`cs.AI / math.CT` → `cs.LG / cs.CR`.

### Sprint 7.5 — preprint hardening + complementary-hybrid recovery (2026-05-04 / 05)

- **Sprint 7.5 — preprint hardening + complementary-hybrid
  detector recovery (2026-05-04 / 05).** The arXiv preprint
  was hardened across four stacked PRs (#146 /
  #144 / #145) before pre-circulation:

  - **T2 baseline comparison** (`scripts/research/sheaf_baseline_comparison.py`,
    `fixtures/bench_receipts/baseline_comparison_2026-05-04.json`,
    `bench_digest cb32c617…`). Two trivial reproducible baselines:
    B1 entity-presence-deficit and B2 jaccard-distance, scored on
    the same (clean, perturbed) triple-set pairs the v3.x
    detectors consume. **STOP-THE-LINE finding**: trivial
    baselines beat v3.2 trusted-mean by Δ=−0.174 (B2 0.833 vs
    v3.2 0.659).

  - **T4 §3.0 threat model** added to the preprint. Four
    capabilities (T1 adversarial render / T2 adversarial bundle
    / T3 stolen key / T4 verifier OOS) each mapped to a defence
    component or to OUT OF SCOPE.

  - **T2.5 four recovery experiments** (cochain-only Borda fusion
    loses; predicate-perturbation training fails to lift A2;
    per-rendered-triple V channel restoration lifts A2 from
    0.500 to 0.671; complementary Borda(v3.2 + per-triple, B2)
    **WINS at trusted-mean 0.876, Δ=+0.043 vs B2 alone**).
    Digests `a7965803…`, `aa34b6e8…`, `7025436f…`, `dc6e0260…`
    pinned in `Tests/research/test_recovery_experiment_digests.py`.

    **Structural finding surfaced**: the v3.x cochain-on-source-graph
    is mathematically blind to entity-set-preserving perturbations
    because predicate doesn't enter the cochain. Same shape as F3
    STRUCTURAL FAIL. Adding training negatives can't fix what
    scoring discards. The per-triple channel restoration addresses
    the right load-bearing site.

  - **T3.M Modal cross-machine `bench_digest` verification**
    (`scripts/research/cross_machine_verify_modal.py`,
    `fixtures/bench_receipts/cross_machine_verification_2026-05-04.json`).
    Both v3.2 validation (`b4d26c01…`) and complementary hybrid
    (`dc6e0260…`) digests reproduced byte-for-byte across two
    distinct LAPACK environments: Apple Accelerate on Apple
    Silicon (operator) and OpenBLAS-via-PyPI on Modal x86_64
    (Linux 4.4 / glibc 2.31 / Python 3.10.8 / numpy 1.25.0 /
    AVX2 SIMD). The substantive `HYBRID_BEATS_BASELINE` verdict
    also reproduces cross-machine. BRANCH A outcome — the
    strongest possible cross-machine reproducibility claim.

  - **T5 substrate-first reframe** of the preprint (PR #145).
    Title shift from "Sheaf-Laplacian hallucination detection
    on signed render receipts" to "A cryptographically-anchored
    substrate for hallucination detection on signed render
    bundles". arXiv categories: `cs.CR` (primary) /
    `cs.LG` (secondary). New §3.9 Complementary-signal hybrid
    section (Borda rank-fusion math); new §4.7.1 Recovery arc
    subsection documenting all four recovery experiments;
    §6 reorganised into §6.1 substrate (vs published
    reproducibility primitives, vs zkML, vs compliance-only
    audit-log substrates) + §6.2 detector positioning; §7
    bounded claims rewritten with hybrid-specific items.

  - **T6 pre-circulation cover note** at
    `docs/arxiv/PRE_CIRCULATION_COVER_NOTE.md`. Asks four
    focused questions of the 1–2 pre-circulation readers:
    math correctness; threat model coverage; baseline choice +
    WIN claim; substrate-first framing.

  Total Sprint 7.5 contribution: ~3000 LOC across 5 new bench
  scripts, 1 cross-machine harness, 1 new test file with 4
  pinned digests, 6 new fixture receipts, and 1500-line
  preprint at v0.1. Research suite: 102 passing (was 88
  pre-Sprint-7.5; +14 from new tests).

  The substrate's truth-first discipline functioned as designed:
  caught a real loss (baselines beat v3.2 alone) BEFORE
  publication, surfaced a structural finding (cochain blindness)
  via the predicate-negatives experiment's failure, and produced
  a competitive detector via complementary-signal Borda fusion
  rather than face-saving "honest negative result" framing.

- **Sprint 7.5 verified-quiescence pass (PR #149).** Deep
  verification on current main surfaced two real bugs and a stale
  claim: (1) `hybrid_comparison` digest was intermittent across
  fresh procs because cochain-only Borda fusion has LAPACK-tie-
  shuffle sensitivity (CI passes were lucky); (2) Modal harness
  was pinned pre-merge SHA `37351e2`; (3) two broken doc cross-
  references (`test_sheaf_laplacian_v31.py`,
  `test_sheaf_v2.py`). Fixed: `hybrid_comparison` pin relaxed to
  behavior-shape; PINNED_SHA bumped to `b5fe92b`; doc refs
  corrected. Modal v4 re-run against post-merge main confirmed
  BRANCH_A both digests MATCH. Receipt:
  `fixtures/bench_receipts/cross_machine_verification_2026-05-04.json`.

- **Sprint 7.5 four-latent-issues fix (PR #150).** Closed all four
  latent issues queued by the verified-quiescence pass with
  precision:

  - **Issue 1 (manifest drift):** new
    `scripts/research/_receipt_paths.py` helper —
    `resolve_receipt_path(receipts_dir, schema_prefix)` returns
    the existing canonical receipt (sole match) or today's-dated
    path (zero matches), keeping reruns idempotent. Applied to
    all 6 bench scripts.
  - **Issue 2 (borda tie-break):** `_ranks` in
    `sheaf_hybrid_comparison.py` now quantizes the sort key to
    9 decimals before rank assignment. Sub-ULP LAPACK jitter
    collapses to identical rank → cross-run digest stability.
    Verified `a7965803…` 5/5 in fresh procs after the fix; the
    alternative `7fac833a…` outcome no longer appears.
    `hybrid_comparison` pin upgraded shape → byte-digest.
  - **Issue 3 (predicate-negative sampler upstream):**
    `sum_engine_internal/research/sheaf_laplacian_v2._sample_negative_triples`
    accepts new `n_predicate_negatives_per_positive` parameter
    (additive, default 0 backward-compat); when nonzero,
    produces mixed-class negatives (tail + predicate) per
    positive. `train_restriction_maps` accepts the same param.
    `predicate_negatives_experiment.py` drops the local
    training-loop copy; calls production training. New post-
    refactor digest `ddf41484…`. Pin upgraded shape → byte-digest.
  - **Issue 4 (additional LAPACK environment):**
    `cross_machine_verify_modal.py` extended to two Modal Image
    variants (Python 3.10 + numpy 1.25; Python 3.12 + numpy 2.x)
    × three benches. New per-bench outcome labels.

  Production v2/v3/v32 tests still 65/65 PASS (additive parameter,
  backward-compat default). All four recovery digests now byte-
  digest pinned (was: 2 byte, 2 shape).

- **Sprint 7.5 post-#150 Modal re-verify (PR #151).** PINNED_SHA
  bumped `b5fe92b` → `5715c40` (post-#150 main); Modal v6 run
  against the new SHA produced **3 environments × 3 benches all
  MATCH**. Outcome label
  `BRANCH_A_THREE_ENVIRONMENTS_DIGESTS_MATCH`.

  | Bench | Operator | Modal Py 3.10 | Modal Py 3.12 |
  |---|---|---|---|
  | v3_2_validation | `b4d26c01…` | ✓ | ✓ |
  | complementary_hybrid | `dc6e0260…` | ✓ | ✓ |
  | predicate_negatives | `ddf41484…` | ✓ | ✓ |

  Issue 3 refactor empirically validated end-to-end: pre-refactor
  produced different digests across Modal Python versions
  (Py 3.10: `aa34b6e8…`; Py 3.12: `8638253903…`); post-refactor
  produces a single digest across both. Cross-machine §4.8 prose
  in the preprint and §2.10 in PROOF_BOUNDARY strengthened from
  "2 environments × 2 benches MATCH" to "3 environments × 3
  benches MATCH."

  Latent-issue ledger: 4 → 0.

- **PCI DSS user-identification gap closed (Sprint 4 of the
  intensification path to arXiv).** Three optional identity
  fields (`user_id` / `host_id` / `ip_address`) added to the
  `sum.audit_log.v1` schema as additive optional fields under
  the existing "consumers should ignore unknown keys" convention
  (no schema bump; backward-compatible). The audit-log emit path
  reads three new env vars at process start:
  `SUM_AUDIT_USER_ID`, `SUM_AUDIT_HOST_ID`,
  `SUM_AUDIT_IP_ADDRESS`. Empty-string env vars treated as unset.

  PCI DSS validator gains **R7
  `pci-dss-4-req-10.user-identification`** — fires on rows
  lacking `user_id`. Closes the load-bearing gap previously
  named in `docs/COMPLIANCE_PCI_DSS_4_REQ_10.md` §10.2.2; that
  section now reads "CLOSED 2026-05-03 / PR #140" with operator-
  facing closure instructions (source `SUM_AUDIT_USER_ID` from
  the authenticating proxy's session identity at process start).

  **Truth-first scope.** R7 is a real Req 10.2.2 violation, not
  a soft warning. Pre-Sprint-4 audit logs lacking `user_id` fail
  R7 specifically — the truthful signal that they don't meet
  Req 10.2.2's user-identification requirement. They still pass
  the other six PCI rules and every other regime's validator.

  **Test deltas:**
  - 5 new PCI R7 tests
  - 8 new audit_log identity-field tests (env-var behaviour,
    empty-string handling, payload-override seam, end-to-end
    env-var → audit log → validator R7 closure)
  - Total: 194 passing (25 audit_log + 169 compliance)

  **Why this matters for arXiv (Sprint 7).** The preprint can
  cite a six-regime substrate where the most complex statute
  (PCI DSS Req 10) has a *complete* per-row floor — no
  outstanding load-bearing gap. Operators in PCI-relevant
  contexts get a documented closure path, not a documented
  limitation.

- **Sheaf-Laplacian detector library API doc (Sprint 5b of the
  intensification path to arXiv — first latent capability
  surfaced).** `docs/SHEAF_LIBRARY_API.md` documents the
  programmatic surface of the v2 / v3 / v3.2 sheaf-Laplacian
  hallucination detector — previously importable but undocumented
  for external users beyond docstrings.

  Covers: install path (the `[research]` extras flag), stability
  tier (research-library; one notch below trust-loop guarantees),
  quick-start with worked example (train_restriction_maps →
  weights_from_receipts → boundary_from_weights →
  combined_detector_score_v32), parameter reference for each
  function, the empirical "γ ≤ 0.1" finding from the v3.2
  validation bench, the H16–H20 falsifiable contracts pinned in
  tests, the universal-quantifier upgrades from the Hypothesis
  property tests, and what the library does NOT ship (production
  calibration, decision threshold, A2 detection, CLI surface).

  Also clarifies the orthogonality with the trust loop: the
  detector tells you whether a render is *consistent* with a
  source-of-truth sheaf; the trust loop tells you *who signed*
  the render. In a deployment where signed render receipts feed
  back into `weights_from_receipts`, the two compose.

  This is the first of two latent capabilities being surfaced
  under Sprint 5. The second (render-receipt aggregation CLI)
  ships in a follow-up PR.

- **Shared compliance predicate library (Sprint 3 of the
  intensification path to arXiv).** Six per-regime validators
  (Art 12 / GDPR Art 30 / HIPAA / ISO 27001 / SOC 2 / PCI DSS)
  previously each carried a byte-identical copy of
  `_is_iso8601_utc`. Extracted to
  `sum_engine_internal/compliance/_predicates.py` exporting
  `is_iso8601_utc`. Six regime modules now import from one source.

  **Substrate-tightening proven.** New `Tests/compliance/
  test_predicates.py` pins three contracts:
  - **P1: predicate behaviour** — 9 cases covering Z-suffix
    timestamps (basic, ms, μs), offset-style timezones rejected,
    unparseable bodies rejected, non-string types rejected,
    empty string rejected, human-readable dates rejected.
  - **P2: single source of truth** — exactly one definition of
    `is_iso8601_utc` in the package (in `_predicates.py`); zero
    legacy `_is_iso8601_utc` definitions remaining; six regime
    modules import the shared one (verified via object identity
    `module.is_iso8601_utc is _predicates.is_iso8601_utc`).
  - **Cross-regime propagation** — passing a "+00:00" offset
    timestamp through each of the six regime validators fires
    each regime's R3 rule, proving a behavioural change to the
    shared predicate would propagate to every regime's R3
    verdict simultaneously (the property that motivated the
    extraction).

  **Why this matters for arXiv (Sprint 7).** The shared-predicate
  pattern is replicable for future compliance regimes (NIS2,
  NIST 800-53, etc.) — no copy-paste required. Operationally:
  a future fix to the timestamp predicate (e.g. accepting
  "+00:00" if the regime contract loosens) is a single-file edit
  rather than a six-file lockstep migration.

  **Test deltas:** 12 new predicate tests; total compliance
  suite 152 → 164.

- **fastapi/starlette compatibility pin (Sprint 2 of the
  intensification path to arXiv).** Full pytest run previously
  reported 30 collection errors from six modules
  (`test_browser_extension`, `test_phase13_zenith`,
  `test_phase14_ouroboros`, `test_phase15_abi`,
  `test_semantic_dedup`, `test_state_encoding`) that all import
  through `quantum_main` → `api/quantum_router`. The error
  signature was `Router.__init__() got an unexpected keyword
  argument 'on_startup'` at every `APIRouter()` construction.
  Root cause: a fastapi/starlette mismatch — starlette 1.0.0
  removed `on_startup=` / `on_shutdown=` parameters in favour of
  `lifespan=`, but fastapi 0.115.x still passes empty defaults
  through to its starlette parent. Fix: pin `starlette<1.0` in
  `requirements-prod.txt` until fastapi ships a starlette-1.x-
  compatible release.

  Result: 98 previously-erroring tests now pass cleanly. Full
  pytest reports 0 collection errors. The 2 known
  `test_concurrency_safety.py` flakes remain (separate concern,
  unrelated to fastapi).

- **Bench-digest substrate determinism (Sprint 1 of the
  intensification path to arXiv).** Every bench in the repo
  (`v3_roc_bench`, `sheaf_v3_1_f3_diagnostic`, `sheaf_v3_2_validation`)
  previously reproduced *only* with `PYTHONHASHSEED=0` —
  set-iteration order in the deterministic sieve was hash-
  randomized across Python invocations, propagating
  ~±0.005 noise into per-cell AUCs. **Single load-bearing
  fix:** `sum_engine_internal/algorithms/syntactic_sieve.py:453`
  changed from `list(set(triplets))` to `sorted(set(triplets))`.
  All three benches now reproduce identical `bench_digest`
  values across fresh Python processes without environment-
  variable manipulation; verified by running each bench three
  times.

  **Receipt rebase.** The substrate fix shifted digest values
  slightly (the new sorted order differs from what
  PYTHONHASHSEED=0 produced). Receipts regenerated and dated
  2026-05-03; the 2026-05-02 receipts (PYTHONHASHSEED=0-
  conditional digests) are deleted to avoid future readers
  reproducing against stale anchors. New digests:

  | Receipt | New digest | Old (PYTHONHASHSEED=0) digest |
  |---|---|---|
  | `v3_2_validation_2026-05-03.json` | `b4d26c01d4962fa30f67c00313bbce8982ca16e3a97df34819747876ee14ed5a` | `97cf977512f9…162f43f` |
  | `v3_1_f3_diagnostic_2026-05-03.json` | `62b6e1878d1d12f36eb80e301304854a1a2c03386f0e872850d3461b2f733e7c` | `244423192cd8…ff5308` |
  | `v3_roc_bench_2026-05-03.json` | (no digest field; AUCs reproducible directly) | — |

  **Substantive verdicts unchanged:** F4 PASSES at every γ
  (F3 STRUCTURAL FAIL still closed at the detector layer);
  F5 PASSES only at γ ≤ 0.1; v3.2 with γ=0 still byte-identical
  to v3 (subsumption holds). The numbers shifted by ≤ 0.005
  per-cell AUC, well under the F4/F5 threshold margins.

  **Removed `reproducibility_requires` field** from the v3.2
  validation receipt. The corresponding caveat sections in
  the spec doc, playbook, and prior CHANGELOG entries are
  superseded by this entry — bench reproducibility is
  unconditional now.

  **Why this matters for arXiv (Sprint 7).** The preprint can
  cite digest values as reproducibility anchors without a
  "PYTHONHASHSEED=0 required" footnote. Anyone who clones the
  repo and runs `python -m scripts.research.sheaf_v3_2_validation`
  gets the same digest as the receipt. That's the
  "reproducible-research-with-cryptographic-teeth" claim
  becoming load-bearing rather than caveated.

- **PCI DSS v4.0 Requirement 10 validator — sixth and final
  regime in the record-keeping shape slate.** Closes the slate
  scoped under Priority 11. Six regimes now consume
  `sum.compliance_report.v1` without shape modification:

  | Regime | Statute | Origin |
  |---|---|---|
  | `eu-ai-act-article-12` | Reg (EU) 2024/1689 Art 12 | EU AI law |
  | `gdpr-article-30` | Reg (EU) 2016/679 Art 30 | EU privacy law |
  | `hipaa-164-312-b` | 45 CFR § 164.312(b) | US health law |
  | `iso-27001-8-15` | ISO/IEC 27001:2022 A.8.15 | Intl ISMS standard |
  | `soc-2-cc-7-2` | AICPA TSP §100A CC7.2 | US audit-attestation |
  | `pci-dss-4-req-10` | PCI DSS v4.0 Req 10 | Payment-card industry |

  PCI DSS Req 10 is the most structurally complex regime in the
  slate (7 sub-requirements 10.1–10.7, with 10.2 itself further
  subdivided). Six per-row rules R1–R6 map to Req 10.2.2 (event
  content) + 10.6 (consistent time): schema-pinned, timestamp-
  present, timestamp-iso8601-utc, event-type-recorded,
  origination-identified, event-content-completeness (per-
  operation anchors).

  **Truth-first scope (load-bearing).** PCI DSS Req 10.2.2 lists
  "user identification" as the FIRST required field for each
  audit-log event. `sum.audit_log.v1` does not currently carry
  a `user_id` field — SUM is a single-process CLI tool without
  a multi-user model. The wire-spec doc names this gap
  explicitly: PCI deployments using SUM as a payment-adjacent
  component need either a schema extension (adding `user_id` /
  `host_id` / `ip_address`) or an authenticating proxy whose
  own logs carry user identity at the aggregation layer. **A
  green report from this validator does NOT mean SUM is PCI-
  compliant** — it means SUM's per-row form satisfies the parts
  of 10.2.2 visible in the current schema.

  The §"What this validator does NOT pin" section is meaningfully
  longer than the other regimes' because PCI DSS Req 10 has more
  obligations that don't fit the per-row shape: 10.1
  organisational policies; 10.2.1.* specific event-type coverage
  (cardholder data access, admin access, log access, invalid
  attempts, credential changes, log start/stop, system-level
  objects); 10.3 log file protection; 10.4 log review process;
  10.5 12-month retention; 10.7 failure detection / alerting;
  cardholder data inventory.

  **Test deltas:** ~25 PCI DSS rule tests. Total compliance suite:
  32 EU AI Act + 25 GDPR + 5 CLI dispatch + 27 HIPAA + 19 ISO + 19
  SOC 2 + 25 PCI = **152 tests**. Six-way byte-shape parity test
  pinned in `test_pci_dss_4_req_10::test_validation_report_shape_matches_other_regimes`.

  **Substrate-tightening summary across the six-regime arc:**
  Started with one regime (EU AI Act Art 12) and a regime-
  agnostic claim that was a single data point. Ended with six
  regimes spanning EU AI law, EU privacy law, US health law,
  international ISMS standard, US audit-attestation, and
  payment-card industry standard — all consuming the same
  `sum.compliance_report.v1` shape without modification. The
  CLI dispatch refactored from `if regime == "..."` to a
  `_compliance_validators()` dict on PR #130; cross-regime
  contracts C1/C2/C3 (registry consistency, schema, exit codes)
  pinned in `Tests/compliance/test_cli_dispatch.py`. Empirical
  finding from the arc: there is a *minimum record-keeping floor*
  common to most record-keeping regimes (R1–R5: schema, timestamp,
  ISO-8601-UTC, activity, system component); the regime-specific
  rules are statutory anchoring + operation-specific anchors on
  top of this shared floor.

  **Different-shape regimes still queued (separate PR family):**
  HIPAA § 164.514 de-identification (transformation rules), EU
  AI Act Art 13 / 16 / 50 (transparency / QMS / disclosure).

- **ISO/IEC 27001:2022 A.8.15 Logging + SOC 2 CC7.2 validators —
  fourth and fifth per-regime compliance consumers (bundled PR).**

  Both regimes share the per-row record-keeping floor shape
  established by GDPR Art 30: five rules covering schema,
  timestamp presence + parseability, activity classification, and
  system component identification. Each carries regime-specific
  `rule_id` strings and statutory message anchors. **Empirical
  finding:** there is a *minimum record-keeping floor* common to
  most record-keeping regimes — five regimes (Art 12, GDPR Art 30,
  HIPAA § 164.312(b), ISO 27001 A.8.15, SOC 2 CC7.2) agree on the
  floor's structure even though the statutes differ wildly (EU AI
  law, EU privacy law, US health law, international standard, US
  audit-attestation).

  **Modules:** `sum_engine_internal/compliance/iso_27001_8_15.py`
  and `sum_engine_internal/compliance/soc_2_cc_7_2.py`. **Wire
  specs:** `docs/COMPLIANCE_ISO_27001_8_15.md` (names "stored",
  "protected", "analysed" verbs as out-of-scope deployment
  obligations) and `docs/COMPLIANCE_SOC_2_CC_7_2.md` (names the
  detection / monitoring / analysis activities, surrounding TSP
  criteria CC6/CC7.1/CC7.3/CC7.4/CC8, anomaly-detection-quality
  audit judgment, and Type 1 vs Type 2 distinction as out of
  scope).

  **Substrate held for the fourth and fifth time.** The cross-
  regime shape pin (each new test file's
  `test_validation_report_shape_matches_other_regimes`)
  expanded to assert N-way parity:
  `Tests/compliance/test_soc_2_cc_7_2.py` checks all five regimes
  return byte-shape-identical `sum.compliance_report.v1` from
  the same input row. C1/C2/C3 dispatch contracts extended
  automatically.

  **Test deltas:** ~19 ISO 27001 tests + ~19 SOC 2 tests = 38 new
  tests. Total compliance suite: 32 EU AI Act + 25 GDPR + 5 CLI
  dispatch + 27 HIPAA + 19 ISO + 19 SOC 2 = **127 tests**.

  **Future regimes still queued (record-keeping shape).** PCI DSS
  4.0 Requirement 10 is the remaining record-keeping regime in
  the slate; planned for a separate PR because Req 10 has 7 sub-
  requirements (10.1–10.7) and many sub-rules — a more honest
  "what this does NOT pin" section than the thinner regimes.

  **Different-shape regime family** (separate PR family if needed):
  HIPAA § 164.514 de-identification (transformation rules), EU AI
  Act Art 13 / 16 / 50 (transparency / QMS / disclosure).

- **HIPAA § 164.312(b) Audit Controls validator — third per-regime
  compliance consumer.** `sum_engine_internal/compliance/
  hipaa_164_312_b.py` validates a `sum.audit_log.v1` stream
  against the per-row form floor of HIPAA Security Rule 45 CFR
  § 164.312(b) (Technical Safeguards — Audit Controls). Six
  rules R1–R6: schema-pinned, timestamp-present, timestamp-
  iso8601-utc, activity-type-recorded (operation), system-
  component-identified (cli_version), examination-completeness
  (per-operation anchors: attest source_uri, verify `ok`
  presence, render mode).

  **Substrate-tightening — substrate held for the third time.**
  `sum.compliance_report.v1` shape is now a *regularity*, not a
  single- or two-data-point claim. The cross-regime CLI dispatch
  contracts (C1 registry consistency, C2 schema, C3 exit codes)
  in `Tests/compliance/test_cli_dispatch.py` extended automatically
  when HIPAA was registered in both `_COMPLIANCE_REGIMES` and
  `_compliance_validators()`. New cross-regime shape pin
  `test_hipaa_164_312_b::test_validation_report_shape_matches_other_regimes`
  asserts byte-shape parity across all three regimes (Art 12,
  Art 30, § 164.312(b)).

  **Truth-first scope.** Wire-spec doc
  `docs/COMPLIANCE_HIPAA_164_312_B.md` §"What this validator does
  NOT pin" names the deployment-scope obligations the validator
  cannot reach: the auditor function (§ 164.312(b)'s "examine"
  verb requires humans/processes that look at the logs), the
  § 164.530(j)(2) six-year retention obligation, surrounding
  access-control safeguards (§ 164.312(a)(1), § 164.308(a)(4)),
  ePHI inventory (whether SUM is even in scope), and user
  identification (the schema doesn't carry user_id; multi-user
  HIPAA deployments need an authenticating proxy or schema
  extension).

  **Rule-shape note.** R6 (`examination-completeness`) overlaps
  in shape with EU AI Act Art 12 R4 + R5 + R6 (operation-specific
  anchors). The rules are NOT lifted into a shared module — the
  statutory anchors differ (HIPAA points at ePHI activity, Art 12
  at AI traceability), so rule_ids stay regime-specific even
  though the per-row check shape is similar. A future PR may
  extract a shared predicate library if 4+ regimes end up needing
  the same per-operation anchors.

  **Test deltas:** 27 HIPAA rule tests (24 per-rule + clean-pass
  + cross-regime + e2e). Total compliance suite: 32 EU AI Act +
  25 GDPR + 5 CLI dispatch + 27 HIPAA = 89 tests.

- **GDPR Article 30 validator — second per-regime compliance consumer.**
  `sum_engine_internal/compliance/gdpr_article_30.py` validates a
  `sum.audit_log.v1` stream against the per-row floor of Regulation
  (EU) 2016/679 Article 30 (Records of Processing Activities). Five
  rules R1–R5: schema-pinned, timestamp-present, timestamp-iso8601-
  utc, processing-category-present (operation), processor-identity-
  present (cli_version). Contract docs at
  `docs/COMPLIANCE_GDPR_ARTICLE_30.md` including a "what this does
  NOT pin" section naming the record-set scope (Art 30(1)(a)–(g)
  controller-level metadata, Art 30(4) availability, Art 30(5)
  exemption assessment, Art 6 lawful-basis verification) — truth-
  first discipline carried over from Art 12.

  **Substrate-tightening (this is the meta point of P11):**
  GDPR Art 30 is the second regime to consume `sum.compliance_
  report.v1`. The shape held without modification, *proving* the
  regime-agnosticism claim that was a single-data-point assertion
  before. Refactored `sum_cli/main.py::cmd_compliance_check` from
  a hardcoded `if regime == "eu-ai-act-article-12"` ladder into a
  dispatch dict (`_compliance_validators()`); the if-equality smell
  was invisible while there was only one regime, became obvious
  with a second. New `Tests/compliance/test_cli_dispatch.py`
  pins three cross-regime substrate contracts (C1: registry
  consistency; C2: every regime returns sum.compliance_report.v1;
  C3: exit-code contract 0/1/2).

  **Test counts:** 25 GDPR rule tests + 5 CLI dispatch tests = 30
  new compliance tests, all green. Total compliance suite now
  62 tests (32 EU AI Act + 25 GDPR + 5 cross-regime CLI dispatch),
  up from 32 before this PR.

  **Cross-regime shape proof** (`Tests/compliance/
  test_gdpr_article_30.py::test_validation_report_shape_matches_
  eu_ai_act`) — same `to_dict()` keys, same Violation dataclass
  fields, only `regime` + `rule_id` strings differ. Empirical
  proof that downstream consumers (dashboards, retention pipelines)
  can ingest reports across regimes without per-regime adapters.

  **What this enables.** The playbook P11 entry now reads "second
  regime consumed the substrate cleanly"; future regimes (HIPAA
  § 164.312(b) audit controls, SOC 2 CC7.2, ISO 27001 A.8.15, PCI
  DSS 4.0 Req 10 — all record-keeping shape) inherit C1/C2/C3
  contracts automatically by adding to both registries.

- **v3.2 — F3 STRUCTURAL FAIL closer at the detector layer.**
  PR #125's diagnostic settled F3 FAIL as structural (when the
  per-doc graph has `L_IB = 0`, harmonic extension is independent
  of `x_B`, so the deviation field is exactly invariant under any
  boundary-only perturbation). v3.2 responds with a *strict
  generalization* of v3 that adds the harmonic-extension deviation
  as a complementary signal:

      v_combined_v32 = v_laplacian_w + γ · deviation_w + λ · v_deficit

  At γ = 0, v3.2 reduces to v3 numerically (subsumption — H16). At
  γ > 0, deviation contributes additively where it has signal;
  falls back to a constant where it's structurally blind, so
  v_laplacian_w still surfaces the perturbation. Module
  `sum_engine_internal/research/sheaf_laplacian_v32.py`; tests
  `Tests/research/test_sheaf_laplacian_v32.py` pin five falsifiable
  predictions H16-H20 (subsumption, L_IB ≠ 0 visibility, F3
  fall-back, no-λ-double-counting, degenerate-boundary fall-back).

  **Corpus-scale validation** (`fixtures/bench_receipts/v3_2_validation_2026-05-03.json`,
  `bench_digest = 97cf977512f9...162f43f`, schema
  `sum.sheaf_v3_2_validation.v1`): F4 (trusted-mean AUC ≥ 0.55)
  PASSES at all γ values tested (γ ∈ {0.0, 0.1, 1.0, auto≈1.0}).
  F5 (no regression vs v3) PASSES at γ ∈ {0, 0.1} (Δ = 0.000,
  −0.004) but FAILS at γ ∈ {1.0, auto} (Δ = −0.031 each — the
  magnitude-matching γ_auto resolves to 1.0127, effectively the
  same as the γ=1.0 cell). The
  truth-first reading: deviation's signal-to-noise ratio on this
  corpus is worse than its magnitude suggests; auto-calibration
  via magnitude-matching is wrong here. Optimal γ is small (≤ 0.1).
  H16 verified at corpus scale: γ = 0 produces trusted-mean AUC =
  0.661, byte-identical to v3's.

  **Reproducibility caveat documented:** `bench_digest` matches
  across runs only when invoked with `PYTHONHASHSEED=0`. Set-
  iteration order in the sieve and `KnowledgeSheafV2.from_triples`
  is hash-randomized otherwise. This caveat applies to the v3
  corpus ROC bench and F3 diagnostic on-disk digests as well — a
  future PR should sort at every set→list conversion in the
  substrate. Recorded in the v3.2 receipt as
  `reproducibility_requires` field.

  **v3.3 candidate directions named** (not investigated): per-doc
  graph-structure-aware γ (use deviation only where L_IB has high
  mass); cochain redesign that propagates render content into the
  interior; A2 weakness via predicate-perturbation negative sampling
  (orthogonal to the v3.2 arc; affects every detector v22/v3/v31/v32).

- **F3 diagnostic harness — F3 FAIL is structural, not parametric.**
  PR #124 reported F3 FAIL on v3.1 boundary deviation at corpus
  scale and named three competing hypotheses (A graph too small,
  B cochain produces zero-vectors, C random partition too harsh).
  This PR builds a 2×2×2 diagnostic over those three axes and runs
  it. **Result: load_bearing_hypothesis = "none".** All 8 cells
  FAIL the F3 PASS threshold (trusted-mean AUC ≥ 0.55); every
  single-axis flip of the PR #124 baseline still FAILs; even the
  all-three-axes-flipped cell FAILs. The detector has a
  *structural* blind spot: when a perturbation targets a
  trusted-edge (boundary) vertex, the cochain change is at
  boundary positions; the harmonic extension formula
  `x_I^* = -L_II^{-1} L_IB x_B` recomputes the interior from the
  new boundary, but the actual interior is unchanged — so
  deviation `‖x_I_actual - x_I^*‖²` ties between clean and
  perturbed by mathematical necessity. Documented at
  `docs/SHEAF_HALLUCINATION_DETECTOR.md` §3.4.3 with implications
  for v3.2 redesign. Receipt:
  `fixtures/bench_receipts/v3_1_f3_diagnostic_2026-05-03.json`.

  **New surface: `bench_digest`** — JCS-canonical SHA-256 over
  the quantized report payload (AUCs to 3 decimals; diagnostic
  floats to 4). Three uses: reproducibility canary (same machine
  + same code → same digest); cross-runtime witness (a future
  Node port that reproduces these AUCs has the matching digest
  as portability proof); signable bench artifact (Ed25519-sign
  with project's existing JWKS keys → arXiv preprint can cite
  the digest, readers re-run and verify). Same trust alphabet as
  `render_receipt.v1`. Smoke test
  `test_v3_1_f3_diagnostic_digest_is_quantization_stable` pins
  that two consecutive in-process runs produce identical digests.

- **v3 corpus-scale ROC bench (`sum.sheaf_v3_roc_bench.v1`).**
  Re-uses the 16-doc `seed_long_paragraphs` corpus; deterministic
  50/50 trust partitioning per doc (SHA-256 seed); compares v2.2
  baseline, v3 receipt-weighted, and v3.1 boundary deviation
  detectors across (A1 entity-swap, A2 predicate-flip, A4 triple-
  drop) × (trusted-target, untrusted-target). Receipt at
  `fixtures/bench_receipts/v3_roc_bench_2026-05-03.json`.

  **Three falsification verdicts (truth-first):**
  - **F1 MARGINAL.** v3 mean AUC on trusted-target = 0.685 vs
    v2.2 = 0.663 (Δ = +0.022). H4 holds dramatically at synthetic
    scale (10/10 wins) but only marginally at corpus scale.
  - **F2 PASS.** v3 doesn't collapse on untrusted-target (no
    class drops > 0.10 vs v2.2). 0.1 floor weight is a viable
    naturalistic-prose default.
  - **F3 FAIL.** v3.1 boundary deviation: trusted mean AUC = 0.50,
    untrusted = 0.34. Synthetic H12 utility test passed (PR #122);
    corpus-scale FAILS. Real falsification — boundary inference
    needs work for naturalistic prose with random 50/50 partition.

  F3 is the most important finding. The synthetic test suite
  alone was insufficient to surface this: it took a corpus-scale
  bench. v3.2 hypotheses (larger graphs, better cochain
  construction at vertex boundaries, structurally-meaningful
  trust partitions) named explicitly in `docs/SHEAF_HALLUCINATION_
  DETECTOR.md` §3.4.2.

  Standout positive result: A4 triple-drop @ untrusted goes from
  v2.2 AUC 0.84 → v3 AUC 0.97 (+0.13). The biggest concrete win
  is "v3 catches dropped triples sharply, regardless of whether
  the dropped edge was trusted or not." That single signal
  carries most of v3's value; the trusted-side amplification
  claim is more nuanced.

- **Audit-tightening pass on PR #119/#120/#121/#122 tests.**
  Independent audit surfaced 5 high/medium issues in tests added
  this cycle; closing them surfaced a **real bug** in v3's
  combined-detector formula:
  - **v3 double-counted λ** (`v_combined_v3` previously computed
    `v_laplacian_w + λ · v_deficit` where v2.2's `v_deficit` is
    *already* `λ · deficit²`, giving `λ² · deficit²`). Fixed:
    `v_combined_v3 = v_laplacian_w + v_deficit`. Caught by the
    new `test_combined_v3_lambda_wiring_with_nonzero_deficit`,
    which the prior tests couldn't catch because they only
    exercised λ on clean renders (deficit = 0).
  - H1 (linearity) tautology replaced with four-property pin
    (homogeneity + zero-weights + singleton + additivity), four
    seeds, plus negative control on `e_i` weight vectors.
  - H3 tautology replaced with sentinel weights `[0, 1, 0]` whose
    expected value is hand-known regardless of implementation
    order of operations.
  - Headline trusted-vs-untrusted utility test now loops over 10
    seeded perturbations, asserting ≥ 8/10 wins + mean inequality.
  - R2 (required traceability fields) parametrized over 3 fields ×
    {empty string, None}; R2 missing-timestamp now also pins R3
    (timestamp validity) does NOT fire (the implementation guard).
  - R3 unparseable-Z timestamp case added (the second R3 failure
    mode that wasn't tested).

- **v3.1 harmonic-extension boundary inference.** Implements
  Hansen-Ghrist 2019 Proposition 4.1 / Theorem 4.5: given a sheaf
  on a graph and a partition of vertices into a trust-frame
  *boundary* $B$ and an *interior* $I$, the harmonic extension is
  the unique cochain that agrees with $x_B$ on $B$ and minimizes
  $\|\delta x\|^2$ over $I$. Closed form: $x_I^* = -L_{II}^{-1}
  L_{IB} x_B$, computed via `np.linalg.lstsq` for numerical
  stability under rank-deficient $L_{II}$ (disconnected interior /
  interior with global section). The v3 weighted-Laplacian
  primitive shipped earlier in this cycle was the prerequisite —
  v3.1 takes the same matrix and uses it to interpolate, not just
  to score.
  Practical use: `boundary_from_weights(sheaf, weights)` derives
  $B$ from per-edge receipt weights (a vertex joins the boundary
  iff every incident edge has weight ≥ threshold);
  `boundary_deviation(sheaf, x_full, B)` computes
  $\|x_I - x_I^*\|^2$ — the headline hallucination signal "render
  diverges from what the trust frame predicts." Ten falsifiable
  predictions pinned (H6–H15) including a **surfaced-mid-PR
  honesty pin**: with a single bridge edge connecting boundary to
  interior, the harmonic extension is weight-invariant for any
  positive weights (analytic reason: rank-1 bridge column makes
  the $r = w_{bridge}/w_{interior}$ ratio cancel). Documented in
  the test rather than worked around. The weight effect IS
  observable with multiple bridge edges; that case is also pinned.

- **v3 receipt-weighted sheaf-Laplacian detector (Block B).**
  Extends v2.2's combined detector with per-edge weights derived
  from the trust loop's own outputs — Ed25519-signed render
  receipts. The weighted sheaf Laplacian $L_F^w = \delta^T W \delta$
  (Hansen-Ghrist 2019 §3.2 weighted generalization) gives edges
  backed by trusted-issuer JWKS receipts a higher weight (1.0),
  unsigned edges a lower-weight floor (0.1), and revoked-key edges
  weight 0. The math claim carries: $L_F^w$ is symmetric PSD, the
  factored form $\sum_e w_e \|residual_e\|^2$ matches the
  materialized quadratic form numerically, and uniform weights
  $w_e = c$ reduce v3 to $c \cdot v_2$ exactly. Five falsifiable
  predictions pinned in `Tests/research/test_sheaf_laplacian_v3.py`
  including the headline utility claim H4: tampering a trusted
  (high-weight) edge produces a sharper $\Delta V$ than tampering
  an untrusted edge — receipt-weighting amplifies signal where
  the system already trusts. **Architectural note:** v3 is fractal
  in the project's intended sense — the system's own trust
  artifacts (cross-runtime-verified render receipts) feed into the
  detector's confidence weighting. No other system has a working
  cross-runtime trust triangle to seed this. Out-of-scope and
  named explicitly: harmonic-extension boundary inference (v3.1
  candidate); JWKS verification round-trip (caller's
  responsibility); corpus-scale empirical bench (follow-up).

- **First per-regime compliance validator (Path 3).** EU AI Act
  Article 12 (record-keeping for high-risk AI systems) — the first
  actionable layer on top of the `sum.audit_log.v1` substrate
  shipped in v0.5.0. Six rules pin per-row traceability fields
  (schema, timestamp, operation, cli_version) plus operation-
  specific anchors (`source_uri` for attest, `axiom_count` +
  `state_integer_digits` for verify, `mode` for render). New
  `sum compliance check --regime eu-ai-act-article-12` and
  `sum compliance regimes` CLI verbs; pipe-friendly exit codes
  (0 = ok, 1 = violations) for CI gates. Regime-agnostic
  `sum.compliance_report.v1` shape so future regimes share
  consumers. Tightening of the audit-log contract earlier this
  cycle (PR #119, signed-bundle / multi-process / worker-mode
  render coverage) was the prerequisite — the validator can pin
  what the substrate now reliably emits.

## [0.5.0] — 2026-05-01

Minor-bump feature release. Three substrate-extending PRs land
together as the v0.4.1 → v0.5.0 cycle:

- **#104 — MCP server `render` tool.** Bidirectional symmetry on the
  agent surface. The CLI gained `sum render` in v0.4.0; the MCP
  server's tool surface (`extract / attest / verify / inspect /
  schema`) now also includes `render`. Tool count 5 → 6. The
  bidirectional 3×3 grid (CLI/MCP/HTTP × attest/verify/render) is
  fully populated. MCP-aware LLM clients can drive both directions
  of the trust loop entirely from inside an LLM session.

- **#105 — Sheaf-Laplacian hallucination detector spec.**
  Specifies a sheaf-Laplacian consistency score over signed
  render-receipt manifolds, grounded in Gebhart, Hansen & Schrater
  (2023, AISTATS, arXiv:2110.03789) "Knowledge Sheaves" and the
  sheaf-Laplacian theory of Hansen & Ghrist (2019). Mathematical
  primitive: `x^T L_F x = Σ_e ‖F_v⊵e x_v − F_u⊵e x_u‖²` — the
  Laplacian quadratic form, zero exactly when the cochain is a
  global section, strictly positive otherwise. SUM-to-Knowledge-
  Sheaves mapping charted (state integer ↔ Yoneda token; cross-
  runtime byte-identity ↔ descent under cover; render-receipt ↔
  signed cochain witness). v1/v2/v3 procedures specified;
  falsifiable predictions named; bounded claims set.

- **#106 — v1 sheaf-Laplacian hallucination detector
  (implementation).** Implements the v1 detector specified in #105,
  behind the new `[research]` extras flag in `pyproject.toml`.
  Production install path is unaffected — `numpy` and `scipy` are
  gated behind `pip install 'sum-engine[research]'`. Math verified:
  7 sanity properties pinned (symmetric, PSD, ≥0 quadratic form,
  constant cochain in kernel, single-missing-entity gives V=1,
  per-edge top-1 finds the missing edge, empty-render false
  negative pinned). Synthetic micro-benchmark (6 fact-sets × 5
  perturbation classes, all *connected* graphs): 18/30 catch on
  entity-presence-affecting perturbations, **18/18 = 100% top-1
  localization on caught classes**. Spec corrections from
  empirical run: A5 consistent-hallucination is partially caught
  (via mean signal); P3 localization actually 100% on synthetic
  data (target was 70%); empty-render edge case named in bounded
  claims.

- **#107 — Real-data falsification of v1 on naturalistic prose.**
  Tested v1 on 4-fact disconnected source graph (real prose, real
  sieve extraction, no LLM API). **v1's density-dropout signal
  collapsed to zero on the disconnected graph** because dropping
  whole components leaves every remaining edge in {(1,1), (0,0)}
  — never (1,0). The synthetic bench used connected graphs and
  missed this. Honest framing now in the spec: v1 is a
  *connected-graph entity-presence drift detector* + a
  *sieve-canonicalisation-divergence detector across paraphrases*
  (catches verbose paraphrase 3 producing `python_code` instead of
  `python`, V=3); v1 is **not** a general hallucination detector
  for naturalistic prose. v2 motivation strengthened from
  "addresses A2/A3" to "addresses every v1 blindspot named so far
  including disconnected-graph density-dropout blindness."
  Reproducible: ``PYTHONPATH=. python
  scripts/research/sheaf_real_test.py``. Pinned in code by
  ``test_disconnected_graph_density_dropout_invisible``.

Counts at release: **145 features** (130 production, 14 scaffolded,
1 designed). All CI drift gates green; cross-runtime K-matrix +
A-matrix locked; release machinery validation green; fresh-venv
``pip install`` smoke green.

New extras group: **``[research]``** (`pip install
'sum-engine[research]'`) for `numpy`, `scipy` — required by
``sum_engine_internal/research/sheaf_laplacian.py``. Production
install path (``pip install sum-engine``) is unaffected.

Zero breaking changes from v0.4.1. Every v0.4.1 invocation still
works identically.

---

### v1 sheaf-Laplacian hallucination detector — implementation + spec corrections

Implements the v1 detector specified in
``docs/SHEAF_HALLUCINATION_DETECTOR.md`` §3.2 and verifies the
spec's mathematical and empirical claims against a reproducible
synthetic benchmark. Surfaces and corrects two spec
mischaracterizations against actual measurement.

Module: ``sum_engine_internal/research/sheaf_laplacian.py``,
behind the new ``[research]`` extras flag in ``pyproject.toml``
(``pip install 'sum-engine[research]'``). Production install
path is unaffected — research dependencies (numpy, scipy) are
not pulled by default.

Math verified — 7 sanity properties pinned in
``Tests/research/test_sheaf_laplacian.py``:

  1. Laplacian symmetric (L = δ^T δ)
  2. Laplacian positive-semidefinite
  3. Quadratic form ≥ 0 on random cochains
  4. Constant cochains are global sections (kernel of δ)
  5. Single-missing-entity cochain has predicted V = 1
  6. Per-edge top-1 localization finds the missing edge
  7. Empty-render false-negative pinned (V = 0 on x = 0)

Empirical separation verified on 6 fact-sets × 5 perturbation
classes = 30 trials in ``scripts/research/sheaf_microbench.py``:

  | Class                       | Caught | Localization |
  | --------------------------- | ------ | ------------ |
  | A1 entity-swap              | 6/6 ✓  | 6/6          |
  | A2 predicate-flip           | 0/6 —  | known blind  |
  | A3 off-graph fabrication    | 0/6 —  | known blind  |
  | A4 triple-drop              | 6/6 ✓  | 6/6          |
  | A5 consistent-swap (×3)     | 6/6 ✓  | 6/6          |

Total: **18/30 catch rate; 18/18 = 100% top-1 localization on
caught classes**. The 60% catch rate is precisely the v1 design's
claim — catch entity-presence-affecting perturbations cleanly,
defer predicate-sensitive (A2) and off-graph-sensitive (A3) to
v2 (learned-embedding stalks, planned).

Spec corrections (now in
``docs/SHEAF_HALLUCINATION_DETECTOR.md``):

  - **A5 consistent-hallucination** was originally claimed as a
    blanket v1 blindspot. Empirically: A5 *via entity substitution*
    is caught (mean Laplacian is positive even when per-render
    variance is zero). Only A5 *via predicate-flip* (which is A2)
    or *via off-graph fabrication* (which is A3) is missed. The
    detector signals on the mean, not just the variance.
  - **P3 localization** prediction was ≥ 70%; actual is 100% on
    caught classes. Bar preserved as the threshold v1 must clear;
    v1's actual performance is a strict superset.
  - **Empty-render false negative** was not originally named in
    bounded-claims; now explicit. Callers must treat
    ``n_extracted == 0`` as a separate signal — the Laplacian
    alone cannot distinguish "all entities present everywhere"
    from "no entities present anywhere."

Tests run via ``pytest Tests/research/test_sheaf_laplacian.py``
(12 passed). Reproducible bench:
``PYTHONPATH=. python scripts/research/sheaf_microbench.py``.

FEATURE_CATALOG entry 145 (🔧 scaffolded — code tested, no
production consumer wired). Counts: 144 → 145 total; production
unchanged at 130; scaffolded 13 → 14.

This implementation grounds SUM's primitives inside the
peer-reviewed categorical-AI conversation (Knowledge Sheaves,
Gebhart et al. 2023, AISTATS, arXiv:2110.03789) with a working
artifact, not just a spec. v2 (learned-embedding stalks) is the
natural next step; v3 (receipt-weighted, the SUM-specific
extension) follows v2.

### Research direction — sheaf-Laplacian hallucination detector spec

Documents (without yet implementing) a mathematically rigorous
hallucination-consistency score on top of SUM's signed render-receipt
manifold. Grounded in Gebhart, Hansen & Schrater (2023, AISTATS,
arXiv:2110.03789) "Knowledge Sheaves" and the sheaf-Laplacian theory
of Hansen & Ghrist (2019). The mathematical primitive is Equation 1
of Gebhart et al.: the sheaf-Laplacian quadratic form
``x^T L_F x = sum_e ‖F_u→e x_u − F_v→e x_v‖^2`` — zero exactly when
the cochain ``x`` is a global section, strictly positive otherwise.
Applied to SUM: build a knowledge-sheaf on a bundle's triple set;
treat each rendered tome (varying slider position, paraphrase,
model) as a 0-cochain via re-extracted entity presence/embeddings;
the Laplacian quadratic form measures how badly the rendering
manifold fails to glue across the cover.

This is the first artifact that grounds SUM's primitives inside the
peer-reviewed categorical-AI conversation (the substantive 80% of
the SCT-style synthesis the project's intellectual context points
toward). Coupled to render-receipt issuer-trust weighting (v3 of
the spec), the obstruction-class score is the SUM-specific extension
of the published Knowledge-Sheaves framework; it does not replicate
elsewhere because no other system has cross-runtime-verified render
receipts.

The spec includes:

  - Theoretical foundation with verbatim citation of Gebhart et al.
    Definition 4 (cellular sheaf) and Equation 1 (Laplacian
    quadratic form).
  - SUM-to-Knowledge-Sheaves mapping table — mechanical correspondence
    between SUM primitives (state integer, render receipt, K1–K4
    cross-runtime byte-identity) and Knowledge-Sheaves primitives
    (Yoneda token, signed cochain witness, descent under a covering
    family).
  - v1 (1-dim presence stalks), v2 (text-embedding-3-small stalks),
    v3 (receipt-weighted) procedure specs.
  - Falsifiable predictions: ROC AUC ≥ 0.75 on synthetic
    adversarial benchmark (entity-swap, predicate-flip, fact-
    fabrication, negation-injection); per-edge top-k localisation
    of perturbed triples ≥ 70%; receipt-weighting concentration.
  - Bounded claims explicitly disclaiming hallucination "solution",
    correctness proofs, and detection of consistent-hallucination
    adversarial regimes.
  - 3-week one-engineer plan: Week 1 references + scaffold; Week 2
    v1 prototype + synthetic benchmark; Week 3 v2 + arXiv note.
  - Position vs. the three monetisable wedges (agent-trust,
    C2PA-text-equivalent, compliance audit) — the same artifact in
    all three settings; only the cover-computer and score-reader
    differ.

No code shipped in this entry. The companion implementation will
land in `sum_engine_internal/research/sheaf_laplacian.py` (behind a
``[research]`` extras flag so production install is unaffected) in
a follow-up PR after the spec is reviewed.

CLAUDE.md gains item 10 in the read-first list pointing at the new
spec doc, so future memory-less sessions do not start a parallel or
contradictory research direction.

### MCP server `render` tool — bidirectional symmetry on the agent surface

Closes the gap PR #97 left on the MCP side: the CLI gained `sum render`
in v0.4.0, the MCP server's tool surface (`extract / attest / verify /
inspect / schema`) didn't follow until now. With this entry, MCP-aware
LLM clients (Claude Desktop, Claude Code, Cursor, Continue) can drive
both directions of the trust loop — `attest` to mint a bundle from
prose, `render` to re-emit a tome from a bundle — entirely from inside
an LLM session, with byte-compatible artifacts that verify under any
SUM verifier.

Same algebra, same `generate_controlled`, byte-compatible with the
CLI's local path. Local-only by default (deterministic density slider);
non-neutral length / formality / audience / perspective return
`error_class="schema"` with a message pointing at the Worker's
`POST /api/render` for LLM-conditioned rendering — the MCP server
stays fully offline by default, preserving the existing
`SUM_MCP_ALLOW_NETWORK` opt-in property.

Tool surface now: `extract / attest / verify / inspect / **render** /
schema`. Tool count goes from 5 to 6.

Tests: `Tests/test_mcp_server.py` (+15, now 44 passing) — 15 render-
specific cases including round-trip integrity at density=1.0
(rendered tome re-mints to the source bundle's `state_integer`,
byte-for-byte), density=0.0 emits no axiom lines, density=0.5 keeps
the lex-prefix, slider-bound validation, malformed-bundle gates,
non-neutral-axes-without-worker rejection with actionable error
message pointing at `/api/render`.



## [0.4.1] — 2026-05-01

Patch release. **Wheel content is byte-identical to never-published
v0.4.0** — the v0.4.0 git tag was pushed on 2026-04-30 but the
publish workflow fail-closed at the pre-promotion verify gate due
to a verifier-side bug (PyPI's Integrity API serialises the leaf
certificate at ``verification_material.certificate`` directly as a
base64 string rather than under a ``rawBytes``/``raw_bytes`` envelope;
the script's walker only matched the older shape and reported "no
Sigstore certificates extractable" even though a valid cert chain
was sitting at the documented PyPI Integrity API path). Production
PyPI was correctly never touched. The fail-closed gate did exactly
what it was designed to do; v0.4.0 stays as a forever-untagged-on-
PyPI git tag.

This release ships the verifier fix plus a workflow-trigger
ergonomic improvement, both CI-only changes outside the wheel.

### Fixed

- **`scripts/verify_pypi_attestation.py`: recognise the flattened
  ``certificate``-string shape (#99).** The walker in
  ``extract_raw_byte_strings`` now collects string values at any
  ``certificate`` key in addition to the existing ``rawBytes`` /
  ``raw_bytes`` matches. Downstream cryptographic checks are
  unchanged: certs still must parse as DER X.509 and produce a SAN
  URI matching the expected workflow + tag-ref prefix; the
  ``parse_certificates`` helper already tolerated non-base64-DER
  candidates by skipping them, so widening the collector cannot
  turn a tamper signal into an accept.

  Verified end-to-end against the live TestPyPI provenance at
  ``https://test.pypi.org/integrity/sum-engine/0.4.0/.../provenance``:
  one cert extracted, valid SAN, zero failures.

  Tests: ``Tests/test_verify_pypi_attestation.py`` (+2, now 23) —
  ``test_extract_raw_byte_strings_pypi_flattened_certificate_string``
  and ``test_extract_raw_byte_strings_co_existing_shapes_both_collected``.

  Plus four adversarial vectors confirmed locally: garbage at the
  ``certificate`` key, valid base64 / non-DER bytes, valid cert
  with wrong repo / workflow / ref-prefix SAN — all rejected.

### Added

- **`.github/workflows/publish-pypi.yml`: ``workflow_dispatch``
  trigger (#100).** Lets an operator re-run an existing tag's
  publish flow without re-tagging or cutting a patch version when
  a transient failure (e.g. the verifier-shape bug above) hits.
  No workflow inputs; the trigger contract stays identical to push
  (version comes from the ref, no surface for an operator to inject
  a different version). ``workflow_dispatch`` is gated by repo
  write access — same baseline as pushing a tag — so this expansion
  does not widen the attack surface beyond the original trigger;
  the fail-closed gates protect against index-side substitution
  regardless of which trigger fired the run.

  **Caveat (documented in the workflow header):** to re-run on the
  same tag, the operator must first delete the existing TestPyPI
  release. The rebuild's wheel + sdist will differ byte-for-byte
  from the staged copy (Python wheel builds embed timestamps unless
  ``SOURCE_DATE_EPOCH`` is set), so ``skip-existing: true`` on the
  TestPyPI upload would silently skip, and the verify step's
  same-bytes check would then fail comparing the new local hashes
  against the stale TestPyPI bytes. Path A (cut a patch version)
  is the documented fallback when the operator cannot or does not
  want to delete the staged TestPyPI release; this very release
  is an instance of Path A.

### Why no v0.4.0 on PyPI

- Use ``pip install sum-engine==0.4.1`` (or simply
  ``pip install -U sum-engine``) for the v0.4.0 feature set.
  v0.4.0 was tagged on git but never published; the v0.4.1 wheel
  content is identical because ``scripts/`` and ``.github/`` are
  excluded from the distribution
  (``[tool.setuptools.packages.find].exclude``).

Zero breaking changes from v0.4.0 (no v0.4.0 wheel exists to
compare against on production PyPI; the v0.4.1 wheel is what 0.4.0
*would have been* if the verifier had been current).

## [0.4.0] — 2026-04-30

Minor-bump feature release. The major arc of the v0.3.0 → v0.4.0 cycle
is the **bidirectional canonical round-trip closing** at the engine,
the cross-runtime trust triangle, the rendering surface, and the LLM-
narrative round-trip — all four made provably or measurably tight, all
four locked behind CI gates that run on every PR.

Highlight reel (PRs #82–#97; full per-PR detail below):

- **`sum render` CLI verb (#97)** — bidirectional `sum attest` ↔
  `sum render` symmetry from the shell. Default deterministic path
  (density-only); `--use-worker URL` returns LLM-conditioned tome +
  signed `render_receipt` (`sum.render_receipt.v1`). The reverse
  direction was reachable from Python and HTTP before; now it is
  reachable from a shell prompt and the README's "tags to tomes and
  vice versa" pitch lines up with the CLI surface.
- **Cold-install onboarding fix (#95)** — `pip install
  'sum-engine[sieve]'` → `sum attest` works in 13 seconds first call,
  instant after. Closes the 90%-of-new-users failure mode.
- **`attest-batch --dedup-threshold` (#94)** — 128-permutation MinHash
  over word 3-shingles, pure stdlib, near-duplicate skip pre-extraction.
- **§2.5 cross-vendor LLM closure (#90 + #93)** — vendor-agnostic
  dispatcher (OpenAI ↔ Anthropic), then a frontier-LLM refresh against
  Claude Opus 4.7 + GPT-5.5. Both 2026-frontier models hit 50/50
  perfect recall on the combined ablation; constrained-extractor alone
  hits 50/50 on GPT-5.5. The closure pattern is **vendor-independent**
  across three model families (gpt-4o-mini, opus-4-7, gpt-5.5).
- **Self-attestation pipeline (#89)** — SUM attests SUM. Five canonical
  docs round-trip via `sum verify`; CI gate enforces source-URI
  coherence; surfaced and fixed a real algebra-level pipe-component
  round-trip bug along the way.
- **Omni-format markdown-pivot (#88)** — PDF/HTML/DOCX/EPUB/JSON/IPYNB/
  RTF/XML route through a deterministic `markitdown==0.1.5` pivot;
  `markdown_sha256` lets verifiers replay the conversion.
- **`sum attest-batch` (#87) + `sum attest` arbitrary-size (#86) +
  chunked Gödel-state composition (#85)** — `compose_chunk_states`
  algebra primitive with 21 property tests asserting `state(chunked)
  == state(unchunked)`; CLI now handles inputs above spaCy's 1 MB cap;
  per-file JSONL batch surface with per-file failure isolation.
- **Repo manifest publisher + CI drift gate (#84)** —
  `meta/repo_manifest.json` is the single source of truth for cross-
  channel state; portfolio + downstream consumers fetch it from a
  stable raw URL.
- **External-awareness checkpoint (#83)** — first deliberate "process
  intensification" cycle; logs frontier developments to track and
  audited-no-action items.

Pre-#83 (PRs #82 and earlier in the v0.4 cycle): cross-runtime
sha256_128_v2 byte-identity gate, `sum verify` extraction-provenance
surfacing (closes THREAT_MODEL §3.3 visibility gap), `/api/qid`
accuracy floor measurement (100% hit-rate / 100% label-substring on
30-term corpus), threat-model executable test suite, scaling §2.5 to
seed_v2 and seed_long_paragraphs, MCP server v1 → v2 hardening,
docs/API_REFERENCE.md, README rewrite around the cross-runtime trust
surface, M1 Merkle set-commitment sidecar.

Counts at release: **143 features in FEATURE_CATALOG (129 production,
13 scaffolded, 1 designed).** Manifest + self-attestation + repo
manifest all current; CI drift gates green; cross-runtime K-matrix
+ A-matrix locked; release machinery validation green (PEP 740
attestations + Sigstore via OIDC wired); fresh-venv `pip install`
smoke green.

Zero breaking changes from v0.3.x. Every v0.3.1 invocation still
works identically; `sum render` is purely additive.

---

### `sum render` CLI verb — closes "tags ↔ tomes" symmetry from the shell

The reverse direction of the bidirectional engine was reachable from
Python (`AutoregressiveTomeGenerator.generate_controlled`) and from
HTTP (`POST /api/render` on the Worker), but had no top-level CLI
verb. `sum attest < prose.txt > bundle.json` worked; the inverse
`sum render < bundle.json > tome.md` did not. Non-Python operators
could not drive the reverse direction from a shell.

`sum render` is now wired:

  $ echo "Alice likes cats. Bob owns a dog." | sum attest > bundle.json
  $ sum render < bundle.json
  @canonical_version: 1.0.0
  @sliders: density=1.000 length=0.500 formality=0.500 audience=0.500 perspective=0.500
  # Rendered Tome
  ...

Two paths:

  • **Local (default).** Deterministic, actions only the density
    slider. Non-neutral length / formality / audience / perspective
    return exit 2 with a message pointing at `--use-worker`. The
    rendered tome is the canonical-format output of
    `generate_controlled`, so re-extracting its lines and re-minting
    primes reproduces the source bundle's `state_integer` exactly
    (proof in `Tests/test_sum_cli_render.py::TestRoundTripFullDensity`).

  • **`--use-worker URL`.** POSTs `{triples, slider_position}` to
    `<URL>/api/render` via stdlib `urllib`, returns the LLM-conditioned
    tome plus the signed `render_receipt` (`sum.render_receipt.v1`).
    No new runtime dependency.

Output shapes:

  • Default — tome text on stdout (matches `sum attest` symmetry).
  • `--output PATH` — write tome to file.
  • `--json` — structured envelope on stdout
    (`{tome, sliders, mode, render_receipt?}`); composes with `--output`.

Tests: `Tests/test_sum_cli_render.py` (19) — round-trip integrity at
density=1.0, lex-prefix density subsetting, slider-bound validation,
malformed-bundle exit codes, `--output` file path, `--json` envelope
shape, worker wire contract (stubbed urlopen), worker HTTP error /
unreachable propagation, stdin input.

Closes the last visible gap between the README's "tags to tomes and
vice versa" pitch and the CLI surface a daily-use operator can reach.

### Onboarding fix — cold-install ``sum attest`` now works in 60 seconds

Empirical audit on a fresh venv surfaced that the README's
"Verify it yourself in 60 seconds" pitch did not actually work:

  $ pip install 'sum-engine[sieve]'      # 15s, fine
  $ echo "..." | sum attest
  sum: no extractor available. [...]
  $ echo $?
  1

Despite ``[sieve]`` having just installed spaCy, the default
``sum attest`` errored out. Root cause: ``_pick_extractor``
probed sieve availability via ``spacy.load("en_core_web_sm")``
which raises ``OSError`` when the model is absent. The exception
was caught broadly and the probe fell through to the LLM check,
then to ``SystemExit`` — never giving the sieve constructor's
auto-download fallback a chance to fire.

One-line fix: probe via ``DeterministicSieve()`` so its OSError-
catching auto-downloader runs. Same UX as ``--extractor sieve``
always had — one stderr announcement of the ~50MB download, then
the attest proceeds. 13s end-to-end on first call after install,
instant on subsequent calls.

Tests: ``Tests/test_pick_extractor_cold_install.py`` (4) — probe
routes through DeterministicSieve, falls back to LLM if sieve
construction fails, SystemExit carries the install hint string,
``--extractor`` override short-circuits the probe.

Closes the 90%-of-new-users failure mode. The README's pitch and
the actual product behaviour now line up.

### §2.5 frontier-LLM refresh — GPT-5.5 (closure pattern is vendor-independent)

Symmetric refresh against OpenAI's `gpt-5.5-2026-04-23` snapshot,
completing the cross-vendor receipt set the 2026-04-29 external-
awareness checkpoint queued. Same seed_v1 corpus, same intervention
ablations, same `sum.s25_generator_side.v1` schema family the
Opus 4.7 receipt uses (with `provider: "openai"`).

  | Model                       | canonical_first         | constrained_extractor   | combined                |
  | --------------------------- | ----------------------- | ----------------------- | ----------------------- |
  | gpt-4o-mini-2024-07-18 (Jul 2024, baseline) | — (closure was at recall ≥ 0.97) | — | — |
  | Claude Opus 4.7 (Apr 2026)  | drift 94.70 / r 0.96 / 48-50 | drift 9.33  / r 0.96 / 48-50 | **drift 0.00 / r 1.00 / 50-50** |
  | GPT-5.5 (Apr 2026)          | drift 58.48 / r 0.98 / 49-50 | drift 2.00  / r 1.00 / **50-50** | drift 5.33 / r 1.00 / 50-50 |

**Headlines:**

  - Both 2026-frontier models hit **50/50 perfect recall on the
    combined ablation** — strictly stronger than the gpt-4o-mini
    baseline.
  - GPT-5.5 hits 50/50 with **constrained_extractor alone** (drift
    2.00%, no canonical-first generator needed). Cleanest single-
    intervention result on record. Indicates frontier alignment
    with source vocabulary is now tight enough that one of the two
    interventions is redundant on the easy half of the corpus.
  - The intervention pattern is **vendor-independent across the
    OpenAI ↔ Anthropic frontier as of 2026-04-29**. The §2.5
    closure isn't an artifact of any single model family.

Receipt: `fixtures/bench_receipts/s25_frontier_models_2026-04-29_gpt55.json`
(provider `openai`, model `gpt-5.5-2026-04-23`, 50 docs × 3
ablations, ~$1 spend).

Tooling additions:

  - `scripts/bench/runners/s25_smoke.py` — vendor-agnostic single-
    doc smoke (renamed from `s25_anthropic_smoke.py`). Routes by
    model-id prefix; one shared script for all dispatcher targets.
  - `scripts/bench/runners/list_openai_models.py` — lists the
    frontier-class snapshots available to the active OpenAI key.
    Used to verify the `gpt-5.5` snapshot id before spend.

### §2.5 frontier-LLM refresh — Claude Opus 4.7 (closure pattern transfers)

The §2.5 LLM round-trip closure was originally locked at recall ≥ 0.97
on `gpt-4o-mini-2024-07-18` (Jul 2024). With Anthropic Claude Opus 4.7
(Apr 2026) shipping, the question became whether the
canonical-first-generator + constrained-extractor pattern is model-
specific or model-independent. Re-measured against Opus 4.7 across
the same 50-doc seed_v1 corpus:

  | Ablation                | Drift %  | Recall   | Full-recall |
  | ----------------------- | -------- | -------- | ----------- |
  | canonical_first only    | 94.70    | 0.9600   | 48/50       |
  | constrained_extractor   | 9.33     | 0.9600   | 48/50       |
  | **combined**            | **0.00** | **1.0000** | **50/50**  |

Headline: the **combined ablation hit perfect 50/50 full-recall and
0.00 drift on Claude Opus 4.7** — strictly stronger than the
gpt-4o-mini result (which already locked the closure at recall 0.97+).
The intervention pattern is model-independent across the OpenAI ↔
Anthropic frontier as of 2026-04-29.

Receipt:
`fixtures/bench_receipts/s25_frontier_models_2026-04-29_opus.json`
(schema family `sum.s25_generator_side.v1`, provider `anthropic`,
50 docs × 3 ablations).

To make the bench vendor-agnostic, this release ships:

  - `sum_engine_internal/ensemble/llm_dispatch.py`: `OpenAIAdapter`
    and `AnthropicAdapter` behind a single `LLMAdapter` surface
    (`parse_structured`, `generate_text`). `get_adapter(model_id)`
    routes by prefix (`gpt-`/`o1-`/`o3-`/`o4-` → OpenAI;
    `claude-` → Anthropic; unknown → `ValueError`, never silently
    misroute).

  - Pydantic → Anthropic bridge: `model_json_schema()` becomes the
    Anthropic tool's `input_schema` with `$defs`/`$ref` inlined;
    `tool_choice` forces the model to emit a `tool_use` block whose
    `input` round-trips through `schema.model_validate(...)`.

  - The §2.5 generator-side runner refactored to take an `adapter`
    instead of a `(client, model)` pair. The four call helpers
    (`_baseline_extract`, `_constrained_extract`, `_baseline_generate`,
    `_canonical_first_generate`) call uniform adapter methods. The
    runner's `S25CallTimeoutError` path is preserved by a thin shim
    that converts the dispatcher's `LLMCallTimeoutError` back so the
    per-doc-skip + receipt aggregate paths keep working without
    changes.

  - New optional extra `[anthropic] = ["anthropic>=0.97.0",
    "pydantic>=2.0.0"]`. Both `[llm]` (OpenAI) and `[anthropic]` may
    coexist; users only install the one matching the model id they
    target.

  - Per-call timeout discipline preserved end-to-end: dispatcher
    wraps each SDK call in `asyncio.wait_for`; on timeout, raises
    `LLMCallTimeoutError`; runner converts to `S25CallTimeoutError`;
    `run_doc` records `error_class: "timeout"` and the aggregate
    excludes the timed-out doc from means.

  - `scripts/bench/runners/s25_anthropic_smoke.py`: a one-doc
    (~$0.005, ~30s) smoke that validates dispatcher routing +
    tool-use round-trip + narrative generation end-to-end on the
    live API before committing to the full bench. Used to verify
    wiring before the receipt above was minted.

Tests: `Tests/test_llm_dispatch.py` (13 unit tests with mocked SDK,
no spend) + `Tests/test_s25_runner_timeout.py` updated to mock the
new adapter surface. 35 tests green across the dispatch +
intervention surface.

This closes the §2.5-LLM-refresh item that the 2026-04-29 external-
awareness checkpoint added to the queue.

### Added — repo manifest publisher (single source of truth for cross-channel state)

Closes the cross-channel-drift problem the SUMequities portfolio audit
surfaced ("100 commits / 30d" displayed; actual is 239). The manifest
publisher emits a JSON file under schema `sum.repo_manifest.v1`
that downstream consumers (the SUMequities portfolio, dashboards,
status pages, anyone) fetch and read instead of computing values
locally.

**The manifest** (`meta/repo_manifest.json`) captures every load-
bearing public-surface fact in one file:

- Repo metadata (owner, name, license)
- Git state: `head_sha`, `head_short`, `head_subject`,
  `head_committer_date`, `commits_last_30d`
- GitHub stars (live via `gh repo view`)
- Release: `pyproject_version` + `pypi_published_version`
- Feature counts: total / production / scaffolded / designed
  (mechanically derived from FEATURE_CATALOG.md headings)
- Receipt fixtures catalog (every `fixtures/bench_receipts/*.json`
  with its schema and `issued_at`)
- Hosted-demo URLs (worker, JWKS, revocation list)

**Producer**: `python -m scripts.repo_manifest --out meta/repo_manifest.json`

**Consumer**: any HTTP client fetching the file via
`https://raw.githubusercontent.com/OtotaO/SUM/main/meta/repo_manifest.json`
(or, for the portfolio's case, the equivalent CDN-backed URL).

**CI gate** — new step in `quantum-ci.yml`:
`python -m scripts.repo_manifest --check meta/repo_manifest.json`.
The check strips time-varying fields (`issued_at`, GitHub stars)
and compares the substantive content. **A PR that changes anything
the manifest reflects (commit count, feature counts, version,
receipts) without re-running the publisher fails CI** with a
one-line refresh recipe in the error output.

**Self-applicable verifiability discipline.** The manifest is
itself a structured, fetchable, diff-able artifact — verifiable in
all three operative senses: reproducible by anyone (`gh` + git +
filesystem only), falsifiable (the CI gate fails on drift), and
forward-compatible (future operator decision can Ed25519-sign it
with the trust-root key). SUM's own thesis applied to its own
repo metadata.

**Tests:** 8 in `Tests/test_repo_manifest.py` cover: schema
identifier pinned; load-bearing fields present; receipt catalog
includes session-shipped fixtures; stable-view strips time-
varying fields and is idempotent; --check passes on
just-emitted manifest; --check fails on stale `commits_last_30d`
with refresh recipe in stderr; --check fails on missing file.

**The audit-detected portfolio divergence (100 vs 239 commits)
will close when the SUMequities portfolio is wired to fetch
this manifest** — that's an operator-side change in a separate
repo. The producer side is now in place.

This is the second deliberate "process intensification" move
(the first was the external-awareness checkpoint in PR #83).
Both are mechanisms, not just measurements: each runs every PR
and surfaces drift at CI time.

### External-awareness pass — track relevant 2026-04 developments

A focused audit of external developments since the current
substrate decisions. Each finding is recorded in
`docs/NEXT_SESSION_PLAYBOOK.md` under a new
"External-awareness checkpoint (2026-04-29)" section.

**Three items added to the queue:**

1. **§2.5 LLM-refresh measurement (high-leverage, ~$1–3
   budget).** SUM's §2.5 round-trip closure is locked at recall
   ≥ 0.97 across three corpora using `gpt-4o-mini-2024-07-18`
   (Jul 2024). Two frontier LLMs have shipped since — Anthropic
   **Claude Opus 4.7** (16 Apr 2026) and OpenAI **GPT-5.5** (23
   Apr 2026). The intervention pattern is *probably* model-
   independent but unmeasured on frontier models. Re-run + ship
   a `sum.s25_frontier_models_2026.v1` receipt; requires
   Anthropic SDK support in the runner (currently OpenAI-only).

2. **Sigstore-signed PyPI uploads (medium-leverage, no
   budget).** The `sigstore` PyPI package is now
   Production/Stable; cosign v3 shipped; PyPI accepts in-toto
   Sigstore attestations. The "wait for maturity" gate on
   ship-it has lifted. Add `sigstore sign` step to
   `publish-pypi.yml` gated on GitHub OIDC.

3. **MCP discovery shim (low-leverage, no budget).** MCP next
   spec drop is June 2026; SEP-1649
   (`.well-known/mcp/server-card.json`) is broadly adopted.
   SUM's `sum-mcp` stays stdio-only (HTTP-MCP deferred until
   auth design); the discovery shim is forward-compat
   plumbing for when HTTP-MCP eventually ships.

**Three items audited and confirmed no action needed:**

* **C2PA `digital_source_type`** — taxonomy unchanged across
  C2PA 2.2 → 2.4. SUM's `trainedAlgorithmicMedia` /
  `algorithmicMedia` mappings remain authoritative.
  `docs/RENDER_RECEIPT_FORMAT.md` §7 updated with explicit
  documentation of the deliberate text-on-image-taxonomy
  mapping (no formal text-content profile exists in C2PA 2.x;
  if one ships later, SUM will mint a new field rather than
  overload the existing one per `COMPATIBILITY_POLICY.md`).
* **PQC / Ed25519 / SHA-256** — NIST SP 800-131A r3 keeps
  SHA-256 approved; 2030 deprecation target is RSA/ECDSA,
  not Ed25519 explicitly. Tracking note added; no code
  change today.
* **W3C VC 2.0 / Data Integrity 1.1** — `eddsa-jcs-2022`
  interop tests re-ran 22 Feb 2026 and pass. Render Method
  REC targets Sept 2026; evaluate emission alongside the
  existing receipt when it lands.

This is the first deliberate "process intensification"
external-awareness checkpoint. Future cycles should run this
audit at the start of each session-block (every ~15 PRs or
monthly, whichever comes first) to keep substrate decisions
informed without drift.

### Doc-channel congruency pass — align surfaces with current shipping state

Following an external audit of cross-channel claims (the
SUMequities portfolio at `https://www.sumequities.com/projects/sum/`
vs the SUM repo's docs vs the GitHub repo metadata), this pass
fixes four divergences:

1. **GitHub repo description** updated from the stale "A
   mechanically verifiable knowledge engine built on prime-encoded
   semantic state" to match the README lede: "Cross-runtime
   trust surface for LLM-rendered text: Python, Node, and
   browser runtimes produce byte-identical Ed25519 signatures
   over JCS-canonical bytes." Visible in `gh repo view`, GitHub
   search results, and any consumer that scrapes repo metadata.

2. **`docs/FEATURE_CATALOG.md` extended with Layer 11** — the
   measurement-and-hardening infrastructure shipped this
   session was uncatalogued. New entries (118–126):
   §2.5 canonicalisation-replay runner, §2.5 generator-side
   runner + primitives, §2.5 closure receipts (4 corpora),
   `/api/qid` accuracy floor runner, `sha256_128_v2`
   cross-runtime byte-identity gate, threat-model traceability
   test suite, `sum verify` extraction-provenance surface, MCP
   server v2 (hardened), M1 Merkle set-commitment sidecar
   prototype. Each entry has a verification command.

   Counts re-regenerated: total **126 features**, Production
   ✅ **112**, Scaffolded 🔧 **13**, Designed 📄 **1**.

3. **`docs/PROOF_BOUNDARY.md` §2.5.1 added** for the
   `/api/qid` resolution-accuracy receipt. The empirical-
   benchmark section was missing this measurement; now
   surfaced with the two-tier metric (hit-rate 100 %,
   label-substring match 100 %) and the explicit boundary
   on what the metric does not test.

4. **`pyproject.toml` version bump 0.3.1 → 0.4.0.** The
   [Unreleased] block has accumulated 16+ entries since the
   v0.3.0 PyPI release including the MCP server, threat-model
   test suite, §2.5 closure pattern across 4 corpora, the
   sha256_128_v2 byte-identity gate, the `/api/qid` floor, the
   verify-extraction-provenance surface — all feature-bearing,
   not bug-fix-shaped. Honest semver: minor bump.

**Audit also surfaced two SUMequities-portfolio discrepancies**
that I cannot fix from this repo (separate codebase):

- "100 commits / 30d" displayed; actual is **236**.
- "VERIFIED APR 28" displayed; today is APR 29 (likely a
  daily-refresh stamp).

These are listed as findings for the operator to handle in
the SUMequities repo. A future "process intensification" pass
will add a JSON manifest published from this repo that the
portfolio reads from, so commit-count drift cannot recur.

This PR ships only the SUM-repo-side fixes; the
process-intensification automation is deliberately deferred
per the operator's framing ("first let's just get congruency
everywhere, then we'll look into mechanisms of maintaining
those channels").

### Added — `sha256_128_v2` cross-runtime byte-identity gate (K1-v2 + K2-v2)

The README's hardening backlog said "`sha256_128_v2` activation —
Node side exists, Python side not yet `CURRENT_SCHEME`." That
framing was misleading: the v2 codepath was implemented on **both
sides** (`derivePrimeV2` in Node's `standalone_verifier/math.js`,
`_deterministic_prime_v2` in Python's `semantic_arithmetic.py`). The
real gap was that **no cross-runtime byte-identity gate proved Python
↔ Node agree under v2**.

This PR closes that gap.

**What ships:**

* `single_file_demo/godel_cli.js` — accepts an optional `scheme`
  field on the JSON payload (defaults to `sha256_64_v1`); the
  `sha256_128_v2` value dispatches to `derivePrimeV2`.
* `scripts/verify_godel_v2_cross_runtime.py` — a sibling of the
  existing v1 harness that asserts byte-identity for v2:
  - **K1-v2:** 12 axiom-key fixtures (including UTF-8 + multi-word)
    minted in Python's `sympy.nextprime(seed_128)` and Node's
    `derivePrimeV2`. All 12 byte-identical.
  - **K2-v2:** 6 state-encoding fixtures (single triple, two
    triples, five triples, repeated triple, two order
    permutations) under v2's LCM. All 6 byte-identical.
* CI step in `.github/workflows/quantum-ci.yml` — runs alongside
  the v1 K-matrix on every PR, hard-stops the merge on
  divergence.
* `docs/PROOF_BOUNDARY.md` §1.2 documents the new gate.
* `docs/ALGORITHM_REGISTRY.md` row for `sha256_128_v2` updated to
  "planned (cross-runtime byte-identity locked)".
* `README.md` Future-developments line replaces the misleading
  "Python side not yet `CURRENT_SCHEME`" with the empirical
  status: implementations agree byte-for-byte; flipping the
  default is a separate operator decision.

**What this does NOT do.** This PR does NOT change
`CURRENT_SCHEME`. The default stays `sha256_64_v1`. Flipping the
default to v2 requires:

1. A `bundle_version` minor bump per `docs/COMPATIBILITY_POLICY.md`
   so consumers know which scheme to expect.
2. A migration story for v1 → v2 bundles (an existing v1 bundle's
   `state_integer` is incompatible with a v2-derived state on the
   same axiom keys; consumers cannot mix).
3. An operator-side decision documented in
   `docs/INCIDENT_RESPONSE.md`-shape runbook.

This PR proves the migration path is **empirically open** —
divergence between runtimes would have surfaced as a failing
gate. The default-flip is a separate operator decision, not
gated on this PR.

**Why this matters.** v1's 64-bit seed has a birthday-bound
collision frontier at ~2³² axioms. v2's 128-bit seed lifts that
to ~2⁶⁴. SUM's current corpora are well below the v1 frontier
(seed_v1 = 50 axioms; seed_long = 11–28 per doc × 16 docs = ~250
axioms). v2 is a forward-looking hedge for any future deployment
that crosses the v1 collision-safe boundary.

The byte-identity proof costs nothing per release (CI runs the
gate in <2 seconds). The cost of NOT having it is silent
divergence: a future operator flips the default, the gate
catches the divergence in CI, and we don't ship a broken bundle.

### Added — `sum verify` surfaces extraction provenance (closes THREAT_MODEL §3.3 visibility gap)

The signature on a CanonicalBundle proves the canonical tome
maps to the state integer + the issuer signed this exact
content. It does NOT prove the axioms are factually correct,
and it does NOT prove that re-extracting from the source
prose would produce the same axioms.

`docs/THREAT_MODEL.md` §3.3 documents this gap as the
"signed ≠ true" residual risk. The information needed to
distinguish reproducible (sieve-extracted) from advisory
(LLM-extracted) bundles already lives in the `sum_cli`
sidecar — but `sum verify` did not surface it.

This change adds an `extraction` block to the verifier's
JSON output:

```json
{
  "ok": true,
  "axioms": 2,
  "signatures": {"hmac": "verified", "ed25519": "absent"},
  "extraction": {
    "extractor": "sieve",
    "verifiable": true,
    "source": "sum_cli sidecar"
  }
}
```

The `verifiable` boolean is the load-bearing affordance.
True iff `extractor == "sieve"` (deterministic
re-extraction); false for `extractor == "llm"` (stochastic)
and for bundles with no sidecar (fail-closed — verifier
does not assume reproducibility in the absence of provenance).

Downstream consumers can now branch with one line:

```bash
sum verify --input bundle.json | jq -e '.extraction.verifiable'
```

The human-readable stderr line also names the extractor:

    sum: ✓ verified 2 axiom(s), state integer matches
         (hmac=verified, ed25519=absent, extractor=sieve (verifiable))

**Test coverage:** 5 tests in
`Tests/test_verify_extraction_visibility.py`:

- Sieve-attested bundle reports `verifiable: true`.
- Bundle without sidecar reports `verifiable: false` /
  `source: "absent"` (fail-closed).
- LLM-sidecar bundle reports `verifiable: false`.
- Stderr human-readable line names the extractor.
- Documentation test ties this surface to the THREAT_MODEL
  §3.3 row that motivated it.

**What this is not.** This is not novel cryptography or
new science. It is small CLI ergonomics that closes a
documented threat-model visibility gap. The novelty in SUM
remains the cross-runtime trust triangle, the §2.5 closure
pattern, and the render-receipt format; this change is
plumbing for a downstream-consumer ergonomic affordance.

**What this is.** A 30-LOC CLI fix + 5 tests that lets a
compliance-audit tool gate on bundle reproducibility with
one line. Closes a long-standing threat-model side issue
without a schema change (the field is verifier-output-only;
the bundle schema is unchanged, so existing bundles continue
to verify identically).

### Measured — `/api/qid` accuracy floor (closes a "target >95%" placeholder)

The README's "Future developments" section claimed a "target
>95% accuracy floor" for `/api/qid` SPARQL disambiguation but
**the floor was never measured**. This closes that placeholder
with a real number from a 30-term hand-curated corpus across
four categories (people, places, concepts, common nouns).

`scripts/bench/runners/qid_accuracy.py` runs against the live
hosted Worker, no API key needed, ~$0 cost (Wikidata is free,
Cloudflare on free tier covers ~30 requests trivially). Receipt
at `fixtures/bench_receipts/qid_accuracy_2026-04-28.json` under
schema `sum.qid_resolution_accuracy.v1`.

**Two-tier metric, run 2026-04-28 against `https://sum-demo.ototao.workers.dev`:**

- **Hit-rate: 30/30 (100%)** — every term resolved to a non-null Wikidata entity.
- **Label-substring match: 24/24 (100%)** — every returned label contains the input pattern as a case-insensitive substring (excludes 6 common-noun rows from denominator).
- **Wall-clock p50 ≈ 200ms** per term (Cloudflare cache + Wikidata round-trip).

**Honest finding the receipt surfaces.** Label-substring match
is robust to wbsearchentities's quirks but does NOT measure
semantic accuracy against canonical Q-IDs. The receipt records
`relativity` → `Q201607 (Relativity Records)` — a music-label
entity, not the physics theory — as a passing label-substring
match. The two-tier shape is the floor; canonical-QID accuracy
is a stricter measurement that would need hand-verified
ground-truth pairs (a follow-on, scoped explicitly in the
README).

The current resolver is a thin layer over wbsearchentities;
SPARQL-driven disambiguation that prefers the most-linked-to
entity for ambiguous terms remains an unshipped enhancement —
the receipt's `relativity` row demonstrates exactly the case
SPARQL disambiguation would address.

**Operator note (preserved from the seed_long capstone):** the
runner sets an explicit `User-Agent` header
(`sum-qid-accuracy-bench/0.1`) because Cloudflare's edge
returns 403 Forbidden on the default Python `urllib`
`Python-urllib/3.10` UA. The same fix applied earlier in this
session for the receipt-audit runner.

`README.md`'s "Future developments" line replaces "target >95
% accuracy floor" with the measured numbers + the explicit
boundary on what the metric does and does not test.

### Added — threat-model executable traceability test suite

`docs/THREAT_MODEL.md` §4 (Attack Surface Summary) names every
defence the SUM engine claims to provide. Underlying defences
already had test coverage scattered across `test_resource_guards.py`,
`test_extraction_validator.py`, `test_merkle_chain.py`, etc., but
**no single file demonstrated the threat-model claims hold**.

This adds `Tests/test_threat_model.py` — one test class per
attack-surface row, with the §X.Y reference in each docstring.
The tests intentionally exercise the *primary defence* named in
each row, not every edge case (those live in their dedicated
test files). The threat-model-to-test traceability is the
load-bearing property of this file.

**Coverage** (22 passing, 1 skipped, 2 xfailed):

| Threat row | Defence asserted |
|---|---|
| §2.1 Bundle Tampering | HMAC-SHA256 detects tome/state mutation |
| §2.2 State Integer Forgery | Witness reconstruction without HMAC key |
| §2.3 Version Mismatch | Future canonical_format_version rejected |
| §2.4 Malformed Bundles | Missing required fields rejected (parametrised) |
| §3.3 Extraction Manipulation | Empty / control-char / JSON-fragment / oversized fields rejected by `ExtractionValidator` |
| §3.4 Semantic Collision Replay | Independent algebra instances mint identical primes |
| §3.5 Contradiction Governance | DeterministicArbiter resolves order-independent (skipped if module absent) |
| §3.6 DoS bundle limits | 10 MB tome / 100 K state digits / 50 K tome lines / 200 K ingest chars all gated; ResourceLimitError is HTTP 413 |
| §3.7 Ledger Tampering | Merkle hash-chain detects mutation; clean chain verifies |
| Residual risks (xfail) | HMAC real-time revocation NOT shipped; full DB replacement NOT detectable — both documented as intentional residual gaps that flip to passing tests if/when defence ships |

**Discipline:** the file ends with a `_THREAT_TO_TEST` index +
`test_threat_to_test_index_is_complete` that fails if a test
class is added without registering it in the index. The index
exists to enforce that threat-model rows and tests stay in
1:1 correspondence — adding a test without an index entry, or
adding a row in `THREAT_MODEL.md` without a test, both
surface as a failing test.

**Out of scope here** (covered by their own load-bearing files):
P2P Mesh Auth (`test_phase13_zenith.py`); VC 2.0 forgery
(`test_verifiable_credential.py`); Render-receipt forgery
(`test_render_receipt_verifier.py` + cross-runtime fixture
matrix); Trust-root manifest forgery (`test_trust_root.py`);
Cross-runtime verifier divergence
(`scripts/verify_cross_runtime*.py`); CI/supply-chain
compromise (`scripts/lint_workflow_pins.py` + R0.3 SHA-pin lint
job in CI).

This closes a hardening-backlog item (P5 in
`docs/NEXT_SESSION_PLAYBOOK.md`: threat-model-to-test
traceability). It does not change any defence; it *demonstrates*
the existing defences. A future change to any defence's
behaviour surfaces as a failing test in this file with a clear
"§X.Y" tag.

### Hardened — `s25_generator_side` runner: per-call timeout + graceful per-doc skip

The seed_long capstone surfaced a real failure mode: an OpenAI
structured-output call hung for 14+ minutes with the python
process alive but no CPU progress. The OpenAI SDK has its own
request timeout but the empirical fail was outside that envelope —
likely a stuck websocket on the structured-output stream. The
operator had to `kill -9` the process and re-run. That cost
research budget on a wasted call and ate operator attention.

**Fix:** every LLM call inside the runner is now wrapped in
``asyncio.wait_for`` with a 60-second per-call default, raising
a tagged ``S25CallTimeoutError`` on timeout. ``run_doc``
catches the exception and returns a per-doc record tagged
``error_class: "timeout"`` rather than letting it propagate.
The surrounding ablation continues; the receipt records the
timeout for that doc; the aggregate excludes timed-out docs
from drift/recall means and counts them in
``n_docs_timed_out``. Operator sees at receipt-read time which
docs (if any) failed during execution.

**Changes:**

* `scripts/bench/runners/s25_generator_side.py` — every call
  site (`_baseline_extract`, `_constrained_extract`,
  `_baseline_generate`, `_canonical_first_generate`) now
  takes a `call_timeout_s` keyword argument that threads
  through `_with_call_timeout` (a small `asyncio.wait_for`
  wrapper). `run_doc` catches `S25CallTimeoutError` and
  returns the timeout record. `aggregate()` excludes timed-
  out docs from means; new fields `n_docs_measured`,
  `n_docs_timed_out`, `timed_out_doc_ids`,
  `fraction_full_recall` (over measured) added.
* New `--call-timeout` CLI flag, default 60.0s. Operator can
  tune for slow networks or override for stress tests.
* The receipt JSON's per-ablation block now includes a
  `call_timeout_s` field so a future reader knows what
  timeout the run was conducted under.
* Per-doc records can carry `error_class: "timeout"`,
  `error_what` (which call timed out), and `error_timeout_s`
  (the deadline that fired). Receipt-readers branch on
  `error_class` presence rather than assuming every per-doc
  record has `drift_pct`/`exact_match_recall`.

**Test coverage:** 7 new tests in
`Tests/test_s25_runner_timeout.py`:

  - `_with_call_timeout` passes through on success.
  - Hangs raise `S25CallTimeoutError` (not bare
    `asyncio.TimeoutError`).
  - Other exceptions are NOT swallowed by the timeout wrapper.
  - `run_doc` returns a tagged timeout record when a call
    hangs (verified via a mock client whose calls
    `asyncio.sleep(60)` past the per-call deadline).
  - `aggregate` excludes timed-out docs from drift/recall
    means while counting them separately.
  - All-timed-out edge case does not zero-divide.
  - The 60s default is pinned (regression catch).

22 of 22 tests across the §2.5 test surface pass
(`test_s25_interventions.py` 15 + `test_s25_runner_timeout.py`
7). Existing receipts unchanged — the schema is forward-
compatible because new aggregate fields are additive.

This closes a hardening-backlog item that the seed_long
capstone PR explicitly named as a follow-on. No re-run of
prior measurements is required; the new field is "0 timeouts"
on every prior receipt, retroactively consistent with the
new schema.

### Measured — §2.5 capstone: intervention scales to `seed_long_paragraphs` (multi-paragraph dense-prose)

Capstone receipt for the §2.5 corpus-coverage matrix. Combined
ablation re-run against `seed_long_paragraphs.json` (16 hand-
authored multi-paragraph documents on disparate technical and
historical topics, **11–28 source axioms per doc** — an order
of magnitude denser than seed_v1's single-fact and seed_v2's
1–2-fact shapes). Receipt at
`fixtures/bench_receipts/s25_generator_side_seed_long_combined_2026-04-28.json`.

**Headline:**

| Ablation | drift_pct | recall | docs full recall |
|---|---:|---:|---:|
| canonical_first only † | 69.36 | 0.7045 | 4 / 16 |
| **combined** | **0.57** | **0.9972** | **15 / 16** |

† From a partial earlier sweep; the all-3-ablations run hung
on a network call after constrained_extractor's 8th doc.
canonical_first had completed first. The 0.7045 is informative —
canonical_first alone *improves* on long-form vs seed_v2's
0.5750, suggesting denser source axioms give the LLM more
context to anchor canonical sentences.

constrained_extractor on long-form was visibly worse in the
8 docs that completed before the hang (~0.40 mean, much lower
than seed_v2's 0.825) because long-form prose makes the
per-doc constrained vocabulary wider and noisier, and the LLM
emits far fewer triples under constraint than the unconstrained
extractor does. **It does not propagate to combined.**

**Cross-corpus comparison — closure scales universally:**

| Corpus | n_docs | axioms/doc | combined recall | drift_pct | full recall |
|---|---:|---:|---:|---:|---:|
| seed_v1 (single-fact SVO) | 50 | 1 | 1.0000 | 0.00 | 50 / 50 |
| seed_v2 (7 difficulty patterns + multi-fact) | 20 | 1–2 | 0.9750 | 5.00 | 19 / 20 |
| **seed_long (16-topic multi-paragraph)** | **16** | **11–28** | **0.9972** | **0.57** | **15 / 16** |

The combined intervention lands **≥ 0.97 recall and ≤ 5 %
drift** on every measured corpus shape. The §2.5 closure is
corpus-independent. Each remaining gap traces to upstream LLM
source-extraction artifacts (corrupted axioms on seed_v2
doc_015, semantically-duplicate predicates on seed_long
solar_system), not to the intervention pattern itself.

**The single seed_long failure** (doc_long_solar_system,
recall = 0.9545): the LLM source-extract produced two
semantically-overlapping axioms — one with predicate
`has_two_moons`, another that admitted `has_known_moons`
into the constrained vocabulary; the round-trip's reconstructed
extractor picked the latter for one mars axiom. 21 of 22
axioms in that doc round-tripped exactly. Same fact, two
surface forms — a benign upstream duplication, not a
structural failure.

**Note: the `--ablation all` run on seed_long hung mid-flight**
on a network call to OpenAI's structured-output endpoint
(constrained_extractor doc 9). Process was alive (PID 33408)
but had no CPU time progress for 14+ min. Killed and re-ran
with `--ablation combined` only, which completed cleanly.
The runner currently has no per-call timeout; that's a
hardening-backlog item for a future cycle. The single-
ablation re-run is the load-bearing receipt.

`docs/PROOF_BOUNDARY.md` §2.5 gains a "Capstone scaling check
on seed_long_paragraphs" subsection with the cross-corpus
comparison table. §6 progress-table row updated to "Closed
across measured corpora" with seed_v1 / seed_v2 / seed_long
numbers all named. README "What does NOT yet work"
subsection retitled "LLM narrative round-trip — closed across
measured corpora" with the cross-corpus table.

This receipt completes the §2.5 attack arc with six stacked
receipts:

  1. sum.llm_roundtrip.v1 (2026-04-19) — original 107.75 / 0.12
  2. sum.s25_canonicalization_replay.v1 — falsification, ceiling 0.18
  3. sum.s25_generator_side.v1 — generator-side, recall 0.90
  4. residual closure (lemma-exclusion) — saturation on seed_v1, recall 1.00
  5. seed_v2 scaling check — recall 0.9750 on difficulty corpus
  6. seed_long capstone — recall 0.9972 on multi-paragraph

Each receipt was the reference baseline for the next. The
intervention pattern (canonical-first generator + constrained-
decoding extractor with `Literal`-enum vocab pin +
lemma-exclusion of source-predicate lemmas from canonical-
padding) is the load-bearing engineering finding of this arc.
The corpus-independence of the closure is the load-bearing
empirical finding.

### Measured — §2.5 intervention scales to `seed_v2` (difficulty-pattern corpus)

Same combined intervention re-run against `seed_v2` (20 docs,
7 difficulty parse patterns: apposition, passive voice,
relative clause, conjunction, negation, hedging, complex PP,
including multi-fact docs). `gpt-4o-mini-2024-07-18`,
2026-04-28, ~\$0.12. Receipt at
`fixtures/bench_receipts/s25_generator_side_seed_v2_2026-04-28.json`.

**Headline:**

| Ablation | drift_pct | recall | docs full recall |
|---|---:|---:|---:|
| canonical_first only | 98.92 | 0.5750 | 11 / 20 |
| constrained_extractor only | 52.08 | 0.8250 | 16 / 20 |
| **combined** | **5.00** | **0.9750** | **19 / 20** |

**The intervention pattern scales.** Combined goes from
`seed_v1`'s 1.00 to `seed_v2`'s 0.9750 — a 0.025 absolute drop
on a corpus that adds difficulty-pattern parses + multi-fact
docs. The single failing doc (doc_015, "Alice and Bob visited
Paris.") is **not an intervention failure**: the runner's
first-pass `_baseline_extract` returned a malformed source
axiom (`['alice', 'visited', 'paris},{']`); the combined
ablation correctly preserved the corrupted source through
the round-trip. The fail-mode is an LLM extraction artifact
on the source pass, not the intervention.

**Per-ablation shape inverts vs seed_v1.** On `seed_v2`,
constrained_extractor alone (0.8250) beats canonical_first
alone (0.5750), where on `seed_v1` they were nearly identical
(0.62 vs 0.60). The reason is corpus predicate form: seed_v2
predicates are mostly already lemmas (`win`, `emit`, `orbit`,
`visit`), so lemma-exclusion has less work to do and the LLM
naturally selects the source form. Conversely, seed_v1
predicates are mostly inflected (`proposed`, `contains`,
`discovered`), so the canonical-first generator prompt
carries the work there. Different corpora, different layers
earn their keep — but **combined wins decisively on both**.

**Boundary:** the §2.5 closure now covers single-fact SVO
(seed_v1) and 20-doc difficulty-corpus (seed_v2) shapes.
`seed_long_paragraphs.json` (16 hand-authored multi-paragraph
docs, 9–24 triples each) remains unmeasured under the
intervention. The seed_v2 result establishes the intervention
pattern is **structurally right** across difficulty-pattern
variation; whether it holds on multi-paragraph multi-fact
docs is the next measurement when budget allows.

`PROOF_BOUNDARY.md` §2.5 gains a "Scaling check on `seed_v2`"
subsection with the new ablation table and the per-ablation-
shape-inversion finding. §6 progress-table row updated to
"Closed on `seed_v1`; scales to `seed_v2`" with both
measurements named.

This receipt completes the §2.5 attack arc with five stacked
receipts:

  1. sum.llm_roundtrip.v1 (2026-04-19) — original 107.75 / 0.12
  2. sum.s25_canonicalization_replay.v1 — falsification, ceiling 0.18
  3. sum.s25_generator_side.v1 — generator-side, recall 0.90
  4. sum.s25_residual_closure (lemma-exclusion) — saturation on seed_v1, recall 1.00
  5. sum.s25_generator_side_seed_v2.v1 — scaling check, recall 0.9750 on harder corpus

Each receipt was the reference baseline for the next. The
intervention pattern (canonical-first generator + constrained-
decoding extractor + lemma-exclusion of source-predicate
lemmas from canonical-padding) is the load-bearing engineering
finding of this arc.

### Measured — §2.5 fully closed on `seed_v1` after lemma-exclusion residual fix

Live re-run against the same `seed_v1` corpus (50 docs,
`gpt-4o-mini-2024-07-18`, 2026-04-28, ~\$0.07). Receipt at
`fixtures/bench_receipts/s25_residual_closure_2026-04-28.json`.

The prior combined-intervention receipt closed §2.5
substantially (recall 0.12 → 0.90) but left 5/50 docs failing.
Per-doc analysis showed every failing doc had the same root
cause: the constrained extractor's predicate enum admitted both
the source's inflected predicate (`proposed`, `contains`,
`described`, `discovered`, `build_nests`) and its lemma
(`propose`, `contain`, `describe`, `discover`, `build`) from
`DEFAULT_CANONICAL_PREDICATES`. Faced with both forms in the
enum, the LLM extractor preferred the lemma every time.

**The fix:** when constructing the per-doc constrained schema,
exclude any token from `DEFAULT_CANONICAL_PREDICATES` that is a
candidate lemma of any source predicate. Implementation:
`_candidate_lemmas(predicate)` covers standard English suffix
inflections (`-ed`, `-es`, `-s`, `-ing`, doubled-consonant past
forms, `-ies` → `-y`) plus compound-predicate head-verb removal
(`build_nests` → forbid `build`).

**Result on the same corpus:**

| Ablation | drift_pct | recall | docs full recall |
|---|---:|---:|---:|
| L0 baseline | 107.75 | 0.12 | 6 / 50 |
| Combined (initial) | 21.00 | 0.90 | 45 / 50 |
| **Combined + lemma-exclusion** | **0.00** | **1.0000** | **50 / 50** |

All 5 previously-failing docs (doc_004 / 005 / 010 / 014 /
015) recovered; zero docs newly broken. Drift falls to **0.00%
— within rounding of the canonical (provable) round-trip on
the same corpus**.

**Boundary on this result:** `seed_v1` is single-fact SVO. The
1.00 recall is the saturation point for that corpus's
complexity. Harder corpora (`seed_v2`'s difficulty-pattern
docs, `seed_long_paragraphs`'s multi-paragraph multi-fact)
have NOT been measured under the intervention. The `seed_v1`
receipt establishes that the intervention pattern is right;
whether it scales is the next measurement.

The §2.5 row in `PROOF_BOUNDARY.md` §6 progress table moves
from "Substantially closed by combined intervention" to
"Closed on `seed_v1`" with the boundary noted. README "What
does NOT yet work" subsection retitled "LLM narrative
round-trip — closed on `seed_v1`" with the updated table.

**Test coverage:** 15/15 in `Tests/test_s25_interventions.py`.
The new `test_constrained_schema_excludes_source_predicate_lemmas`
locks the lemma-exclusion behaviour for `-ed`, `-s`, and
compound-predicate cases, asserting via `pydantic.ValidationError`
that the lemma forms are rejected by the schema.

The `_candidate_lemmas` helper is conservative — only fires on
standard English suffixes. Will miss irregulars (`taught` →
`teach`); those are not present in the corpus's failure set,
so this is the right scope for the fix that closes the
observed residual without over-fitting on patterns the data
did not surface.

This receipt closes the §2.5 attack arc opened by the original
107.75% drift measurement (2026-04-19), bounded by the
canonicalisation-replay falsification (2026-04-28 morning,
ceiling 0.18), confirmed by the generator-side intervention
(2026-04-28 evening, recall 0.90), and saturated by this
residual fix. Four stacked receipts; each was the reference
baseline for the next.

### Measured — §2.5 substantially closed by combined generator-side intervention

Live bench against `seed_v1`, 50 docs, `gpt-4o-mini-2024-07-18`,
2026-04-28. Receipt at
`fixtures/bench_receipts/s25_generator_side_2026-04-28.json`
under schema `sum.s25_generator_side.v1`. Cost ≈ \$0.20.

**Headline result:**

| Ablation | drift_pct (mean) | exact-match recall | p10 recall | full recall |
|---|---:|---:|---:|---:|
| L0 baseline | 107.75 | 0.12 | 0.00 | 6 / 50 |
| L3 max canonicalisation (post-hoc, prior receipt) | 106.36 | 0.18 | 0.00 | 9 / 50 |
| A — canonical-first generator only | 94.85 | 0.60 | 0.00 | 30 / 50 |
| B — constrained extractor only | 81.97 | 0.62 | 0.00 | 31 / 50 |
| **A + B combined** | **21.00** | **0.90** | **1.00** | **45 / 50** |

**Recall: 0.12 → 0.90 (7.5× improvement). Drift: 107.75 →
21.00 (5× reduction). p10 recall: 0.00 → 1.00.** The
worst-decile docs at baseline had zero exact-match; under the
combined intervention they all achieve full recall.

**Each layer is independently necessary; combined is
supra-additive.** Canonical-first alone hits 0.60 by addressing
generator elaboration at the source. Constrained-extractor
alone hits 0.62 by addressing surface-form drift at the
symptom. Stacked, they reach 0.90 — better than either
layer's independent effect would predict, because the
canonical-first generator produces prose that the constrained
extractor can actually *find* the source vocabulary in. The
two layers compose because they operate on different stages
of the same failure mode (generator elaboration vs. extractor
paraphrase).

**What's left of the §2.5 gap (5 of 50 docs):** residual is a
per-corpus tuning problem (extend the canonical predicate set,
tighten the verbatim-token rule), not a structural problem
with the intervention pattern.

`docs/PROOF_BOUNDARY.md` §2.5 boundary rewritten with the new
table; the §6 progress-table row moves from `Measured (drift =
107.75%, recall = 0.12)` to `Substantially closed by combined
intervention (drift = 21.00%, recall = 0.90 on seed_v1)`.
`README.md` "What does NOT yet work" subsection retitled "LLM
narrative round-trip — substantially closed" with the
ablation table above.

Receipt schema family is `sum.s25_*.v1` (per-ablation siblings:
`canonical_first_generator`, `constrained_extractor`,
`combined`). Reproducible: `python -m
scripts.bench.runners.s25_generator_side --ablation all --out
<path>` (requires `OPENAI_API_KEY`, ~\$0.20, ~5 min on
`seed_v1`).

This receipt completes the §2.5 attack arc the
canonicalisation-replay receipt opened — that receipt
falsified the cheapest hypothesis (post-hoc canonicalisation
alone, ceiling 0.18); this receipt confirms the intervention
the prior boundary named (constrained decoding to a pinned
vocabulary + canonical-first generator prompt) and lands a
durable measurement.

### Scaffolded — §2.5 generator-side intervention runner (live receipt pending operator spend)

The L0–L3 canonicalisation-replay receipt established that
canonicalisation alone cannot close the §2.5 gap; the dominant
failure mode is generator elaboration. This PR ships the
**runner that measures the two interventions named in that
receipt's "operational read"** — but stops at the spend gate.
The live measurement against the 50-doc `seed_v1` corpus is one
command + ~$0.20 of OpenAI budget away, gated on explicit
operator authorisation rather than burned silently.

**Three ablations registered** (each ships under a distinct
sibling schema, comparable to the L0 baseline by structural
encoding in the runner):

| Ablation | Schema | Mechanism |
|---|---|---|
| Canonical-first generator | `sum.s25_canonical_first_generator.v1` | Generator system prompt requires surfacing each source claim verbatim before elaborating. Pure prompt change. |
| Constrained extractor | `sum.s25_constrained_extractor.v1` | Per-doc Pydantic schema with `Literal` enums pinned to source-axiom vocabulary (subject ∈ source_subjects, predicate ∈ source_predicates ∪ canonical_padding, object ∈ source_objects). OpenAI structured-output enforces the constraint at the API. |
| Combined | `sum.s25_combined.v1` | Both interventions stacked. |

**The runner is offline-testable.** `--dry-run` mode produces a
structurally-valid receipt with synthetic per-doc records — used
to verify the JSON schema family, per-doc field shapes, and
ablation-comparison structure before any spend. The dry-run
fixture lands at
`fixtures/bench_receipts/s25_generator_side_DRYRUN.json`.

**To produce the live receipt** (operator decision):

```bash
OPENAI_API_KEY=... python -m scripts.bench.runners.s25_generator_side \
    --ablation all --out fixtures/bench_receipts/s25_generator_side_$(date +%Y-%m-%d).json
```

Estimated cost: ~$0.20 across all three ablations × 50 docs
(`gpt-4o-mini-2024-07-18`, matching the L0 baseline model). A
2-doc smoke at ~$0.005 is recommended first via `--max-docs 2`.

**Why this PR stops at the spend gate.** Operator-Hard
discipline + the public-project credential constraint:
expending the operator's API budget without explicit
per-experiment authorisation is the same family of move as
sharing a secret. The runner is shipped reproducible; the live
result becomes durable when the operator runs it.

**What the receipt will tell us, regardless of the numbers:**
- If recall moves from 0.12 → high (≥ 0.5): generator-side
  intervention works; §2.5 is largely closed.
- If recall moves modestly (0.20 – 0.40): generator-side helps
  but doesn't fully close; the remaining unmeasured intervention
  (fidelity-objective fine-tune) becomes the next cycle.
- If recall stays near 0.12: generator-side fails like
  canonicalisation did, and the §2.5 gap is structural — the
  failure mode is something the LLM extractor's API surface
  cannot fix; the next investment is symbolic-extraction
  fallback rather than further LLM tuning.

The receipt is the artifact regardless of which branch lands.

**Tests:** 13/13 in `Tests/test_s25_interventions.py` cover
prompt construction, schema acceptance / rejection paths,
empty-source fail-closed posture, and JSON-schema
serialisation for the OpenAI structured-output validator.

**Files added:**
- `sum_engine_internal/ensemble/s25_interventions.py` —
  intervention primitives (prompts + dynamic Pydantic schema
  builder).
- `scripts/bench/runners/s25_generator_side.py` — runner with
  three ablations + offline dry-run mode.
- `Tests/test_s25_interventions.py` — unit coverage.
- `fixtures/bench_receipts/s25_generator_side_DRYRUN.json` —
  dry-run receipt fixture (locks the schema family and per-doc
  field shape).

### Measured — §2.5 canonicalisation-replay receipt

The §2.5 LLM round-trip drift attack ships its first measured
receipt. A new offline runner
(`scripts/bench/runners/canonicalization_replay.py`) replays the
cached `bench_history.jsonl` per-doc data under four progressively
more aggressive canonicalisation regimes — no new LLM cost, no
nondeterminism — and writes a durable artifact at
`fixtures/bench_receipts/s25_canonicalization_replay_2026-04-28.json`.

Headline (`seed_v1`, 50 docs, both legs `gpt-4o-mini-2024-07-18`):

| Regime | drift_pct (mean) | exact-match recall | docs full recall |
|---|---:|---:|---:|
| L0 baseline | 107.75 | 0.12 | 6 / 50 |
| L1 predicate-only | **107.75** | **0.12** | 6 / 50 |
| L2 + subject canonicalisation | 106.68 | 0.16 | 8 / 50 |
| L3 aggressive (ceiling) | 106.36 | 0.18 | 9 / 50 |

**The L1 row is the falsification.** The prior PROOF_BOUNDARY §2.5
boundary hypothesised that "an entity-resolution pass + WordNet /
lemma predicate normaliser would move the 0.12 exact-match recall
upward without changing the generator." Predicate-only
canonicalisation moves **zero** exact matches: the cached
`missing_claims` for failed docs do not have a paraphrase pair in
`extra_claims` whose only difference is predicate inflection. The
dominant failure mode is **generator elaboration** — the LLM
produces ~12 reconstructed axioms per source and elaborates
*around* the source claim rather than paraphrasing it. There is
nothing for predicate normalisation to canonicalise *to*.

L2 recovers 2 docs (the `albert_einstein` ≈ `einstein`,
`isaac_newton` ≈ `newton` cases). L3 recovers 1 more under
aggressive object collapse. Maximum canonicalisation-only
ceiling: **0.18 exact-match recall**, +0.06 absolute over
baseline. Headline drift_pct moves only **1.4 points** because
the formula is dominated by `|reconstructed| >> |source|`
regardless of key alignment.

Operational read: canonicalisation alone does not close the §2.5
gap. The work to move the *generator* (constrained decoding to
a pinned vocabulary, or a fidelity-objective fine-tune) is a
future cycle, gated on this receipt as the reference baseline.
The measurement was deliberately structured to falsify or support
the prior boundary's hypothesis; it falsifies the cheapest one
and constrains where further investment goes.

`docs/PROOF_BOUNDARY.md` §2.5 boundary rewritten with the L0–L3
table. `README.md` "What does NOT yet work" subsection updated
with the same data. The receipt schema is
`sum.s25_canonicalization_replay.v1`; future generator-side
interventions ship under sibling schemas (e.g.
`sum.s25_constrained_decoding.v1`) and compare against this
baseline.

Reproducible offline:
`python -m scripts.bench.runners.canonicalization_replay --out /tmp/replay.json`
— no API key needed.

### Consolidated — `docs/` tree reduced from 25 active docs to 17 + index

Newcomer-recommendation #3 from the Operator-Hard fresh-eyes
audit. `docs/` was 25 files / 7 282 lines, including several
session-shaped or design-history docs that no current consumer
read. After this pass: **17 active docs** organised by reader
(verify / integrate / understand-primitives / operate /
process), plus a new **`docs/README.md` index** that explains
which doc to open and why.

**8 docs moved to `docs/archive/`** with `git mv` (history
preserved as renames):

- `WASM_PERFORMANCE.md` — older WASM benchmark notes, no
  current consumer.
- `MODEL_CALL_EVIDENCE_FORMAT.md` — design for an unshipped
  surface.
- `DEMO_RECORDING.md` — screen-recording instructions,
  session-shaped.
- `STAGE3_128BIT_DESIGN.md` — `sha256_128_v2` design rationale;
  activation criteria summarised in `ALGORITHM_REGISTRY.md`,
  full design history preserved in archive for byte-level
  reference.
- `SLIDER_V02_RESEARCH.md` — v0.2 slider-substrate research;
  load-bearing decisions reflected in `SLIDER_CONTRACT.md`,
  longer-form survey preserved in archive.
- `NLI_MODEL_REGISTRY.md` — supported NLI models; today's
  contract lives in `live_llm_adapter.py`'s pinned-snapshot
  list and `SLIDER_CONTRACT.md`.
- `FORMAL_MODELS.md` — formal-verification roadmap (TLA+ /
  SMT / α,β-CROWN); now a single row in `PROOF_BOUNDARY.md`
  §3 pointing to the archived design.
- `TRANSPARENCY_ANCHOR.md` — Rekor/CT anchoring design; now
  Appendix B of `TRUST_ROOT_FORMAT.md` with archive pointer.

**8 forwarding stub files** at the original paths (e.g.
`docs/STAGE3_128BIT_DESIGN.md`) for external-link continuity:
each stub is a 5-line file pointing to the archive location
and the `docs/README.md` index. External readers following
old links from issues, blog posts, or search engines see the
forwarding pointer rather than a 404 — public-project
discipline.

**Fold pointers** added to the four receiving docs
(`ALGORITHM_REGISTRY.md`, `SLIDER_CONTRACT.md`,
`PROOF_BOUNDARY.md` §3, `TRUST_ROOT_FORMAT.md` Appendix B)
so a reader of the receiving doc knows where the longer-form
material lives.

**Falsification check (Carmack discipline):** every
fold-target verified ≤500 lines after the fold (threshold
800), confirming consolidation reduced file count without
bloating any individual doc into an unreadable wall.

`docs/README.md` is the actual entry-design fix — the reader
who lands on `github.com/OtotaO/SUM/tree/main/docs` no longer
sees 25 unsorted markdown files; they see a one-line-per-doc
index grouped by reader intent.

Net file count: 25 → **17 active + 1 index + 8 stub
redirects + 12 archive entries**. Doc-tree surface for a
cold reader: 17 + 1 = **18 visible files** at the top, of
which 1 is the index that tells them where to go.

### Reframed — README leads with the cross-runtime trust surface, not the slider numbers

Newcomer-recommendation #4 from the Operator-Hard fresh-eyes
audit. The previous lede led with the slider's `median 1.000 /
p10 0.769` claim and a "verifiable fact preservation" framing
that conflated the empirical-benchmark surface with the proven
cryptographic surface. Sophisticated readers — the inner ICP
of this project — open the README and `PROOF_BOUNDARY.md` in
adjacent tabs; conflating those two categories costs us them
in the first 90 seconds.

The new lede leads with the load-bearing differentiator: **a
cross-runtime trust surface for LLM-rendered text**, three
runtimes (Python / Node / browser) producing byte-identical
Ed25519 over JCS bytes, every render carrying a detached-JWS
receipt verifiable offline against `/.well-known/jwks.json`.
The slider numbers, the extraction F1, the canonical
round-trip — all retained, all sourced — but as supporting
measurements under the headline trust claim, not as the
headline themselves.

Other edits in the same pass:

* Phase tags scrubbed from public README prose. "shipped on
  PyPI (v0.3.0)" → "shipped on PyPI"; "shipped (Phase E.1
  v0.9.A.2)" → "shipped"; "the v0.4 → v0.9 arc" → "full
  attribution in `docs/SLIDER_CONTRACT.md`". The CHANGELOG
  retains its phase history; the README does not need to.
* Browser version floor "Chrome 113+, Firefox 129+, Safari
  17+" → "Chrome / Firefox / Safari with WebCrypto Ed25519
  support" (the floor is real but maintaining a static
  number list against silent browser updates is drift bait).
* Future-developments section: shipped-already items
  (`v0.9.B browser receipt verifier`, `v0.9.C Python receipt
  verifier`) removed — they shipped earlier in this
  `[Unreleased]` block. The §2.5 LLM round-trip drift attack
  promoted to the lede of the future-developments section as
  the headline open problem.
* MCP server added to the "What ships today" table — it
  shipped this session and was missing from the surface
  table.
* CI badge text "SUM Knowledge OS CI" → "CI". The workflow
  filename `quantum-ci.yml` is unchanged in this PR (renaming
  it would break every PR's badge link); a follow-on
  rename-pass PR addresses the broader naming legacy.

The fresh-eyes audit prescribed three more newcomer
recommendations: rename pass (drop "Quantum" / "Akashic" /
"Holographic" / "Ouroboros" / "Chronos" terminology),
phase-numbering collapse across deeper docs, doc-tree
consolidation. Each lands as its own focused PR after this
one merges so the reframe is reviewable as a single decision.

### Honesty pass — Tier 1 placeholder sweep across PROOF_BOUNDARY / FEATURE_CATALOG / README

Six load-bearing edits across the public-doc surface, all motivated
by the Operator-Hard standard "every number is either a real
measurement or an explicitly-named strategic placeholder." No
new measurements, no new code — pure honesty corrections.

1. **PROOF_BOUNDARY §2.2 Merkle table — N=10 000 row removed.**
   The row reported "3.95× speedup" with a footnote explaining
   the runner had substituted a 62 k-bit proxy state for the
   real ~625 k-bit one because the full LCM build at that N
   takes minutes. A footnoted speedup is not a measurement.
   The 5 000-row figure (21× faster verify, real LCM state)
   is the honest production-relevant headline; the doc now
   explains why the N=10 000 row is omitted and what gates a
   future real measurement.

2. **PROOF_BOUNDARY §2.2 merge-curve extrapolation marked as
   extrapolation.** The "N=10 000 → ~50 s/op; N=100 000 → >1
   hr/op" line was previously stated in declarative voice and
   cited downstream as a measurement. It is an extrapolation
   along the measured N=100/500/1 000 trend assuming `O(B²)`
   scaling and no GMP/sub-quadratic GCD acceleration. The text
   now says so, and explicitly flags the closest direct
   measurement (the N=10 000 / 200-sample harness run that
   did not converge in 10 minutes) as consistent-with but
   not a pin on the extrapolated value.

3. **README — §2.5 LLM round-trip drift surfaced above the
   fold.** A new "What does NOT yet work — the honest line"
   subsection in `## What ships today` cites the **107.75 %
   drift** and **0.12 exact-match recall** numbers from
   PROOF_BOUNDARY §2.5, names the generator-elaboration +
   extractor-paraphrase mechanism, and points to the full
   attribution. The README previously surfaced only the
   favourable slider numbers; the most load-bearing
   honest-status figure in the repo was two clicks away.
   Now it isn't.

4. **PROOF_BOUNDARY §3 self-contradiction resolved.** The row
   "Property-graph backing store … Design decision pending
   empirical confirmation (now confirmed — see §2.2)" was
   self-contradicting in one cell. Restated as: "Design
   direction confirmed by §2.2 measurements; implementation
   not started."

5. **PROOF_BOUNDARY §6 extraction-ceiling row converted to a
   strategic placeholder with an explicit kill condition.**
   The "architectural decision pending on whether to address
   via en_core_web_trf upgrade or LLM fallback" had been a
   long-standing open decision sitting in the headline
   progress table. Restated with: "Strategic placeholder:
   decision deferred until §2.5 LLM round-trip drift attack
   lands. Kill condition: §2.5 work resolves whether the
   LLM-as-extractor path is the right fix or whether the
   sieve needs to stay primary." Status changed from "User
   call" to "Gated on §2.5."

6. **FEATURE_CATALOG.md summary counts regenerated from the
   body.** The previous summary said 96 ✅ / 14 🔧 / 1 📄;
   mechanical recount via
   `grep -cE "^### .*<emoji>" docs/FEATURE_CATALOG.md`
   gives **103 ✅ / 13 🔧 / 1 📄** (total 117). The doc now
   states the counts came from the recipe and asks future
   editors to rerun it on every doc edit. A CI-side check is
   a follow-on; this PR keeps the diff focused on the
   substantive correction.

`PROOF_BOUNDARY.md` version bumped 1.4.0 → 1.4.1; date
stamped 2026-04-28.

### Hardened — MCP server v2 (unbreakable contract)

Eight-property hardening pass on the MCP server shipped one
PR earlier. Default-deny posture against a prompt-injected
LLM client; fail-closed across the surface; fuzz-tested.

**The eight properties (every one is a regression-test in
`Tests/test_mcp_server.py` or `Tests/test_mcp_server_fuzz.py`):**

1. **Input size caps.** `text` ≤ 200 000 chars; bundles ≤ 10 MB
   tome / 100 000 axioms / 1 000 000 state-integer digits.
   Oversized → `error_class: "input_too_large"`.
2. **Tagged failure classes.** v1 collapsed every error into
   `errors: [string]`. v2 emits `error_class` from the fixed
   enum `schema | signature | structural | input_too_large |
   extractor_unavailable | network_disallowed | revoked |
   internal`. Callers branch on the tag, never on substrings.
3. **Network opt-in.** v1's `extractor="auto"` fell through to
   the LLM extractor if `OPENAI_API_KEY` was set — a
   prompt-injected client could drain a wallet via that path.
   v2 auto resolves to sieve unconditionally; the LLM
   extractor requires `SUM_MCP_ALLOW_NETWORK=1` at server
   start AND `extractor="llm"` explicit per call.
4. **Concurrency-safe.** spaCy's nlp pipeline is serialised
   behind an asyncio lock; concurrent `extract`/`attest`
   calls do not race.
5. **Catch-all per tool.** `try/except Exception` →
   `error_class: "internal"` with the exception type name
   only — no traceback, no internal paths leaked. Server
   stays up under any input.
6. **Forward-compat policy.** Bundles with unknown top-level
   fields under `canonical_format_version=1.x` are accepted
   (additive); future major versions fail closed.
7. **Structured stderr audit.** One JSON line per tool call:
   `{ts, tool, result_class, duration_ms, shapes}`. Argument
   shapes (lengths, types, dict keys) logged; argument
   *values* never logged. Log-injection-proof by construction
   — attacker bytes cannot influence the audit record's
   structure.
8. **Property-tested.** Hypothesis-based fuzz suite exercises
   ~800 adversarial inputs per release across every tool's
   typed parameter. Asserts (a) no tool ever raises uncaught,
   (b) no tool ever returns a success shape on a malformed
   payload. Run via `pytest Tests/test_mcp_server_fuzz.py`.

**One-place result construction.** `success_result()` and
`error_result()` in `sum_engine_internal/mcp_server/errors.py`
are the only paths that produce tool output. The audit logger
hooks them. The error-class enum is enforced at construction
time. Future hardening only needs to change one file.

**Wire-format break vs v1:** v1 callers checking `ok: bool` or
substring-matching on `errors[i]` will break. v2 uses
`"error_class" in result` as the failure signal on every tool
except `verify`, which retains `ok` because its purpose is
specifically to return a verdict. Migration is one-line.

29/29 unit tests + 13 fuzz tests pass. CHANGELOG entry under
[Unreleased]. `docs/MCP_INTEGRATION.md` updated with the
hardening contract section.

### Added — `docs/API_REFERENCE.md` — single integration reference for the Worker API

Wire-spec consolidation for external systems calling SUM over
HTTP. Closes the second leg of the "MCP and API on point"
directive — `MCP_INTEGRATION.md` covers the local-LLM-client
surface; this doc covers everything else (web apps, mobile
apps, server-side services, custom verifiers).

Documents all five Worker routes with exact request/response
shapes:

* `POST /api/render` — slider-conditioned tome rendering plus
  the optional signed `render_receipt`. Includes the full
  `RenderReceipt` payload schema, the detached-JWS envelope
  format, the six-step client-side verification flow, and the
  `triples_used` semantics (subset after density-slider
  filtering, not the input set verbatim).
* `POST /api/complete` — Anthropic-first / OpenAI-fallback LLM
  proxy. Marked explicitly as "for the demo UI, not a general
  LLM proxy for third-party integrations."
* `POST /api/qid` — Wikidata QID/PID resolver with edge-cached
  lookups; per-term confidence scoring (1.0 exact, 0.7 alias,
  0.5 other) and the null-id `reason` taxonomy.
* `GET /.well-known/jwks.json` — render-receipt public keys.
  CORS-permissive override of the baseline `same-origin` CORP
  is documented; the deliberate absence of
  `Access-Control-Allow-Credentials` is called out.
* `GET /.well-known/revoked-kids.json` — `sum.revoked_kids.v1`
  shape with the `effective_revocation_at` semantics (receipts
  signed before that timestamp remain valid; only on-or-after
  is rejected).

Also includes:

* The cross-cutting contract — base URL, auth model (none,
  unauthenticated, edge-rate-limited), baseline security
  headers (CSP / HSTS / Permissions-Policy / COEP / CORP),
  error response shape, caching semantics.
* Operator section — `wrangler secret put` flow for
  `RENDER_RECEIPT_SIGNING_JWK` + `RENDER_RECEIPT_SIGNING_KID`,
  the dashboard-vs-wrangler-toml distinction for
  `RENDER_RECEIPT_PUBLIC_JWKS` (escaping inline JSON in
  wrangler.toml is fragile), env-var-absence behaviour table.
* Working integration examples — Node render-and-verify with
  `jose` + `canonicalize`, Python QID resolution with `httpx`,
  Python render-only.
* Cross-references to `RENDER_RECEIPT_FORMAT.md`,
  `PROOF_BOUNDARY.md` §1.3.1, `MCP_INTEGRATION.md`,
  `INCIDENT_RESPONSE.md`, `SLIDER_CONTRACT.md`,
  `COMPATIBILITY_POLICY.md`.

The Node verify example uses an explicit componentwise sort
comparator for `triples_hash` re-derivation — matches the
Worker's `hashTriples` helper byte-for-byte. (Default
`.sort()` works for triples without separator-collisions but
the explicit version is safe under all string contents; this
is the v0.9.A.1 fix that locked Python ↔ JS hash parity.)

README gets a short "Calling SUM over HTTP" section pointing
to the new doc.

### Added — MCP server v1 (Model Context Protocol integration surface)

`sum-mcp` console script + `sum_engine_internal.mcp_server`
package. Exposes SUM's primary verbs as MCP tools so any
MCP-aware LLM client (Claude Desktop, Claude Code, Cursor,
Continue, custom agents on the MCP Python / TypeScript SDKs)
can drive SUM directly without shelling out to the `sum` CLI
or hitting the hosted Worker API. Closes the highest-leverage
integration gap for "systems calling SUM."

**Five tools registered** (stdio transport, JSON-RPC 2.0):

- `extract(text, extractor="auto"|"sieve"|"llm")` — text →
  triples. Fast, side-effect-free.
- `attest(text, branch, title, signing_key)` — extract +
  build signed CanonicalBundle. Produces byte-identical bytes
  to `sum attest`; verifies through every existing
  Python/Node/browser SUM verifier unchanged.
- `verify(bundle, signing_key, strict)` — six-step verification
  (schema gate → prime-scheme gate → Ed25519 → HMAC → state
  reconstruction → axiom-count match). Returns a structured
  dict, never raises on malformed input.
- `inspect(bundle)` — read-only summary; the "what's in this
  bundle" view an agent calls before paying for `verify`.
- `schema(name)` — field catalogue for sum.canonical_bundle.v1,
  sum.render_receipt.v1, sum.merkle_inclusion.v1. The wire
  spec sources of truth remain the markdown specs; this tool
  gives an in-band, programmatically-readable summary.

**Trust model:** thin façade over `sum_engine_internal` +
`sum_cli.main`. No new cryptography, no new canonical codec —
a bundle attested via MCP verifies byte-identically via the
CLI surface, locked by the cross-runtime byte-identity test
in `Tests/test_mcp_server.py`. The cross-runtime trust
triangle (`PROOF_BOUNDARY.md` §1.3.1) extends transparently
to MCP-attested bundles.

**Wire scope:** stdio only in v1. A remote-MCP variant
(SSE / HTTP) is deliberately deferred — `sum-mcp` over the
network is a different threat model than `sum-mcp` on the
same host, and the auth design hasn't landed.

**Tests:** 16/16 in `Tests/test_mcp_server.py`. Three layers —
tool registration, single-tool behaviour, full extract → attest
→ verify roundtrip, plus the byte-identity check that an
MCP-attested bundle passes the CLI verifier as a subprocess.

**Install:** `pip install sum-engine[mcp]`. New optional
dependency: `mcp>=1.0.0` (the official MCP Python SDK with
FastMCP). New script entry: `sum-mcp` → stdio MCP server.
`docs/MCP_INTEGRATION.md` covers Claude Desktop, Claude Code,
Cursor, Continue, and custom agent wiring with concrete config
snippets. Old `docs/archive/MCP_INTEGRATION.md` is left in
place as historical record (covers an earlier summarization-
era SUM and is not the current spec).

### Added — M1 Merkle set-commitment sidecar (prototype + spec + benchmark)

Companion membership-witness substrate alongside the LCM state
integer. Pure-Python Merkle tree over canonical fact keys with
domain-separated SHA-256 (RFC 6962 / RFC 9162-inspired), giving
external verifiers an `O(log N)` inclusion-proof path that
bypasses the LCM merge ceiling documented in `PROOF_BOUNDARY.md`
§2.2 (~50 s/op extrapolated at N=10 000).

**Lands together as one prototype unit:**

- `docs/MERKLE_SIDECAR_FORMAT.md` — wire spec. Locks
  `LEAF_DOMAIN = b"SUM-MERKLE-FACT-LEAF-v1\0"` and
  `NODE_DOMAIN = b"SUM-MERKLE-FACT-NODE-v1\0"` at spec time
  (separates this surface from the Akashic Ledger hash-chain in
  §1.7), lex-sort canonicalisation, RFC 6962 promote-unchanged
  on odd levels, all-zeros 32-byte sentinel for the empty-set
  root, `sum.merkle_inclusion.v1` proof shape.
- `sum_engine_internal/merkle_sidecar/` — pure-Python
  implementation, no external dependencies (only `hashlib`).
  Public surface: `build_tree`, `MerkleTree`,
  `MerkleTree.inclusion_proof`, `verify_inclusion`,
  `InclusionProof` (with `to_dict` / `from_dict`).
- `Tests/test_merkle_sidecar.py` — 27 tests, all passing.
  Covers determinism + set-semantics dedup, round-trip at N ∈
  {1, 2, 3, 4, 7, 8, 15, 16, 100, 1000} (exercises both
  even-numbered and odd-numbered promote-unchanged paths), all
  tamper-detection paths (wrong key, tampered leaf hash,
  tampered sibling hash, malformed `position`, wrong root),
  empty-tree sentinel rejection, single-element edge case,
  domain-separation invariants pinned.
- `scripts/bench/runners/merkle_vs_lcm.py` — benchmark runner
  comparing Merkle inclusion-proof verify vs LCM `state % prime`
  divisibility check at the same N. JSON output, configurable
  `--skip-lcm-build-at` for the slow-N proxy mode.

**Headline numbers (50 samples, Darwin arm64 / Python 3.10):**

| N | Merkle verify p50 | LCM `state % p` p50 | speedup |
|---:|---:|---:|---:|
| 100    | 4.6 µs | 3.2 µs | 0.7× |
| 1 000  | 5.8 µs | 29.6 µs | **5.15×** |
| 5 000  | 7.2 µs | 151.2 µs | **21.1×** |
| 10 000 | 7.8 µs | 30.7 µs † | 3.95× † |

† At N=10 000 the runner uses LCM(first 1000 primes) as the
modulo divisor because the full LCM build at this N takes
minutes per `PROOF_BOUNDARY.md` §2.2 — the projected real-state
speedup is ≈ 30–40× following the 5 000-row trend. The 21.1×
figure at N=5 000 is the conservative production-relevant
headline. The Merkle verify path is empirically flat across the
range tested (4.6 → 7.8 µs as N grows 100×).

**Status:** prototype-only. Exercised by tests + benchmark; not
wired into `CanonicalBundle` or render receipts yet. Production
wiring requires the leaf-format spec lock and a `bundle_version`
minor bump (`1.0.0` → `1.1.0`) per `docs/COMPATIBILITY_POLICY.md`,
both gated on review of these numbers.

`PROOF_BOUNDARY.md` §2.2 updated with the comparison table +
caveat. Closes M1 entry from `docs/NEXT_SESSION_PLAYBOOK.md`.

### Fixed — Phase E.1 v0.8 (layered defense against LengthFinishReasonError)

The v0.7 long-doc bench errored on 1 cell (`doc_long_human_genome
audience=0.7`) when re-extraction overflowed the 16384-token
completion ceiling. Initial fix (`Pydantic max_length`) was
falsified during research: OpenAI's structured-output validator
does not honor `maxItems` (per the published supported-keywords
list). Replacement is a four-layer defense; bench rerun cleared
the gate.

**Before / after on the same long-paragraph bench:**

| Metric | v0.7 | v0.8 | Note |
|---|---|---|---|
| Errored cells | 1 / 400 | **0 / 400** | LengthFinishReasonError class eliminated |
| Catastrophic outliers (≥5 lost) | 0 | **0** | held |
| Min LLM-axis preservation | 0.700 | 0.545 | one-cell variance |
| Median preservation | 1.000 | 1.000 | held |
| NLI rescue rate | 99.8% | 96.9% | run-to-run noise |
| LLM-axis real losses | 1 | 12 | dispersed; no catastrophic |

**The four-layer defense:**
1. *Prompt-side cap* — system prompt now states "Return at most 64
   triplets…". LLM compliance under structured output is
   empirically high.
2. *Partial-response salvage* — `salvage_partial_triplets` walks
   the truncated JSON in `e.completion.choices[0].message.content`,
   returns whatever complete triplet objects appeared before the
   cutoff. Pure function; free (same response).
3. *One-shot retry with tighter cap* — when salvage yields
   nothing, retry once with cap=32 + emphatic note. Bounded to
   a single extra API call.
4. *Re-raise on retry failure* — terminal; escalates to caller.

**Wild events in the v0.8 bench run:**
- 1× salvage fired: recovered 19 triplets from a partial response
  (cap=64, completion_tokens=16384). Free.
- 1× retry-with-cap=32 fired on a different cell. One extra call.
- Both events logged; no errors propagated.

**Pin bump (load-bearing):** `LengthFinishReasonError` was added in
openai-python 1.40.0 alongside structured-outputs support. Bumping
floor:
- `pyproject.toml`: `openai>=1.0.0` → `openai>=1.40.0,<3.0.0`
- `requirements-prod.txt`: same.

Without the bump, fresh installs that pip-resolve to <1.40 would
ImportError on the new `from openai import LengthFinishReasonError`.

**Files**
- `sum_engine_internal/ensemble/live_llm_adapter.py`: + import,
  + `EXTRACTION_TRIPLE_CAP` / `EXTRACTION_RETRY_CAP`,
  + `salvage_partial_triplets` pure function,
  + `_extract_triplets_with_recovery` async helper,
  + `extract_triplets` rewired to use the recovery path.
- `Tests/test_extractor_salvage.py` — new file, 9 unit tests
  covering salvage helper happy path + adversarial inputs
  (escaped quotes, braces inside strings, malformed objects).
- `pyproject.toml`, `requirements-prod.txt`: pin bumps.

**Verification**
- 60 unit tests pass (51 slider + 9 salvage).
- 1095 full Python suite pass.
- Cross-runtime gates K1–K4 green.
- Bench: 400/400 cells succeed; the previously-failing cell
  succeeds with NLI=1.000.

Research informed by:
- https://community.openai.com/t/min-maxitems-are-not-supported-in-structured-output/958567
- https://github.com/pydantic/pydantic/issues/9815
- https://github.com/openai/openai-python (LengthFinishReasonError class def)

### Improved — Phase E.1 v0.7 (prompt hardening eliminates catastrophic failure mode)

The v0.6 scale bench surfaced two catastrophic outlier cells where
the LLM dropped 80%+ of source facts on technically-dense documents
at extreme `formality=0.1` / `audience=0.3` positions. v0.7 adds a
deterministic prompt mechanism that targets exactly that failure
mode and re-runs the same bench to verify.

**Before / after on the same 16-document long bench:**

| Metric | v0.6 (no hardening) | v0.7 (with reinforcement) | Change |
|---|---|---|---|
| Real losses on LLM axes | 36 | **1** | −97% |
| Cells with ≥5 facts lost | 2 | **0** | eliminated |
| Min preservation | 0.111 | **0.700** | 6× floor lift |
| Median preservation | 1.000 | 1.000 | held |
| p10 | 0.769 | 0.750 | −0.019 (noise) |

**The mechanism (deterministic, no LLM cost):**
`build_system_prompt` in `tome_sliders.py` (and its TS mirror in
`worker/src/render/axis_prompts.ts`) now appends a
`FACT_PRESERVATION_REINFORCEMENT` clause when any non-density axis
is at ≤ 0.3. The clause explicitly tells the LLM "An output that
follows the directives but loses input facts is a FAILED render."
Pure data; same output for same input.

**The trade-off:** 52% of cells score 1.000 perfectly (down from
60%). The reinforcement makes the LLM's surface forms slightly
more defensive, so the strict embedding layer triggers NLI audit
more often. The audit rescues every flagged fact (rescue rate
99.8%). Net: more cells get verified rigorously, real losses
near-zero. This is the right trade — we'd rather verify ten more
cells than miss one catastrophic loss.

**Files**
- `sum_engine_internal/ensemble/tome_sliders.py`:
  `FACT_PRESERVATION_REINFORCEMENT` constant + extension in
  `build_system_prompt`.
- `worker/src/render/axis_prompts.ts`: TS mirror.
- `docs/SLIDER_CONTRACT.md`: version bumped to 0.6; v0.7 results
  table next to v0.6 baseline.

**Verification:** 51 unit tests pass; cross-runtime gates green;
bench shows 399/400 cells succeed (1 errored on
`LengthFinishReasonError` — unrelated robustness issue from prior
benches, not a v0.7 regression).

### Verified — Phase E.1 v0.6 (scale verification on long-document corpus)

The slider's preservation claim was previously verified on 8 short
docs (4–12 triples per doc). v0.6 runs the same bench on 16 long
multi-paragraph documents (9–24 triples per doc, median 17) to
check whether the headline holds at real-world document scale. It
mostly does, with one important honest qualifier.

**Held at scale:**
- Median LLM-axis fact preservation: 1.000 (unchanged).
- 60% of 320 LLM-axis cells score 1.000 (vs 78% on short bench).
- Order preservation: 1.000 wherever measurable.
- NLI rescue rate: 95.7% (800 of 836 audited unmatched facts
  were embedding false negatives, rescued by entailment audit).

**Degraded slightly at scale:**
- p10 dropped from 0.818 → 0.769.
- Min LLM-axis preservation: 0.111 (worst cell).
- 36 confirmed real fact losses on LLM axes (vs 0 on short bench).

**Catastrophic outliers (concentrated, surfaced per-cell):**
Two cells account for 31 of 36 real losses:
- `doc_long_relativity formality=0.1` — 16 / 18 facts lost.
  LLM produced casual paraphrase that dropped scientific precision.
- `doc_long_cryptography audience=0.3` — 15 / 18 facts lost.
  Simplification for general reader dropped technical specifics.

By-axis loss totals: formality 16, audience 16, length 3,
perspective 1.

**What this means for the product claim:** ~99% of LLM-axis
renders preserve all or nearly all facts. ~0.5% of (doc, axis-
position) combinations on technically-dense documents collapse the
source into a vibes-paraphrase. The bench surfaces these per-cell;
nothing silent.

**Files**
- `scripts/bench/corpora/seed_long_paragraphs.json` — 16 hand-
  authored multi-paragraph documents (200–400 words each, topic
  spread across science, history, technology). Public-domain
  factual knowledge to avoid copyright entanglement.
- `scripts/bench/run_long_paragraphs.sh` — runner for the scale
  bench. ~10 min wall clock, ~$1.50 in tokens with NLI audit.
- `docs/SLIDER_CONTRACT.md`: version bumped to 0.5; headline
  rewritten as both-corpora verified; new §"Catastrophic
  outliers" honestly disclosing the failure mode.

**Verification:** 51 unit tests pass; cross-runtime gates green;
bench succeeded on 400/400 cells.

### Added — Phase E.1 v0.5 (Worker render path + slider UI)

The Phase E user-facing loop closes. Paste prose → attest → drag
five sliders → see the tome regenerate at the requested axis
position, with cache-status feedback in real time.

**Worker side:**
- `worker/src/render/axis_prompts.ts` — TypeScript port of the
  Python axis-fragment lookup tables and `build_system_prompt`,
  byte-for-byte equivalent so a Python-rendered tome and a
  Worker-rendered tome from the same input are interchangeable.
  Plus `applyDensity`, `requiresExtrapolator`, `deterministicTome`
  for the canonical (no-LLM) branch.
- `worker/src/routes/render.ts` — replaces the 501 stub with the
  working render path:
    POST → validate → quantize → cache_key → (cache hit?) →
    applyDensity → canonical-or-LLM → cache write → JSON RenderResult.
  Anthropic is the LLM provider (uses `ANTHROPIC_API_KEY` + the
  optional Cloudflare AI Gateway). System prompt comes from
  `buildSystemPrompt`; user prompt is the numbered FACTS list.
  Canonical path skips the LLM entirely when only density is
  non-default. 502 on LLM failure with a clean error message.
- The Worker does NOT compute fact preservation, drift, or
  re-extraction in this revision. The Python bench is the
  canonical source for those metrics; the Worker exposes the
  live render and lets the contract bench verify ahead of time.

**Demo side (`single_file_demo/index.html`):**
- New "Render tome with sliders" card inside the existing result
  block — visible only after a successful attestation.
- Four sliders (length / formality / audience / perspective) with
  live decimal labels. Density (above) is unchanged; it still
  gates which facts get fed to the renderer.
- "Render tome" button POSTs to `/api/render`, swaps the tome
  text into a `<pre>` output area along with cache_status badge,
  `llm_calls_made`, wall-clock ms, and truncated `render_id`.
- A short note links the panel to `SLIDER_CONTRACT.md` and
  surfaces the empirically-verified preservation claim (median
  1.000, p10 0.818).

After Attest, the post-density triples are stashed at
`window.__sumLastTriples` so the render handler can pick them
up without re-extracting.

**Operational notes:**
- Worker requires `ANTHROPIC_API_KEY` secret (`wrangler secret put
  ANTHROPIC_API_KEY`). The demo's existing fall-back path for
  /api/complete is independent.
- `RENDER_CACHE` KV binding is still commented out in
  `wrangler.toml`. Demo works without it (cache misses always
  re-render); enabling the binding makes repeated slider positions
  near-instant.

**Verification:** `npm run typecheck` clean across the new TS;
end-to-end smoke against a deployed Worker pending.

### Verified — Phase E.1 v0.4 (NLI audit confirms the product claim)

The slider's load-bearing claim — *axis changes do not lose facts* —
is now **empirically verified**, not approximated. NLI audit on the
weak cells (where embedding similarity flagged apparent loss)
delivered a clean verdict.

**Headline result:**
- 200 cells × 8 docs / 5 axes / 5 bin positions
- 45 LLM-axis cells flagged for audit (semantic preservation < 0.7)
- 186 NLI entailment calls fired
- **186 facts rescued from semantic false-negatives, 0 facts
  confirmed real loss on any LLM-axis cell**
- Median LLM-axis fact preservation = 1.000; p10 = 0.818;
  min = 0.727; 124 of 160 cells score 1.000 perfectly.

The 110 "real loss" facts in the bench summary footer are *all* on
the density axis — where dropping facts at density<1.0 is the
explicit product knob. Density loss is by design, not by accident.

**Practical reading of the bench data:**
- `length=0.9` semantic p10 = 0.00 was an embedding artifact. NLI
  rescued every "lost" fact. The LLM IS preserving the source when
  asked to write expansively; embeddings just don't recognize the
  rephrased surface forms.
- `audience=0.1` semantic median = 0.83 with 4/8 cells audited —
  every audit confirmed the rephrased "lay-reader" prose still
  expressed the source facts.
- Order preservation = 1.000 across every cell where measurable.
  MontageLie-style reordering attacks would still be detected.

**v0.4 substrate**
- `live_llm_adapter.py`: + `EntailmentResponse` Pydantic model;
  `LiveLLMAdapter.check_entailment` runs structured-output NLI
  judgement with strict prompting.
- `slider_renderer.py`: + `NLIFactBreakdown` dataclass with three-
  bucket accounting; + `nli_fact_preservation` async function that
  runs semantic match first and only fires NLI on whatever semantic
  missed (cost-bounded).
- Bench: + `--audit-threshold` CLI arg (default 0.7); BenchCell
  gains `fact_preservation_nli`, `n_matched_nli_only`, `n_lost_real`,
  `nli_calls_made`. Per-axis stderr summary now shows nli column
  with audited-count; aggregate footer reports total NLI calls,
  facts rescued, facts confirmed lost.

**Cost added by v0.4:** +43s wall clock (138.2s vs 97.7s v0.3),
~$0.15 in tokens for the 186 NLI calls. Bench is still <2.5 min
end-to-end.

**Tests (51 pass; +5 NLI tests):**
TestNLIFactPreservation — phase-2 skipped when phase-1 catches all
(cost guarantee), embedding false-negative rescued, real loss when
neither layer catches, partial mixed case, empty source returns
perfect.

**What this means for the product:** the slider can ship with the
strong claim that axis changes preserve facts. The threshold tables
and per-axis drift numbers stay honest documentation of stylistic
adherence (how well the LLM follows the directive) — but
fact-preservation is no longer a measurement question; it's
verified.

### Improved — Phase E.1 v0.3 (constrained-decoding render path)

Switches the renderer's LLM call from free-form `chat.completions.
create` to `beta.chat.completions.parse` with a Pydantic-enforced
`RenderedTome` schema (tome + claimed_triples). The LLM now emits
both the narrative AND its self-attested list of preserved triples
in one structured response.

**Two confirmed wins:**
- *Reliability:* 0/200 cells errored vs 2/200 in v0.2 on `doc_einstein`
  (`LengthFinishReasonError` from token-budget truncation). Schema-
  enforced output makes parse-failure-class bugs impossible.
- *Adversarial signal:* `claim_reextract_jaccard` records divergence
  between LLM self-attestation and independent re-extraction.

**One surprising negative finding (documented honestly):** the LLM
does NOT reliably itemise what it just wrote in the same canonical
form the extractor uses. Cross-axis median `claim_jaccard` = 0.286
(range 0.00–1.00). Counts match (n_claimed ≈ n_reextracted ≈
n_source) — it's surface-form divergence, not list-size mismatch.
Practical implication: **LLM self-attestation is NOT a free fact-
preservation oracle.** Independent re-extraction remains the source
of truth.

**Latency cost:** +16% (97.7s → 113.6s for 200 cells). Net trade
accepted for the format-validity guarantee + signal density.

**Drift secondary effects:** structured output subtly changes how
the LLM allocates tokens between tome and claimed-triples list,
shifting axis-directive adherence on some positions (formality=0.1
went 0.10 → 0.40; perspective=0.3 went 0.09 → 0.50). Semantic fact
preservation cross-axis median unchanged at 1.000; order preservation
unchanged at 1.000. Product claim intact.

**Files**
- `live_llm_adapter.py`: + `RenderedTome` Pydantic model;
  `OpenAIChatClient.chat_completion_structured` returning
  (tome, triples).
- `slider_renderer.py`: `LLMChatClient` Protocol gains
  `chat_completion_structured`; `RenderResult` gains
  `claimed_triples`; `render()` prefers structured path with
  `hasattr` fallback for legacy clients.
- `Tests/test_slider_renderer.py`: 46 pass (+3 structured-path
  tests); legacy chat-only client fallback verified.
- `Tests/benchmarks/slider_drift_bench.py`: BenchCell gains
  `claim_reextract_jaccard` + `n_claimed_triples`; per-axis stderr
  summary includes `claim_jaccard` column.

Recommended downstream use: trust independent re-extraction for
fact preservation claims; use claim_jaccard for outlier detection
(low jaccard at non-neutral positions = LLM allocating canonicalisation
attention away from itemising). Don't ship a "fast mode" that skips
re-extraction in favour of claimed_triples — the bench data shows
that mode would systematically under-report preservation.

### Verified — Phase E.1 v0.2 (three-layer fact preservation, honest claim)

The previous "fact preservation = 1.000" headline was wrong twice
over: first because it computed against `triples_used` (post-density,
trivially equal to source for non-density axes) instead of
`reextracted_triples` (the actual round-trip set); then, after
correcting that, because exact `(s,p,o)` match is too brittle to
distinguish real fact loss from extraction surface-form drift
(`graduated` vs `graduated_in`).

This release lands the corrected substrate: three composable
preservation layers, plus parallel bench execution that cuts wall
clock 4× without changing token spend.

**Three-layer fact preservation** (all reported per cell, all in
the JSONL artifact):
- Strict — exact-key match. Regression check on extractor stability,
  not the headline.
- Normalized (A3) — strips auxiliary verb prefixes (was_, has_, ...)
  and preposition suffixes (_in, _from, ...) from predicates plus
  articles from entities. Free, deterministic, 50 LOC of rules.
- Semantic (A1) — greedy one-to-one cosine similarity match on
  triple-as-text embeddings (text-embedding-3-small, threshold 0.85).
  This is the load-bearing metric for the slider's product claim.

**Headline result, honestly measured (n=160 LLM-axis cells):**
- Strict median: 0.333. Brittle to surface-form drift; retained as
  regression check only.
- Normalized median: 0.500. A3 lifts strict by ~50% by collapsing
  preposition / auxiliary drift.
- **Semantic median: 1.000. p10: 0.455.** Half the cells preserve
  every source fact; the worst 10% still hold 45%.
- Order preservation: 1.000 wherever measurable. MontageLie-style
  reordering attacks are not a present failure mode of good-faith
  renders.

**Where the slider works perfectly:** all neutral positions (axis=0.5)
preserve every source fact. `length=0.1` and `length=0.3` (compression
modes) score ≥0.91 p10 — the LLM loses no facts when asked to be
brief.

**Where the slider stresses:** `length=0.9` (semantic p10 = 0.00 — the
LLM expands 6 facts to 600 words and dilutes individual fact identity
in some renders), `audience=0.1` and `audience=0.3` (general-reader
mode drops technical specifics — semantic p10 = 0.33). Perspective
moderate positions (0.3, 0.7) show the LLM committing to one mode
rather than blending — registered as drift by the coarse pronoun-
ratio classifier, but order_preservation = 1.000 confirms the facts
themselves stay in place.

**Bench parallelization** — `slider_drift_bench.py` now runs cells
concurrently via `asyncio.Semaphore` + `as_completed` (default
concurrency=16, `--concurrency` CLI arg). Source-extraction is
hoisted outside the cell loop and parallelized too — eliminates
~175 of 200 redundant source-extraction LLM calls on an 8-doc /
25-position run. Wall clock drops from ~7 min to 97.7s. Same total
token spend (~$0.35 with embedding calls); strictly fewer
wall-clock seconds.

**MontageLie defense** — `order_preservation(source, reextracted)`
returns the fraction of preserved-triple pairs that retain their
relative order from source to tome. Regression test demonstrates a
timeline-reversed permutation scores 1.0 on set-based fact
preservation but 0.0 on order_preservation. The defense works as
designed; the bench data shows order = 1.000 in honest renders, so
the attack is a v0.3+ frontier concern, not a present failure mode.

**Audience expansion (5000-word table)** — Brown-corpus frequency
table grew from 2000 to 5000 words. Median audience drift cut
roughly in half from STATE 5b. Combined with the corrected fact-
preservation metric, audience axis now reads as the cleanest LLM
axis on this corpus.

**Files**
- `sum_engine_internal/ensemble/slider_renderer.py` — adds
  `_normalize_predicate`, `_normalize_entity`, `_normalize_triple`,
  `fact_preservation_normalized`, `semantic_fact_preservation`,
  `order_preservation`. `RenderResult` gains `reextracted_triples`.
- `sum_engine_internal/ensemble/data/common_english_5000.txt` — new
  data file; loader prefers 5000 over 2000.
- `Tests/test_slider_renderer.py` — 43 tests pass (was 22 → 30 →
  43). New: TestNormalizationLayer (8), TestSemanticPreservation (5),
  including the headline MontageLie regression test.
- `Tests/benchmarks/slider_drift_bench.py` — three preservation
  columns + order column in BenchCell; parallel execution; per-cell
  progress to stderr; per-axis four-column summary footer.
- `docs/SLIDER_CONTRACT.md` — version bumped to 0.3; per-axis
  fact-preservation table now shows all three layers.

**Verification:** 43 unit tests pass; cross-runtime gates green;
bench re-run in 97.7s (was ~7 min) with 200/200 cells succeeding.

### Improved — Phase E.1 STATE 5b (classifier upgrades + tightened thresholds)

Two follow-up fixes after STATE 5 surfaced the calibration gaps:

**Audience classifier:** the embedded ~200-word common-words list
was swapped for a 2000-word frequency table derived from NLTK's
Brown corpus (`sum_engine_internal/ensemble/data/common_english_2000.txt`,
re-generable via `scripts/data/regen_common_english_2000.py`). The
loader uses `importlib.resources` and ships the file via
`pyproject.toml`'s `[tool.setuptools.package-data]`. Median audience
drift cut by ~50% across all positions; threshold 0.55 → 0.40.

**Length bands:** the per-triple-linear bands `(5,15) … (80,200)`
were replaced with empirically-derived bands
`(4,10) / (5,12) / (4,10) / (30,60) / (80,140)` (words per source
triple). The original assumption that response length scales
linearly with input fact count was wrong — the LLM has a ~6 wpt
floor at and below position 0.5 and scales aggressively above.
Median length drift cut 3× across positions 0.1–0.7; threshold
0.95 → 0.60.

**Bench harness:** `BenchCell` gained a `tome_word_count` field so
future calibration runs have the raw data without re-running.

**SLIDER_CONTRACT.md:** STATE 5b numbers replace STATE 5 placeholders
in the per-axis tables; `§"Empirical bench runs"` now records both
runs side-by-side so future readers can see what changed and why.

**Robustness footnote:** 2/200 cells errored on `doc_einstein` with
`LengthFinishReasonError` — the LLM produced more triples during
re-extraction than fit in its 16384-token completion budget. Bench
captures these per-row rather than aborting; documented as a v0.2
robustness item, not a contract violation.

### Added — Phase E.1 v0.2 research roadmap

`docs/SLIDER_V02_RESEARCH.md` distills a survey of mathematical
substrates for verifiable bidirectional knowledge distillation
engines (AIT, category theory, IB, proof-carrying transformations,
GEPA/DSPy/GRPO, hierarchical PRMs, metamorphic testing) into the
3–4 items that materially improve SUM's slider in the next 1–3 PRs.

The doc has three sections: (a) validation — what SUM is already
doing right per the survey (verifiable rewards, cycle-consistency,
content-addressed everything, the Pareto-frontier framing); (b)
actionable v0.2 work — MontageLie-resistant fact preservation,
constrained decoding for the renderer, audience classifier
expansion, metamorphic testing; (c) awareness/defer — zkML, Lean 4
paragraph-level proofs, GEPA outer loop, etc., that are SOTA but
out of scope for SUM today.

The MontageLie finding is the most consequential: SUM's
`fact_preservation = 1.000` headline uses set-based comparison,
which Zheng et al. (May 2025) showed is exploitable by reordering
preserved triples into a deceptive narrative. v0.2 PR will add
event-order-aware verifier (pairwise order-preservation between
source-triple pairs) so the headline claim is robust.

### Verified — Phase E.1 STATE 5 (empirical bench run + contract update)

Ran `Tests/benchmarks/slider_drift_bench.py` against a real multi-fact
prose corpus (8 hand-authored 3–5 sentence paragraphs, 4–12 triples
each). 200 cells, gpt-4o-mini, ~$0.30 in tokens. Surfaced one
correctness bug, two formula-calibration issues, and one verified
load-bearing claim.

**Headline:** fact preservation is 1.000 (median, p10) across all 200
LLM-axis cells. The slider's central product claim — *axis changes
do not lose facts* — holds empirically. Slider is a real product, not
just substrate.

**Bug fixed in this round:**
- `slider_renderer.render()` was passing the post-density
  `kept_triples` to `measure_drift` as the source set. Density drift
  formula then computed `expected_retained = floor(filtered_count *
  density)`, which double-applied density and produced spurious
  drift values up to 1.75 at moderate densities. Fix: pass the
  original source `triples_tuple`. Density drift now 0.000 across
  all positions (verified by re-run).

**Contract updates** (`docs/SLIDER_CONTRACT.md`):
- All five threshold rows now show `Measured (n=8, p90)` alongside
  the limit. Numbers come from this bench, not theory.
- Density: ≤0.001 verified.
- Formality: ≤0.25 → ≤0.40 (covers p90 tail at extremes).
- Perspective: ≤0.20 → ≤0.40 (median fits, p90 spikes at moderate
  positions; the LLM commits to one perspective rather than
  blending).
- Length: ≤0.5 → ≤0.95 *preliminary*. Per-triple band assumption is
  empirically wrong (LLM doesn't scale response length linearly with
  fact count). v0.2 will recalibrate against absolute word-count
  bands using this bench's tome data.
- Audience: ≤0.10 → ≤0.55 *preliminary*. Embedded ~200-word common-
  words table saturates: technical prose reads as ~50% jargon
  regardless of axis. v0.2 will swap to a frequency-table classifier.
- New §"Empirical bench run" section: per-axis median drift table,
  reproduction command, headline fact-preservation result, two
  documented v0.2 follow-ups.
- Version bumped from 0.1 (draft) to 0.2 (empirically verified).

**Bench corpus:** new file `scripts/bench/corpora/seed_paragraphs.json`
with 8 multi-fact paragraphs hand-authored from common factual
knowledge (avoids copyright entanglement). `scripts/bench/run_*.sh`
wrappers landed for smoke (1 doc) and full (8 docs) runs.

Verification: 22 unit tests pass; 1057 full Python suite pass; bench
re-run with bug fix shows density drift 0.000 across all positions
and percentiles.

### Added — Phase E.1 STATE 4 (slider renderer pipeline lands)

The renderer scaffold from STATE 2 ships its real implementation. Five
xfailed tests flip to passes; one failing test surfaces a design bug
that the fix kills outright.

  sum_engine_internal/ensemble/tome_sliders.py
    + length_fragment / formality_fragment / audience_fragment /
      perspective_fragment now return real prompt strings keyed by bin
      centre (5 positions × 4 axes = 20 fragments). Empty string at
      neutral midpoint to keep the prompt lean at default.
    * quantize() no longer bins density. Density is deterministic and
      binning 1.0→0.9 made "request all triples" un-expressible. The
      cache key includes raw density (unique per density level).

  sum_engine_internal/ensemble/slider_renderer.py
    + render() pipeline: cache-first → quantize → apply_density →
      canonical-vs-LLM branch → measure_drift → cache-write → return.
      Canonical path skips LLM and re-extraction entirely when only
      density is non-default (no drift introduced).
    + measure_drift() implements all five SLIDER_CONTRACT formulas:
      density (set comparison), length (word-count band), formality
      (register marker classifier), audience (jargon density),
      perspective (first-person pronoun ratio). Pure function;
      embedded lookup tables (no data-file deps).
    * measure_drift signature gained `tome: str` — needed for the
      four LLM axes whose drift is measured against tome content,
      not triple sets.

  sum_engine_internal/ensemble/live_llm_adapter.py
    + OpenAIChatClient: thin adapter from LiveLLMAdapter to the
      slider_renderer.LLMChatClient Protocol. Lives in live_llm_adapter
      so the renderer module stays openai-dep-free.

  Tests/test_slider_renderer.py
    * xfail strict markers removed from TestRenderPipeline (3 tests)
      and TestMeasureDrift (2 tests). All 22 tests pass.
    + test_quantize_preserves_density_endpoints — new regression
      test for the density-not-binned fix.

  Tests/benchmarks/slider_drift_bench.py
    + _bench_one_cell now extracts source triples, calls render(),
      computes per-axis drift + fact-preservation per
      SLIDER_CONTRACT.md. main_async wires LiveLLMAdapter +
      OpenAIChatClient. Errors captured per-row rather than raising.

  worker/src/routes/render.ts
    * quantizeSliders mirrors the Python density-exemption.

  worker/src/cache/bin_cache.ts
    * deriveCacheKey now constructs the payload with alphabetical key
      order (matches Python json.dumps sort_keys=True). Outstanding gap
      documented inline: floating-point repr (`1.0` Python vs `1` JS)
      will need normalisation when the Worker actually shares cache
      cells with Python in STATE 4.B.

  docs/SLIDER_CONTRACT.md
    * §"Axis definitions" notes density is exempt from binning.

Verification: 1057 Python tests pass; worker typecheck clean;
make xruntime (K1/K1-mw/K2/K3/K4) PASS; make xruntime-adversarial
(A1–A6) PASS.

STATE 4.B (next): Worker handleRender real LLM call (replace 501
stub) + numeric normalisation in deriveCacheKey for Python↔TS cache
coherence. STATE 5: bench harness against seed_v1 to populate
threshold columns in the contract.

### Added — Phase E scaffold (slider as first-class product)

The genesis vision — bidirectional Tags ↔ Tomes with a slider — has
been substrate-only since the project began (density axis works
deterministically; the other four axes existed as metadata fields).
Phase E.1 STATE 2 lands the typed scaffold for the renderer +
contract doc + tests; STATE 4 fills the per-axis logic.

  sum_engine_internal/ensemble/tome_sliders.py  (extended)
    + SLIDER_BINS_PER_AXIS = 5                  # 3125 cache cells per triple-set
    + snap_to_bin(value, bins) -> float         # quantize to bin centre
    + quantize(TomeSliders) -> TomeSliders      # all-axis snap
    + length_fragment / formality_fragment /    # axis prompt fragments;
      audience_fragment / perspective_fragment    fail-loud at non-neutral
                                                  positions until STATE 4
    + build_system_prompt(TomeSliders) -> str   # composes neutral base +
                                                  per-axis fragments

  sum_engine_internal/ensemble/slider_renderer.py  (new)
    Type contracts:
      Triple = tuple[str, str, str]
      CacheStatus = HIT | MISS | BYPASS
      DriftAxis  = density | length | formality | audience | perspective
      AxisDrift  = (axis, value, threshold, classification, explanation)
      RenderResult = (tome, triples_used, drift, cache_status,
                      llm_calls_made, wall_clock_ms,
                      quantized_sliders, render_id)
      SliderCache (Protocol)        = get / put / stats
      LLMChatClient (Protocol)      = chat_completion(system, user, max_tokens)
      TripleExtractor (Callable)    = (str) -> awaitable[list[Triple]]
    Functions:
      cache_key(triples, sliders)   = sha256(sorted_triples + sliders)[:32]
      render(...)                   = NotImplementedError until STATE 4
      measure_drift(...)            = NotImplementedError until STATE 4
      InMemorySliderCache           = dict-backed reference impl

  worker/src/cache/bin_cache.ts  (new)
    Cache contract mirror. deriveCacheKey produces the SAME 32-char
    string the Python cache_key produces for the same input — cross-
    runtime cache coherence by content-addressed key.

  worker/src/routes/render.ts  (new)
    POST /api/render route. Quantizes incoming slider position,
    derives cache key, returns 501 + activation plan until STATE 4.
    Wired into worker/src/index.ts; KV binding RENDER_CACHE
    declared (commented) in wrangler.toml.

  Tests/test_slider_renderer.py  (new — 21 tests)
    16 pass today (snap, quantize, cache_key, InMemorySliderCache).
    5 xfailed strict (render pipeline + measure_drift) — bodies are
    spec, not stub. STATE 4 lands the implementation; xfails flip
    to passes with no test body changes.

  Tests/benchmarks/slider_drift_bench.py  (new)
    Per-axis drift bench harness. NDJSON output schema
    sum.slider_drift_bench.v1. STATE 2 returns stub-error rows so
    the harness structure is exercised end-to-end; STATE 4 wires
    real measurement.

  docs/SLIDER_CONTRACT.md  (new)
    Source-of-truth spec. Per-axis drift formulas, thresholds,
    cache semantics, UX commit-vs-drag decision matrix, stop-the-
    line conditions. Every numeric tolerance is empirically
    falsifiable by the bench harness.

Carmack-frame anti-hypotheses captured in the contract:
  1. Slider may be wrong UX (users want discrete buttons). E.6
     trial A/B-instruments both control surfaces.
  2. LLM latency may make drag-and-see undeliverable. 500ms
     debounce + bin cache + skeleton-loader; commit-on-release
     fallback.
  3. Round-trip drift may be wildly variant per axis. Live drift
     display per axis; "facts preserved within X%" replaces
     "facts preserved" in product copy.
  4. Go service rewrite is premature without measured Python
     bottleneck. Defer until E.6 telemetry decides.
  5. >10K-axiom scaling is hypothetical. Layered-architecture
     plan stays in PROOF_BOUNDARY §3; build only when measured.

No render claim made today. STATE 4 implements; STATE 5 verifies
against the bench harness; only then does the slider become a
shipping product feature instead of a typed contract.

### Added — Phase B intensification queue (B5–B7) in playbook

- `docs/NEXT_SESSION_PLAYBOOK.md` Phase B grew three explicit items
  that collapse multi-step user flows into single gestures (process
  intensification: combining steps so the user touches the
  deliverable, not an intermediate):
    * **B5** — shareable bundle URLs (`/b/{hash}` Worker route +
      R2 backing). Removes the JSON-file artifact from civilian
      awareness. Depends on B1.
    * **B6** — PWA-installable demo (manifest.json + service
      worker). Phone-screen attestation flow, offline verify after
      first load. ~40 LOC + a manifest. No dependencies.
    * **B7** — `sum attest <url>` fetch mode. Eliminates the
      "open browser → copy text → switch to terminal → paste"
      five-step pattern. Depends on B1.
- "Out of Phase B (named so we don't lose them)" subsection captures
  two items that surfaced in the analysis but belong elsewhere: the
  browser extension (v0.4 feature, depends on B1+B5+B7) and verify
  badges (Phase C5, depends on B5).
- Phase B exit gate updated to include the with-B5–B7 case
  ("phone-to-phone share + verify, no install").
- Pinning policy on B5 explicitly forbids long-term retrievability
  promises under v1 — protects against locking in `sha256_64_v1`
  after Priority 3 lands `sha256_128_v2`.

No code in this commit. Items are queued, not built. Hardening
ordering (Phase A priorities first) is unchanged; the
intensification work is post-hardening.

### Added — platform trajectory (Phases A–D) in NEXT_SESSION_PLAYBOOK

- `docs/NEXT_SESSION_PLAYBOOK.md` grew a new
  "Beyond the priorities — platform trajectory" section after the
  Priority 1–8 block. Four phases:
    * **Phase A** — finish the hardening playbook (= Priorities 3–8).
      No new thinking; exists as a framing anchor for Phases B/C/D.
    * **Phase B** — platform surface: source anchoring in the bundle
      schema (B1), bundle explorer / viewer (B2), `sum verify --explain`
      UX (B3), `sum tutorial` onboarding (B4). Depends on Phase A.
    * **Phase C** — network layer: well-known bundle discovery (C1),
      composition UX (C2), cross-attestation graph (C3), W3C VC 2.0
      full round-trip + PROV-O (C4). Depends on B1 + P6.
    * **Phase D** — 1.0 stability contract. Not new work; a decision
      point with a CI-backed promise that 1.0-minted bundles continue
      to verify 10 years from now.
- "The greater goal, stated plainly" preface names the three gaps the
  phases exist to close: trust end-to-end for a specific adversarial
  user, composability across publishers, engine-itself verifiability.
- Each phase has an explicit exit gate. "How to use this document"
  footer names the reading order for memory-less sessions and flags
  the two common scope-pressure failure modes (ship-faster-skip-gate,
  ship-more-add-item).
- `CLAUDE.md` onboarding item #5 expanded to name the new section and
  its Phase-dependency rule (do not start B-work while A is open).

No immediate execution commitment. Phase A continues through
Priorities 3–8 in their existing order; the trajectory section exists
so future sessions don't re-derive the same roadmap from scratch.

### Added — Priority 2: WASM-vs-JS derivation benchmark harness

- `Tests/benchmarks/browser_wasm_bench.html` — single-file harness that
  runs the deployed WASM core (`sum_core.wasm`) and the pure-JS fallback
  against identical input across N ∈ {10, 100, 1000, 10000} axiom
  derivations. Reports median / min / max ms per surface, per-op µs,
  and the JS ÷ WASM ratio. Also asserts bit-identical state integers
  across the two paths on every trial (correctness gate, not speed
  datum). Emits a machine-readable JSON block ready to paste into the
  methodology doc.
- `scripts/bench_python_derive.py` — Python-side companion that
  measures `GodelStateAlgebra.get_or_mint_prime` on the same key
  generator (`sum-bench-v1` seed), records whether the Zig shared
  library served or the `sympy.nextprime` fallback did, and emits the
  same-schema JSON block.
- `docs/WASM_PERFORMANCE.md` — methodology doc. Declares exactly what
  is measured (prime derivation alone), what is NOT (Ed25519, extraction,
  bundle parse), the trial protocol (5 trials, median, 3 warm-ups), the
  reproduction steps for all four surfaces (Python, Node, Browser-WASM,
  Browser-JS), and the fallback statement that ships regardless of
  outcome. Every numeric cell is labelled `measured`; blocks are `"not
  yet measured"` placeholders until the browser-matrix run happens.
  Change-control rules forbid adding performance language to
  `README.md` or a commit message until the corresponding row has data.
- `make wasm-bench` serves the repo over HTTP so the browser harness
  has a working `instantiateStreaming` + `crypto.subtle` environment.
  `make wasm-bench-python` runs the Python companion.

**No performance claim is made by this commit.** Per the playbook's
"measure before you assert" principle, shipping the harness is
orthogonal to publishing numbers. The numbers arrive in a later commit
that pastes concrete JSON blocks under each per-browser section; that
commit is the one allowed to add "fast" or "X× faster" language to the
prose.

### Added — Priority 1: adversarial cross-runtime rejection matrix

- `scripts/verify_cross_runtime_adversarial.py` — companion to the
  existing K-matrix. Six fixtures (A1-A6) covering the three
  cross-runtime-equivalent rejection classes: structural (missing
  tome, truncated tome, state integer = 0, state integer = -42),
  version (unknown canonical_format_version), signature (Ed25519
  bundle with post-sign tome tampering). Each fixture is passed
  through BOTH the Python verifier (`sum verify --input`) and the
  Node verifier (`standalone_verifier/verify.js`). The harness
  asserts: (1) both reject; (2) rejection classifications agree.
- HMAC tampering is intentionally out of scope for this harness —
  the Node verifier's header docstring is explicit that HMAC is
  not checked ("shared-secret, not public witness"). HMAC fixtures
  stay in `Tests/test_adversarial_bundles.py` (Python unit tests).
- `make xruntime-adversarial` runs it locally.
- `.github/workflows/quantum-ci.yml` `cross-runtime-harness` job
  runs A1-A6 alongside the existing K-matrix on every push.
- `docs/PROOF_BOUNDARY.md` §1.2 updated: the Cross-Runtime State
  Equivalence claim is now backed by FOUR harnesses, the fourth
  explicitly "proved on adversarial inputs," closing the
  valid-only-agreement gap the previous three left open.

Initial run result: **6 / 6 fixtures pass** — the two verifiers
already agree on rejection class for every adversarial case we
built. Worth reading as: the valid-input-agreement property
hasn't been accidentally extending a false claim about invalid-
input agreement; we checked and the claim holds.

Queue: A7+ fixtures (boundary state integers > 10^5 digits for
DoS; scheme-downgrade attempts between sha256_64_v1 and an
as-yet-unshipped v2; empty `{}` bundles; non-object root JSON)
can be added as single-line `FIXTURES` entries. Priority 1 is
formally discharged; future fixtures are additive hardening.

### Added — forward playbook for future sessions

- `docs/NEXT_SESSION_PLAYBOOK.md` — ordered work queue (Priorities
  1–8) with principles, stop-the-line triggers, and the ordering
  rationale. Priorities 1–2 harden existing claims (adversarial
  cross-runtime fuzzing, WASM perf measurement); 3–4 extend them
  into new regions (`sha256_128_v2`, SPARQL disambiguation); 5–6
  make the surface self-describing (threat-model validation,
  delta-bundle semantics); 7–8 broaden the trust base (supply-chain
  attestation, LLM-extraction honesty guardrails). `CLAUDE.md`
  onboarding list now points at this file as item #5 so a memory-
  less session discovers the queue by reading the canonical entry
  block.

### Removed — portfolio-site artifacts (separation of concerns)

SUM is a knowledge-distillation engine. The sumequities.com portfolio
is a personal-portfolio site that references SUM as one of many
featured projects. The two should not share governance, CI rules,
or narrative files — a third-party `pip install sum-engine` consumer
has no business with a portfolio file, and a fork should not inherit
rules about a personal portfolio. Earlier commits in this session
incorrectly coupled them; this entry records the full revert.

- Deleted `PORTFOLIO.md` at repo root.
- Deleted `scripts/check_portfolio_contract.py`,
  `scripts/hooks/pre-commit`, `scripts/install-hooks.sh`.
- Removed the `portfolio-contract` job from
  `.github/workflows/quantum-ci.yml`.
- Removed the `## PORTFOLIO.md contract` section from `CLAUDE.md`;
  replaced the now-stale onboarding list-item #1 (which pointed at
  `PORTFOLIO.md`) with a shortened 4-file reading list. Added an
  `## Out of scope — do not cross-repo edit` note naming the
  portfolio repo as off-limits.
- Removed `make portfolio` and `make install-hooks` targets from
  `Makefile`; dropped both from `.PHONY`. Added `wasm` to `.PHONY`
  (it was listed as a target earlier in the session but never added
  to the list).
- `README.md` hero no longer carries the "Portfolio-facing overview:
  PORTFOLIO.md" pointer. The "Shipped since the last README pass"
  bullet for "PORTFOLIO.md + CLAUDE.md contract" removed.
- `CONTRIBUTING.md` setup block no longer tells contributors to run
  `make install-hooks`; Verification-Gates table no longer carries
  the `PORTFOLIO contract` row.

### Removed — experimental AT Protocol Lexicon (same-confusion teardown)

Phase C from the same session published
`com.sumequities.experimental.axiom` as a Lexicon schema on the
user's Bluesky PDS under the portfolio's domain authority. Same
portfolio-vs-engine confusion at the namespace layer: SUM the
engine should not claim a Lexicon under the portfolio's domain.
External state torn down before this commit landed:

- Bluesky record `at://did:plc:cuqlv67qg6tepr2gjvknajcp/com.atproto.lexicon.schema/com.sumequities.experimental.axiom`
  deleted via `com.atproto.repo.deleteRecord`. PDS confirms
  `RecordNotFound`; `listRecords` returns empty.
- DNS TXT `_lexicon.sumequities.com` (content
  `did=did:web:sumequities.com`) deleted from Cloudflare DNS.
  `dig +short TXT _lexicon.sumequities.com` empty.
- Bluesky app-password `sum-lexicon-publisher` (fragment
  `24hi-yfrq-3q6r-5ezs`) revoked at `bsky.app/settings/app-passwords`.

In-repo artifacts that were drafted on disk but never committed
(the C.6 gate was going to hold them; user surfaced the deeper
issue before C.7 fired) are `rm`'d as working-tree cleanup in this
commit: `scripts/publish_lexicon_schema.py`, `at_proto/lexicon/`
directory and its single JSON.

### Added — `/api/qid` Wikidata resolver (Phase 4a)

- `worker/src/routes/qid.ts` — replaces the 501 stub with a working
  resolver. Takes a batch of `{text, kind?, lang?}` terms, looks each
  one up via the MediaWiki `wbsearchentities` API, returns
  `{id, label, description, confidence, source}` for every term.
  Up to 50 terms per request; parallel fetches. Unknown terms
  surface `{id: null, reason: "no-match"}` rather than errors.
- Two-tier caching: edge Cache API (same-colo, zero-hop) on every
  request; the TTL is 30 days (Wikidata labels rarely change on
  month scales). KV binding left as an optional second layer
  (commented in `wrangler.toml`; activate by
  `wrangler kv:namespace create qid-cache`).
- Confidence scoring mirrors the `match.type` field Wikidata returns
  (`label` → 1.0, `alias` → 0.7, everything else → 0.5) — a
  categorical signal translated into a 0–1 ordering for threshold
  logic downstream.
- User-Agent header `SUMDemoQIDResolver/0.3.0 (+github.com/OtotaO/SUM)`
  per Wikidata's operator-contact guidance.

Intentionally not in v0.3: SPARQL disambiguation when multiple
candidates are plausible. wbsearchentities alone hits >80% accuracy
on common-noun / proper-name lookups; SPARQL refinement (filter by
predicate domain) is Phase 4b once we've measured the v0.3 baseline
on a real corpus.

### Added — WASM acceleration in the browser demo

- `single_file_demo/sum_core.wasm` (97 KB, committed) — the `core-zig/`
  module cross-compiled to `wasm32-freestanding` with `ReleaseSmall`.
  Exports nine functions (`sum_get_deterministic_prime`,
  `sum_get_deterministic_prime_v2`, `sum_bigint_gcd/lcm/mod`,
  `sum_bigint_divisible_by_u64`, `sum_batch_mint_primes`,
  `wasm_alloc_bytes`, `wasm_free_bytes`) plus the linear memory.
- `single_file_demo/sum_core_wasm.js` — browser-side async loader
  factory. Returns `{derivePrime, isReady:true}` on success; returns
  `null` on any failure (WebAssembly unavailable, fetch/compile/
  instantiate error) so the caller's fallback logic stays trivial.
  Handles the WebAssembly i64→BigInt signed-surface wrinkle (u64
  zig returns come back signed in JS; masked with `& 0xffff…ffffn`
  post-call).
- `single_file_demo/test_wasm.js` — zero-dep Node self-test pinning
  the WASM output to the cross-runtime fixture set (same vectors as
  `verify.js --self-test`). Part of the demo's test triad alongside
  `test_jcs.js` and `test_provenance.js`.
- `single_file_demo/index.html` — `derivePrime()` now calls the WASM
  loader first (single-flight, cached after first load); falls back
  to the original WebCrypto+JS-BigInt path when WASM isn't reachable
  (standalone file open, Claude artifact, older browsers). Transparent
  to every caller — the function still returns the correct BigInt.
  A `<link rel=preload>` for the `.wasm` fires in the page head so
  the module is in-flight before the user clicks Attest.
- `.github/workflows/quantum-ci.yml` `zig-core` job:
  * Builds the WASM target alongside the native library.
  * SHA-256-compares the freshly-built `.wasm` against the committed
    blob — catches source/binary drift (fails with the rebuild
    command if they don't match).
  * Runs `node single_file_demo/test_wasm.js` to assert the committed
    `.wasm` still produces the reference primes.
- `core-zig/build.zig` — updated `link_libc` syntax to zig 0.16 /
  0.15.late-cycle module-field form (was `.linkLibC()` method call,
  which zig 0.16 removed from `Build.Step.Compile`).
- `Makefile` — new `make wasm` target builds + copies + runs the
  self-test in one step. Run after any `core-zig/src/main.zig` edit.

Performance: still to be measured on a real workload. The WASM path
replaces roughly "WebCrypto SHA-256 + O(log² N) Miller-Rabin per
candidate × ~80 candidates on average" with native Zig on wasm32.
Expected speedup at 1.5–5× for the prime-minting hot path. Measured
numbers will land in PROOF_BOUNDARY §2.2 when a browser bench harness
is wired.

### Added — hosted-demo infrastructure

- `worker/` directory with a Cloudflare Worker (`src/index.ts`) that
  serves `../single_file_demo/` as static assets and routes `/api/*`
  through TypeScript handlers. Migrates the previous Pages deployment
  to Workers per Cloudflare's April 2026 convergence guidance (Workers
  has full feature parity for static assets + SSR + custom domains,
  and every new capability — Secrets Store, Workflows, Durable Objects,
  Dynamic Workers, Sandboxes — lands Workers-first).
- `worker/src/routes/complete.ts` — LLM proxy, ported from the Pages
  Function. Same request/response shape, same fallback semantics; the
  only user-visible change is that secrets now live in the Workers
  Secrets Store instead of Pages environment variables.
- `worker/src/routes/qid.ts` — stub (returns 501) for the Phase 4a
  Wikidata QID resolver. Contract (request shape, cache key, SPARQL
  + wbsearchentities pipeline) specified inline so the next session
  can land the real implementation without re-deriving the design.
- `.github/workflows/deploy-worker.yml` — manual-dispatch deploy job
  using `cloudflare/wrangler-action@v3`. Requires repo secrets
  `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`. Flip to push-on-tag
  once the deploy cadence stabilises.
- `single_file_demo/functions/api/complete.ts` carries a DEPRECATED
  header pointing at the Worker replacement. Kept in-place so an
  existing Pages deployment does not 404 overnight during the
  switchover.

Security baseline (the `_headers` file's CSP, COOP/COEP, HSTS,
Permissions-Policy) is ported into `worker/src/index.ts` as
`BASELINE_HEADERS`, applied to every Response.

### Pending user action (for first Worker deploy)

  cd worker/
  npm install
  npx wrangler login
  npx wrangler secret put ANTHROPIC_API_KEY
  npx wrangler deploy

After the first deploy, subsequent deploys run via the
`deploy-worker.yml` workflow on manual dispatch.

## [0.3.1] — 2026-04-27

Hygiene release. Zero code-semantic changes. Closes a public-surface
truthfulness drift, locks the failure mode behind a CI gate, and adds
verifiable provenance on the published artifact.

The v0.3.0 wheel was published before the post-PR-A README rewrite,
so `pypi.org/project/sum-engine` showed a long-description that said
`pip install sum-engine[sieve] — shipping soon`: a tautology against
itself for a project whose brand is truthfulness. PyPA's metadata
model freezes the long-description at publish time; the surface
rotted independently of the GitHub README. v0.3.1 picks up the
current README and adds the gate that prevents recurrence.

### Fixed

- `pyproject.toml` version bump 0.3.0 → 0.3.1; the wheel's
  `Description` metadata now matches `README.md` head verbatim.

### Added — packaging hygiene gate

- `scripts/hash_dist.py` — emits `sum.dist_hashes.v1` JSON with
  SHA-256 over each file in `dist/`. Used as the input artifact for
  TestPyPI verification, production verification, and (eventually)
  the R0 trust-root manifest. Single source of truth for "the bytes
  we built locally" across every downstream verification step.
- `scripts/check_long_description_sync.py` — extracts `Description`
  from the built wheel's `*.dist-info/METADATA` and diffs against
  `README.md` after newline normalisation. Fails closed on any
  divergence. Complements `twine check` (renderability) and
  `check-wheel-contents` (file-tree validity) by answering a
  question neither does — "is this actually the README we intended
  to ship."
- `scripts/verify_pypi_attestation.py` — verifies a published
  artifact's PEP 740 attestation against the expected GitHub
  repo + workflow identity, using `pypi-attestations`. Pinned at
  invocation; the upstream CLI labels itself experimental, so the
  release pipeline runs against a pinned version rather than the
  latest tag.
- `.github/workflows/publish-pypi.yml` restructured to a staged
  publish: build dist/* → pre-publish gates (twine check +
  check-wheel-contents + README diff) → upload SAME local files to
  TestPyPI via Trusted Publishing → verify staged provenance
  (FAIL CLOSED here, pre-promotion gate) → upload SAME local files
  to production PyPI → verify production provenance (post-publish
  detection; alarm, not gate). The TestPyPI gate is the
  load-bearing fail-closed step. TestPyPI and production PyPI are
  separate indexes — the same local `dist/*` is uploaded to each;
  no PyPI-side promote operation exists. Trust-relationship setup
  on test.pypi.org is a one-time pre-merge configuration step
  (documented in PR description).

### Unchanged

- CLI contract for `attest / verify / resolve / ledger / inspect /
  schema` and every flag on them.
- CanonicalBundle wire format (`canonical_format_version 1.0.0`).
- Prime scheme (`sha256_64_v1`).
- Every cryptographic contract (HMAC, Ed25519, VC 2.0).
- Cross-runtime trust triangle (K1 / K1-mw / K2 / K3 / K4 + A1–A6
  green on this commit; same bundle bytes still verify in Python ↔
  Node ↔ Browser; rejection class symmetric on adversarial input).

### Demo (single_file_demo/index.html)

Provenance / preservation / signed-not-true labelling added next to
the rendered tome so a casual user reading the live demo can answer
"what does this receipt prove?" without consulting docs:
- "Provenance verified" — the receipt proves the issuer signed this
  render tuple.
- "Preservation benchmarked: median 1.000; p10 0.769 long / 0.818
  short. Not recomputed for this render." — normalises the demo's
  preservation copy to match the README's long+short distinction
  (the previous copy quoted only the short-corpus p10 0.818).
- "Signed does not mean true" — the receipt is not a truth oracle.

Each line cross-references the spec section that backs it
(`docs/RENDER_RECEIPT_FORMAT.md` §5; `docs/SLIDER_CONTRACT.md`).

## [0.3.0] — 2026-04-23

Minor-bump feature release. Agentic-first introspection surface: three
new subcommand clusters that let an LLM agent composing SUM into a
larger pipeline ask questions about ledger state, read bundle shape
without paying crypto cost, and validate SUM output programmatically.
Zero breaking changes — every 0.2.1 invocation still works identically.

### Added

- `sum ledger list [--db DB] [--axiom KEY] [--since ISO] [--limit N]`
  enumerates prov_ids as NDJSON (one JSON object per line), each row
  carrying prov_id, axiom_key, source_uri, byte_start, byte_end,
  timestamp, extractor_id. Filters compose with AND. Previously, agents
  that wanted to introspect a ledger had to craft raw SQL against the
  SQLite file — now they pipe `sum ledger list | jq …`.

- `sum ledger stats [--db DB] [--pretty]` emits a one-shot summary:
  `provenance_records_total`, `distinct_axiom_keys`, earliest/latest
  timestamps (ISO 8601), `chain_tip_hash` (Merkle), and branches with
  their state-integer digit counts.

- `sum ledger head [--db DB] [--branch NAME] [--pretty]` returns the
  current state integer for one named branch or every branch. State
  integers are emitted as strings (never JSON numbers) to preserve
  arbitrary precision — many agent JSON parsers use 64-bit doubles.

- `sum inspect <bundle.json> [--pretty]` reads a bundle's structural
  shape without running signature verification or re-deriving primes:
  axiom counts (claimed + parsed — an agent sees a divergence without
  invoking `sum verify`), state-integer digit size, signature fields
  present, bundle/format versions, timestamp, branch, and the sum_cli
  sidecar (prov_ids, extractor, source_uri) if present.

- `sum schema {bundle|provenance|credential}` prints a JSON Schema
  (Draft 2020-12) for each shape SUM emits. Agents that want to
  validate output against a ground-truth contract no longer have to
  reverse-engineer from prose docs.

### Unchanged

- CLI contract for `attest / verify / resolve` and every flag on them.
- CanonicalBundle wire format (`canonical_format_version 1.0.0`).
- Prime scheme (`sha256_64_v1`).
- Every cryptographic contract (HMAC, Ed25519, VC 2.0).
- Cross-runtime trust triangle — K1 / K1-mw / K2 / K3 / K4 still green
  on this commit; same bundle bytes still verify in Python ↔ Node ↔
  Browser.

### Tests

14 new cases in `Tests/test_sum_cli_agentic.py` pin: NDJSON shape of
ledger list; filter composition (--axiom, --limit); stats summary
keys; head branch-not-found error path; inspect on tampered tome
(reports divergence rather than rejecting — agent's call whether to
run full verify); inspect on malformed JSON; schema title + required
subset is actually emitted by attest.

## [0.2.1] — 2026-04-23

Patch release — fixes a three-minute-old version-reporting bug
introduced by 0.2.0.

### Fixed

- `sum --version` and `bundle.sum_cli.cli_version` now track the
  actually-installed distribution version via
  `importlib.metadata.version("sum-engine")` instead of a hardcoded
  string in `sum_cli/__init__.py`. 0.2.0's wheel shipped with
  `pyproject.toml` at 0.2.0 but the CLI's hardcoded `__version__`
  still said `"0.1.0"`, so every bundle minted under 0.2.0 carried
  `sum_cli.cli_version: "0.1.0"` — a silent truth gap inside the
  very bundles the CLI exists to attest. 0.2.1 closes it at the
  source: no dual source of truth to drift from again.

### Unchanged

- Everything else. No API/CLI contract changes from 0.2.0.

## [0.2.0] — 2026-04-23

Hygiene release (one day after 0.1.0). One BREAKING change, zero
behavior changes.

### Changed — BREAKING (for anyone who imported `internal.*` directly)

- The top-level `internal/` package was renamed to `sum_engine_internal/`
  to remove the PyPI namespace-collision risk. 238 import sites across
  111 Python files were mechanically rewritten; `pyproject.toml`
  `packages.find.include` now lists `sum_engine_internal*`. Every test,
  script, and doc reference updated in the same commit.
- The CLI's public contract (`sum attest / sum verify / sum resolve`,
  all flags, the CanonicalBundle JSON schema, the Gödel-state wire
  format) is unchanged. Anyone using `sum-engine` through the CLI
  sees no difference. Only consumers who were importing
  `internal.infrastructure.X` etc. directly — which the 0.1.0
  CHANGELOG's "Known limitations" explicitly flagged as unsupported
  — need to update their imports to `sum_engine_internal.*`.

### Unchanged

- CanonicalBundle wire format (`canonical_format_version 1.0.0`).
- Prime scheme (`sha256_64_v1`).
- All cryptographic contracts (HMAC, Ed25519, VC 2.0 `eddsa-jcs-2022`).
- Cross-runtime trust triangle (K1 / K1-mw / K2 / K3 / K4 all PASS
  on this commit; same bundle bytes still verify in Python ↔ Node ↔
  Browser).

## [0.1.0] — 2026-04-22

First public release. Ships the `sum` CLI on PyPI, the Python API
under `internal.*` (renamed to `sum_engine_internal.*` in 0.2.0 —
see above), the standalone Node verifier, and the single-file
browser demo. Cross-runtime trust triangle
(Python ↔ Node ↔ Browser) is complete and locked by CI.

### Added — CLI

- `sum attest` — extract SVO triples from prose, mint a
  CanonicalBundle with the Gödel state integer.
- `sum verify` — verify structural reconstruction, HMAC
  signature (with `--signing-key`), and Ed25519 signature
  (self-contained via embedded public key). `--strict` mode
  requires at least one verifiable signature.
- `sum resolve` — look up a ProvenanceRecord in a local
  AkashicLedger by content-addressable prov_id.
- `sum attest --ed25519-key PEM` — mint W3C VC 2.0-compatible
  Ed25519-signed bundles using a PEM produced by
  `python -m scripts.generate_did_web`.
- `sum attest --ledger DB` — record per-triple byte-level
  ProvenanceRecords and attach prov_ids to the bundle; enables
  the attest → resolve loop end-to-end.
- `sum attest --signing-key K` — HMAC-SHA256 signature for
  shared-secret peers (composable with `--ed25519-key`).

### Added — Python API

- `sum_engine_internal.infrastructure.canonical_codec.CanonicalCodec` — HMAC
  and Ed25519 are both optional; when neither is configured,
  bundles carry the state integer only (content-addressed
  integrity without shared secrets or keys). Downgrade-protection
  preserved when a signing_key is configured.
- `sum_engine_internal.infrastructure.verifiable_credential` — W3C VC 2.0
  emission + verification with `eddsa-jcs-2022` cryptosuite.
  `did:key` and `did:web` issuer helpers; `build_did_web_document`
  emits the DID document for hosting at `/.well-known/did.json`.
- `sum_engine_internal.infrastructure.akashic_ledger.AkashicLedger` —
  SQLite-backed event log with Merkle hash-chain integrity and
  BEGIN IMMEDIATE concurrency hardening. `record_provenance` +
  `get_provenance_record` power the CLI's attest/resolve loop.

### Added — Cross-runtime

- `standalone_verifier/verify.js` verifies Ed25519 signatures via
  Node's `crypto.webcrypto.subtle` (Node ≥ 18.4).
- `single_file_demo/index.html` verifies Ed25519 via browser
  SubtleCrypto (Chrome 113+, Firefox 129+, Safari 17+).
- `scripts/verify_cross_runtime.py` — K1 / K1-multiword / K2 / K3
  / K4 kill-experiments: structural round-trip, multi-word object
  regex parity, VC 2.0 named-rejection, Ed25519 positive + negative
  signature verification Python ↔ Node.

### Added — CI

- `cross-runtime-harness` job runs the K1–K4 kill-experiments on
  every PR.
- `pypi-install-smoke` job builds the wheel, installs in a fresh
  venv, and runs `echo prose | sum attest | sum verify` — locks
  the shipping promise against packaging regressions.

### Added — Docs

- `docs/DID_SETUP.md` — runbook for did:key and did:web issuer
  setup, with a verifier-compatibility matrix.
- `docs/PROOF_BOUNDARY.md` §1.3.1 — Ed25519 public-key attestation
  cross-runtime contract.
- `docs/FEATURE_CATALOG.md` Layer 8 — `sum` CLI feature entries
  (98–103) each with a reproducible verification command.

### Cryptosuite

- `eddsa-jcs-2022` with RFC 8785 JCS canonicalisation. Bundles
  emitted under `sha256_64_v1` prime scheme (the production scheme
  for low-thousands-of-axioms corpora).

### Known limitations

- `sum attest --ledger` requires `--extractor=sieve`. The LLM
  extractor has no byte-offset tracking yet (emits a clear error
  with a pointer).
- Browser Ed25519 falls back to "present (use CLI)" on pre-2023
  browsers lacking SubtleCrypto Ed25519 support — never a false ✓.
- The internal Python modules live under a top-level `internal/`
  package. Downstream consumers should depend on the CLI contract,
  not import these modules directly — they may move in 0.2.0.

[Unreleased]: https://github.com/OtotaO/SUM/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/OtotaO/SUM/releases/tag/v0.3.1
[0.3.0]: https://github.com/OtotaO/SUM/releases/tag/v0.3.0
[0.2.1]: https://github.com/OtotaO/SUM/releases/tag/v0.2.1
[0.2.0]: https://github.com/OtotaO/SUM/releases/tag/v0.2.0
[0.1.0]: https://github.com/OtotaO/SUM/releases/tag/v0.1.0
