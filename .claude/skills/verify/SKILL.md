---
name: verify
description: Use before calling any change to this repo done, to prove it end to end (pre-push gate, pytest, Node and Worker suites, a real-browser run of the demo) and to report exactly what was and was not verified.
---

# Verify a change in SUM

Passing tests is not the claim. The claim is "this was exercised and here is the
output". Run the smallest set below that covers what you touched, then report it.

## Setup (once per session)

Python 3.10+ and Node 22. Use a venv so `python` and `sum` resolve to it:

```bash
python -m venv .venv && export PATH="$PWD/.venv/bin:$PATH"
make install                                    # prod deps, -e '.[verify,mcp,dev]', spaCy model
npm --prefix single_file_demo ci --ignore-scripts
(cd worker && npm ci)                           # only if you touch worker/
```

## Fast loop

- Python: run the test file nearest your change, `python -m pytest Tests/<file>.py -q`.
- CLI: `echo 'Alice likes cats. Bob owns a dog.' | sum attest --extractor=sieve | sum verify`
  must print `"ok": true` and exit 0.
- Browser JS: `node single_file_demo/<test_file>` (for example `test_jcs.js`,
  `test_render_receipt_verify.js`, `test_transform_receipt_fixtures.js`,
  `test_meaning_receipt_verify.js`, `test_wasm.js`).

## Full gate

```bash
make pre-push                           # 6 stages: attestation drift, manifest drift (fetches PyPI),
                                        # focused pytest, K matrix, A matrix, fortress
make test                               # whole pytest suite, about 12 minutes here
npm --prefix single_file_demo test      # workbench, review packet, memory suites (node --test)
python scripts/lint_workflow_pins.py    # only matters if you touched .github/workflows/
make smoke                              # wheel build, fresh venv in /tmp, attest | verify
```

If you touched `worker/`, also run from `worker/`: `npm run typecheck`, `npm run test:sign`,
`npm run test:density`, `npm run test:prompts`, `npm run test:rate-limit`, `npm run test:hardening`.

Editing README.md, CHANGELOG.md, docs/PROOF_BOUNDARY.md, docs/FEATURE_CATALOG.md or the two
receipt format docs fails stage 1 until you re-attest in the same commit (see AGENTS.md).
CI runs more than this (Zig build, vendored bundle bytes, wheel install variants); a green
local gate is not a green CI.

## Exercise the running app

Static demo (what most frontend changes need):

```bash
python -m http.server 8765 --bind 127.0.0.1 -d single_file_demo    # or `make demo` on port 8000
```

Drive it with the pre-installed Playwright Chromium (no install; if `require` cannot resolve
it, set `NODE_PATH=/opt/node-tools/node_modules`):

```js
const { chromium } = require('playwright');
const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
page.on('pageerror', e => errors.push(String(e)));
await page.goto('http://127.0.0.1:8765/', { waitUntil: 'networkidle' });
await page.click('#try-example');
await page.click('#compare-btn');
await page.waitForFunction(() => document.querySelector('#review-summary').textContent.trim());
await page.click('#meaning-sample-btn');
await page.click('#meaning-verify-btn');
await page.screenshot({ path: 'demo.png', fullPage: true });   // look at it
await browser.close();                                         // errors must be empty
```

Then drive the element you changed and read the result off the page. `file://` does not
work: the page's module scripts need HTTP.

Worker routes: `cd worker && npx wrangler dev --port 8799 --ip 127.0.0.1` serves the demo
plus `/.well-known/jwks.json` and `/.well-known/revoked-kids.json` locally with no login.
`/api/render`, `/api/transform` and `/api/complete` need signing and provider secrets in
`worker/.dev.vars`: not run here, no keys in a cloud session.

## What a cloud session cannot do

- Reach the live site. `make verify-frontend-bytes` and `make probe-live-trust-loop` were
  not run here: `sum-demo.ototao.workers.dev` is not on the session's allowed hosts. The
  probe also POSTs to `/api/render` and spends provider tokens, so it is an operator step.
- Deploy or publish. `deploy-worker.yml` and the PyPI tag are operator-gated. "Merged" and
  "live" are separate facts; never report the second from the first.
- Run anything that needs a provider key (`make iterated-round-trip`), the live Worker
  (`make bench-receipt-audit`, which spends the operator's LLM tokens) or `wrangler login`
  (`make probe-operator-audit`). Not run here for those reasons.

## Report honestly

List each command you ran with its result (counts, exit code), then list what you did not
run and why. Say "not verified" for anything you only read. Do not round a partial run up
to "tests pass". Outbound text (commit messages, PR title and body) goes through
`python scripts/lint_outbound_text.py <file>` before posting: no em dashes, no secrets.

## Principles live here

This skill is procedure only. The standing rules are in existing files; read them, do not
restate or fork them:

- `docs/NORTH_STAR.md`: doctrine, invariants, session protocol. Wins on conflict.
- `docs/PRODUCT_VISION.md`: what the product is for.
- `docs/PROOF_BOUNDARY.md`: what is proved, measured, or only claimed.
- `docs/THREAT_MODEL.md` and root `SECURITY.md`: what is defended and how to report a flaw.
