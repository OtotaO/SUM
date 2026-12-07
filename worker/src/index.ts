// SUM hosted demo — Cloudflare Worker entry point.
//
// Routing shape:
//   /api/complete   → routes/complete.ts (LLM proxy, migrated from
//                     the Pages Function at single_file_demo/functions/
//                     api/complete.ts)
//   /api/qid        → routes/qid.ts (Phase 4a — Wikidata QID resolver)
//   everything else → static assets from ../single_file_demo/, served by
//                     the assets layer without running this Worker
//                     (wrangler.toml [assets] run_worker_first lists only
//                     /api/* and /.well-known/*).
//
// withBaselineHeaders() adds the security headers to every response this
// Worker returns. Static assets never reach it: their headers come from
// single_file_demo/_headers, which the assets layer applies. Keep the two
// lists in step: Tests/test_csp_permits_page_scripts.py checks that their
// Content-Security-Policy values match; nothing checks the other headers.

import { handleComplete } from "./routes/complete";
import { handleJwks } from "./routes/jwks";
import { handleQid } from "./routes/qid";
import { handleRender } from "./routes/render";
import { handleRevokedKids } from "./routes/revoked_kids";
import { handleTransform } from "./routes/transform";

export { LLMBudget } from "./llm_budget";

export interface Env {
  // SQLite Durable Object: missing or unavailable fails closed for provider work.
  LLM_BUDGET?: DurableObjectNamespace;
  // Static-asset binding — resolves to the ../single_file_demo/
  // directory at deploy time.
  ASSETS: Fetcher;

  // Secrets (optional — absence is signalled to /api/complete callers
  // with a 503; the demo's JS then extracts no claims).
  ANTHROPIC_API_KEY?: string;
  OPENAI_API_KEY?: string;
  CF_AI_GATEWAY_BASE?: string;

  // v0.9.A render-receipt signing. Signing JWK is a secret (single-line
  // JSON of the private JWK with `kty: "OKP"`, `crv: "Ed25519"`, `d`,
  // `x`). Public JWKS (the other half) is plaintext and served at
  // /.well-known/jwks.json. Both optional — absence ⇒ /api/render
  // returns the tome but no `render_receipt` field.
  RENDER_RECEIPT_SIGNING_JWK?: string;
  RENDER_RECEIPT_SIGNING_KID?: string;
  RENDER_RECEIPT_PUBLIC_JWKS?: string;

  // G3 revocation list. Plaintext JSON matching sum.revoked_kids.v1
  // shape. Absent ⇒ /.well-known/revoked-kids.json serves an empty
  // list (no kid revoked). Populating is a deliberate operator
  // action when a kid is suspected compromised; see
  // docs/INCIDENT_RESPONSE.md case 1.
  RENDER_RECEIPT_REVOKED_KIDS?: string;

  // Plaintext vars (wrangler.toml [vars]).
  SUM_DEFAULT_MODEL_ANTHROPIC?: string;
  SUM_DEFAULT_MODEL_OPENAI?: string;

  // KV — optional until Phase E render route goes live.
  // Stores RenderResult JSON under render-v2:<key>:<provider>, where <key> is
  // cache/bin_cache.ts::deriveCacheKey (routes/render.ts).
  RENDER_CACHE?: KVNamespace;
}

// Security-baseline Response headers — ported from the Pages `_headers`
// file. Keep in sync.
//
// script-src carries 'self' because the page loads three same-origin
// scripts: sum_core_wasm.js and the two ES modules behind the in-page
// verify boxes (receipt_verifier.js, meaning_receipt_verifier.js).
// 'unsafe-inline' covers only inline blocks — it never permits an
// external fetch, and module imports are script-src-governed too — so
// dropping 'self' silently kills both verify boxes (buttons render,
// no handlers bind). 'wasm-unsafe-eval' is separately required because
// WebAssembly compilation is governed by script-src and 'self' does not
// grant it (note default-src is NOT consulted once script-src exists, so
// removing default-src 'none' would not make this directive unnecessary).
// If a CDN-hosted asset is ever added, widen script-src / style-src
// again. Tests/test_csp_permits_page_scripts.py pins this against the
// page's actual script references.
const BASELINE_HEADERS: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
  "Content-Security-Policy": [
    "default-src 'none'",
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'",
    "style-src 'unsafe-inline'",
    "connect-src 'self'",
    "img-src 'self' data:",
    "font-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
  ].join("; "),
  "Permissions-Policy": [
    "accelerometer=()", "autoplay=()", "camera=()",
    "cross-origin-isolated=()", "display-capture=()", "encrypted-media=()",
    "fullscreen=(self)", "geolocation=()", "gyroscope=()",
    "keyboard-map=()", "magnetometer=()", "microphone=()",
    "midi=()", "payment=()", "picture-in-picture=()",
    "publickey-credentials-get=()", "screen-wake-lock=()", "sync-xhr=()",
    "usb=()", "web-share=()", "xr-spatial-tracking=()",
  ].join(", "),
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
};

function withBaselineHeaders(res: Response): Response {
  // Response objects returned from fetch() or new Response() have
  // immutable headers on the static-asset path; clone to mutate.
  const h = new Headers(res.headers);
  for (const [k, v] of Object.entries(BASELINE_HEADERS)) {
    if (!h.has(k)) h.set(k, v);
  }
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);

    try {
      if (url.pathname === "/api/complete") {
        return withBaselineHeaders(await handleComplete(request, env));
      }
      if (url.pathname === "/api/qid") {
        return withBaselineHeaders(await handleQid(request, env, ctx));
      }
      if (url.pathname === "/api/render") {
        return withBaselineHeaders(await handleRender(request, env, ctx));
      }
      if (url.pathname === "/api/transform") {
        return withBaselineHeaders(await handleTransform(request, env));
      }
      if (url.pathname === "/.well-known/jwks.json") {
        return withBaselineHeaders(await handleJwks(request, env));
      }
      if (url.pathname === "/.well-known/revoked-kids.json") {
        return withBaselineHeaders(await handleRevokedKids(request, env));
      }

      // Any other /api/* or /.well-known/* path (the paths
      // run_worker_first sends here) is passed to the ASSETS binding,
      // with the baseline headers added to whatever it returns. Other
      // paths never reach this Worker.
      const assetRes = await env.ASSETS.fetch(request);
      return withBaselineHeaders(assetRes);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return withBaselineHeaders(
        new Response(JSON.stringify({ error: `worker: ${msg}` }), {
          status: 500,
          headers: { "content-type": "application/json; charset=utf-8" },
        }),
      );
    }
  },
} satisfies ExportedHandler<Env>;
