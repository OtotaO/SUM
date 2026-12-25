import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { webcrypto } from 'node:crypto';
import { JSDOM, VirtualConsole } from 'jsdom';
import { handle as detailHandle } from './detail_worker.js';

// jsdom has no Worker. This stand-in answers with the real worker module's handler, asynchronously, so the
// page's message protocol and deadline are exercised; 'hang' never answers, 'manual' answers only when the
// test calls deliver() (even after terminate, as a message already queued would), and 'absent' leaves
// Worker undefined, as in a browser without module workers.
function fakeWorker(mode, created) {
  return class {
    constructor(url, options) { this.url = String(url); this.options = options; this.terminated = false; created.push(this); }
    postMessage(data) {
      if (mode === 'manual') { this.deliver = () => this.onmessage({ data: structuredClone(detailHandle(data)) }); return; }
      if (mode === 'hang') return;
      setTimeout(() => { if (!this.terminated && this.onmessage) this.onmessage({ data: structuredClone(detailHandle(data)) }); }, 0);
    }
    terminate() { this.terminated = true; }
  };
}

const html = await readFile(new URL('./index.html', import.meta.url), 'utf8');
const captured = JSON.parse(await readFile(new URL('../fixtures/render_receipts/source_render.json', import.meta.url)));
const keys = JSON.parse(await readFile(new URL('../fixtures/render_receipts/jwks_at_capture.json', import.meta.url)));
let instance = 0;
async function until(predicate) {
  for (let i = 0; i < 500; i++) { if (predicate()) return; await new Promise(r => setTimeout(r, 2)); }
  assert.fail('Timed out waiting for the workbench action');
}
const detailsDone = p => until(() => p.$('detail-summary').textContent && !p.$('detail-summary').textContent.startsWith('Checking'));
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

// The meaning receipt box is the page's inline module script, which jsdom does not run. Its text is cut out
// of the page, its two relative imports are pointed at this directory, and it runs as a data: URL module
// (Node resolves absolute imports from one); the page number in it makes each page's copy a new instance.
function meaningModule(markup) {
  const tag = '<script type="module">';
  const start = markup.indexOf(tag, markup.indexOf('<script type="module" src="./workbench.js">'));
  assert.ok(start > 0, 'the meaning box script follows workbench.js');
  let src = markup.slice(start + tag.length, markup.indexOf('</script>', start));
  for (const file of ['meaning_receipt_verifier.js', 'review_packet.js']) {
    assert.equal(src.split(`"./${file}"`).length, 2, `one import of ${file}`);
    src = src.replace(`"./${file}"`, JSON.stringify(new URL(`./${file}`, import.meta.url).href));
  }
  return src;
}

async function page(handler = async () => new Response('{}', { status: 503 }), { worker = 'answer', url = 'https://workbench.example', markup = html, meaning = false } = {}) {
  const errors = [], requests = [], downloads = [], workers = [];
  const mockFetch = async (url, init) => {
    if (String(url).includes('altitude_rungs') || String(url).includes('tags_roundtrip_panel')) return new Response('{}', { status: 404 });
    requests.push({ url, init });
    return handler(url, init);
  };
  const console = new VirtualConsole();
  console.on('jsdomError', e => { if (!e.message.includes('navigation')) errors.push(e); });
  const dom = new JSDOM(markup, { url, runScripts: 'dangerously', virtualConsole: console,
    beforeParse(window) {
      Object.defineProperty(window, 'crypto', { value: webcrypto });
      window.TextEncoder = TextEncoder; window.structuredClone = structuredClone;
      window.fetch = mockFetch; window.alert = message => { errors.push(new Error(message)); };
      window.HTMLElement.prototype.scrollIntoView = () => {};
      if (worker !== 'absent') window.Worker = fakeWorker(worker, workers);
    } });
  const window = dom.window;
  globalThis.window = window; globalThis.document = window.document; globalThis.fetch = mockFetch;
  // workbench.js runs as a Node module here, so it sees Node's globals, not the jsdom window's.
  globalThis.Worker = window.Worker;
  const originalCreate = URL.createObjectURL, originalRevoke = URL.revokeObjectURL;
  URL.createObjectURL = blob => { downloads.push(blob); return 'blob:test'; };
  URL.revokeObjectURL = () => {};
  await import(`./workbench.js?test=${++instance}`);
  if (meaning) await import('data:text/javascript;charset=utf-8,' + encodeURIComponent(`// page ${instance}\n${meaningModule(markup)}`));
  const $ = id => window.document.getElementById(id);
  const input = (id, value) => { $(id).value = value; $(id).dispatchEvent(new window.Event('input', { bubbles: true })); };
  return { $, input, window, requests, downloads, errors, workers, close() { dom.window.close(); URL.createObjectURL = originalCreate; URL.revokeObjectURL = originalRevoke; } };
}

test('existing rewrite comparison, source selection, decision, export and offline recipient checks', async () => {
  const p = await page();
  try {
    p.input('prose', 'Alice may cancel with 30 days notice. Deposit is refundable unless overdue.');
    p.input('rewrite', 'Alice must cancel with 3 days notice. Deposit is refundable.');
    p.$('compare-btn').click();
    assert.equal(p.$('review-panel').hidden, false);
    assert.match(p.$('review-rows').textContent, /Possible changed passage/);
    const sourceLink = p.$('review-rows').querySelector('button'); sourceLink.click();
    assert.equal(p.$('prose').value.slice(p.$('prose').selectionStart, p.$('prose').selectionEnd), 'Alice may cancel with 30 days notice.');
    const decision = p.$('review-rows').querySelector('select');
    decision.value = 'needs-change'; decision.dispatchEvent(new p.window.Event('change'));
    p.$('export-review-btn').click();
    await until(() => p.downloads.length === 1);
    const packet = JSON.parse(await p.downloads[0].text());
    assert.equal(packet.review.rows[0].decision, 'needs-change');
    assert.equal(packet.render, null);
    assert.equal(packet.source.text, p.$('prose').value);
    p.input('packet-input', JSON.stringify(packet)); p.$('verify-packet-btn').click();
    await until(() => p.$('packet-status').textContent.includes('Checks completed'));
    assert.match(p.$('packet-status').textContent, /"signature": "absent"/);
    p.$('open-packet-btn').click();
    assert.equal(p.$('review-rows').querySelector('select').value, 'needs-change');
    assert.equal(p.requests.length, 0, 'comparison and recipient verification must make no network requests');
    p.input('rewrite', 'Changed again.');
    assert.equal(p.$('export-review-btn').disabled, true);
    assert.equal(p.$('review-panel').hidden, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('review text treats markup as literal content and every textarea has an accessible name', async () => {
  const p = await page();
  try {
    const markup = '<img src=x onerror="alert(1)"> Alice may cancel.';
    p.input('prose', markup); p.input('rewrite', markup); p.$('compare-btn').click();
    assert.equal(p.$('review-rows').querySelector('img'), null);
    assert.ok(p.$('review-rows').textContent.includes(markup));
    for (const textarea of p.window.document.querySelectorAll('textarea')) {
      assert.ok(textarea.hasAttribute('aria-label') || p.window.document.querySelector(`label[for="${textarea.id}"]`));
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('full extraction is retained and each density selection starts at the original baseline', async () => {
  const triples = Array.from({ length: 10 }, (_, i) => [`person${i}`, 'likes', 'cats']);
  const p = await page(async (url, init) => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(triples) });
    const body = JSON.parse(init.body);
    const kept = body.triples.slice(0, Math.floor(body.triples.length * body.slider_position.density));
    return Response.json({ tome: kept.map(t => t.join(' ')).join('. '), triples_used: kept, quantized_sliders: body.slider_position });
  });
  try {
    p.input('prose', 'Ten source claims.'); p.input('density', '0.5');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    assert.equal(p.window.__sumLastTriples.length, 10);
    assert.equal(p.$('fact-count').textContent, '10');
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    let request = JSON.parse(p.requests.find(r => r.url === '/api/render').init.body);
    assert.equal(request.triples.length, 10); assert.equal(request.slider_position.density, 0.5);
    assert.equal(p.window.__sumLastRender.triples_used.length, 5);
    p.input('density', '0.8'); p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    request = JSON.parse(p.requests.filter(r => r.url === '/api/render')[1].init.body);
    assert.equal(request.triples.length, 10); assert.equal(request.slider_position.density, 0.8);
    assert.equal(p.window.__sumLastRender.triples_used.length, 8);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('source edits invalidate a pending extraction and unavailable extraction never invents claims', async () => {
  const pending = deferred();
  const p = await page(() => pending.promise);
  try {
    p.input('prose', 'Alice may cancel.'); p.$('attest').click();
    p.input('prose', 'Marie Curie won two prizes.');
    pending.resolve(Response.json({ completion: '[["alice","cancel","lease"]]' }));
    await until(() => !p.$('attest').disabled);
    assert.equal(p.window.__sumLastTriples, null);
    assert.equal(p.$('result').style.display, 'none');
    assert.equal(p.window.naiveExtract('Alice may cancel.').length, 0);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('render and verification responses cannot revive stale evidence after source or slider changes', async () => {
  const waitingRender = deferred(), waitingKeys = deferred(); let renderCalls = 0;
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return waitingKeys.promise;
    if (url === '/api/render') return ++renderCalls === 1 ? Response.json(captured) : waitingRender.promise;
    return new Response('{}', { status: 404 });
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    assert.equal(p.$('render-trust-status').textContent, 'Receipt not checked:');
    p.$('verify-receipt-btn').click();
    p.input('density', '0.5');
    waitingKeys.resolve(Response.json(keys));
    await new Promise(r => setTimeout(r, 30));
    assert.equal(p.$('verify-receipt-btn').disabled, true);
    assert.equal(p.$('verify-receipt-result').textContent, '');
    p.$('render-btn').click(); p.input('prose', 'A new source.');
    waitingRender.resolve(Response.json(captured));
    await until(() => !p.$('render-btn').disabled);
    assert.equal(p.window.__sumLastRender, null);
    assert.equal(p.$('render-output').style.display, 'none');
    assert.equal(p.$('export-review-btn').disabled, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('signed render export contains the displayed output, exact receipt and public keys; later failure clears it', async () => {
  let calls = 0;
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return Response.json(keys);
    return ++calls === 1 ? Response.json(captured) : Response.json({ error: 'fixture failure' }, { status: 502 });
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    p.$('verify-receipt-btn').click(); await until(() => p.$('render-trust-status').textContent.startsWith('Signature and'));
    p.$('export-review-btn').click(); await until(() => p.downloads.length === 1);
    const packet = JSON.parse(await p.downloads[0].text());
    assert.equal(packet.output.text, p.$('rewrite').value);
    assert.deepEqual(packet.render.receipt, captured.render_receipt);
    assert.deepEqual(packet.jwks, keys);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    assert.equal(p.window.__sumLastRender, null);
    assert.equal(p.$('verify-receipt-btn').disabled, true);
    assert.match(p.$('render-meta').textContent, /fixture failure/);
    assert.equal(p.$('render-trust-status').textContent, 'Receipt not checked:');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('decision changes during pending public-key retrieval cancel an outdated export', async () => {
  const pending = deferred(); let keyCalls = 0;
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return ++keyCalls === 1 ? pending.promise : Response.json(keys);
    return Response.json(captured);
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    p.$('export-review-btn').click();
    const decision = p.$('review-rows').querySelector('select');
    decision.value = 'needs-change'; decision.dispatchEvent(new p.window.Event('change'));
    assert.equal(p.$('export-review-btn').disabled, false);
    pending.resolve(Response.json(keys));
    await new Promise(r => setTimeout(r, 30));
    assert.equal(p.downloads.length, 0);
    p.$('export-review-btn').click(); await until(() => p.downloads.length === 1);
    assert.equal(JSON.parse(await p.downloads[0].text()).review.rows[0].decision, 'needs-change');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('slider change during pending export clears receipt and leaves unsigned review exportable', async () => {
  const pending = deferred();
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return pending.promise;
    return Response.json(captured);
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    p.$('export-review-btn').click();
    p.input('density', '0.5');
    assert.equal(p.$('export-review-btn').disabled, false);
    pending.resolve(Response.json(keys));
    await new Promise(r => setTimeout(r, 30));
    assert.equal(p.downloads.length, 0);
    p.$('export-review-btn').click(); await until(() => p.downloads.length === 1);
    const packet = JSON.parse(await p.downloads[0].text());
    assert.equal(packet.render, null);
    assert.equal(packet.jwks, null);
    assert.equal(packet.output.text, captured.tome);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// ---------------------------------------------------------------- key pin
// Packets are unsigned containers: anyone can sign a render receipt with a
// fresh key and carry that key in the packet. The workbench must pin the
// signing key to this site's /.well-known/jwks.json and say plainly when it
// is not one of them.
// A namespace import, so these names cannot collide with imports elsewhere in this file.
import * as packetLib from './review_packet.js';
import { canonicalize } from './vendor/sum-verify-deps.js';

const packetSource = 'Alice was born in 1990. Alice graduated in 2012.';
const siteKeysOnly = async url => url === '/.well-known/jwks.json' ? Response.json(keys) : new Response('{}', { status: 404 });
const sitePacket = () => packetLib.makeReviewPacket({ source: packetSource, output: captured.tome, review: packetLib.compareTexts(packetSource, captured.tome),
  render: { receipt: captured.render_receipt, triples: captured.triples_used, sliders: captured.quantized_sliders }, jwks: keys });

// Signed the way worker/src/receipt/sign.ts signs: detached JWS, header
// {alg, kid, b64: false, crit: ['b64']}, Ed25519 over header + '.' + JCS(payload).
async function forgedPacket(kid, privateKey = null, x = null, header = {}) {
  if (!privateKey) {
    const pair = await webcrypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify']);
    privateKey = pair.privateKey; x = (await webcrypto.subtle.exportKey('jwk', pair.publicKey)).x;
  }
  const tome = 'Alice was born in 1990. Alice graduated in 2099.';
  const triples = [['alice', 'born_in', '1990'], ['alice', 'graduated_in', '2099']];
  const payload = { ...captured.render_receipt.payload, render_id: 'f0f0f0f0f0f0f0f0', triples_hash: await packetLib.hashText(canonicalize(triples)), tome_hash: await packetLib.hashText(tome) };
  const protectedHeader = Buffer.from(JSON.stringify({ alg: 'EdDSA', kid, b64: false, crit: ['b64'], ...header })).toString('base64url');
  const signature = await webcrypto.subtle.sign('Ed25519', privateKey, new TextEncoder().encode(protectedHeader + '.' + canonicalize(payload)));
  const render = { receipt: { schema: 'sum.render_receipt.v1', kid, payload, jws: `${protectedHeader}..${Buffer.from(signature).toString('base64url')}` }, triples, sliders: payload.sliders_quantized };
  return packetLib.makeReviewPacket({ source: packetSource, output: tome, review: packetLib.compareTexts(packetSource, tome), render, jwks: { keys: [{ kty: 'OKP', crv: 'Ed25519', x, kid, alg: 'EdDSA', use: 'sig' }] } });
}

// The site-key sentence, now and before: a packet must never print it.
const SITE_KEY_WORDING = /Signed by key|listed when this page fetched it|This site publishes key/;

async function checkPacket(p, packet) {
  p.input('packet-input', JSON.stringify(packet)); p.$('verify-packet-btn').click();
  // Wait for any final status, whatever its wording.
  await until(() => !p.$('packet-status').textContent.startsWith('Checking packet'));
  return p.$('packet-status').textContent;
}

test('a packet signed with its own key never shows the site-key wording, checked or opened', async () => {
  const forged = await forgedPacket('sum-render-2026-10-01-1');
  const p = await page(siteKeysOnly);
  try {
    const shown = await checkPacket(p, forged);
    assert.match(shown, /^Checks completed/);
    assert.match(shown, /"signature": "verified"/, 'the forged packet is internally consistent');
    assert.match(shown, /"key_pin": "not-site-key"/);
    assert.match(shown, /\nKey "sum-render-2026-10-01-1" came from the packet and was not in this site's \/\.well-known\/jwks\.json when this page fetched it\. Anyone can create a packet signed with their own key, so the signer is unknown\.\n/);
    assert.doesNotMatch(shown, SITE_KEY_WORDING);
    assert.ok(p.requests.some(r => r.url === '/.well-known/jwks.json'), 'site keys are fetched from this site');
    p.$('open-packet-btn').click();
    // Opening a packet resets the receipt: the receipt button stays disabled
    // and the render pane hidden, so no user can reach the receipt check from
    // here. The handler's packet-key branch is kept as defense in depth and
    // is exercised by enabling the button directly.
    assert.equal(p.$('verify-receipt-btn').disabled, true);
    assert.equal(p.$('render-output').style.display, 'none');
    p.$('verify-receipt-btn').click(); await new Promise(r => setTimeout(r, 20));
    assert.equal(p.$('verify-receipt-result').textContent, '', 'a disabled button does not run the check');
    p.$('verify-receipt-btn').disabled = false; p.$('verify-receipt-btn').click();
    await until(() => p.$('render-trust-status').textContent !== 'Receipt not checked:');
    assert.equal(p.$('render-trust-status').textContent, 'Signature valid, signer unknown:');
    const result = p.$('verify-receipt-result').textContent;
    assert.match(result, /^The signature is valid, and the output bytes, selected claims and slider settings match the signed receipt\. Key "sum-render-2026-10-01-1" came from the packet and was not in this site's/);
    assert.match(result, /signer is unknown/);
    assert.doesNotMatch(result, SITE_KEY_WORDING);
    assert.doesNotMatch(result, /^Verified/);
    // Export re-emits the packet's own keys unchanged; they never become this site's keys.
    p.$('export-review-btn').click(); await until(() => p.downloads.length === 1);
    const exported = JSON.parse(await p.downloads[0].text());
    assert.deepEqual(exported.jwks, forged.jwks);
    assert.deepEqual(exported.render.receipt, forged.render.receipt);
    const again = await checkPacket(p, await sitePacket());
    assert.match(again, /"key_pin": "site-key"/, 'opening a packet does not replace the site keys');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a packet that reuses this site key ID for another key fails closed in the packet verifier', async () => {
  const p = await page(siteKeysOnly);
  try {
    const shown = await checkPacket(p, await forgedPacket(keys.keys[0].kid));
    assert.match(shown, /^Verification failed: Key ID collision: the packet reuses key ID "sum-render-2026-04-27-1", which this site's public keys list for a different key\./);
    assert.equal(p.$('open-packet-btn').disabled, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a site-signed packet shows the site-key wording; unavailable site keys leave the pin not checked', async () => {
  const p = await page(siteKeysOnly);
  try {
    const shown = await checkPacket(p, await sitePacket());
    assert.match(shown, /"key_pin": "site-key"/);
    assert.equal(shown.split('\n')[1], "In short: the rewrite matches a render signed with this site's published key. The site signs renders for anyone, so this does not show who sent the packet, what the original was, or whether the decisions are genuine.");
    assert.equal(shown.split('\n')[2], `Signed by key "sum-render-2026-04-27-1", which this site's /.well-known/jwks.json listed when this page fetched it. This site signs renders for anyone, so this does not show who requested the render or what source it came from.`);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
  for (const [response, reason] of [[() => new Response('{}', { status: 503 }), 'Public keys unavailable (503).'],
    [() => Response.json([keys.keys[0]]), 'Public keys are malformed.'], [() => Response.json({ keys: 'x' }), 'Public keys are malformed.']]) {
    const q = await page(async () => response());
    try {
      const shown = await checkPacket(q, await sitePacket());
      assert.match(shown, /"signature": "verified"/);
      assert.match(shown, /"key_pin": "not-checked"/);
      assert.ok(shown.includes(`\nKey "sum-render-2026-04-27-1" was not checked against this site's /.well-known/jwks.json. Reason: ${reason} Anyone can create a packet signed with their own key, so the signer is unknown.\n`), shown);
      assert.doesNotMatch(shown, SITE_KEY_WORDING);
      assert.deepEqual(q.errors, []);
    } finally { q.close(); }
  }
});

// A browser rejects an aborted fetch, and errors an aborted response body, with an AbortError.
const abortError = () => new DOMException('The operation was aborted.', 'AbortError');
const stalledHeaders = (url, init) => new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(abortError())));
const stalledBody = (url, init) => new Response(new ReadableStream({ start(stream) {
  stream.enqueue(new TextEncoder().encode('{"keys": ['));
  init.signal.addEventListener('abort', () => stream.error(abortError()));
} }), { headers: { 'content-type': 'application/json' } });

test('a key request that never settles, before or after the headers, leaves the pin not checked', async () => {
  // The workbench gives up on the key request after 8 seconds; run that delay as 5 ms here.
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = (fn, ms, ...rest) => realSetTimeout(fn, ms === 8000 ? 5 : ms, ...rest);
  try {
    for (const stall of [stalledHeaders, stalledBody]) {
      let signal = null;
      const p = await page(async (url, init) => {
        if (url !== '/.well-known/jwks.json') return new Response('{}', { status: 404 });
        signal = init.signal; return stall(url, init);
      });
      try {
        const shown = await checkPacket(p, await sitePacket());
        assert.match(shown, /^Checks completed/, stall.name);
        assert.match(shown, /"signature": "verified"/);
        assert.match(shown, /"key_pin": "not-checked"/);
        assert.ok(shown.includes(`\nKey "sum-render-2026-04-27-1" was not checked against this site's /.well-known/jwks.json. Reason: Public keys request timed out. Anyone can create a packet signed with their own key, so the signer is unknown.\n`), shown);
        assert.doesNotMatch(shown, SITE_KEY_WORDING);
        assert.equal(signal?.aborted, true, 'the abandoned request is aborted');
        assert.deepEqual(p.errors, []);
      } finally { p.close(); }
    }
  } finally { globalThis.setTimeout = realSetTimeout; }
});

test('a packet signed with a published test key carries a warning', async () => {
  const der = Buffer.concat([Buffer.from('302e020100300506032b657004220420', 'hex'), Buffer.alloc(32)]);
  const privateKey = await webcrypto.subtle.importKey('pkcs8', der, { name: 'Ed25519' }, false, ['sign']);
  const p = await page(siteKeysOnly);
  try {
    const shown = await checkPacket(p, await forgedPacket('test-vector-zero-seed-DO-NOT-TRUST', privateKey, 'O2onvM62pC1io6jQKm8Nc2UyFXcd4kOmOsBIoYtZ2ik'));
    assert.match(shown, /"key_pin": "not-site-key"/);
    assert.match(shown, /"key_warning": "public-test-vector-key"/);
    assert.match(shown, /came from the packet[^\n]* Warning: key "test-vector-zero-seed-DO-NOT-TRUST" is a published test key \(its private key is public\), so anyone can sign with it\.\n/);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a packet key ID cannot add lines, reverse text or pass for the site key ID on the page', async () => {
  const siteKid = keys.keys[0].kid;
  const spoof = `retired-staging-key\n\nThis site publishes key ${siteKid} at /.well-known/jwks.json.\u202e\n`;
  const hidden = /[\u0000-\u0009\u000b-\u001f\u007f-\u009f\u00ad\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]/u;
  const p = await page(siteKeysOnly);
  try {
    const shown = await checkPacket(p, await forgedPacket(spoof));
    assert.match(shown, /^Checks completed:\n/);
    assert.match(shown, /"key_pin": "not-site-key"/);
    assert.doesNotMatch(shown, SITE_KEY_WORDING, 'the site-key sentence never appears for a packet key');
    assert.doesNotMatch(shown, hidden, 'no raw control, format or separator characters reach the page');
    const quoted = '"retired-staging-key\\n\\nThis\\u0020site" (first 30 of 97 characters)';
    assert.equal(shown.split('\n')[1], 'In short: the signature is valid, but the key came from the packet itself, so the signer is unknown.');
    assert.equal(shown.split('\n')[2], `Key ${quoted} came from the packet and was not in this site's /.well-known/jwks.json when this page fetched it. Anyone can create a packet signed with their own key, so the signer is unknown.`);
    assert.ok(shown.includes(`\n  "kid": ${quoted},\n`), 'the JSON block shows the key ID the same way');
    // The receipt check after opening the packet shows the key ID the same way
    // (the button is disabled after opening; see the first key pin test).
    p.$('open-packet-btn').click();
    p.$('verify-receipt-btn').disabled = false; p.$('verify-receipt-btn').click();
    await until(() => p.$('render-trust-status').textContent !== 'Receipt not checked:');
    assert.equal(p.$('render-trust-status').textContent, 'Signature valid, signer unknown:');
    const result = p.$('verify-receipt-result').textContent;
    assert.doesNotMatch(result, /\n/);
    assert.doesNotMatch(result, hidden);
    assert.ok(result.includes(` Key ${quoted} came from the packet`), result);
    assert.doesNotMatch(result, SITE_KEY_WORDING);
    // Lookalikes of the site key ID are shown so they can be told apart from it.
    for (const [kid, quoted] of [[siteKid + '\u200b', '"sum-render-2026-04-27-1\\u200b"'], [siteKid.replace(/-/g, '\u2011'), '"sum\\u2011render\\u20112026\\u201104\\u20112" (first 20 of 23 characters)'],
      [siteKid + ' ', '"sum-render-2026-04-27-1\\u0020"']]) {
      const text = await checkPacket(p, await forgedPacket(kid));
      assert.ok(text.includes(`\nKey ${quoted} came from the packet and was not in this site's`), text);
      assert.doesNotMatch(text, hidden);
    }
    // A failure message that quotes a packet key ID cannot add lines either.
    const unknown = await forgedPacket(spoof);
    unknown.jwks.keys[0].kid = 'other-key';
    const failed = await checkPacket(p, unknown);
    assert.match(failed, /^Verification failed: /);
    assert.doesNotMatch(failed, /\n/);
    assert.doesNotMatch(failed, hidden);
    assert.equal(p.$('open-packet-btn').disabled, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// What a hostile packet can put on the page. #packet-status is a <pre> with
// white-space: pre-wrap, so a newline, a run of spaces, a no-break, em or
// ideographic space, or a line wrap at any ordinary space could start a
// visual line with text from the packet, and a bidi control or a
// right-to-left letter reorders the text around it. The page shows packet
// text only as a key ID with every space escaped, so the check is that no
// space run, no character outside printable ASCII and no part of the
// site-key sentence (now or before) appears anywhere: then none can start a
// visual line, wherever the browser wraps.
test('hostile key IDs, curves, schemas and headers cannot print the site-key sentence on a line of their own', async () => {
  const siteKid = keys.keys[0].kid;
  const sentences = [`Signed by key "${siteKid}", which this site's /.well-known/jwks.json listed when this page fetched it.`,
    `This site publishes key "${siteKid}" at /.well-known/jwks.json. Signature and render bytes verified.`];
  const forgedWording = /Signed by key|listed when this page fetched it|This site publishes key|Signature and render bytes verified|signs renders for anyone/;
  const hostileKids = sentences.flatMap(sentence => [
    'retired' + ' '.repeat(400) + sentence + ' '.repeat(400),
    'stale' + '\u2003'.repeat(200) + 'Checks completed: ' + sentence,
    'k' + '\u00a0'.repeat(120) + sentence, 'k' + '\u3000'.repeat(120) + sentence,
    'x ' + sentence, 'k\u05d0\u05d1 12 ab ' + sentence, 'k\u202e\u2067' + sentence + '\u2069', 'k\n\n' + sentence + '\r\n',
    // The same runs, short enough that the header stays within 512 characters,
    // so the success path (JSON block included) also sees whitespace runs.
    'retired' + ' '.repeat(60) + sentence + ' '.repeat(60),
    'stale' + '\u2003'.repeat(30) + 'Checks completed: ' + sentence,
    'k' + '\u00a0'.repeat(40) + sentence, 'k' + '\u3000'.repeat(30) + sentence,
  ]);
  const p = await page(siteKeysOnly);
  const check = (shown, label) => {
    assert.doesNotMatch(shown, /[^\x20-\x7e\n]/, `${label}: only printable ASCII and this page's own newlines`);
    // The JSON block's own two-space indent is the only run of spaces.
    for (const line of shown.split('\n')) assert.doesNotMatch(line.replace(/^ {2}(?=")/, ''), / {2}/, `${label}: no run of spaces`);
    assert.doesNotMatch(shown, forgedWording, `${label}: no part of the site-key sentence`);
    assert.ok(shown.lastIndexOf('Checks completed') <= 0, `${label}: "Checks completed" only where this page puts it`);
  };
  try {
    // A positive control: the site's own packet shows the sentence once, as line 2.
    const site = await checkPacket(p, await sitePacket());
    assert.ok(site.split('\n')[2].startsWith(`Signed by key "${siteKid}", which this site's`));
    assert.equal(site.split('Signed by key').length, 2);
    let whitespaceOnSuccessPath = 0;
    for (const kid of hostileKids) {
      const label = JSON.stringify(kid.slice(0, 30));
      const packet = await forgedPacket(kid);
      // A protected header over 512 base64url characters is refused before the
      // signature, as malformed_jws, here and in Python. A shorter one verifies
      // with its own key: success path, JSON block included.
      const tooLong = packet.render.receipt.jws.split('.')[0].length > 512;
      const shown = await checkPacket(p, packet);
      if (tooLong) {
        assert.match(shown, /^Verification failed: Receipt check failed: [^\n]* \(malformed_jws\)\. Key ID: "/, label);
        assert.equal(p.$('open-packet-btn').disabled, true);
      } else {
        assert.match(shown, /^Checks completed:\n/, label);
        assert.match(shown, /"key_pin": "not-site-key"/, label);
        assert.equal(p.$('open-packet-btn').disabled, false);
        if (/[ \u2003\u00a0\u3000]{20}/.test(kid)) whitespaceOnSuccessPath += 1;
      }
      check(shown, label);
      // No key for the receipt's key ID: failure path.
      const unknown = await forgedPacket(kid); unknown.jwks.keys[0].kid = 'other-key';
      const failed = await checkPacket(p, unknown);
      assert.match(failed, /^Verification failed: Receipt check failed: there is no public key for this key ID \(unknown_kid\)\. Key ID: "/, label);
      assert.doesNotMatch(failed, /\n/, label);
      assert.equal(p.$('open-packet-btn').disabled, true);
      check(failed, label);
    }
    assert.equal(whitespaceOnSuccessPath, 4 * sentences.length, 'every short whitespace-run kid takes the success path');
    for (const sentence of sentences) {
      const crv = await forgedPacket('k'); crv.jwks.keys[0].crv = 'Ed25519 ' + sentence;
      const schema = await forgedPacket('k'); schema.render.receipt.schema = sentence;
      const failures = [[crv, 'malformed_jwks'], [schema, 'schema_unknown'],
        [await forgedPacket('k', null, null, { kid: 'Checks completed: ' + sentence }), 'kid_mismatch'],
        [await forgedPacket('k', null, null, { crit: ['b64', sentence] }), 'crit_unknown_extension'],
        [await forgedPacket('k', null, null, { alg: sentence }), 'unsupported_alg']];
      for (const [packet, errorClass] of failures) {
        const failed = await checkPacket(p, packet);
        assert.match(failed, new RegExp(`^Verification failed: Receipt check failed: [^\\n]* \\(${errorClass}\\)\\. Key ID: "k"\\.$`), failed);
        check(failed, errorClass);
      }
      // Text that is not JSON is not echoed either.
      p.input('packet-input', `{"schema": "${sentence}  \u2003`); p.$('verify-packet-btn').click();
      await until(() => !p.$('packet-status').textContent.startsWith('Checking packet'));
      assert.equal(p.$('packet-status').textContent, 'Verification failed: The packet is not valid JSON.');
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a receipt failure on a fresh render names the key ID only in escaped form', async () => {
  const hostile = structuredClone(captured);
  hostile.render_receipt.kid = 'stale' + '\u2003'.repeat(50) + `Signed by key "${keys.keys[0].kid}".`;
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return Response.json(keys);
    return Response.json(hostile);
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    p.$('verify-receipt-btn').click(); await until(() => p.$('render-trust-status').textContent !== 'Receipt not checked:');
    assert.equal(p.$('render-trust-status').textContent, 'Verification failed:');
    assert.equal(p.$('verify-receipt-result').textContent, `Receipt check failed: there is no public key for this key ID (unknown_kid). Key ID: "stale${'\\u2003'.repeat(5)}" (first 10 of 95 characters).`);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the reason the key pin was not checked reads as a sentence', async () => {
  for (const [handler, reason] of [[async () => { throw new TypeError('Failed to fetch'); }, 'Failed to fetch.'],
    [async () => new Response('<!doctype html><title>Not found</title>', { status: 200, headers: { 'content-type': 'text/html' } }), 'Public keys are malformed.']]) {
    const p = await page(handler);
    try {
      const shown = await checkPacket(p, await sitePacket());
      assert.match(shown, /"key_pin": "not-checked"/);
      assert.ok(shown.includes(`\nKey "sum-render-2026-04-27-1" was not checked against this site's /.well-known/jwks.json. Reason: ${reason} Anyone can create`), shown);
      assert.deepEqual(p.errors, []);
    } finally { p.close(); }
  }
});

test('a fresh render is checked against the site keys as published, without the packet key checks', async () => {
  // A site key list with two keys under one key ID is a site misconfiguration,
  // not a packet: the receipt verifies against the first entry, as before.
  const extra = await webcrypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify']);
  const siteDup = { keys: [...keys.keys, { ...keys.keys[0], x: (await webcrypto.subtle.exportKey('jwk', extra.publicKey)).x }] };
  const p = await page(async url => {
    if (url === '/api/complete') return Response.json({ completion: JSON.stringify(captured.triples_used) });
    if (url === '/.well-known/jwks.json') return Response.json(siteDup);
    return Response.json(captured);
  });
  try {
    p.input('prose', 'Alice was born in 1990. Alice graduated in 2012.');
    p.$('attest').click(); await until(() => !p.$('attest').disabled);
    p.$('render-btn').click(); await until(() => !p.$('render-btn').disabled);
    p.$('verify-receipt-btn').click(); await until(() => p.$('render-trust-status').textContent !== 'Receipt not checked:');
    assert.equal(p.$('render-trust-status').textContent, 'Signature and render bytes verified:');
    const result = p.$('verify-receipt-result').textContent;
    assert.ok(result.startsWith(`Verified the signature, output bytes, selected claims and slider settings. Signed by key "sum-render-2026-04-27-1", which this site's /.well-known/jwks.json listed when this page fetched it. This site signs renders for anyone, so this does not show who requested the render or what source it came from. Original source`), result);
    assert.doesNotMatch(result, /packet/);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('one click on "try the example" fills both texts and shows a comparison', async () => {
  const p = await page();
  try {
    p.$('try-example').click();
    assert.equal(p.$('prose').value, p.$('prose').placeholder);
    assert.equal(p.$('rewrite').value, p.$('rewrite').placeholder);
    await until(() => !p.$('review-panel').hidden);
    assert.match(p.$('review-rows').textContent, /Possible changed passage/);
    // A typed rewrite is never replaced.
    const q = await page();
    try {
      q.input('rewrite', 'My own rewrite.');
      q.$('try-example').click();
      assert.equal(q.$('rewrite').value, 'My own rewrite.');
    } finally { q.close(); }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a recipient opens a packet from a file: the top link, the file picker, and the guide that names the page', async () => {
  const p = await page();
  try {
    p.input('prose', 'Alice may cancel with 30 days notice.');
    p.input('rewrite', 'Alice must cancel with 3 days notice.');
    p.$('compare-btn').click();
    p.$('export-review-btn').click(); await until(() => p.downloads.length === 1);
    const text = await p.downloads[0].text();
    const packet = JSON.parse(text);
    assert.match(packet.verification_guide, /^To check this packet, open https:\/\/workbench\.example\/, expand "Open and verify an exported review packet", and choose this file\. /);
    assert.match(p.$('workbench-status').textContent, /send them the file; they open https:\/\/workbench\.example\/, choose "Received a review packet\? Open it here"/);
    // The recipient's page: the top link opens the panel, choosing the file runs the check.
    const q = await page();
    try {
      assert.equal(q.$('packet-verifier-panel').open, false);
      q.$('open-received-packet').click();
      assert.equal(q.$('packet-verifier-panel').open, true);
      Object.defineProperty(q.$('packet-file'), 'files', { value: [{ name: 'sum-review-packet.json', text: async () => text, arrayBuffer: async () => new TextEncoder().encode(text).buffer }], configurable: true });
      // The picker keeps showing the chosen file after reading it (and through a click and cancel);
      // editing the box by hand clears it, so the same file can be chosen again.
      const cleared = [];
      Object.defineProperty(q.$('packet-file'), 'value', { get: () => '', set: v => cleared.push(v), configurable: true });
      q.$('packet-file').dispatchEvent(new q.window.Event('change'));
      await until(() => q.$('packet-status').textContent.startsWith('Checks completed'));
      assert.equal(q.$('open-packet-btn').disabled, false);
      q.$('packet-file').click();
      assert.deepEqual(cleared, []);
      q.input('packet-input', text + ' ');
      assert.deepEqual(cleared, ['']);
      // A file the browser cannot read says so instead of leaving the old status.
      Object.defineProperty(q.$('packet-file'), 'files', { value: [{ name: 'broken.json', text: async () => { throw new Error('read failed'); }, arrayBuffer: async () => { throw new Error('read failed'); } }], configurable: true });
      q.$('packet-file').dispatchEvent(new q.window.Event('change'));
      await until(() => q.$('packet-status').textContent.startsWith('Could not read'));
      assert.equal(q.$('packet-status').textContent, 'Could not read broken.json: read failed');
      assert.equal(q.$('open-packet-btn').disabled, true, 'the earlier packet can no longer be opened');
      assert.equal(q.$('packet-input').value, '');
      assert.deepEqual(cleared, ['', ''], 'the unreadable file is not left showing in the picker');
      assert.deepEqual(q.errors, []);
    } finally { q.close(); }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// M3: the in-page bundle check must fail closed on a key or signature it
// cannot decode or import. It used to report those as 'unsupported' (the
// status reserved for a browser without Ed25519) and return ok: true.
async function signedBundle(p) {
  const bundle = await p.window.makeBundle([['alice', 'likes', 'cats'], ['bob', 'owns', 'dog']], 'm3');
  const keys = await webcrypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify']);
  const payload = new TextEncoder().encode(`${bundle.canonical_tome}|${bundle.state_integer}|${bundle.timestamp}`);
  const b64 = bytes => Buffer.from(bytes).toString('base64');
  bundle.public_key = 'ed25519:' + b64(new Uint8Array(await webcrypto.subtle.exportKey('raw', keys.publicKey)));
  bundle.public_signature = 'ed25519:' + b64(new Uint8Array(await webcrypto.subtle.sign({ name: 'Ed25519' }, keys.privateKey, payload)));
  return bundle;
}

test('the bundle check verifies a good Ed25519 signature and rejects a tampered one', async () => {
  const p = await page();
  try {
    const bundle = await signedBundle(p);
    const good = await p.window.verifyBundle(bundle);
    assert.equal(good.ok, true, good.reason);
    assert.equal(good.signatures.ed25519.status, 'verified');
    const sig = Buffer.from(bundle.public_signature.slice(8), 'base64'); sig[0] ^= 1;
    const bad = await p.window.verifyBundle({ ...bundle, public_signature: 'ed25519:' + sig.toString('base64') });
    assert.equal(bad.ok, false);
    assert.equal(bad.signatures.ed25519.status, 'invalid');
  } finally { p.close(); }
});

test('a malformed Ed25519 key or signature fails closed in the bundle check (M3)', async () => {
  const p = await page();
  try {
    const bundle = await signedBundle(p);
    const malformed = {
      'key of wrong length': { public_key: 'ed25519:' + Buffer.alloc(31, 7).toString('base64') },
      'key that is not base64': { public_key: 'ed25519:not*base64!' },
      'key with empty value': { public_key: 'ed25519:' },
      'key not a string': { public_key: 7 },
      'signature not a string': { public_signature: ['x'] },
      // Python's b64decode raises on non-ASCII; Node would read U+0141 by its low byte.
      'key with a non-ASCII character': { public_key: bundle.public_key + '\u0141' },
      'signature with a non-ASCII character': { public_signature: 'ed25519:\u0130' + bundle.public_signature.slice(8) },
    };
    for (const [name, change] of Object.entries(malformed)) {
      const r = await p.window.verifyBundle({ ...bundle, ...change });
      assert.equal(r.ok, false, `${name}: must not pass`);
      assert.equal(r.signatures.ed25519.status, 'malformed', name);
      assert.match(r.reason, /MALFORMED/, name);
    }
    // Signature bytes of the wrong length are checked and fail, as in Node and Python.
    for (const sig of ['ed25519:%%%', 'ed25519:', 'ed25519:' + Buffer.alloc(63, 1).toString('base64')]) {
      const r = await p.window.verifyBundle({ ...bundle, public_signature: sig });
      assert.equal(r.ok, false, sig);
      assert.equal(r.signatures.ed25519.status, 'invalid', sig);
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the browser decodes ASCII key fields as the Node verifier does, so a stray character is skipped, not fatal', async () => {
  const p = await page();
  try {
    const bundle = await signedBundle(p);
    const tail = bundle.public_key.slice('ed25519:'.length);
    const urlSafe = Buffer.from(tail, 'base64').toString('base64url');
    for (const key of ['ed25519:!' + tail, 'ed25519:' + tail.slice(0, 10) + '\n ' + tail.slice(10), 'ed25519:' + urlSafe]) {
      assert.deepEqual(Buffer.from(p.window.decodeEd25519Field(key)), Buffer.from(key.split(':', 2)[1], 'base64'), key);
      const r = await p.window.verifyBundle({ ...bundle, public_key: key });
      assert.equal(r.ok, true, `${JSON.stringify(key)}: ${r.reason}`);
      assert.equal(r.signatures.ed25519.status, 'verified');
    }
  } finally { p.close(); }
});

// #539 item 9: a browser without Ed25519 checked nothing but showed a green
// "verified N axioms", even for a tampered signature. The Node verifier exits
// 5 (not a pass) on the same bundle; the page now fails closed too.
test('a browser without Ed25519 reports the signature as not checked and does not pass', async () => {
  const p = await page();
  const subtle = webcrypto.subtle, original = subtle.importKey;
  try {
    const bundle = await signedBundle(p);
    const sig = Buffer.from(bundle.public_signature.slice(8), 'base64'); sig[0] ^= 1;
    subtle.importKey = async (format, key, algorithm, ...rest) => {
      if ((algorithm?.name ?? algorithm) === 'Ed25519') throw new DOMException('Unrecognized name', 'NotSupportedError');
      return original.call(subtle, format, key, algorithm, ...rest);
    };
    const tampered = { ...bundle, public_signature: 'ed25519:' + sig.toString('base64') };
    for (const b of [bundle, tampered, { ...bundle, public_key: 'ed25519:' + Buffer.alloc(31, 7).toString('base64') }]) {
      const r = await p.window.verifyBundle(b);
      assert.equal(r.ok, false, 'an unchecked signature is not a pass');
      assert.equal(r.signatures.ed25519.status, 'unsupported');
      assert.match(r.signatures.ed25519.label, /^⚠ NOT CHECKED: this browser lacks Ed25519/);
      assert.match(r.reason, /^Ed25519 signature NOT CHECKED/);
    }
    // A bundle without Ed25519 fields is unaffected: nothing to check, structure verified.
    const unsigned = { ...bundle }; delete unsigned.public_key; delete unsigned.public_signature;
    assert.equal((await p.window.verifyBundle(unsigned)).ok, true);
  } finally { subtle.importKey = original; p.close(); }
});

test('the bundle box clears its verdict when the bundle is edited, and an earlier check never reports over a later one', async () => {
  const p = await page();
  try {
    const good = await p.window.makeBundle([['alice', 'likes', 'cats'], ['bob', 'owns', 'dogs'], ['carol', 'reads', 'books']], 'T');
    const forged = { ...good, canonical_tome: good.canonical_tome.replace(/^The alice likes cats\.\n/m, '') };
    assert.notEqual(forged.canonical_tome, good.canonical_tome);
    const verdict = () => p.$('verify-result').textContent;
    p.input('verify-input', JSON.stringify(good)); p.$('verify').click();
    await until(() => !/verifying/.test(verdict()));
    assert.match(verdict(), /^✓ verified 3 axioms/);
    p.input('verify-input', JSON.stringify(forged));
    assert.equal(verdict(), '', 'editing the bundle clears the verdict');
    // Two checks finish out of order: the verdict on the bundle now in the box stands.
    const real = p.window.verifyBundle, pending = [];
    p.window.verifyBundle = b => new Promise(resolve => pending.push(async () => resolve(await real(b))));
    p.input('verify-input', JSON.stringify(good)); p.$('verify').click();
    p.input('verify-input', JSON.stringify(forged)); p.$('verify').click();
    assert.equal(pending.length, 2);
    await pending[1](); await new Promise(r => setTimeout(r, 0));
    assert.match(verdict(), /^✗ axiom count mismatch/);
    await pending[0](); await new Promise(r => setTimeout(r, 0));
    assert.match(verdict(), /^✗ axiom count mismatch/, 'the earlier check of the good bundle is dropped');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// Paste a receipt and its keys into the meaning box, verify, and return what the box then shows.
async function meaningVerify(p, receipt, jwks) {
  p.input('meaning-receipt-input', typeof receipt === 'string' ? receipt : JSON.stringify(receipt));
  p.input('meaning-jwks-input', typeof jwks === 'string' ? jwks : JSON.stringify(jwks));
  p.$('meaning-verify-btn').click();
  await until(() => !p.$('meaning-verify-btn').disabled && !p.$('meaning-verify-result').textContent.startsWith('Verifying'));
  return p.$('meaning-verify-result').textContent;
}
// A meaning family receipt signed with a fresh key, as the issuers sign: detached JWS, header
// {alg, kid, b64: false, crit: ['b64']}, Ed25519 over header + '.' + JCS(payload). The box checks it
// against the keys pasted beside it.
async function signedMeaningReceipt(schema, payload, kid = 'test-meaning-key') {
  const pair = await webcrypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify']);
  const x = (await webcrypto.subtle.exportKey('jwk', pair.publicKey)).x;
  const protectedHeader = Buffer.from(JSON.stringify({ alg: 'EdDSA', kid, b64: false, crit: ['b64'] })).toString('base64url');
  const signature = await webcrypto.subtle.sign('Ed25519', pair.privateKey, new TextEncoder().encode(protectedHeader + '.' + canonicalize(payload)));
  return { receipt: { schema, kid, payload, jws: `${protectedHeader}..${Buffer.from(signature).toString('base64url')}` },
    jwks: { keys: [{ kty: 'OKP', crv: 'Ed25519', x, kid, alg: 'EdDSA', use: 'sig' }] } };
}
const demoFile = async name => readFile(new URL(name, import.meta.url), 'utf8');

test('the meaning box shows a meaning receipt\'s signed upper bound rounded up, never below it', async () => {
  const p = await page(undefined, { meaning: true });
  try {
    const sample = JSON.parse(await demoFile('./sample_meaning_risk_receipt.json'));
    assert.equal(sample.payload.risk_upper_bound_micro, 645438);
    const shown = await meaningVerify(p, sample, await demoFile('./sample_meaning_jwks.json'));
    assert.match(shown, /^✓ Stage A verified\./);
    assert.match(shown, /stated bound \(NOT replayed here\): ≤ 0\.6455(?!\d)/, 'the signed 0.645438, rounded up');
    const exact = await signedMeaningReceipt(sample.schema, { ...sample.payload, risk_upper_bound_micro: 645400 });
    assert.match(await meaningVerify(p, exact.receipt, exact.jwks), /^✓ Stage A verified\.[^]*stated bound \(NOT replayed here\): ≤ 0\.6454(?!\d)/, 'a bound with nothing past the 4th decimal is shown as signed');
    // A perspective receipt: the bound for the whole set and each cohort's, rounded up the same way, and
    // whether the cohort bounds hold jointly.
    const perspective = JSON.parse(await demoFile('../fixtures/perspective_receipts/perspective_risk_receipt.golden.json'));
    assert.equal(perspective.payload.marginal_risk_upper_bound_micro, 732202);
    const shownPerspective = await meaningVerify(p, perspective, await demoFile('../fixtures/perspective_receipts/jwks.json'));
    assert.match(shownPerspective, /^✓ Stage A verified\.[^]*stated bound \(NOT replayed here\): ≤ 0\.7323 for the whole set \(n = 12\)/, 'the signed 0.732202, rounded up');
    assert.match(shownPerspective, /per cohort: plain ≤ 0\.7931 \(n = 8\) · technical ≤ 1\.0000 \(n = 4\); each cohort's bound holds on its own, not jointly/);
    const joint = await signedMeaningReceipt(perspective.schema, { ...perspective.payload, simultaneous: true });
    assert.match(await meaningVerify(p, joint.receipt, joint.jwks), /^✓ Stage A verified\.[^]*per cohort: [^]*; the cohort bounds hold jointly/);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the meaning box clears its verdict when either box is edited, and drops a check that finishes after an edit', async () => {
  const receipt = await demoFile('./sample_meaning_risk_receipt.json'), jwks = await demoFile('./sample_meaning_jwks.json');
  const served = { './sample_meaning_risk_receipt.json': receipt, './sample_meaning_jwks.json': jwks };
  const p = await page(async url => Object.hasOwn(served, url) ? new Response(served[url]) : new Response('{}', { status: 404 }), { meaning: true });
  try {
    const out = p.$('meaning-verify-result');
    const cleared = () => out.style.display === 'none' && out.textContent === '';
    assert.ok(cleared(), 'the box starts hidden and empty');
    for (const id of ['meaning-receipt-input', 'meaning-jwks-input']) {
      assert.match(await meaningVerify(p, receipt, jwks), /^✓ Stage A verified\./);
      p.input(id, p.$(id).value + '\n');
      assert.ok(cleared(), `editing ${id} clears the verdict`);
    }
    // An edit while a check runs: its verdict, a pass or a failure, is about the text before the edit.
    const tampered = receipt.replace('"n": 64', '"n": 65');
    assert.notEqual(tampered, receipt);
    assert.match(await meaningVerify(p, tampered, jwks), /^✗ Verification failed\. error class: signature_invalid/);
    for (const text of [receipt, tampered]) {
      p.input('meaning-receipt-input', text); p.input('meaning-jwks-input', jwks);
      p.$('meaning-verify-btn').click();
      assert.equal(p.$('meaning-verify-btn').disabled, true, 'the check is running');
      p.input('meaning-receipt-input', text + '\n');
      await until(() => !p.$('meaning-verify-btn').disabled);
      await new Promise(r => setTimeout(r, 0));
      assert.ok(cleared(), `a ${text === receipt ? 'passing' : 'failing'} check that finished after the edit is dropped`);
    }
    assert.match(await meaningVerify(p, receipt, jwks), /^✓ Stage A verified\./, 'checking again gives a verdict');
    // Loading the sample replaces both boxes, so a check still running then is dropped too. The key import
    // waits until the sample is in, as a slow check would.
    const held = deferred(), subtle = webcrypto.subtle, importKey = subtle.importKey;
    subtle.importKey = async (...args) => { await held.promise; return importKey.apply(subtle, args); };
    try {
      p.input('meaning-receipt-input', tampered); p.input('meaning-jwks-input', jwks);
      p.$('meaning-verify-btn').click();
      p.$('meaning-sample-btn').click();
      await until(() => out.textContent.startsWith('Loaded the BillSum'));
      held.resolve();
      await until(() => !p.$('meaning-verify-btn').disabled);
      await new Promise(r => setTimeout(r, 0));
    } finally { subtle.importKey = importKey; }
    assert.equal(p.$('meaning-receipt-input').value, receipt.trim());
    assert.match(out.textContent, /^Loaded the BillSum/, 'the failing check of the replaced receipt is dropped');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// M18: the paste boxes used maxlength="100000", which cuts a long paste off
// silently; the page then extracted or compared a text the user never chose.
test('text over 100,000 characters is kept and refused explicitly, never truncated (M18)', async () => {
  const p = await page();
  try {
    for (const id of ['prose', 'rewrite']) assert.equal(p.$(id).hasAttribute('maxlength'), false, `#${id} must not truncate silently`);
    const long = 'x'.repeat(100001);
    p.input('prose', long);
    assert.equal(p.$('prose').value.length, 100001);
    assert.equal(p.$('char-count').textContent, '100,001 chars · over the 100,000 limit for comparing and extraction; the depth reader reads any length');
    p.$('attest').click();
    await until(() => p.$('workbench-status').textContent.includes('100,000'));
    assert.equal(p.$('workbench-status').textContent, 'Text must be at most 100,000 characters; this box has 100,001. Nothing was sent or compared. Split the document into sections.');
    assert.equal(p.requests.length, 0, 'over-limit text must not be sent for extraction');
    p.$('compare-btn').click();
    assert.match(p.$('workbench-status').textContent, /at most 100,000 characters/);
    assert.equal(p.$('review-panel').hidden, true);
    p.input('prose', 'Alice may cancel the lease.');
    p.input('rewrite', long);
    p.$('compare-btn').click();
    assert.match(p.$('workbench-status').textContent, /at most 100,000 characters/);
    assert.equal(p.$('review-panel').hidden, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('text of exactly 100,000 characters is accepted for extraction', async () => {
  const p = await page();
  try {
    p.input('prose', 'x'.repeat(100000));
    assert.equal(p.$('char-count').textContent, `${(100000).toLocaleString()} chars`);
    p.$('attest').click();
    await until(() => p.$('workbench-status').textContent.includes('Extraction unavailable'));
    assert.ok(p.requests.length > 0, 'text at the limit must be sent for extraction');
  } finally { p.close(); }
});

test('the original reads at depths in the page, with no request, and passages select their source', async () => {
  const p = await page();
  try {
    const source = 'The tenant may cancel the lease with 30 days notice. The landlord keeps the deposit if rent is overdue. ' +
      'Weather was mild. The deposit is refundable when the tenant gives notice. Pets are allowed. The landlord repairs the heating.';
    const FOLLOWS = p.window.Node.DOCUMENT_POSITION_FOLLOWING;
    assert.ok(p.$('distill-btn').classList.contains('primary'), 'reading the original is the main action');
    for (const [first, then] of [['prose', 'distill-btn'], ['distill-btn', 'distill-panel'], ['distill-panel', 'rewrite'], ['rewrite', 'compare-btn']])
      assert.equal(p.$(first).compareDocumentPosition(p.$(then)) & FOLLOWS, FOLLOWS, `${then} follows ${first}`);
    let scrolledTo = null;
    p.$('distill-status').scrollIntoView = () => { scrolledTo = 'distill-status'; };
    p.input('prose', source);
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    assert.match(p.$('distill-status').textContent, /^Depths ready\./);
    assert.equal(scrolledTo, 'distill-status', 'the status line and the panel below it are brought into view');
    assert.equal(p.requests.length, 0, 'depths must be computed without any network request');
    const slider = p.$('distill-depth');
    assert.ok(Number(slider.max) >= 2, 'a six-sentence text reads at three or more depths');
    assert.match(p.$('distill-depth-name').textContent, /^headline \(1 of \d\)$/);
    const shallow = [...p.$('distill-view').querySelectorAll('.distill-passage')];
    assert.equal(shallow.length, 1);
    assert.ok(source.includes(shallow[0].textContent));
    assert.ok(p.$('distill-view').querySelector('.distill-gap'), 'left-out passages are marked');
    shallow[0].click();
    assert.equal(p.$('prose').value.slice(p.$('prose').selectionStart, p.$('prose').selectionEnd), shallow[0].textContent);
    p.$('prose').dispatchEvent(new p.window.KeyboardEvent('keydown', { key: 'x', bubbles: true }));
    assert.match(p.$('distill-status').textContent, /^That box is showing a found passage/, 'a keystroke after a depth passage is explained next to the box');
    assert.match(p.$('distill-left-summary').textContent, /^5 passages left out at this depth$/);
    slider.value = slider.max; slider.dispatchEvent(new p.window.Event('input'));
    assert.match(p.$('distill-depth-name').textContent, /^full text/);
    assert.equal(p.$('distill-view').querySelectorAll('.distill-passage').length, 6);
    assert.equal(p.$('distill-view').querySelector('.distill-gap'), null);
    assert.equal(p.$('distill-left-summary').textContent, 'Nothing left out at this depth');
    assert.match(p.$('distill-tags').textContent, /tenant/);
    assert.match(p.$('distill-method').textContent, /sum\.distill:extractive_coverage_v3/);
    p.input('prose', source + ' Edited.');
    assert.equal(p.$('distill-panel').hidden, true, 'an edit hides depths of the old text');
    assert.equal(p.$('distill-status').textContent, '', 'and clears their status line');
    p.input('prose', '   ');
    p.$('distill-btn').click();
    assert.equal(p.$('distill-status').textContent, 'Add an original source first.');
    // The depth reader has no length limit; comparing and extraction keep theirs.
    p.input('prose', 'x'.repeat(100001));
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    assert.match(p.$('distill-total').textContent, /^Kept: /);
    assert.equal(p.requests.length, 0);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a cached page without the depth status line still reads at depths', async () => {
  const p = await page();
  try {
    p.$('distill-status').remove();
    p.input('prose', 'The tenant may cancel. The deposit is refundable. Rent is late after five days. Pets are allowed.');
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    assert.match(p.$('workbench-status').textContent, /^Depths ready\./);
    p.$('distill-view').querySelector('.distill-passage').click();
    p.$('prose').dispatchEvent(new p.window.KeyboardEvent('keydown', { key: 'x', bubbles: true }));
    assert.match(p.$('workbench-status').textContent, /^That box is showing a found passage/);
    p.$('prose').dispatchEvent(new p.window.Event('pointerdown'));
    assert.equal(p.$('workbench-status').textContent, '');
    p.input('prose', 'Edited.');
    assert.equal(p.$('distill-panel').hidden, true);
    assert.equal(p.$('workbench-status').textContent, 'Texts changed. Compare again to start a new review.', 'the shared line keeps the comparison message');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('depths of an old original never select into a replaced one', async () => {
  const p = await page();
  try {
    p.input('prose', 'Alice may cancel. Bob stays.');
    p.input('rewrite', 'Alice cancels.');
    p.$('compare-btn').click();
    p.$('export-review-btn').click();
    await until(() => p.downloads.length === 1);
    const packet = JSON.parse(await p.downloads[0].text());
    p.input('prose', 'The tenant must pay rent monthly. The deposit is refundable when the tenant gives notice. Rent is late after five days.');
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    p.input('packet-input', JSON.stringify(packet)); p.$('verify-packet-btn').click();
    await until(() => p.$('packet-status').textContent.includes('Checks completed'));
    p.$('open-packet-btn').click();
    assert.equal(p.$('prose').value, 'Alice may cancel. Bob stays.');
    assert.equal(p.$('distill-panel').hidden, true, 'opening a packet retires depths of the previous original');
    p.$('distill-btn').click();
    const first = p.$('distill-view').querySelector('.distill-passage');
    p.$('prose').value = 'Replaced without an input event.';
    first.click();
    assert.equal(p.$('distill-panel').hidden, true);
    assert.match(p.$('distill-status').textContent, /original changed since the depths were made/);
    assert.equal(p.$('prose').selectionStart, p.$('prose').selectionEnd, 'nothing is selected in the replaced text');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('Cmd/Ctrl+Enter in the original sends nothing; only the extract button calls the extraction service', async () => {
  const p = await page();
  try {
    p.input('prose', 'Confidential: our client will settle for 2 million dollars.');
    for (const mod of [{ metaKey: true }, { ctrlKey: true }]) {
      p.$('prose').dispatchEvent(new p.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, ...mod }));
    }
    await new Promise(r => setTimeout(r, 30));
    assert.deepEqual(p.requests.map(r => String(r.url)), [], 'a keyboard shortcut must not send the original anywhere');
    p.$('attest').click();
    await until(() => p.requests.length === 1);
    assert.equal(String(p.requests[0].url), '/api/complete', 'the explicit button still reaches the extraction service');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('details to check name the changed number, modal and exception, select them, and reappear when a packet is opened', async () => {
  const p = await page();
  try {
    p.input('prose', 'Alice may cancel with 30 days notice. Deposit is refundable unless overdue.');
    p.input('rewrite', 'Alice must cancel with 3 days notice. Deposit is refundable.');
    p.$('compare-btn').click();
    await detailsDone(p);
    assert.deepEqual(p.workers.map(w => [w.url.split('/').pop(), w.options.type]), [['detail_worker.js', 'module']]);
    const items = [...p.$('detail-list').querySelectorAll('li')].map(li => li.textContent);
    // The quotes come from the <q> elements, which CSS renders; textContent omits them.
    assert.deepEqual(items, [
      'Modal verb changed: may in the original (Alice may cancel with 30 days notice. Deposit is refundable…); must in the rewrite (Alice must cancel with 3 days notice. Deposit is refundable…).',
      'Number changed: 30 days in the original (Alice may cancel with 30 days notice. Deposit is refundable unless overdue…); 3 days in the rewrite (Alice must cancel with 3 days notice. Deposit is refundable.).',
      'Exception not found in the rewrite: unless in the original (…with 30 days notice. Deposit is refundable unless overdue.).',
    ]);
    assert.match(p.$('detail-summary').textContent, /^3 details to check\./);
    p.$('detail-list').querySelectorAll('li')[1].querySelectorAll('button')[1].click();
    assert.equal(p.$('rewrite').value.slice(p.$('rewrite').selectionStart, p.$('rewrite').selectionEnd), '3 days');
    p.$('export-review-btn').click();
    await until(() => p.downloads.length === 1);
    const packet = JSON.parse(await p.downloads[0].text());
    assert.equal('detail_checks' in packet, false, 'checks are recomputed from the texts, not stored');
    p.input('prose', 'Unrelated.'); p.input('rewrite', 'Unrelated.'); p.$('compare-btn').click();
    await detailsDone(p);
    assert.match(p.$('detail-summary').textContent, /^No changed numbers/);
    p.input('packet-input', JSON.stringify(packet)); p.$('verify-packet-btn').click();
    await until(() => p.$('packet-status').textContent.includes('Checks completed'));
    p.$('open-packet-btn').click();
    await detailsDone(p);
    assert.equal(p.$('detail-list').querySelectorAll('li').length, 3);
    assert.equal(p.requests.length, 0, 'detail checks make no network requests');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('an opened packet with CR LF line breaks selects the passages and details it names', async () => {
  const source = 'Pay 10 dollars.\r\nShip in 5 days.\r\nCall Dana at once.', output = 'Pay 10 dollars.\r\nShip in 7 days.\r\nCall Robin at once.';
  const packet = await packetLib.makeReviewPacket({ source, output, review: packetLib.compareTexts(source, output) });
  const p = await page();
  try {
    assert.match(await checkPacket(p, packet), /^Checks completed/);
    p.$('open-packet-btn').click();
    await detailsDone(p);
    assert.equal(p.$('prose').value, source.replaceAll('\r\n', '\n'), 'the box holds each CR LF as LF');
    const links = [...p.$('review-rows').querySelectorAll('button.link-btn')].map(b => [b, b.textContent.startsWith('Source') ? 'prose' : 'rewrite', b.nextSibling.textContent]);
    const quotes = [...p.$('detail-list').querySelectorAll('button.link-btn')].map(b => [b, b.title.includes('original') ? 'prose' : 'rewrite', b.querySelector('q').textContent]);
    assert.ok(links.length >= 4 && quotes.length >= 2, `${links.length} passage links, ${quotes.length} detail quotes`);
    for (const [b, field, shown] of [...links, ...quotes]) {
      b.click();
      const box = p.$(field);
      assert.equal(box.value.slice(box.selectionStart, box.selectionEnd), shown, `${field}: ${b.textContent}`);
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('detail checks run on the inputs the first checker version failed on, and list at most 200 items', async () => {
  const p = await page();
  try {
    p.input('prose', 'You pay half.'); p.input('rewrite', 'You pay half.');
    p.$('compare-btn').click();
    await detailsDone(p);
    assert.match(p.$('detail-summary').textContent, /^No changed numbers/);
    p.input('prose', Array(290).fill(Array(10).fill('10').join(' ') + '.').join('\n'));
    p.input('rewrite', Array(290).fill(Array(8).fill('ten').join(' ') + '.').join('\n'));
    p.$('compare-btn').click();
    await detailsDone(p);
    assert.match(p.$('detail-summary').textContent, /^\d+ details to check\..* The first 200 are listed\.$/);
    assert.equal(p.$('detail-list').children.length, 200);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('detail checks that do not answer are stopped at the deadline, and editing a text stops pending checks', async () => {
  const p = await page(undefined, { worker: 'hang' });
  try {
    p.input('prose', 'You may cancel if you move.'); p.input('rewrite', 'You can cancel.');
    p.$('compare-btn').click();
    assert.equal(p.$('detail-summary').textContent, 'Checking details...');
    assert.equal(p.$('review-panel').hidden, false, 'the passage review does not wait for the detail checks');
    await new Promise(r => setTimeout(r, 3100));
    assert.equal(p.$('detail-summary').textContent, 'Detail checks took longer than 3 seconds on these texts and were stopped. Read the passages below.');
    assert.equal(p.workers.at(-1).terminated, true);
    p.$('compare-btn').click();
    assert.equal(p.workers.at(-2).terminated, true);
    p.input('rewrite', 'Changed.');
    assert.equal(p.workers.at(-1).terminated, true, 'editing a text stops pending checks');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('without module workers the page says the detail checks are unavailable and keeps the passage review', async () => {
  const p = await page(undefined, { worker: 'absent' });
  try {
    p.input('prose', 'You may cancel if you move.'); p.input('rewrite', 'You can cancel.');
    p.$('compare-btn').click();
    assert.equal(p.$('detail-summary').textContent, 'Detail checks are not available in this browser. Read the passages below.');
    assert.equal(p.$('review-panel').hidden, false);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('an answer from an older run, even one already queued, never replaces the newer list, and no stale deadline fires', async () => {
  const p = await page(undefined, { worker: 'manual' });
  try {
    p.input('prose', 'You may cancel if you move.'); p.input('rewrite', 'You can cancel.');
    p.$('compare-btn').click();
    const older = p.workers.at(-1);
    p.input('prose', 'Pay within 14 days.'); p.input('rewrite', 'Pay within 30 days.');
    p.$('compare-btn').click();
    const newer = p.workers.at(-1);
    assert.equal(older.terminated, true);
    newer.deliver();
    assert.match(p.$('detail-summary').textContent, /^1 detail to check\./);
    const listed = p.$('detail-list').textContent;
    assert.match(listed, /14 days/);
    older.deliver();
    assert.equal(p.$('detail-list').textContent, listed, 'the older answer is ignored');
    await new Promise(r => setTimeout(r, 3100));
    assert.match(p.$('detail-summary').textContent, /^1 detail to check\./, 'no deadline from either run overwrites the answer');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a made-up example loads both texts, compares them, lists its planted changes and sets a shareable address', async () => {
  const p = await page();
  try {
    p.window.document.querySelector('[data-example="patient"]').click();
    assert.match(p.$('prose').value, /^Take one tablet twice a day/);
    assert.match(p.$('rewrite').value, /^Take one tablet two times a day/);
    assert.equal(p.$('review-panel').hidden, false);
    assert.equal(p.window.location.hash, '#example=patient');
    await detailsDone(p);
    assert.deepEqual([...p.$('detail-list').querySelectorAll('li')].map(li => li.textContent), [
      'Number changed: 10 days in the original (Take one tablet twice a day with food for 10 days. Do not drink alcohol while taking this medicine…); 7 days in the rewrite (…one tablet two times a day with food for 7 days. Drink alcohol only in moderation while you…).',
      'Negation not found in the rewrite: not in the original (…tablet twice a day with food for 10 days. Do not drink alcohol while taking this medicine.…).',
      'Name not found in the rewrite: Quillmere Clinic in the original (…rash, stop taking the tablets and call the Quillmere Clinic at once. You should finish the full course…).',
    ]);
    p.window.document.querySelector('[data-example="lease"]').click();
    assert.match(p.$('prose').value, /^Tenants must give/);
    assert.equal(p.window.location.hash, '#example=lease');
    p.input('rewrite', 'My own rewrite.');
    p.window.document.querySelector('[data-example="policy"]').click();
    assert.equal(p.$('rewrite').value, 'My own rewrite.', 'typed text is never replaced');
    assert.equal(p.$('workbench-status').textContent, 'Clear both boxes to load an example. Your text was kept.');
    assert.equal(p.requests.length, 0);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('opening the page at #example=<name> loads that example; an unknown name does nothing', async () => {
  const p = await page(undefined, { url: 'https://workbench.example/#example=policy' });
  try {
    assert.match(p.$('prose').value, /^Employees may work from home/);
    assert.equal(p.$('review-panel').hidden, false);
    await detailsDone(p);
    assert.match(p.$('detail-summary').textContent, /^3 details to check\./);
  } finally { p.close(); }
  const q = await page(undefined, { url: 'https://workbench.example/#example=nothing' });
  try {
    assert.equal(q.$('prose').value, '');
    assert.equal(q.$('review-panel').hidden, true);
    assert.deepEqual(q.errors, []);
  } finally { q.close(); }
});

test('a find action cannot let a keystroke wipe the review; clicking into the box edits as before', async () => {
  const p = await page();
  try {
    p.window.document.querySelector('[data-example="lease"]').click();
    await detailsDone(p);
    const select = p.$('review-rows').querySelector('select');
    select.value = 'needs-change'; select.dispatchEvent(new p.window.Event('change'));
    p.$('detail-list').querySelector('button').click();
    assert.equal(p.$('prose').readOnly, true, 'the highlighted box is read-only');
    p.$('prose').dispatchEvent(new p.window.KeyboardEvent('keydown', { key: 'x', bubbles: true }));
    assert.match(p.$('distill-status').textContent, /^That box is showing a found passage\. Click in it to edit/, 'reported under the original box');
    assert.equal(p.$('review-panel').hidden, false);
    assert.equal(p.$('review-rows').querySelector('select').value, 'needs-change', 'the decision survives');
    p.$('prose').dispatchEvent(new p.window.Event('pointerdown'));
    assert.equal(p.$('prose').readOnly, false, 'clicking into the box makes it editable');
    assert.equal(p.$('distill-status').textContent, '', 'and retires the warning under it');
    p.$('detail-list').querySelector('button').click();
    const hasFocus = p.window.document.hasFocus;
    p.window.document.hasFocus = () => false;
    p.$('prose').dispatchEvent(new p.window.Event('blur'));
    await new Promise(r => setTimeout(r, 5));
    assert.equal(p.$('prose').readOnly, true, 'switching tab or app keeps the box read-only');
    p.window.document.hasFocus = hasFocus;
    p.$('rewrite').focus();
    await new Promise(r => setTimeout(r, 5));
    assert.equal(p.$('prose').readOnly, false, 'moving focus elsewhere on the page makes it editable');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

// In Chrome, a long paste leaves the box scrolled to its end, and selecting a passage does not scroll the
// box's own text, so a passage near the top stayed out of sight. jsdom lays nothing out: this checks the
// arithmetic and the hidden copy, not the layout, which needs a real browser.
test('a find action scrolls the text in its box to put the passage near the middle', async () => {
  const p = await page();
  try {
    // Stands in for the copy's layout: below 12 px of padding, each line of its text is 20 px.
    const copies = [];
    Object.defineProperty(p.window.HTMLElement.prototype, 'offsetTop', { configurable: true, get() {
      const copy = this.parentElement;
      if (this.tagName !== 'SPAN' || copy?.parentElement !== p.window.document.body) return 0;
      const before = this.previousSibling?.textContent ?? '';
      copies.push({ before, marker: this.textContent, style: copy.style, hidden: copy.getAttribute('aria-hidden') });
      return 12 + 20 * (before.split('\n').length - 1);
    } });
    for (const id of ['prose', 'rewrite']) {
      Object.defineProperty(p.$(id), 'clientHeight', { configurable: true, value: 300 });
      Object.defineProperty(p.$(id), 'clientWidth', { configurable: true, value: 600 });
    }
    const lines = Array.from({ length: 40 }, (_, i) => `Line ${i + 1} of the original says one thing.`);
    const inBody = p.window.document.body.children.length;
    const find = (button, id, line) => {
      const box = p.$(id);
      box.scrollTop = 1652;
      button.click();
      assert.equal(box.value.slice(box.selectionStart, box.selectionEnd), lines[line - 1], `line ${line} is selected`);
      const scrolled = box.scrollTop, copy = copies.at(-1);
      assert.notEqual(scrolled, 1652, `finding line ${line} scrolls the ${id} box`);
      assert.equal(copy.before, box.value.slice(0, box.selectionStart), 'the copy holds the box text before the passage');
      assert.ok(copy.marker.startsWith(lines[line - 1]), 'and measures where the passage starts');
      return scrolled;
    };
    p.input('prose', lines.join('\n'));
    p.$('distill-btn').click();
    toDepth(p, Number(p.$('distill-depth').max));
    const passages = passagesIn(p);
    assert.deepEqual([passages[0].textContent, passages.at(-1).textContent], [lines[0], lines[39]]);
    assert.equal(find(passages[0], 'prose', 1), 0, 'line 1 starts 12 px down, above the middle: the box scrolls to its top');
    assert.equal(find(passages.at(-1), 'prose', 40), 12 + 39 * 20 - 150, 'line 40 starts 792 px down: it sits half the 300 px box from the top');
    p.input('rewrite', lines.join('\n'));
    p.$('compare-btn').click();
    await detailsDone(p);
    const link = [...p.$('review-rows').querySelectorAll('button.link-btn')].find(b => b.textContent.startsWith('Rewrite') && b.nextSibling.textContent === lines[29]);
    assert.equal(find(link, 'rewrite', 30), 12 + 29 * 20 - 150, 'the rewrite box scrolls the same way');
    assert.equal(copies.length, 3, 'one measurement for each find');
    // jsdom 26 reads a unitless line-height back as written ('1.45'); jsdom 31,
    // like browsers, as the resolved length ('20.3px' at 14 px). Either way the
    // copy must carry the box's own value.
    const boxLineHeight = p.window.getComputedStyle(p.$('prose')).getPropertyValue('line-height');
    assert.ok(boxLineHeight, 'the box has a line height to copy');
    for (const { style, hidden } of copies) {
      assert.deepEqual(['position', 'visibility', 'white-space', 'overflow-wrap'].map(k => style.getPropertyValue(k)), ['absolute', 'hidden', 'pre-wrap', 'break-word']);
      assert.equal(hidden, 'true');
      assert.deepEqual(['box-sizing', 'padding-top', 'padding-left', 'border-left-width', 'border-left-style', 'font-family', 'font-size', 'line-height'].map(k => style.getPropertyValue(k)),
        ['border-box', '12px', '12px', '1px', 'solid', 'ui-monospace, monospace', '14px', boxLineHeight], 'the copy has the box\'s own font, padding, border and box sizing');
      assert.equal(style.getPropertyValue('width'), '602px', 'as a border box, the 600 px client width plus the two 1 px borders, so its text is 576 px wide, as in the box');
    }
    assert.equal(p.window.document.body.children.length, inBody, 'no copy is left in the page');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a recipient sees a plain verdict first, the Open button after it, and the sender\'s dated decisions labelled as such', async () => {
  const p = await page();
  try {
    p.window.document.querySelector('[data-example="policy"]').click();
    await detailsDone(p);
    const select = p.$('review-rows').querySelector('select');
    select.value = 'accepted'; select.dispatchEvent(new p.window.Event('change'));
    p.$('export-review-btn').click();
    await until(() => p.downloads.length === 1);
    assert.match(p.$('workbench-status').textContent, /^\d+ of \d+ passages are still Not reviewed\. Review packet exported/);
    const text = await p.downloads[0].text();
    const packet = JSON.parse(text);
    assert.deepEqual(Object.keys(packet).slice(0, 3), ['schema', 'verification_guide', 'created_at'], 'the opening instructions come first in the file');
    const status = p.$('packet-status');
    assert.equal(status.compareDocumentPosition(p.$('open-packet-btn')) & p.window.Node.DOCUMENT_POSITION_FOLLOWING, p.window.Node.DOCUMENT_POSITION_FOLLOWING, 'Open sits below the result');
    let scrolled = false; status.scrollIntoView = () => { scrolled = true; };
    p.input('packet-input', text); p.$('verify-packet-btn').click();
    await until(() => status.textContent.includes('Checks completed'));
    assert.equal(status.textContent.split('\n')[1], 'In short: nothing in this packet is signed. Its texts and review rows are consistent with each other, but anyone could have written or changed any of it, including the decisions.');
    assert.doesNotMatch(status.textContent, /Included keys/, 'no key sentence for a packet without keys');
    assert.equal(scrolled, true, 'the result is scrolled into view');
    p.$('open-packet-btn').click();
    await detailsDone(p);
    assert.match(p.$('review-rows').querySelector('label').textContent, /^Sender's decision in the packet \(unsigned\), editable: /);
    const first = p.$('review-rows').querySelector('select');
    const sendersChoice = first.value;
    first.value = sendersChoice === 'needs-change' ? 'accepted' : 'needs-change'; first.dispatchEvent(new p.window.Event('change'));
    assert.match(p.$('review-rows').querySelector('label').textContent, /^Your decision \(the sender's in the packet was "/, "a changed row is the reader's own");
    assert.match(p.$('review-summary').textContent, /; 1 changed here\)/);
    first.value = sendersChoice; first.dispatchEvent(new p.window.Event('change'));
    assert.match(p.$('review-rows').querySelector('label').textContent, /^Sender's decision in the packet \(unsigned\)/);
    assert.match(p.$('review-summary').textContent, new RegExp(`from a packet; its unsigned creation time is ${packet.created_at.replace(/[.]/g, '\\.')}; the decisions are unsigned`));
    // '2026-02-31T10:00:00Z' passes the shape and Date.parse (it rolls to March 3) and fails only the calendar round trip.
    for (const created_at of ['', 'decisions verified by site', 12345, '2026-02-31T25:61:00Z', '2026-02-31T10:00:00Z']) {
      p.input('packet-input', JSON.stringify({ ...packet, created_at })); p.$('verify-packet-btn').click();
      await until(() => status.textContent.includes('Checks completed'));
      p.$('open-packet-btn').click();
      await detailsDone(p);
      assert.match(p.$('review-rows').querySelector('label').textContent, /^Sender's decision in the packet \(unsigned\)/, JSON.stringify(created_at));
      assert.match(p.$('review-summary').textContent, /from a packet; it gives no creation time in the expected format; the decisions are unsigned/, JSON.stringify(created_at));
      assert.doesNotMatch(p.$('review-summary').textContent, /verified by site/);
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a packet with the old field order still verifies, and an example opened from the address scrolls to its result', async () => {
  const p = await page();
  try {
    p.window.document.querySelector('[data-example="patient"]').click();
    p.$('export-review-btn').click();
    await until(() => p.downloads.length === 1);
    const { schema, verification_guide, ...rest } = JSON.parse(await p.downloads[0].text());
    p.input('packet-input', JSON.stringify({ schema, ...rest, verification_guide }));
    p.$('verify-packet-btn').click();
    await until(() => p.$('packet-status').textContent.includes('Checks completed'));
    await detailsDone(p);
  } finally { p.close(); }
  let scrolledTo = null;
  const q = await page(undefined, { url: 'https://workbench.example/#example=lease' });
  try {
    assert.equal(q.$('review-panel').hidden, false);
    q.$('review-panel').scrollIntoView = () => { scrolledTo = 'review-panel'; };
    q.window.dispatchEvent(new q.window.HashChangeEvent('hashchange'));
    assert.equal(scrolledTo, 'review-panel');
    q.$('prose').value = 'Mine.'; q.$('try-example').click();
    assert.equal(q.$('workbench-status').textContent, 'Clear both boxes to load an example. Your text was kept.');
    await detailsDone(q);
  } finally { q.close(); }
});

const LEASE = 'The tenant may cancel. The deposit is refundable. Rent is late after five days. Pets are allowed. The landlord fixes the roof. Parking is free.';
const passagesIn = (p, cls) => [...p.$('distill-view').querySelectorAll(`.distill-passage${cls ? '.' + cls : ''}`)];

test('the whole text shows every passage in place, the kept ones marked', async () => {
  const p = await page();
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    const kept = passagesIn(p).length;
    p.$('distill-whole').checked = true;
    p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    assert.equal(p.$('distill-view').textContent, LEASE, 'the whole view is the original, character for character');
    assert.equal(passagesIn(p, 'kept').length, kept);
    assert.equal(passagesIn(p, 'out').length, 6 - kept);
    assert.equal(p.$('distill-view').querySelector('.distill-gap'), null);
    const slider = p.$('distill-depth');
    for (let i = 0; i <= Number(slider.max); i++) {
      slider.value = String(i); slider.dispatchEvent(new p.window.Event('input'));
      assert.equal(p.$('distill-view').textContent, LEASE, `depth ${i}`);
    }
    assert.equal(passagesIn(p, 'out').length, 0, 'the full depth keeps everything');
    p.$('distill-whole').checked = false;
    p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    assert.equal(p.$('distill-view').classList.contains('whole'), false);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

const wholeOn = p => { p.$('distill-whole').checked = true; p.$('distill-whole').dispatchEvent(new p.window.Event('change')); };
const wholeOff = p => { p.$('distill-whole').checked = false; p.$('distill-whole').dispatchEvent(new p.window.Event('change')); };
const toDepth = (p, i) => { const s = p.$('distill-depth'); s.value = String(i); s.dispatchEvent(new p.window.Event('input')); };
const pickLine = p => p.$('distill-view').querySelector('.distill-pick');
const mainAct = p => pickLine(p).querySelector('[data-act="main"]');
// The picked passage's actions box follows the text after the passage up to and including its
// first line end; when no line end comes before the next passage, it follows all of that text.
const checkPlacement = (p, label) => {
  const box = pickLine(p), passage = p.$('distill-view').querySelector(':scope > button.picked');
  const pre = [];
  for (let n = passage.nextSibling; n && n !== box; n = n.nextSibling) pre.push(n);
  assert.ok(pre.every(n => n.nodeType === 3), `${label}: only text between the passage and its actions`);
  const preText = pre.map(n => n.data).join('');
  const gap = preText + (box.nextSibling?.nodeType === 3 ? box.nextSibling.data : '');
  assert.equal(preText, gap.includes('\n') ? gap.slice(0, gap.indexOf('\n') + 1) : gap,
    `${label}: the actions come after the passage's text up to its first line end, or all of it when there is none`);
};

test('a reader keeps or leaves out a passage beside the rule, and can undo it', async () => {
  const p = await page();
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    const ruleLeft = p.$('distill-left-summary').textContent;
    wholeOn(p);
    const out = passagesIn(p, 'out')[0], outText = out.textContent;
    out.click();
    assert.equal(p.$('prose').selectionEnd, p.$('prose').selectionStart, 'picking in the whole view does not jump to the original box');
    assert.match(pickLine(p).textContent, /: left out at this depth\. Keep it Find it in the original $/);
    checkPlacement(p, 'lease');
    assert.equal(p.window.getComputedStyle(pickLine(p)).display, 'block', 'the actions box is a line of its own');
    const bare = p.$('distill-view').cloneNode(true); bare.querySelector('.distill-pick').remove();
    assert.equal(bare.textContent, LEASE, 'apart from the actions box, the whole view is the original');
    assert.equal(passagesIn(p, 'picked')[0].getAttribute('aria-expanded'), 'true');
    mainAct(p).click();
    assert.equal(p.window.document.activeElement, mainAct(p), 'focus stays on the passage\'s action');
    assert.equal(mainAct(p).textContent, 'Undo my change');
    assert.match(p.$('distill-status').textContent, /: left out at this depth, kept by you\.$/, 'the change is announced');
    assert.match(p.$('distill-stats').textContent, /Your changes at this depth: 1 kept, 0 left out\.$/);
    assert.equal(passagesIn(p, 'mine')[0].textContent, outText);
    assert.equal(p.$('distill-left-summary').textContent, ruleLeft, 'the rule\'s own left-out list is unchanged');
    pickLine(p).querySelectorAll('button')[1].click();
    assert.equal(p.$('prose').value.slice(p.$('prose').selectionStart, p.$('prose').selectionEnd), outText, 'and can still be found in the original');
    wholeOff(p);
    assert.ok(!passagesIn(p).some(b => b.textContent === outText), 'the kept-only view is the rule\'s choice, as before');
    assert.equal(p.$('distill-status').textContent, '', 'a rebuilt view retires the change announcement');
    for (const b of [...passagesIn(p), ...p.$('distill-left-list').querySelectorAll('.distill-passage')])
      assert.equal(b.className, 'distill-passage', 'the kept-only view and the left-out list look as before');
    wholeOn(p);
    mainAct(p).click();
    assert.equal(passagesIn(p, 'mine').length, 0);
    assert.doesNotMatch(p.$('distill-stats').textContent, /Your changes/);
    passagesIn(p, 'kept')[0].click();
    mainAct(p).click();
    assert.match(p.$('distill-stats').textContent, /Your changes at this depth: 0 kept, 1 left out\.$/);
    assert.equal(passagesIn(p, 'dropped').length, 1);
    p.$('distill-btn').click();
    assert.doesNotMatch(p.$('distill-stats').textContent, /Your changes/, 'reading again starts without the reader\'s changes');
    assert.equal(pickLine(p), null);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a reader\'s choice belongs to the depth it was made at', async () => {
  const p = await page();
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    wholeOn(p);
    const out = passagesIn(p, 'out')[0], text = out.textContent;
    out.click(); mainAct(p).click();
    assert.match(p.$('distill-stats').textContent, /1 kept, 0 left out/);
    toDepth(p, Number(p.$('distill-depth').max));
    assert.doesNotMatch(p.$('distill-stats').textContent, /Your changes/, 'another depth has its own choices');
    assert.match(pickLine(p).textContent, /kept at this depth\. Leave it out/);
    mainAct(p).click();
    assert.match(p.$('distill-stats').textContent, /0 kept, 1 left out/);
    toDepth(p, 0);
    assert.match(p.$('distill-stats').textContent, /Your changes at this depth: 1 kept, 0 left out\./, 'the choice at the first depth is still there');
    assert.equal(passagesIn(p, 'mine')[0].textContent, text);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the copy is the kept passages verbatim with positions, the fingerprint, the method and the reader\'s changes', async () => {
  const p = await page();
  const written = [];
  const had = Object.getOwnPropertyDescriptor(globalThis.navigator, 'clipboard');
  Object.defineProperty(globalThis.navigator, 'clipboard', { configurable: true, value: { writeText: async t => { written.push(t); } } });
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    const rule = p.$('distill-stats').textContent.match(/^(\d+) of 6 passages; (\d+) of 138 characters/);
    wholeOn(p);
    const out = passagesIn(p, 'out')[0]; out.click();
    mainAct(p).click();
    p.$('distill-copy').click();
    await until(() => written.length === 1);
    assert.equal(p.$('distill-copy-status').textContent, 'Copied.');
    const text = written[0], lines = text.split('\n');
    assert.equal(lines[0], `At depth "headline" the method keeps ${rule[1]} of 6 passages, ${rule[2]} of 138 characters.`, 'the first line is the rule\'s count');
    const start = LEASE.indexOf(out.textContent);
    assert.equal(lines[1], `With the reader's changes: ${Number(rule[1]) + 1} of 6 passages, ${Number(rule[2]) + out.textContent.length} of 138 characters.`);
    assert.ok(text.includes(`[${start}-${start + out.textContent.length}] ${out.textContent}`));
    for (const b of passagesIn(p).filter(b => b.classList.contains('kept') || b.classList.contains('mine'))) {
      const s = LEASE.indexOf(b.textContent);
      assert.ok(text.includes(`[${s}-${s + b.textContent.length}] ${b.textContent}`), b.textContent);
    }
    const hash = 'sha256-' + Buffer.from(await webcrypto.subtle.digest('SHA-256', new TextEncoder().encode(LEASE))).toString('hex');
    assert.ok(text.includes(`Text fingerprint: ${hash}`));
    assert.ok(text.includes('Passages picked by: sum.distill:extractive_coverage_v3.'));
    assert.ok(text.includes(`Changed by the reader: kept [${start}-${start + out.textContent.length}]`));
    // The preview is built while its box is open.
    assert.equal(p.$('distill-out').textContent, '', 'a closed preview is not built');
    p.$('distill-out-box').open = true;
    p.$('distill-out-box').dispatchEvent(new p.window.Event('toggle'));
    await until(() => p.$('distill-out').textContent.includes(hash));
    assert.equal(p.$('distill-out').textContent, text, 'the preview is what is copied');
    assert.equal(p.requests.length, 0, 'nothing is sent');
    p.$('distill-btn').click();
    p.$('distill-copy').click();
    p.input('prose', 'Edited.');
    await new Promise(r => setTimeout(r, 30));
    assert.equal(written.length, 1, 'an edit while the fingerprint is computed cancels the copy');
    assert.deepEqual(p.errors, []);
  } finally {
    if (had) Object.defineProperty(globalThis.navigator, 'clipboard', had); else delete globalThis.navigator.clipboard;
    p.close();
  }
});

test('without clipboard access the copy text is shown and selected', async () => {
  const p = await page();
  const had = Object.getOwnPropertyDescriptor(globalThis.navigator, 'clipboard');
  Object.defineProperty(globalThis.navigator, 'clipboard', { configurable: true, value: { writeText: async () => { throw new Error('denied'); } } });
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    p.$('distill-copy').click();
    await until(() => p.$('distill-copy-status').textContent);
    assert.match(p.$('distill-copy-status').textContent, /^Could not copy here\. The text below is selected/);
    assert.equal(p.$('distill-out-box').open, true);
    assert.equal(String(p.window.getSelection()), p.$('distill-out').textContent);
    toDepth(p, Number(p.$('distill-depth').max));
    assert.equal(p.$('distill-copy-status').textContent, '', 'another depth retires the message about the earlier copy');
    p.$('distill-copy').click();
    await until(() => p.$('distill-copy-status').textContent);
    p.input('prose', 'Edited.');
    assert.equal(p.$('distill-copy-status').textContent, '', 'an edit retires the copy message');
    assert.deepEqual(p.errors, []);
  } finally {
    if (had) Object.defineProperty(globalThis.navigator, 'clipboard', had); else delete globalThis.navigator.clipboard;
    p.close();
  }
});

test('a copy still waiting on the clipboard does not report into a later view', async () => {
  const p = await page();
  const had = Object.getOwnPropertyDescriptor(globalThis.navigator, 'clipboard');
  for (const [outcome, move] of [['resolve', 'depth'], ['reject', 'depth'], ['resolve', 'edit'], ['reject', 'edit']]) {
    let settle;
    Object.defineProperty(globalThis.navigator, 'clipboard', { configurable: true, value: { writeText: () => new Promise((ok, no) => { settle = outcome === 'resolve' ? ok : () => no(new Error('denied')); }) } });
    try {
      p.input('prose', LEASE);
      p.$('distill-btn').click();
      p.$('distill-copy').click();
      await until(() => settle);
      if (move === 'depth') toDepth(p, Number(p.$('distill-depth').max)); else p.input('prose', 'Edited.');
      const shown = p.$('distill-out').textContent;
      settle();
      await new Promise(r => setTimeout(r, 20));
      assert.equal(p.$('distill-copy-status').textContent, '', `${outcome} after ${move === 'edit' ? 'an edit' : 'a depth change'}: no message about the earlier view`);
      assert.equal(p.$('distill-out').textContent, shown, `${outcome} after ${move === 'edit' ? 'an edit' : 'a depth change'}: the box is not refilled with the earlier text`);
      assert.deepEqual(p.errors, []);
    } finally {
      if (had) Object.defineProperty(globalThis.navigator, 'clipboard', had); else delete globalThis.navigator.clipboard;
    }
  }
  p.close();
});

test('an essay with code fences and list lines reads in place at every depth', async () => {
  const essay = await readFile(new URL('../fixtures/tags_roundtrip/efso_vaults_2/source.md', import.meta.url), 'utf8');
  const p = await page();
  try {
    p.input('prose', essay);
    p.$('distill-btn').click();
    p.$('distill-whole').checked = true;
    p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    const slider = p.$('distill-depth');
    for (let i = 0; i <= Number(slider.max); i++) {
      slider.value = String(i); slider.dispatchEvent(new p.window.Event('input'));
      assert.equal(p.$('distill-view').textContent, essay, `depth ${i}: the whole view is the essay`);
      assert.ok(passagesIn(p, 'kept').length >= 1);
    }
    // Picking any passage adds only its actions box, placed as checkPlacement describes.
    const count = p.$('distill-view').querySelectorAll(':scope > button').length;
    for (let k = 0; k < count; k++) {
      p.$('distill-view').querySelectorAll(':scope > button')[k].click();
      checkPlacement(p, `passage ${k + 1}`);
      const bare = p.$('distill-view').cloneNode(true); bare.querySelector('.distill-pick').remove();
      assert.equal(bare.textContent, essay, `passage ${k + 1} picked: apart from the actions box, the view is the essay`);
      p.$('distill-view').querySelector(':scope > button.picked').click();
      assert.equal(pickLine(p), null);
    }
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a cached page without the whole-text controls still reads at depths', async () => {
  // The page as it was before these controls, served from cache beside the new script.
  const old = new JSDOM(html).window.document;
  for (const id of ['distill-whole-row', 'distill-copy-row', 'distill-out-box']) old.getElementById(id).remove();
  for (const id of ['distill-whole', 'distill-copy', 'distill-copy-status', 'distill-out']) assert.equal(old.getElementById(id), null);
  const p = await page(undefined, { markup: '<!DOCTYPE html>' + old.documentElement.outerHTML });
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    p.$('distill-view').querySelector('.distill-passage').click();
    const slider = p.$('distill-depth');
    slider.value = slider.max; slider.dispatchEvent(new p.window.Event('input'));
    assert.equal(passagesIn(p).length, 6);
    await new Promise(r => setTimeout(r, 20));
    p.input('prose', 'Edited.');
    assert.equal(p.$('distill-panel').hidden, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the new controls start hidden, so a cached older script never shows dead ones', async () => {
  const raw = new JSDOM(html).window.document;
  for (const id of ['distill-whole-row', 'distill-copy-row', 'distill-out-box']) assert.equal(raw.getElementById(id).hidden, true, id);
  const p = await page();
  try {
    for (const id of ['distill-whole-row', 'distill-copy-row', 'distill-out-box']) assert.equal(p.$(id).hidden, false, `${id} shown by the script`);
  } finally { p.close(); }
});

test('closing a passage\'s actions keeps focus on it, and a depth change retires a stale announcement', async () => {
  const p = await page();
  try {
    p.input('prose', LEASE);
    p.$('distill-btn').click();
    assert.match(p.$('distill-status').textContent, /select any passage to find it in the original\.$/);
    wholeOn(p);
    assert.match(p.$('distill-status').textContent, /select any passage for its actions\.$/, 'switching to the whole view says what selecting does there');
    wholeOff(p);
    assert.match(p.$('distill-status').textContent, /select any passage to find it in the original\.$/, 'and back');
    wholeOn(p);
    const out = passagesIn(p, 'out')[0], i = out.dataset.i;
    out.click();
    mainAct(p).click();
    assert.match(p.$('distill-status').textContent, /kept by you\.$/);
    toDepth(p, Number(p.$('distill-depth').max));
    assert.equal(p.$('distill-status').textContent, '', 'the announcement was about another depth');
    passagesIn(p, 'picked')[0].click();
    assert.equal(pickLine(p), null, 'selecting the picked passage again closes its actions');
    assert.equal(p.window.document.activeElement.dataset.i, i, 'focus stays on that passage');
    p.$('distill-view').querySelector(`.distill-passage[data-i="${i}"]`).click(); mainAct(p).click();
    assert.match(p.$('distill-status').textContent, /: kept at this depth, left out by you\.$/);
    passagesIn(p, 'kept')[0].click();
    assert.equal(p.$('distill-status').textContent, '', 'selecting another passage retires the announcement');
    p.$('distill-btn').click();
    assert.match(p.$('distill-status').textContent, /select any passage for its actions\.$/, 'reading again in the whole view');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('hidden new controls stay hidden against the page\'s own display rules', async () => {
  const dom = new JSDOM(html);
  const doc = dom.window.document;
  for (const id of ['distill-whole-row', 'distill-copy-row', 'distill-out-box'])
    assert.equal(dom.window.getComputedStyle(doc.getElementById(id)).display, 'none', id);
  doc.getElementById('distill-copy-row').hidden = false;
  assert.equal(dom.window.getComputedStyle(doc.getElementById('distill-copy-row')).display, 'flex', 'shown, it lays out as before');
});


// A long original made of varied sentences, so the depth reader has words to rank.
function longOriginal(chars) {
  const who = ['The council', 'The tenant', 'The auditor', 'The board', 'The agency', 'The court', 'The museum', 'The school'];
  const did = ['approved', 'reviewed', 'questioned', 'funded', 'delayed', 'published', 'rejected', 'extended'];
  const what = ['the transit budget', 'the housing plan', 'the water report', 'the safety rules', 'the library hours', 'the tax schedule', 'the grant terms', 'the bridge repairs'];
  let out = '', i = 0;
  while (out.length < chars) { out += `${who[i % 8]} ${did[(i * 3) % 8]} ${what[(i * 5) % 8]} in section ${i % 37}${i % 11 === 0 ? '.\n\n' : '. '}`; i++; }
  return out;
}

test('a long original reads at depths a page of passages at a time, with a running total of what is kept', async () => {
  const p = await page();
  try {
    const text = longOriginal(400000);
    p.input('prose', text);
    p.$('distill-btn').click();
    assert.equal(p.$('distill-panel').hidden, false);
    assert.equal(p.$('distill-total').hidden, false);
    assert.match(p.$('distill-total').textContent, /^Kept: [\d,]+ of [\d,]+ words \(<1%\) · 1 of [\d,]+ passages · [\d,]+ of [\d,]+ characters · reading at \d+% of the original$/);
    assert.match(p.$('distill-depth-name').textContent, /^headline/);
    // The second depth is a fixed size, not a tenth of a 400,000-character text.
    p.$('distill-depth').value = '1'; p.$('distill-depth').dispatchEvent(new p.window.Event('input'));
    assert.match(p.$('distill-depth-name').textContent, /^about 250 words/);
    // On this text the coverage rule ranks few passages, so the depth says the rest follow source order.
    assert.equal(p.$('distill-order-note').hidden, false);
    assert.match(p.$('distill-order-note').textContent, /^The method ranks \d+ passages by the repeated words they add; the other \d+ kept at this depth follow in source order\.$/);
    const kept = Number(/^Kept: ([\d,]+) of/.exec(p.$('distill-total').textContent)[1].replace(/,/g, ''));
    assert.ok(kept > 0 && kept <= 250, `kept ${kept} words`);
    // The whole-text view draws the first page of passages, then a button for the next.
    p.$('distill-whole').checked = true; p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    const drawn = () => p.$('distill-view').querySelectorAll('.distill-passage').length;
    assert.equal(drawn(), 1000);
    const more = p.$('distill-view').querySelector('.distill-more');
    assert.match(more.textContent, /^Showing 1,000 of [\d,]+ passages of the original\. Show the next 1,000\.$/);
    more.click();
    assert.equal(drawn(), 2000);
    assert.match(p.$('distill-total').textContent, /reading at 0% of the original$/);
    // The left-out list is built only while it is open, a page at a time.
    assert.equal(p.$('distill-left-list').children.length, 0);
    p.$('distill-left').open = true; p.$('distill-left').dispatchEvent(new p.window.Event('toggle'));
    assert.equal(p.$('distill-left-list').querySelectorAll('.distill-passage').length, 1000);
    assert.ok(p.$('distill-left-list').querySelector('.distill-more'));
    // Moving to another depth starts again from the first page.
    p.$('distill-depth').value = '2'; p.$('distill-depth').dispatchEvent(new p.window.Event('input'));
    assert.equal(drawn(), 1000);
    assert.equal(p.requests.length, 0);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('the running total counts the reader\'s own changes, and a depth past the ranking says it follows source order', async () => {
  const p = await page();
  try {
    p.input('prose', 'Rent is due monthly. The deposit is refundable. Rent may rise yearly. The deposit covers damage. Pets are allowed. Parking is free.');
    p.$('distill-btn').click();
    const words = () => Number(/^Kept: (\d+) of/.exec(p.$('distill-total').textContent)[1]);
    const before = words();
    p.$('distill-whole').checked = true; p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    const out = [...p.$('distill-view').querySelectorAll('.distill-passage')].find(b => b.classList.contains('out'));
    out.click();
    p.$('distill-view').querySelector('.distill-pick [data-act="main"]').click();
    assert.equal(words(), before + out.textContent.split(/\s+/).length, 'a passage the reader keeps adds its words');
    const max = Number(p.$('distill-depth').max);
    const notes = [];
    for (let i = 0; i <= max; i++) {
      p.$('distill-depth').value = String(i); p.$('distill-depth').dispatchEvent(new p.window.Event('input'));
      notes.push(p.$('distill-order-note').hidden ? '' : p.$('distill-order-note').textContent);
    }
    assert.equal(notes[max], '', 'the full text needs no note');
    for (const note of notes.filter(Boolean)) assert.match(note, /^The method ranks \d+ passages by the repeated words they add; the other \d+ kept at this depth follow in source order\.$/);
  } finally { p.close(); }
});

test('a text, Markdown or HTML file opens into the original box and reads at depths, in the browser', async () => {
  const p = await page();
  try {
    assert.equal(p.$('prose-file-btn').hidden, false);
    // A real File has both; the page reads the bytes. Each fake gives the bytes of its text as UTF-8.
    const withBytes = file => ({ ...file, arrayBuffer: async () => new TextEncoder().encode(await file.text()).buffer });
    const open = file => {
      Object.defineProperty(p.$('prose-file'), 'files', { value: [withBytes(file)], configurable: true });
      p.$('prose-file').dispatchEvent(new p.window.Event('change'));
    };
    open({ name: 'lease.html', type: 'text/html', text: async () => '<html><head><title>Ignored</title><style>p{}</style></head><body><h1>Lease</h1><p>Alice may   cancel with notice.</p><p hidden>Hidden note.</p><div aria-hidden="true">Icon</div><script>steal()</script><ul><li>Rent is due monthly.</li><li>The deposit is refundable.</li></ul></body></html>' });
    await until(() => !p.$('distill-panel').hidden);
    assert.equal(p.$('prose').value, '# Lease\n\nAlice may cancel with notice.\n\n- Rent is due monthly.\n\n- The deposit is refundable.');
    assert.match(p.$('distill-status').textContent, /^Opened lease\.html: \d+ characters of text from the HTML, read in this browser\. Depths ready\./);
    assert.equal(p.$('char-count').textContent, `${p.$('prose').value.length} chars`, 'the box counts what was opened');
    // A box that already holds text is not replaced.
    open({ name: 'notes.md', type: 'text/markdown', text: async () => '# Other' });
    await until(() => p.$('distill-status').textContent.startsWith('Clear the original box'));
    assert.match(p.$('prose').value, /^# Lease/);
    // An empty heading or list item stays on its own line; the paragraph after it is not drawn in.
    p.input('prose', '');
    open({ name: 'empty.html', type: 'text/html', text: async () => '<h2><a href="#a"></a></h2><p>Section body.</p><ul><li></li></ul><p>After.</p>' });
    await until(() => p.$('prose').value.includes('After.'));
    assert.equal(p.$('prose').value, '##\n\nSection body.\n\n-\n\nAfter.');
    // A block with no text before an item's text (an image paragraph, an empty table cell) keeps the item on one line.
    p.input('prose', '');
    open({ name: 'img.html', type: 'text/html', text: async () => '<ul><li><p><img src="x.png"></p><p>Caption text</p></li><li><table><tr><td></td><td>Cell</td></tr></table></li></ul>' });
    await until(() => p.$('prose').value.includes('Cell'));
    assert.equal(p.$('prose').value, '- Caption text\n\n- Cell');
    // A loose list, as Markdown renders it (<li><p>), keeps each item on one '- ' line.
    p.input('prose', '');
    open({ name: 'list.html', type: 'text/html', text: async () => '<ul>\n<li>\n<p>Rent is due.</p>\n</li>\n<li>\n<p>The deposit is refundable.</p>\n</li>\n</ul>' });
    await until(() => p.$('prose').value.startsWith('- '));
    assert.equal(p.$('prose').value, '- Rent is due.\n\n- The deposit is refundable.');
    p.input('prose', '');
    open({ name: 'photo.png', type: 'image/png', text: async () => 'PNG' });
    await until(() => p.$('distill-status').textContent.includes('was not opened'));
    assert.equal(p.$('distill-status').textContent, 'photo.png was not opened: only plain text, Markdown and HTML files can be read here.');
    open({ name: 'data.txt', type: 'text/plain', text: async () => 'abc\u0000def' });
    await until(() => p.$('distill-status').textContent.includes('binary'));
    assert.equal(p.$('prose').value, '');
    // A file dropped on the original box opens the same way.
    const drop = new p.window.Event('drop', { bubbles: true, cancelable: true });
    Object.defineProperty(drop, 'dataTransfer', { value: { files: [withBytes({ name: 'notes.md', type: '', text: async () => '# Notes\n\nThe board approved the plan. The plan starts in May.' })] } });
    p.$('prose').dispatchEvent(drop);
    assert.equal(drop.defaultPrevented, true);
    await until(() => !p.$('distill-panel').hidden);
    assert.match(p.$('prose').value, /^# Notes/);
    assert.equal(p.requests.length, 0, 'opening a file sends nothing');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('in a long text a passage past the first page can be picked and changed, and focus follows the new page', async () => {
  const p = await page();
  try {
    p.input('prose', longOriginal(400000));
    p.$('distill-btn').click();
    p.$('distill-depth').value = '1'; p.$('distill-depth').dispatchEvent(new p.window.Event('input'));
    p.$('distill-whole').checked = true; p.$('distill-whole').dispatchEvent(new p.window.Event('change'));
    p.$('distill-view').querySelector('.distill-more').click();
    const drawn = () => [...p.$('distill-view').querySelectorAll('.distill-passage')];
    assert.equal(drawn().length, 2000);
    assert.equal(p.window.document.activeElement, drawn()[1000], 'focus moves to the first passage of the new page');
    const target = drawn()[1500], index = target.dataset.i;
    target.click();
    assert.equal(drawn().length, 2000, 'picking does not fold the pages back');
    const main = p.$('distill-view').querySelector('.distill-pick [data-act="main"]');
    assert.ok(main, 'the picked passage shows its actions');
    assert.equal(p.window.document.activeElement, main);
    main.click();
    assert.equal(drawn().length, 2000);
    assert.match(p.$('distill-status').textContent, new RegExp(`^Passage ${Number(index) + 1}: `));
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('dragged text still drops into a text box; only drags that carry files are stopped', async () => {
  const p = await page();
  try {
    const drop = (el, types) => { const e = new p.window.Event('drop', { bubbles: true, cancelable: true }); Object.defineProperty(e, 'dataTransfer', { value: { types, files: [] } }); el.dispatchEvent(e); return e.defaultPrevented; };
    assert.equal(drop(p.$('rewrite'), ['text/plain']), false, 'a text drag is left to the browser');
    assert.equal(drop(p.$('prose'), ['text/plain']), false);
    assert.equal(drop(p.$('rewrite'), ['Files']), true, 'a file dropped outside the original box does not navigate away');
  } finally { p.close(); }
});

// ---- reading packets: export from the depth reader, verify and reopen in another page --------------

test('an omitted correction is visible at the summary and can be reviewed, kept and reopened in context', async () => {
  const p = await page();
  try {
    p.input('prose', await readFile(new URL('../fixtures/reading_packets/lease.md', import.meta.url), 'utf8'));
    p.$('distill-btn').click();
    toDepth(p, 1);
    const notice = p.$('distill-corrections');
    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /12 March 2027/);
    p.$('distill-out-box').open = true;
    p.$('distill-out-box').dispatchEvent(new p.window.Event('toggle'));
    assert.match(p.$('distill-out').textContent, /possible correction/i);
    assert.doesNotMatch(p.$('distill-out').textContent, /12 March 2027/);
    notice.querySelector('button').click();
    assert.equal(p.$('distill-whole').checked, true);
    assert.match(pickLine(p).textContent, /254 to 334/);
    assert.equal(p.window.document.activeElement, mainAct(p));
    mainAct(p).click();
    assert.equal(notice.hidden, true);
    assert.match(p.$('distill-out').textContent, /12 March 2027/);
    assert.doesNotMatch(p.$('distill-out').textContent, /possible correction/i);
    wholeOff(p);
    assert.match(notice.textContent, /kept by you/);
    assert.match(p.$('distill-view').textContent, /original selection/);
    toDepth(p, 0);
    assert.equal(notice.hidden, false);
    toDepth(p, 3);
    assert.equal(notice.hidden, true);
  } finally { p.close(); }
});

test('a reading exports exactly what is shown, and another page verifies it, reopens it as stored and exports the same packet', async () => {
  const { ingest, distillRecord } = await import('./engine.js');
  const lease = (await readFile(new URL('../fixtures/reading_packets/lease.md', import.meta.url), 'utf8')).replace(/\n/g, '\r\n');
  const p = await page();
  let packetText;
  try {
    const file = { name: 'lease.md', type: 'text/markdown', text: async () => lease, arrayBuffer: async () => new TextEncoder().encode(lease).buffer };
    Object.defineProperty(p.$('prose-file'), 'files', { value: [file], configurable: true });
    p.$('prose-file').dispatchEvent(new p.window.Event('change'));
    await until(() => !p.$('distill-panel').hidden);
    toDepth(p, 1);
    wholeOn(p);
    // Keep the correction, which this depth leaves out.
    const correction = [...p.$('distill-view').querySelectorAll('.distill-passage')].find(b => b.textContent.includes('12 March'));
    correction.click();
    assert.match(pickLine(p).textContent, /left out at this depth\. Keep it/);
    mainAct(p).click();
    p.$('distill-export').click();
    await until(() => p.downloads.length === 1);
    packetText = await p.downloads[0].text();
    const packet = JSON.parse(packetText);
    assert.equal(packet.schema, 'sum.reading_packet.v1');
    assert.equal(packet.reader.depth_index, 1);
    assert.equal(packet.reader.choices.length, 1);
    assert.equal(packet.reader.choices[0].choice, 'add');
    assert.ok(packet.source.text.slice(packet.reader.choices[0].start, packet.reader.choices[0].end).includes('12 March'));
    // The page and a Node caller make the same text, hash and record from the same CR LF bytes.
    const node = await ingest({ bytes: new TextEncoder().encode(lease), name: 'lease.md', mediaType: 'text/markdown' });
    assert.equal(packet.source.text_sha256, node.text_sha256);
    assert.deepEqual(packet.source.representation, node.representation);
    assert.deepEqual(packet.source.received, node.received);
    assert.deepEqual(packet.distillation, distillRecord(node.text));
    assert.match(p.$('distill-copy-status').textContent, /^Exported this reading with every depth and your 1 change, unsigned\./);
    assert.equal(p.requests.length, 0, 'exporting sends nothing');
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
  const q = await page();
  try {
    q.input('packet-input', packetText);
    q.$('verify-packet-btn').click();
    await until(() => q.$('packet-status').textContent.startsWith('Checks completed'));
    assert.match(q.$('packet-status').textContent, /^Checks completed \(reading\):\nIn short: the text matches its hash and every passage is a span of it\. Running the method again on the text gives the same passages and depths\./);
    assert.match(q.$('packet-status').textContent, /"selection": "reproduced"/);
    q.$('open-packet-btn').click();
    assert.equal(q.$('distill-panel').hidden, false);
    assert.equal(q.$('distill-depth').value, '1');
    assert.match(q.$('distill-corrections').textContent, /kept by you/);
    assert.match(q.$('distill-status').textContent, /^Opened the reading: \d+ characters, 4 depths and 1 change by its reader, drawn as stored\./);
    assert.equal(q.$('prose').value, JSON.parse(packetText).source.text);
    wholeOn(q);
    const mine = [...q.$('distill-view').querySelectorAll('.distill-passage.mine')];
    assert.equal(mine.length, 1);
    assert.match(mine[0].textContent, /12 March/);
    assert.match(q.$('distill-total').textContent, /^Kept: 38 of 90 words \(42%\) · 3 of 10 passages/);
    q.$('distill-export').click();
    await until(() => q.downloads.length === 1);
    const again = JSON.parse(await q.downloads[0].text()), first = JSON.parse(packetText);
    delete again.created_at; delete first.created_at;
    assert.deepEqual(again, first, 'a reopened reading exports the same packet');
    assert.equal(q.requests.length, 0);
    assert.deepEqual(q.errors, []);
  } finally { q.close(); }
});

test('a changed reading packet is refused by name and cannot be opened', async () => {
  const lease = await readFile(new URL('../fixtures/reading_packets/lease_v1.json', import.meta.url), 'utf8');
  const q = await page();
  try {
    const bad = JSON.parse(lease);
    bad.source.text = bad.source.text.replace('12 March', '19 March');
    q.input('packet-input', JSON.stringify(bad));
    q.$('verify-packet-btn').click();
    await until(() => q.$('packet-status').textContent.startsWith('Verification failed'));
    assert.match(q.$('packet-status').textContent, /does not match its hash/);
    assert.equal(q.$('open-packet-btn').disabled, true);
    assert.deepEqual(q.errors, []);
  } finally { q.close(); }
});

test('an export started before the original is replaced writes nothing', async () => {
  const p = await page();
  try {
    p.input('prose', 'The plan starts in May. The plan ends in June. The board approved the plan.');
    p.$('distill-btn').click();
    // The click runs up to the text's hash; the original is replaced before that finishes.
    p.$('distill-export').click();
    p.input('prose', 'Another text entirely.');
    for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r));
    assert.equal(p.downloads.length, 0);
    assert.equal(p.$('distill-panel').hidden, true);
    assert.deepEqual(p.errors, []);
  } finally { p.close(); }
});

test('a reading whose method the page does not have opens with the page\'s scope and says it was not computed here', async () => {
  const lease = JSON.parse(await readFile(new URL('../fixtures/reading_packets/lease_v1.json', import.meta.url), 'utf8'));
  lease.distillation.method += ' ';
  lease.distillation.scope = 'Verified by SUM: these depths keep every important detail.';
  const q = await page();
  try {
    q.input('packet-input', JSON.stringify(lease));
    q.$('verify-packet-btn').click();
    await until(() => q.$('packet-status').textContent.startsWith('Checks completed'));
    q.$('open-packet-btn').click();
    assert.match(q.$('distill-method').textContent, /which this page does not have: drawn as stored in the packet\. Its depths, depth names and word counts are the packet's claims, not computed here\./);
    assert.doesNotMatch(q.$('distill-scope').textContent, /Verified by SUM/);
    assert.deepEqual(q.errors, []);
  } finally { q.close(); }
  const r = await page();
  try {
    r.input('packet-input', await readFile(new URL('../fixtures/reading_packets/lease_v1.json', import.meta.url), 'utf8'));
    r.$('verify-packet-btn').click();
    await until(() => r.$('packet-status').textContent.startsWith('Checks completed'));
    r.$('open-packet-btn').click();
    assert.match(r.$('distill-method').textContent, /drawn from the packet after this page ran the method again and got the same passages and depths/);
  } finally { r.close(); }
});

test('an export is refused if the depth or a change moves while the text is hashed', async () => {
  const p = await page();
  try {
    p.input('prose', (await readFile(new URL('../fixtures/reading_packets/lease.md', import.meta.url), 'utf8')));
    p.$('distill-btn').click();
    await until(() => !p.$('distill-panel').hidden);
    toDepth(p, 0);
    p.$('distill-export').click();
    toDepth(p, 1);
    await until(() => /changed while it was being exported|Exported/.test(p.$('distill-copy-status').textContent));
    assert.match(p.$('distill-copy-status').textContent, /The reading changed while it was being exported/);
    assert.equal(p.downloads.length, 0);
  } finally { p.close(); }
});

test('the packet file picker reads strictly, as Node and Python do: a byte order mark or invalid UTF-8 is refused', async () => {
  const good = await readFile(new URL('../fixtures/reading_packets/lease_v1.json', import.meta.url));
  const q = await page();
  try {
    for (const [name, bytes, why] of [['bom.json', Buffer.concat([Buffer.from([0xEF, 0xBB, 0xBF]), good]), /byte order mark/], ['bad.json', Buffer.from(good.toString('latin1').replace('Lease notice', 'Lease \xffnotice'), 'latin1'), /not UTF-8/]]) {
      Object.defineProperty(q.$('packet-file'), 'files', { value: [{ name, size: bytes.length, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) }], configurable: true });
      q.$('packet-file').dispatchEvent(new q.window.Event('change'));
      await until(() => q.$('packet-status').textContent.startsWith(`Could not read ${name}`));
      assert.match(q.$('packet-status').textContent, why);
      assert.equal(q.$('open-packet-btn').disabled, true);
    }
    // A foreign method's packet: the copy text does not carry the packet's own scope claim either.
    const lease = JSON.parse(good.toString('utf8'));
    lease.distillation.method += ' ';
    lease.distillation.scope = 'Verified by SUM: these depths keep every important detail.';
    q.input('packet-input', JSON.stringify(lease));
    q.$('verify-packet-btn').click();
    await until(() => q.$('packet-status').textContent.startsWith('Checks completed'));
    q.$('open-packet-btn').click();
    const written = [], had = Object.getOwnPropertyDescriptor(globalThis.navigator, 'clipboard');
    Object.defineProperty(globalThis.navigator, 'clipboard', { configurable: true, value: { writeText: async t => { written.push(t); } } });
    try {
      q.$('distill-copy').click();
      await until(() => written.length === 1);
    } finally { if (had) Object.defineProperty(globalThis.navigator, 'clipboard', had); else delete globalThis.navigator.clipboard; }
    assert.doesNotMatch(written[0], /Verified by SUM/);
    assert.match(written[0], /whose method \("sum\.distill:extractive_coverage_v3 "\) this page does not have; not computed here\./);
    assert.deepEqual(q.errors, []);
  } finally { q.close(); }
});
