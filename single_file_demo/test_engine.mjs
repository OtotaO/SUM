// Engine contract: ingest, spans, views, pins and budgets, and reading-packet export, import and tampering.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  ingest, resolveSpan, readingView, fitWithin, makeReadingPacket, verifyReadingPacket, openReadingPacket,
  distillRecord, expandRecord, normalizeNewlines, EngineError, MAX_READING_CHARS, READING_SCHEMA, NEWLINES_ID, UTF8_DECODE_ID,
  compare, describeComparison, correctionSpans, leftBehind, sha256Text,
} from './engine.js';
import { distill } from './distiller.js';

const DOC = `# Lease notice

The tenant must pay rent by 5 March 2027. Rent is $1,200 per month.
The deposit is refundable unless rent is overdue by more than 30 days.
The landlord may enter the flat only with 24 hours notice, except in an emergency.

## Correction

The rent deadline moved: the tenant must pay rent by 12 March 2027, not 5 March.
Late rent costs $50 per week. The landlord may not raise the rent before 2028.
The deposit is refundable unless rent is overdue by more than 30 days.
`;

const codeOf = async (promise, code) => {
  await assert.rejects(promise, e => e instanceof EngineError && e.code === code, `expected ${code}`);
};

async function packetFor(text, opts = {}) {
  const source = await ingest({ text });
  const record = distillRecord(source.text);
  return { source, record, packet: makeReadingPacket({ source, record, createdAt: '2026-12-02T00:00:00.000Z', ...opts }) };
}

test('ingest: a CR LF file and the same text pasted give one text, one hash and one set of spans', async () => {
  const crlf = DOC.replace(/\n/g, '\r\n');
  const file = await ingest({ bytes: new TextEncoder().encode('﻿' + crlf), name: 'lease.md', mediaType: 'text/markdown' });
  const pasted = await ingest({ text: DOC });
  assert.equal(file.text, pasted.text);
  assert.equal(file.text_sha256, pasted.text_sha256);
  assert.deepEqual(distillRecord(file.text), distillRecord(pasted.text));
  assert.deepEqual(file.representation.map(s => s.id), [UTF8_DECODE_ID, NEWLINES_ID]);
  assert.equal(file.representation[0].bom_removed, true);
  assert.equal(file.representation[0].invalid_bytes_replaced, false);
  assert.equal(file.representation[1].changed, true);
  assert.equal(file.received.kind, 'file');
  assert.match(file.received.bytes_sha256, /^sha256-[0-9a-f]{64}$/);
  assert.deepEqual(pasted.received, { kind: 'text' });
  assert.equal(normalizeNewlines('a\r\nb\rc\n'), 'a\nb\nc\n');
});

test('ingest: refusals are named, and invalid UTF-8 is marked rather than hidden', async () => {
  const bad = await ingest({ bytes: new Uint8Array([0x48, 0x69, 0xff, 0x2e]), name: 'x.txt' });
  assert.equal(bad.representation[0].invalid_bytes_replaced, true);
  assert.equal(bad.text, 'Hi�.');
  await codeOf(ingest({ bytes: new Uint8Array([0x41, 0, 0x42]), name: 'x.bin' }), 'unsupported_input');
  await codeOf(ingest({ bytes: new TextEncoder().encode('<p>Hi</p>'), name: 'x.html' }), 'unsupported_input');
  await codeOf(ingest({ text: 'a\uD800b' }), 'malformed_text');
  await codeOf(ingest({ text: ' \n\t' }), 'empty_input');
  await codeOf(ingest({}), 'unsupported_input');
  await codeOf(ingest({ text: 'x'.repeat(MAX_READING_CHARS + 1) }), 'too_large');
  const html = await ingest({ bytes: new TextEncoder().encode('<h1>T</h1><p>Body.</p>'), name: 'x.html', htmlToText: () => '# T\n\nBody.' });
  assert.deepEqual(html.representation.map(s => s.id), [UTF8_DECODE_ID, 'sum.html_text.v1', NEWLINES_ID]);
});

test('resolveSpan: exact text and offsets in UTF-16, code points and UTF-8 bytes across emoji, combining marks and CJK', () => {
  const text = 'a😀 café 漢字 end';
  const emoji = resolveSpan(text, { start: 1, end: 3 });
  assert.deepEqual(emoji, { text: '😀', utf16: [1, 3], codepoints: [1, 2], utf8_bytes: [1, 5] });
  const word = resolveSpan(text, { start: 4, end: 9, quote: 'café' });
  assert.deepEqual(word.codepoints, [3, 8]);
  assert.deepEqual(word.utf8_bytes, [6, 12]);
  const han = resolveSpan(text, { start: 10, end: 12 });
  assert.deepEqual(han.utf8_bytes, [13, 19]);
  assert.throws(() => resolveSpan(text, { start: 2, end: 4 }), e => e.code === 'span_invalid');
  assert.throws(() => resolveSpan(text, { start: 0, end: 2 }), e => e.code === 'span_invalid');
  assert.throws(() => resolveSpan(text, { start: 3, end: 3 }), e => e.code === 'span_invalid');
  assert.throws(() => resolveSpan(text, { start: 0, end: 99 }), e => e.code === 'span_invalid');
  assert.throws(() => resolveSpan(text, { start: 4, end: 9, quote: 'cafe' }), e => e.code === 'span_mismatch');
});

test('distillRecord expands to exactly what distill returns', () => {
  const full = r => JSON.stringify({ ...r, depths: r.depths.map(d => ({ ...d, passages: d.passages, left_out: d.left_out })) });
  for (const t of [DOC, 'One. Two. Three.', 'x']) assert.equal(full(expandRecord(t, distillRecord(t))), full(distill(t)));
});

test('reading packet: export, JSON, verify, reopen and export again give the same packet', async () => {
  const { source, record } = await packetFor(DOC);
  const view = readingView(source.text, record, 1);
  const out = view.left_out[0], keptOne = view.kept[0];
  const choices = [{ depth_index: 1, passage: out.index, start: out.start, end: out.end, choice: 'add' },
    { depth_index: 1, passage: keptOne.index, start: keptOne.start, end: keptOne.end, choice: 'drop' }];
  const packet = makeReadingPacket({ source, record, depthIndex: 1, choices, createdAt: '2026-12-02T00:00:00.000Z' });
  const wire = JSON.parse(JSON.stringify(packet));
  const result = await verifyReadingPacket(wire);
  assert.equal(result.selection, 'reproduced');
  assert.equal(result.text_hash, 'consistent-not-authenticated');
  assert.equal(result.signature, 'absent');
  const opened = openReadingPacket(wire);
  assert.equal(opened.text, DOC);
  const again = makeReadingPacket({ source: opened.source, record: opened.record, depthIndex: opened.depthIndex, choices: opened.choices, createdAt: packet.created_at });
  assert.equal(JSON.stringify(again), JSON.stringify(packet));
  const reopenedView = readingView(opened.text, opened.record, 1, opened.choices);
  assert.ok(reopenedView.kept.some(p => p.index === out.index && p.state === 'mine'));
  assert.ok(reopenedView.left_out.some(p => p.index === keptOne.index && p.state === 'dropped'));
});

test('reading packet: each tampering gets a named failure; an unknown method is checked at the span level only', async () => {
  const { packet } = await packetFor(DOC);
  const mutate = f => { const p = structuredClone(packet); f(p); return p; };
  await codeOf(verifyReadingPacket(mutate(p => { p.source.text = p.source.text.replace('5 March', '6 March'); })), 'text_hash_mismatch');
  await codeOf(verifyReadingPacket(mutate(p => { p.schema = 'sum.reading_packet.v2'; })), 'schema_unknown');
  await codeOf(verifyReadingPacket(mutate(p => { p.distillation.passages[1][0] += 1; })), 'selection_differs');
  await codeOf(verifyReadingPacket(mutate(p => { p.distillation.passages[1][1] = p.source.text.length + 5; })), 'span_invalid');
  await codeOf(verifyReadingPacket(mutate(p => { p.distillation.ranking[0] = p.distillation.ranking[1]; })), 'ranking_invalid');
  await codeOf(verifyReadingPacket(mutate(p => { p.distillation.depths.pop(); })), 'depth_invalid');
  await codeOf(verifyReadingPacket(mutate(p => { p.reader.choices.push({ depth_index: 0, passage: 999, start: 0, end: 1, choice: 'add' }); })), 'choice_invalid');
  await codeOf(verifyReadingPacket(mutate(p => { p.reader.depth_index = 99; })), 'choice_invalid');
  await codeOf(verifyReadingPacket(mutate(p => { p.distillation.ranking.reverse(); })), 'selection_differs');
  await codeOf(verifyReadingPacket(null), 'malformed');
  // Text and hash edited together. The packet is unsigned, so a consistent edit that leaves the selection
  // unchanged verifies (digits are not coverage words): verification shows self-consistency, not origin.
  const { sha256Text } = await import('./engine.js');
  const rehash = async p => { p.source.text_sha256 = await sha256Text(p.source.text); return p; };
  const numberEdit = await rehash(mutate(p => { p.source.text = p.source.text.replace('$1,200', '$9,200'); }));
  assert.equal((await verifyReadingPacket(numberEdit)).selection, 'reproduced');
  // An edit that changes which words repeat changes the method's selection, and that is caught.
  // (Same length, so every span still resolves: only the selection check can catch it.)
  const wordEdit = await rehash(mutate(p => { const t = p.source.text, i = t.lastIndexOf('deposit'); p.source.text = t.slice(0, i) + 'payment' + t.slice(i + 7); }));
  await codeOf(verifyReadingPacket(wordEdit), 'selection_differs');
  // An edit that changes the length moves the text out from under the spans.
  const shorter = await rehash(mutate(p => { p.source.text = p.source.text.replaceAll('deposit', 'bond'); }));
  await codeOf(verifyReadingPacket(shorter), 'span_invalid');
  const other = mutate(p => { p.distillation.method = 'sum.distill:some_future_method'; });
  const r = await verifyReadingPacket(other);
  assert.equal(r.selection, 'not-recomputed');
  assert.equal(r.spans, 'resolved');
});

test('reading packet: a choice binds to the passage at its exact offsets, so repeated identical passages stay distinct', async () => {
  const text = 'Same sentence here. Other words entirely. Same sentence here. Same sentence here.';
  const { source, record } = await packetFor(text);
  const [p0, , p2] = record.passages;
  assert.equal(text.slice(p0[0], p0[1]), text.slice(p2[0], p2[1]));
  const depth = 0, kept = new Set(record.ranking.slice(0, record.depths[depth].count));
  const target = kept.has(2) ? 2 : [...Array(record.passages.length).keys()].find(i => !kept.has(i));
  const choice = kept.has(target) ? 'drop' : 'add';
  const [s, e] = record.passages[target];
  const good = makeReadingPacket({ source, record, choices: [{ depth_index: depth, passage: target, start: s, end: e, choice }] });
  assert.equal((await verifyReadingPacket(good)).selection, 'reproduced');
  const wrongSpan = structuredClone(good);
  wrongSpan.reader.choices[0].start = p0[0]; wrongSpan.reader.choices[0].end = p0[1];
  if (target !== 0) await codeOf(verifyReadingPacket(wrongSpan), 'choice_invalid');
  const noOp = structuredClone(good);
  noOp.reader.choices[0].choice = choice === 'add' ? 'drop' : 'add';
  await codeOf(verifyReadingPacket(noOp), 'choice_invalid');
});

test('fitWithin: pins come first; a hard limit is never exceeded and impossible pins are reported, not dropped', async () => {
  const { source, record } = await packetFor(DOC);
  const text = source.text;
  const deadline = record.passages.findIndex(([s, e]) => text.slice(s, e).includes('12 March'));
  const [ds, de, dw] = record.passages[deadline];
  const hard = fitWithin(text, record, { words: dw + 3, pins: [{ start: ds, end: de }], hard: true });
  assert.equal(hard.status, 'fits');
  assert.ok(hard.used_words <= dw + 3);
  assert.ok(hard.kept.some(p => p.index === deadline && p.pinned));
  const tooSmall = fitWithin(text, record, { words: dw - 1, pins: [{ start: ds, end: de }], hard: true });
  assert.equal(tooSmall.status, 'infeasible');
  assert.equal(tooSmall.needed_words, dw);
  assert.equal(tooSmall.kept, undefined);
  const soft = fitWithin(text, record, { words: dw - 1, pins: [{ start: ds, end: de }] });
  assert.equal(soft.status, 'fits');
  assert.equal(soft.over_budget_words, 1);
  // Without pins, a larger budget keeps everything a smaller one does.
  const small = new Set(fitWithin(text, record, { words: 20, hard: true }).kept.map(p => p.index));
  const large = new Set(fitWithin(text, record, { words: 60, hard: true }).kept.map(p => p.index));
  for (const i of small) assert.ok(large.has(i));
  assert.throws(() => fitWithin(text, record, { words: 10, pins: [{ start: ds, end: de - 1 }] }), e => e.code === 'span_unknown');
  assert.throws(() => fitWithin(text, record, { words: 0 }), e => e.code === 'budget_invalid');
});

test('the committed v1 packet still verifies and reproduces (compatibility fixture)', async () => {
  const packet = JSON.parse(readFileSync(new URL('../fixtures/reading_packets/lease_v1.json', import.meta.url), 'utf8'));
  assert.equal(packet.schema, READING_SCHEMA);
  const r = await verifyReadingPacket(packet);
  assert.equal(r.selection, 'reproduced');
});

test('verifying a long packet is linear: 2 MB and about 40,000 passages check in seconds, not minutes', async () => {
  const sentence = i => `Item ${i} covers topic ${i % 97} and area ${i % 89} with care. `;
  let text = '';
  for (let i = 0; text.length < 2_000_000; i++) text += sentence(i) + (i % 5 === 4 ? '\n\n' : '');
  const { packet } = await packetFor(text);
  const t0 = performance.now();
  const r = await verifyReadingPacket(packet, { methods: {} });
  const ms = performance.now() - t0;
  assert.equal(r.spans, 'resolved');
  assert.ok(packet.distillation.passages.length > 30000);
  // The quadratic version took about 130 s here (2 million characters); the linear one takes well under a second.
  assert.ok(ms < 15000, `span-level verification took ${Math.round(ms)} ms`);
});

// ---- Sentinel ---------------------------------------------------------------------------------

test('compare: an unchanged candidate is no difference found, never "faithful"; a changed one names spans in both texts', async () => {
  const src = 'The tenant must pay $1,200 by 5 March unless the landlord agrees otherwise. Pets are not allowed.';
  const same = await compare(src, src);
  assert.equal(same.verdict, 'no-difference-found-by-these-checks');
  assert.equal(same.status, 'complete');
  assert.deepEqual(same.support, { candidate_sentences: 2, literal: 2, changed: 0, not_found: 0, source_sentences_without_counterpart: 0 });
  assert.doesNotMatch(describeComparison(same), /faithful\./);
  assert.match(describeComparison(same), /not evidence the candidate is faithful/);
  const changed = await compare(src, 'The tenant may pay $1,200 by 5 March. Pets are allowed.');
  assert.equal(changed.verdict, 'differences-found');
  const modal = changed.findings.find(f => f.kind === 'detail-changed' && f.source?.text === 'must');
  assert.equal(modal.candidate.text, 'may');
  assert.equal(src.slice(modal.source.start, modal.source.end), 'must');
  assert.ok(changed.findings.some(f => f.kind === 'detail-missing' && f.category === 'exception'));
  assert.equal(changed.inputs.source_sha256, await sha256Text(src));
});

test('compare: protected details are required, checked at any length, and an empty candidate is a finding', async () => {
  const src = 'Payment is due on 12 March. Late fees are $50.';
  const r = await compare(src, '', { protect: ['12 March'] });
  assert.equal(r.verdict, 'differences-found');
  assert.ok(r.findings.some(f => f.kind === 'candidate-empty' && !f.advisory));
  const p = r.findings.find(f => f.kind === 'protected-missing');
  assert.equal(p.advisory, false);
  assert.deepEqual([p.source.start, p.source.end], [18, 26]);
  const ok = await compare(src, 'Pay by  12\nMarch; late fees are $50.', { protect: ['12 March'] });
  assert.equal(ok.survival.protected_missing, 0);
  await assert.rejects(compare(src, 'x', { protect: [' '] }), e => e.code === 'usage');
});

test('compare: a text over the check limit is not-checked, never a pass, and protected details are still checked', async () => {
  const big = 'The fee is due. '.repeat(7000);
  const r = await compare(big, 'The fee is due.');
  assert.equal(r.status, 'incomplete');
  assert.equal(r.verdict, 'not-checked');
  assert.equal(r.checks.sentences, 'not-performed');
  assert.match(describeComparison(r), /^Not checked/);
  const q = await compare(big, 'Nothing.', { protect: ['The fee is due.'] });
  assert.equal(q.verdict, 'differences-found');
  assert.equal(q.status, 'incomplete');
});

test('compare: a sentence in the candidate with no source sentence is reported as such', async () => {
  const r = await compare('The office opens at 9.', 'The office opens at 9. Parking is free for all visitors.');
  assert.equal(r.support.not_found, 1);
  assert.ok(r.findings.some(f => f.kind === 'candidate-sentence-not-in-source' && /Parking/.test(f.candidate.text)));
});

test('omitted corrections follow actual choices and budgets without changing the stored ranking', async () => {
  const source = await ingest({ text: DOC });
  const record = distillRecord(DOC);
  const correction = { index: 6, start: 254, end: 334 };
  const summary = readingView(DOC, record, 1);
  assert.ok(summary.kept.some(p => p.text.includes('5 March 2027')));
  assert.deepEqual(summary.omitted_corrections, [correction]);
  const fit = fitWithin(DOC, record, { words: 22, hard: true });
  assert.equal(fit.used_words, 22);
  assert.deepEqual(fit.omitted_corrections, [correction]);
  assert.deepEqual(fitWithin(DOC, record, { words: 16, hard: true, pins: [correction] }).omitted_corrections, []);
  const choices = [1, 3].map(depth_index => ({ depth_index, passage: 6, start: 254, end: 334, choice: depth_index === 1 ? 'add' : 'drop' }));
  const packet = JSON.parse(JSON.stringify(makeReadingPacket({ source, record, depthIndex: 1, choices })));
  assert.equal((await verifyReadingPacket(packet)).selection, 'reproduced');
  const opened = openReadingPacket(packet);
  assert.deepEqual(readingView(DOC, opened.record, 1, opened.choices).omitted_corrections, []);
  assert.deepEqual(readingView(DOC, opened.record, 3, opened.choices).omitted_corrections, [correction]);
  assert.deepEqual(readingView(DOC, record, 3).omitted_corrections, []);
  assert.deepEqual(record, distillRecord(DOC));
});

test('correction cues use exact positions, including repeated text, without treating every later date as a correction', () => {
  const text = '📬 The filing is due 3 June. The next meeting is 4 June.\n\n## Erratum\n\nFile by 5 June.\n\nCorrection: File by 6 June. Correction: File by 6 June.\n\nThe deadline was extended to 7 June. Error correction is a topic.\n\n## Correction\n\n## Other business\n\nFriday is a holiday.';
  const record = distillRecord(text);
  const result = fitWithin(text, record, { words: 1, hard: true });
  const hits = result.omitted_corrections;
  assert.deepEqual(hits.map(p => text.slice(p.start, p.end)), ['File by 5 June.', 'Correction: File by 6 June.', 'Correction: File by 6 June.', 'The deadline was extended to 7 June.']);
  assert.ok(hits[1].end < hits[2].start);
});

test('an inline Markdown correction points to its own words, even on the final line', () => {
  for (const line of ['## Correction: Pay tomorrow.', '**Correction:** Pay tomorrow.', '## The deadline moved to Monday.', '__Erratum__: Pay tomorrow.']) {
    for (const tail of ['', '\n\nParking is free.']) {
      const text = 'Pay today.\n\n' + line + tail;
      assert.deepEqual(correctionSpans(text, distillRecord(text)).map(p => text.slice(p.start, p.end)), [line]);
    }
  }
  const text = 'Pay today.\n\n## Correction to the notice\n\nPay tomorrow.\n\nParking is free.';
  assert.deepEqual(correctionSpans(text, distillRecord(text)).map(p => text.slice(p.start, p.end)), ['Pay tomorrow.']);
});

test('leftBehind: the lease summary leaves out the correction, and says which details it holds', async () => {
  const lease = readFileSync(new URL('../fixtures/reading_packets/lease.md', import.meta.url), 'utf8');
  const rec = distillRecord(lease);
  const lb = leftBehind(lease, rec, 0);
  assert.equal(lb.status, 'complete');
  const corr = lb.passages.find(p => lease.slice(p.start, p.end).includes('12 March'));
  assert.ok(corr, 'the correction is left out at the first depth');
  const date = corr.details.find(d => d.category === 'date' && d.text.startsWith('12 March'));
  assert.equal(lease.slice(date.start, date.end), date.text);
  // Keeping it with a reader choice removes it from the list.
  const after = leftBehind(lease, rec, 0, [{ depth_index: 0, passage: corr.index, start: corr.start, end: corr.end, choice: 'add' }]);
  assert.ok(!after.passages.some(p => p.index === corr.index));
});

test('compare: a protected detail must appear as a whole word or number, not inside a longer one', async () => {
  const src = 'The fee is $50 from 12 March 2027.';
  for (const [cand, missing] of [['The fee is $500 from 112 March 20270.', 2], ['The fee is $50 from 12 March 2027.', 0], ['Fee: US$50, from 12 March 2027.', 0]]) {
    const r = await compare(src, cand, { protect: ['$50', '12 March 2027'] });
    assert.equal(r.survival.protected_missing, missing, cand);
  }
  const r = await compare('Pay 1250 now. Pay 50 later.', 'Pay later.', { protect: ['50'] });
  const f = r.findings.find(x => x.kind === 'protected-missing');
  assert.deepEqual([f.source.start, f.source.end], [18, 20], 'the span is the whole number, not the 50 inside 1250');
});

test('compare: when only sentences differ, the account names them and says the detail checks found nothing', async () => {
  const r = await compare('The cat sat on the mat. The tenant keeps the flat clean. Birds sing in the garden.', 'The cat sat on the mat.');
  assert.equal(r.verdict, 'differences-found');
  assert.equal(r.support.source_sentences_without_counterpart, 2);
  const text = describeComparison(r);
  assert.match(text, /Source sentences with no counterpart in the candidate: 2\./);
  assert.match(text, /source-sentence-not-in-candidate: source \[24, 56\)/);
  assert.match(text, /cannot judge/);
});

test('a protected number is not found inside a longer number', async () => {
  // Each found inside a longer number before the PR critic rounds; each must be reported missing.
  for (const [src, cand, protect] of [
    ['Take 50 mg.', 'Take 0.50 mg.', '50'],
    ['The deposit is $50 and is due on 1 May.', 'The deposit is $50,000 and is due on 1 May.', '$50'], ['The deposit is $50 and is due on 1 May.', 'The deposit is $50.75 and is due on 1 May.', '$50'],
    ['Pay 200 now.', 'Pay $1,200 now.', '200'], ['Wait 15 days.', 'Wait 15.5 days.', '15'], ['The rate is 5%.', 'The rate is 0.5%.', '5%'], ['The rate is 5%.', 'The rate is 2.5%.', '5%'],
    ['Pay 75 now.', 'Pay 50.75 now.', '75'], ['Wait 30 days.', 'Wait 2.30 days.', '30 days'], ['Pay 200 now.', 'Pay 1.200 now.', '200'],
    ['The price is €1.200.', 'The price is €1.200.000.', '€1.200'], ['See clause 3.2 now.', 'See clause 3.2.1 now.', 'clause 3.2'], ['Pay 200 now.', 'Pay 1.200.000 now.', '200'], ['Pay 1,200 now.', 'Pay 1,200,000 now.', '1,200'],
    // decimal commas, lakh grouping, space, no-break space and apostrophe groups
    ['The rate is 5%.', 'The rate is 0,5%.', '5%'], ['Pay €50 now.', 'Pay €50,75 now.', '€50'], ['Pay 1.200 now.', 'Pay 1.200,50 now.', '1.200'], ['Pay ₹10 now.', 'Pay ₹10,00,000 now.', '₹10'],
    ['The price is €1 200.', 'The price is €1 200 000.', '€1 200'], ['The price is €1 200.', 'The price is €1 200 000.', '€1 200'], ["Pay CHF 1'200.", "Pay CHF 1'200'000.", "CHF 1'200"], ['Pay 200 now.', "Pay 1'200 now.", '200'],
    // punctuation at an edge of the protected text
    ['Pay $50. Done.', 'Pay $50.75 now.', 'Pay $50.'], ['See clause 3. Now.', 'See clause 3.2 now.', 'clause 3.'], ['Pay .75 now.', 'Pay 50.75 now.', '.75'],
    // other digits and separators, a leading dot, fractions, ranges and signs
    ['Pay ２００ now.', 'Pay １,２００ now.', '２００'], ['Pay ٥ now.', 'Pay ٠٫٥ now.', '٥'], ['Pay 200 now.', 'Pay 1٬200 now.', '200'], ['The rate is 5%.', 'The rate is .5%.', '5%'],
    ['Wait 2 days.', 'Wait 1/2 days.', '2 days'], ['Change is 5%.', 'Change is -5%.', '5%'], ['Change is 5%.', 'Change is −5%.', '5%'], ['Pay $50.', 'Pay -$50.', '$50'],
  ]) {
    const r = await compare(src, cand, { protect: [protect] });
    assert.equal(r.survival.protected_missing, 1, `${protect} in ${cand}`);
  }
  // A whole number is found, including with its own punctuation.
  for (const [t, p] of [['The deposit is $50.', '$50'], ['The lease ends on 12.03.2027.', '12.03.2027'], ['Codes 4.20.3 apply.', '4.20.3'], ['Pay 50.75.', '50.75'], ['Pay $1,200.', '$1,200'],
    ['Rent is $1,200 per month.', '$1,200'], ['On 5 March 2027, rent is due.', '5 March 2027'], ['Pay .75 now.', '.75'], ['The price is €1 200.', '€1 200'], ['A 3-year lease.', '3-year'], ['Pay $50.', '$50.'], ['See clauses 10,15 and 20.', '10,15']]) {
    assert.equal((await compare(t, t, { protect: [p] })).survival.protected_missing, 0, `${p} in an identical "${t}"`);
  }
  // Errors go to false alarms: a part of a dotted date, a version, a time or a list is reported missing even in identical text.
  for (const [t, p] of [['Meet at 9.30.', '30'], ['The lease ends on 12.03.2027.', '12'], ['The lease ends on 12.03.2027.', '03'], ['The lease ends on 12.03.2027.', '2027'], ['Codes 4.20.3 apply.', '20'],
    ['Codes 4.20.3 apply.', '4.20'], ['See clauses 10,15 and 20.', '15'], ['See clauses 10,15 and 20.', '10'], ['Items 1,2,3 apply.', '3'], ['Rooms 100,200,300.', '200']]) {
    assert.equal((await compare(t, t, { protect: [p] })).survival.protected_missing, 1, `${p} in an identical "${t}"`);
  }
});

