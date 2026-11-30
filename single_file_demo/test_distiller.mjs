import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { distill, passages, rankPassages, DISTILLER_ID, MAX_PASSAGE_CHARS } from './distiller.js';

const bills = JSON.parse(await readFile(new URL('../fixtures/meaning_receipts_billsum/corpus_billsum_test_first64.json', import.meta.url))).pairs;
const receiptFormat = await readFile(new URL('../docs/RENDER_RECEIPT_FORMAT.md', import.meta.url), 'utf8');
const fenced = 'A receipt carries a signature. A verifier checks the signature against the key.\n\n' +
  '```json\n{ "receipt": "signed", "receipt_kid": "signed", "payload": "signed receipt payload" }\n```\n\n' +
  '| field | receipt | signed |\n| payload | receipt | signed |\n\n' +
  'The key is published so anyone can check a receipt.';
const unclosed = 'Plain words about the lease and the lease terms.\n\n```\nlease lease lease terms terms\n\nlease terms again';
const docs = [...bills.map(p => p.source), await readFile(new URL('../docs/NORTH_STAR.md', import.meta.url), 'utf8'),
  'Alice may cancel the lease with 30 days notice. The deposit is refundable unless rent is overdue.', receiptFormat, fenced, unclosed];

// Seeded generator so the property cases are the same on every run.
function lcg(seed) { let x = seed >>> 0; return () => (x = (Math.imul(x, 1664525) + 1013904223) >>> 0) / 2 ** 32; }
function randomText(seed) {
  const r = lcg(seed); r(); r(); r(); // the first draws of a small seed vary little
  const words = ['deposit', 'tenant', 'notice', 'refund', 'the', 'shall', 'not', '30', 'U.S.C.', 'Dr.', 'e.g.', 'café', '\u{1F600}', 'rent'];
  const seps = [' ', ' ', ' ', '. ', '! ', '? ', '\n', '\n\n', '\n# ', '\n- ', '\n(a) ', '  \t', '...'];
  let t = '';
  for (let i = 0, n = Math.floor(r() * 120); i < n; i++) t += words[Math.floor(r() * words.length)] + seps[Math.floor(r() * seps.length)];
  return t;
}
const cases = ['', ' \n ', ...docs, ...Array.from({ length: 300 }, (_, i) => randomText(i + 1))];

test('every passage and tag is copied verbatim from the original at its offsets', () => {
  for (const text of cases) {
    const d = distill(text);
    assert.equal(d.method, DISTILLER_ID);
    for (const depth of d.depths) for (const p of [...depth.passages, ...depth.left_out]) assert.equal(p.text, text.slice(p.start, p.end));
    for (const t of d.tags) assert.equal(t.text, text.slice(t.start, t.end));
  }
});

test('passages cover every non-space character exactly once, in order, never empty', () => {
  for (const text of cases) {
    const ps = passages(text), owner = new Int32Array(text.length).fill(-1);
    ps.forEach((p, i) => {
      assert.ok(p.end > p.start && p.start >= 0 && p.end <= text.length);
      assert.equal(text.slice(p.start, p.end), text.slice(p.start, p.end).trim());
      if (i) assert.ok(p.start >= ps[i - 1].end);
      for (let c = p.start; c < p.end; c++) owner[c] = i;
    });
    for (let c = 0; c < text.length; c++) if (/\S/u.test(text[c])) assert.notEqual(owner[c], -1, `uncovered character ${c} in ${JSON.stringify(text.slice(0, 80))}`);
  }
});

test('depths are nested, kept and left out partition the passages, and the deepest is the full text', () => {
  for (const text of cases) {
    const d = distill(text), n = passages(text).length;
    assert.equal(d.passage_count, n);
    if (!n) { assert.deepEqual(d.depths, []); continue; }
    assert.equal(d.depths.at(-1).count, n);
    assert.equal(d.depths.at(-1).label, 'full text');
    let prev = new Set();
    for (const depth of d.depths) {
      const kept = depth.passages.map(p => p.index), left = depth.left_out.map(p => p.index);
      assert.equal(kept.length, depth.count);
      assert.deepEqual([...kept, ...left].sort((a, b) => a - b), Array.from({ length: n }, (_, i) => i));
      assert.deepEqual(kept, [...kept].sort((a, b) => a - b));
      for (const i of prev) assert.ok(kept.includes(i), 'a shallower passage is missing from a deeper depth');
      assert.ok(kept.length > prev.size || depth === d.depths[0]);
      prev = new Set(kept);
    }
  }
});

test('the same text gives the same depths on every run', () => {
  for (const text of cases.slice(0, 80)) assert.equal(JSON.stringify(distill(text)), JSON.stringify(distill(text)));
});

test('lazy ranking equals plain greedy maximum coverage with ties to the earlier passage', () => {
  function plain(spanKeys, weight) {
    const covered = new Set(), order = [], left = new Set(spanKeys.keys());
    for (;;) {
      let best = -1, bestGain = 0;
      for (const i of left) {
        let s = 0; for (const k of spanKeys[i]) if (!covered.has(k)) s += weight.get(k);
        const g = s / Math.sqrt(1 + spanKeys[i].length);
        if (g > bestGain || (g === bestGain && g > 0 && i < best)) { best = i; bestGain = g; }
      }
      if (best < 0) break;
      order.push(best); left.delete(best); for (const k of spanKeys[best]) covered.add(k);
    }
    return [...order, ...[...left].sort((a, b) => a - b)];
  }
  for (let seed = 1; seed <= 400; seed++) {
    const r = lcg(seed), n = 1 + Math.floor(r() * 40), vocab = 1 + Math.floor(r() * 25);
    const spanKeys = Array.from({ length: n }, () => [...new Set(Array.from({ length: Math.floor(r() * 8) }, () => `w${Math.floor(r() * vocab)}`))].sort());
    const df = new Map(); spanKeys.forEach(ks => ks.forEach(k => df.set(k, (df.get(k) || 0) + 1)));
    const weight = new Map([...df].map(([k, c]) => [k, c - 1]));
    assert.deepEqual(rankPassages(spanKeys, weight), plain(spanKeys, weight), `seed ${seed}`);
  }
});

test('with no repeated words the ranking falls back to source order', () => {
  const d = distill('Alpha bravo charlie. Delta echo foxtrot. Golf hotel india. Juliet kilo lima.');
  assert.deepEqual(d.depths[0].passages.map(p => p.index), [0]);
  assert.deepEqual(d.tags, []);
});

test('segmentation joins wrapped lines and splits at sentences, headings, list items and clauses', () => {
  const text = 'The tenant may cancel\nwith 30 days notice. Dr. Smith agrees with\n20 U.S.C. 1099b. Done!\n# Terms\nRent is due.\n- first item\n- second item\n(a) A clause\n\nLast line';
  assert.deepEqual(passages(text).map(p => text.slice(p.start, p.end)), [
    'The tenant may cancel\nwith 30 days notice.', 'Dr. Smith agrees with\n20 U.S.C. 1099b.', 'Done!', '# Terms', 'Rent is due.', '- first item', '- second item', '(a) A clause', 'Last line']);
});

test('empty, blank, single-passage and non-string inputs', () => {
  assert.deepEqual(distill('').depths, []);
  assert.deepEqual(distill(' \n\t ').depths, []);
  assert.equal(distill('').passage_count, 0);
  const one = distill('no terminal punctuation here');
  assert.deepEqual(one.depths.map(d => [d.label, d.count]), [['full text', 1]]);
  assert.throws(() => distill(null), /must be a string/);
});

test('lowercase dotted abbreviations such as i.i.d. and a.k.a. do not end a passage before a lowercase word', () => {
  const text = 'We draw i.i.d. samples from the pool. The pool, a.k.a. the reservoir, is fixed. See e.g. the appendix.';
  assert.deepEqual(passages(text).map(p => text.slice(p.start, p.end)), [
    'We draw i.i.d. samples from the pool.', 'The pool, a.k.a. the reservoir, is fixed.', 'See e.g. the appendix.']);
  // Before a capitalised word the dotted letters end the sentence, as before.
  const time = 'Come at 5 p.m. You must bring two forms of ID. Doors open at 9 a.m. on Monday.';
  assert.deepEqual(passages(time).map(p => time.slice(p.start, p.end)), [
    'Come at 5 p.m.', 'You must bring two forms of ID.', 'Doors open at 9 a.m. on Monday.']);
  const lone = 'Pick option a. Then stop.';
  assert.deepEqual(passages(lone).map(p => lone.slice(p.start, p.end)), ['Pick option a.', 'Then stop.']);
});

test('numbers alone are not coverage words, so a line of figures does not take the headline', () => {
  const text = 'Fees for 2025: 10, 20, 30 and 40.\nFees for 2026: 10, 20, 30 and 40.\n\n' +
    'The tenant pays rent each month. The tenant may end the lease with notice. Rent and notice terms follow the lease.';
  const d = distill(text);
  assert.deepEqual(d.depths[0].passages.map(p => p.text), ['The tenant may end the lease with notice.']);
  assert.ok(d.tags.every(t => !/^\p{N}+$/u.test(t.text)), JSON.stringify(d.tags.map(t => t.text)));
  const mixed = distill('The hash is sha256 here. The hash is sha256 there. Nothing else.');
  assert.ok(mixed.tags.some(t => t.text === 'sha256'), 'a word mixing letters and digits stays a coverage word');
});

// Lines inside a ``` fence (fence lines included, an unclosed fence running to
// the end) and lines opening with |. Separate code, but the same two rules as
// distiller.js, so it shares their blind spots.
function inertLines(text) {
  const out = [];
  let fence = 0, at = 0;
  for (const line of text.split('\n')) {
    let inert;
    if (fence) { inert = true; const m = /^[ \t]*(`{3,})[ \t\r]*$/.exec(line); if (m && m[1].length >= fence) fence = 0; }
    else { const m = /^[ \t]*(`{3,})[^`]*$/.exec(line); if (m) { fence = m[1].length; inert = true; } else inert = /^[ \t]*\|/.test(line); }
    if (inert) out.push([at, at + line.length]);
    at += line.length + 1;
  }
  return out;
}
const allInert = (spans, p) => {
  for (let c = p.start; c < p.end; c++) if (/\S/u.test(p.text[c - p.start]) && !spans.some(([s, e]) => c >= s && c < e)) return false;
  return true;
};

// The verbatim, coverage and nesting tests above also run on these texts (they are in cases).
test('words inside code fences and table rows are not coverage words', () => {
  const text = fenced, d = distill(text), inert = inertLines(text);
  assert.ok(!allInert(inert, d.depths[0].passages[0]), `headline is ${JSON.stringify(d.depths[0].passages[0].text)}`);
  assert.deepEqual(d.tags.map(t => t.text).sort(), ['receipt', 'signature', 'key'].sort());
  for (const t of d.tags) assert.ok(!inert.some(([s, e]) => t.start >= s && t.start < e), `tag ${t.text} points into code or a table`);
  assert.deepEqual(distill(unclosed).tags.map(t => t.text), [], 'an unclosed fence runs to the end of the text');
});

test('on RENDER_RECEIPT_FORMAT.md the headline and brief are prose, not code or table rows', () => {
  const text = receiptFormat, d = distill(text), inert = inertLines(text);
  for (const depth of d.depths.filter(x => x.label === 'headline' || x.label === 'brief')) {
    for (const p of depth.passages) assert.ok(!allInert(inert, p), `${depth.label} keeps ${JSON.stringify(p.text.slice(0, 80))}`);
  }
});

test('a real bill reads at three or more depths', () => {
  for (const p of bills) {
    const d = distill(p.source);
    assert.ok(d.depths.length >= 3, `${p.id} has ${d.depths.length} depths`);
    for (const depth of d.depths) {
      const { unit, amount } = depth.budget;
      const fits = unit === 'words' ? depth.words <= amount : depth.chars <= amount * d.total_chars;
      assert.ok(fits || depth.count === 1, `${p.id} ${depth.label}`);
    }
  }
});

// A long document built from varied sentences, so coverage has words to rank.
function longText(chars) {
  const subjects = ['The council', 'The tenant', 'The auditor', 'The board', 'The agency', 'The court', 'The museum', 'The school'];
  const verbs = ['approved', 'reviewed', 'questioned', 'funded', 'delayed', 'published', 'rejected', 'extended'];
  const objects = ['the transit budget', 'the housing plan', 'the water report', 'the safety rules', 'the library hours', 'the tax schedule', 'the grant terms', 'the bridge repairs'];
  let out = '', i = 0;
  while (out.length < chars) {
    out += `${subjects[i % 8]} ${verbs[(i * 3) % 8]} ${objects[(i * 5) % 8]} in section ${i % 37}${i % 11 === 0 ? '.\n\n' : '. '}`;
    i++;
  }
  return out;
}

test('text of any length is read: no character limit on the depth reader', () => {
  const text = longText(300000);
  const d = distill(text);
  assert.ok(d.passage_count > 1000);
  assert.equal(d.depths[d.depths.length - 1].label, 'full text');
  assert.equal(d.depths[d.depths.length - 1].count, d.passage_count);
});

test('a long document opens with short fixed-size depths, not a tenth of its length', () => {
  const d = distill(longText(300000));
  const labels = d.depths.map(x => x.label);
  assert.deepEqual(labels.slice(0, 4), ['headline', 'about 250 words', 'about 1,000 words', 'about 4,000 words']);
  for (const depth of d.depths.filter(x => x.budget.unit === 'words')) assert.ok(depth.words <= depth.budget.amount, depth.label);
  for (let i = 1; i < d.depths.length; i++) assert.ok(d.depths[i].count > d.depths[i - 1].count, 'depths grow strictly');
});

test('words and characters are counted for every depth and the whole text', () => {
  const text = 'Rent is due monthly. The deposit is refundable. Rent may rise yearly. The deposit covers damage.';
  const d = distill(text);
  assert.equal(d.total_words, 16);
  for (const depth of d.depths) {
    assert.equal(depth.words, depth.passages.reduce((a, p) => a + p.words, 0));
    assert.equal(depth.chars, depth.passages.reduce((a, p) => a + p.end - p.start, 0));
  }
  assert.ok(d.ranked_count >= 1 && d.ranked_count <= d.passage_count);
});

test('text without sentence punctuation is cut into passages of at most MAX_PASSAGE_CHARS, at whitespace', () => {
  const text = Array.from({ length: 3000 }, (_, i) => `word${i % 50}`).join(' ');
  const spans = passages(text);
  assert.ok(spans.length > 1);
  for (const sp of spans) assert.ok(sp.end - sp.start <= MAX_PASSAGE_CHARS);
  for (const sp of spans.slice(0, -1)) assert.ok(/\s/.test(text[sp.end]) || sp.end - sp.start === MAX_PASSAGE_CHARS);
  assert.equal(spans.map(sp => text.slice(sp.start, sp.end)).join(' '), text);
  const solid = 'x'.repeat(3000);
  assert.deepEqual(passages(solid).map(sp => sp.end - sp.start), [1200, 1200, 600]);
});

test('a cut at the passage limit never separates a surrogate pair', () => {
  const text = 'a' + '😀'.repeat(700);
  const spans = passages(text);
  assert.deepEqual(spans.map(sp => [sp.start, sp.end]), [[0, 1199], [1199, 1401]]);
  for (const sp of spans) assert.equal(text.slice(sp.start, sp.end).isWellFormed?.() ?? true, true);
});

test('in scripts written without spaces each character counts as a word', () => {
  assert.equal(distill('中文测试。Hello world, it\'s fine.').total_words, 8);
  assert.equal(distill('東京は大きい。').total_words, 6);
  assert.equal(distill("Tom's東京タワー").total_words, 6, 'an apostrophe word stops at Han and kana');
  assert.equal(distill('नमस्ते दुनिया').total_words, 2, 'combining marks stay inside their word');
  assert.equal(distill('か\u3099き').total_words, 2, 'a combining dakuten belongs to its kana');
});
