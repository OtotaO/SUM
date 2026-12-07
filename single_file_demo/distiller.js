// Deterministic extractive depths over the user's own text. No model, no
// network, no randomness: every passage returned is source.slice(start, end).
// The identifier is distinct from every LLM render path so an extractive view
// cannot be mistaken for a generated rewrite.
export const DISTILLER_ID = 'sum.distill:extractive_coverage_v3';
export const DISTILL_SCOPE = 'Every passage shown is copied from your text at the stated position; nothing is written or paraphrased by a model. Which passages appear at each depth is a word-coverage heuristic. It does not measure importance, meaning or accuracy, and a passage left out may matter more than one kept.';

const STOP = new Set(('a about above after again against all also am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most must my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up upon very was we were what when where which while who whom why will with would you your yours yourself yourselves ' +
  'may might shall per via etc one two its').split(' '));

// A line break inside a paragraph is treated as wrapping, so hard-wrapped
// prose yields whole sentences. A blank line, or a next line that opens a
// heading, list item, quote or numbered clause, ends the passage. A heading
// line is always a passage of its own.
const HEADING = /^[ \t]*#{1,6}\s/;
const STRUCTURAL = /^[ \t]*(?:#{1,6}\s|[-*+>]\s|\d{1,3}[.)]\s|\(\w{1,5}\)\s|`{2}|\|)/;
const ABBREV = /(?:(?:^|[\s(.])[A-Z]|(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|St|No|Nos|Sec|Secs|Art|Fig|vs|etc|Inc|Ltd|Co|Corp|Jr|Sr|e\.g|i\.e|U\.S|cf|al))\.$/;
// Two or three dotted lowercase letters (a.k.a., i.i.d., p.m.) end a passage
// only when the next word does not start with a lowercase letter: "5 p.m. on
// Monday" and "i.i.d. samples" stay whole, "at 5 p.m. You must" still splits.
// A single one ("option a.") always ends it.
const LOWER_DOTTED = /(?:^|[\s(])[a-z](?:\.[a-z]){1,2}\.$/;
const NEXT_LOWER = /^\s+\p{Ll}/u;
// A passage longer than this is cut at its last whitespace before the limit (or at
// the limit, never inside a surrogate pair, when it has none), so text without sentence punctuation still yields
// passages a depth can choose between. Any length of text is accepted.
export const MAX_PASSAGE_CHARS = 1200;

function splitLong(text, s, e, out) {
  while (e - s > MAX_PASSAGE_CHARS) {
    let cut = s + MAX_PASSAGE_CHARS;
    const ws = text.slice(s, cut).search(/\s\S*$/u);
    if (ws > 0) cut = s + ws;
    // Without whitespace the cut falls at the limit; it never separates a surrogate pair.
    else if (/[\uD800-\uDBFF]/.test(text[cut - 1])) cut--;
    out.push([s, cut]);
    s = cut;
  }
  out.push([s, e]);
}

export function passages(text) {
  if (typeof text !== 'string') throw new Error('Text must be a string.');
  const units = [];
  let unitStart = -1, lineStart = 0;
  const close = end => { if (unitStart >= 0) units.push([unitStart, end]); unitStart = -1; };
  while (lineStart <= text.length) {
    const nl = text.indexOf('\n', lineStart), lineEnd = nl < 0 ? text.length : nl;
    const line = text.slice(lineStart, lineEnd);
    if (!line.trim()) close(lineStart);
    else if (HEADING.test(line)) { close(lineStart); units.push([lineStart, lineEnd]); }
    else { if (STRUCTURAL.test(line)) close(lineStart); if (unitStart < 0) unitStart = lineStart; }
    if (nl < 0) break;
    lineStart = nl + 1;
  }
  close(text.length);
  const out = [];
  for (const [us, ue] of units) {
    let from = us;
    for (const m of text.slice(us, ue).matchAll(/[.!?]+["'”’)\]]*(?=\s)/gu)) {
      const cut = us + m.index + m[0].length;
      const tail = text.slice(Math.max(from, cut - 8), cut);
      if (ABBREV.test(tail) || (LOWER_DOTTED.test(tail) && NEXT_LOWER.test(text.slice(cut, ue)))) continue;
      out.push([from, cut]); from = cut;
    }
    out.push([from, ue]);
  }
  const trimmed = out.map(([s, e]) => {
    const raw = text.slice(s, e), lead = raw.length - raw.trimStart().length;
    return [s + lead, s + lead + raw.trim().length];
  }).filter(([s, e]) => e > s);
  const split = [];
  for (const [s, e] of trimmed) splitLong(text, s, e, split);
  return split.map(([s, e]) => {
    const raw = text.slice(s, e), lead = raw.length - raw.trimStart().length;
    return { start: s + lead, end: s + lead + raw.trim().length };
  }).filter(p => p.end > p.start);
}

// Lines inside a ``` fence (the fence lines too; an unclosed fence runs to the
// end of the text, as in CommonMark) and table rows (lines opening with |)
// stay passages, but their words are not coverage words, so the ranking does
// not pick code or table cells for the words they repeat.
const FENCE_OPEN = /^[ \t]*(`{3,})[^`]*$/;
const FENCE_CLOSE = /^[ \t]*(`{3,})[ \t\r]*$/;
const TABLE_ROW = /^[ \t]*\|/;
function inertMask(text) {
  const mask = new Uint8Array(text.length);
  let fence = 0, lineStart = 0;
  while (lineStart <= text.length) {
    const nl = text.indexOf('\n', lineStart), lineEnd = nl < 0 ? text.length : nl;
    const line = text.slice(lineStart, lineEnd);
    let inert = fence > 0;
    if (fence) { const m = FENCE_CLOSE.exec(line); if (m && m[1].length >= fence) fence = 0; }
    else { const m = FENCE_OPEN.exec(line); if (m) { fence = m[1].length; inert = true; } else inert = TABLE_ROW.test(line); }
    if (inert) mask.fill(1, lineStart, lineEnd);
    if (nl < 0) break;
    lineStart = nl + 1;
  }
  return mask;
}

// A token of digits alone (a year, a count, a list number) is not a coverage
// word; a token mixing letters and digits (sha256, v2) still is.
function terms(text, start, end, inert) {
  const found = [];
  for (const m of text.slice(start, end).matchAll(/[\p{L}\p{N}]+(?:['’]\p{L}+)?/gu)) {
    if (inert[start + m.index]) continue;
    // toLowerCase is the locale-independent full case mapping, the same as toLocaleLowerCase('en')
    // (English has no tailoring) at a fraction of the cost.
    let key = m[0].toLowerCase().replace(/['’]s$/u, '');
    if (STOP.has(key) || /^\p{N}+$/u.test(key) || (key.length < 3 && !/\p{N}/u.test(key))) continue;
    found.push({ key, start: start + m.index, end: start + m.index + m[0].length });
  }
  return found;
}

// Ordering used by both the heap and the reference greedy: larger gain wins,
// then the earlier passage.
const better = (ga, ia, gb, ib) => ga > gb || (ga === gb && ia < ib);

function gainOf(keys, weight, covered) {
  let sum = 0;
  for (const k of keys) if (!covered.has(k)) sum += weight.get(k);
  return sum / Math.sqrt(1 + keys.length);
}

// Lazy greedy maximum coverage of repeated content words. Gains only fall as
// words become covered, so a stale heap entry is an upper bound and the
// selection order equals the plain greedy order (ties go to the earlier
// passage). Once no passage adds an uncovered repeated word, the remainder
// follows source order.
export function rankPassages(spanKeys, weight) {
  const n = spanKeys.length, covered = new Set(), order = [], heap = [];
  const push = e => { heap.push(e); let i = heap.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (!better(heap[i].g, heap[i].i, heap[p].g, heap[p].i)) break; [heap[i], heap[p]] = [heap[p], heap[i]]; i = p; } };
  const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < heap.length && better(heap[l].g, heap[l].i, heap[m].g, heap[m].i)) m = l; if (r < heap.length && better(heap[r].g, heap[r].i, heap[m].g, heap[m].i)) m = r; if (m === i) break; [heap[i], heap[m]] = [heap[m], heap[i]]; i = m; } } return top; };
  for (let i = 0; i < n; i++) push({ g: gainOf(spanKeys[i], weight, covered), i });
  const taken = new Uint8Array(n);
  while (heap.length) {
    const top = pop(), g = gainOf(spanKeys[top.i], weight, covered);
    if (g <= 0) continue; // a passage that adds nothing never gains again
    if (heap.length && !better(g, top.i, heap[0].g, heap[0].i)) { push({ g, i: top.i }); continue; }
    order.push(top.i); taken[top.i] = 1;
    for (const k of spanKeys[top.i]) covered.add(k);
  }
  // How many passages the coverage rule chose before the rest fell back to source order.
  Object.defineProperty(order, 'ranked', { value: order.length });
  for (let i = 0; i < n; i++) if (!taken[i]) order.push(i);
  return order;
}

// Each depth takes the longest prefix of the ranking that fits its budget (at
// least one passage), so every depth contains the one above it. Budgets are a
// share of the text's characters or a fixed number of words; the fixed ones keep
// a long document's first depths short however long the document is. Depths are
// ordered by size, and a depth that would repeat a smaller one, or keep every
// passage before the full text, is dropped.
const BUDGETS = [
  { unit: 'share', amount: 0, label: 'headline' },
  { unit: 'words', amount: 250, label: 'about 250 words' },
  { unit: 'words', amount: 1000, label: 'about 1,000 words' },
  { unit: 'words', amount: 4000, label: 'about 4,000 words' },
  { unit: 'words', amount: 16000, label: 'about 16,000 words' },
  { unit: 'share', amount: 0.1, label: 'brief' },
  { unit: 'share', amount: 0.25, label: 'summary' },
  { unit: 'share', amount: 0.5, label: 'half' },
];
function depthCounts(lengths, words) {
  const n = lengths.length, total = lengths.reduce((a, b) => a + b, 0), out = [];
  if (!n) return out;
  for (const budget of BUDGETS) {
    const size = budget.unit === 'words' ? words : lengths;
    const limit = budget.unit === 'words' ? budget.amount : budget.amount * total;
    let count = 0, used = 0;
    while (count < n && (count === 0 || used + size[count] <= limit)) used += size[count++];
    if (count < n) out.push({ count, label: budget.label, budget: { unit: budget.unit, amount: budget.amount } });
  }
  out.sort((x, y) => x.count - y.count);
  const kept = out.filter((d, i) => i === 0 || d.count !== out[i - 1].count);
  kept.push({ count: n, label: 'full text', budget: { unit: 'share', amount: 1 } });
  return kept;
}

// A word is a run of letters or digits; in scripts written without spaces (Han, Hiragana,
// Katakana) each character counts as one word, so the word budgets do not swell there.
const NO_SPACE = '\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}';
// Combining marks belong to the word or character they follow (Devanagari vowel signs, Arabic harakat,
// NFD accents, a dakuten after kana).
const WORD = new RegExp(`[${NO_SPACE}]\\p{M}*|(?:(?![${NO_SPACE}])[\\p{L}\\p{M}\\p{N}])+(?:['’](?:(?![${NO_SPACE}])[\\p{L}\\p{M}])+)?`, 'gu');
function countWords(text, start, end) {
  let n = 0;
  for (const _ of text.slice(start, end).matchAll(WORD)) n++;
  return n;
}

// The compact record a distillation is built from: the passages in source order as [start, end,
// words], the ranking, how many passages the coverage rule chose, each depth as a prefix count of
// the ranking, and the tags. distill() expands this record; a reading packet stores it, and
// reopening the packet expands the stored record without running the method again.
export function distillRecord(text) {
  const spans = passages(text);
  const inert = inertMask(text);
  const spanTerms = spans.map(s => terms(text, s.start, s.end, inert));
  const spanKeys = spanTerms.map(list => [...new Set(list.map(t => t.key))].sort());
  // A word's weight is the number of further passages that repeat it, so a
  // word used once adds nothing and the most repeated words count most.
  const df = new Map(), first = new Map();
  spanKeys.forEach(keys => keys.forEach(k => df.set(k, (df.get(k) || 0) + 1)));
  spanTerms.forEach(list => list.forEach(t => { if (!first.has(t.key)) first.set(t.key, t); }));
  const weight = new Map([...df].map(([k, c]) => [k, c - 1]));
  const order = rankPassages(spanKeys, weight);
  const words = spans.map(sp => countWords(text, sp.start, sp.end));
  const depths = depthCounts(order.map(i => spans[i].end - spans[i].start), order.map(i => words[i]));
  const tags = [...df].filter(([, c]) => c >= 2)
    .sort((a, b) => b[1] - a[1] || first.get(a[0]).start - first.get(b[0]).start)
    .slice(0, 8)
    .map(([k, c]) => { const t = first.get(k); return { start: t.start, end: t.end, passages: c }; });
  return { method: DISTILLER_ID, offset_unit: 'utf16-code-unit', scope: DISTILL_SCOPE,
    passages: spans.map((s, i) => [s.start, s.end, words[i]]), ranking: [...order], ranked_count: order.ranked, depths, tags };
}

// The reader's view of a record: per depth, the passages kept and left out (built when read, so a
// long text keeps one ranking rather than a copy of every passage per depth), with totals.
export function expandRecord(text, record) {
  const spans = record.passages.map(([start, end]) => ({ start, end }));
  const words = record.passages.map(p => p[2]);
  const order = record.ranking;
  const rank = new Int32Array(spans.length); order.forEach((idx, r) => { rank[idx] = r; });
  const passage = (s, index) => ({ index, start: s.start, end: s.end, words: words[index], text: text.slice(s.start, s.end) });
  const depths = record.depths.map(({ count, label, budget }) => {
    let chars = 0, kept_words = 0;
    for (let r = 0; r < count; r++) { const i = order[r]; chars += spans[i].end - spans[i].start; kept_words += words[i]; }
    const depth = { label, count, budget, chars, words: kept_words };
    Object.defineProperty(depth, 'passages', { enumerable: true, get: () => spans.flatMap((s, i) => (rank[i] < count ? [passage(s, i)] : [])) });
    Object.defineProperty(depth, 'left_out', { enumerable: true, get: () => spans.flatMap((s, i) => (rank[i] < count ? [] : [passage(s, i)])) });
    return depth;
  });
  const tags = record.tags.map(t => ({ text: text.slice(t.start, t.end), start: t.start, end: t.end, passages: t.passages }));
  return { method: record.method, offset_unit: record.offset_unit, scope: record.scope, passage_count: spans.length,
    total_chars: spans.reduce((a, s) => a + s.end - s.start, 0), total_words: words.reduce((a, b) => a + b, 0),
    ranked_count: record.ranked_count, tags, depths };
}

export function distill(text) {
  return expandRecord(text, distillRecord(text));
}
