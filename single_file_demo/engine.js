// The reading engine: one small surface shared by the page (workbench.js) and Node callers
// (scripts/sum_read.mjs). Source in, views out, every passage a span of the retained text, and a
// portable reading packet that reopens to the same views. Deterministic and model-free; nothing here
// makes a network request.
//
//   ingest(input)                     Source: the text read, its SHA-256, the steps that produced it
//   distillRecord(text)               the method's record: passages, ranking, depths, tags
//   readingView(text, record, depth, choices)   one depth with the reader's changes applied
//   fitWithin(text, record, {words, pins, hard}) pinned passages first, then the ranking, in a budget
//   resolveSpan(text, span)           the quoted text at a span, with its offsets in three units
//   makeReadingPacket / verifyReadingPacket     export and import
//   leftBehind(text, record, depth, choices)    left-out passages that hold a number, date, negation,
//                                     modal, condition, exception or name
//   compare(source, candidate, {protect})       Sentinel: what in a candidate is not literally in the
//                                     source, and which source details do not survive, as findings
//
// Offsets count UTF-16 code units of the text after ingest (the unit of JavaScript strings and of
// textarea selections). resolveSpan also reports Unicode code points and UTF-8 bytes.
import { distillRecord, expandRecord, DISTILLER_ID } from './distiller.js';
import { compareTexts, MAX_REVIEW_CHARS } from './review_packet.js';
import { detailFlags, extractDetails, DETAIL_FLAGS_ID } from './detail_flags.js';

export { distillRecord, expandRecord, DISTILLER_ID, DETAIL_FLAGS_ID };

export const READING_SCHEMA = 'sum.reading_packet.v1';
// Identified transformations a Source's text went through, in order.
export const UTF8_DECODE_ID = 'sum.utf8_decode.v1';
export const HTML_TEXT_ID = 'sum.html_text.v1';
export const NEWLINES_ID = 'sum.newlines_lf.v1';
// Measured on an M3 Pro (Chrome 158 headless, Node 22.22): at 4.9 million characters each page step
// (distil and draw, export, verify, reopen) takes at most 1.9 s; at 24.6 million, distil and draw 4.6 s,
// export 0.7 s, verify 10.9 s and reopen 4.0 s, with the page busy meanwhile, and Node verifies the
// 44 MB packet in 3.3 s using 622 MB. Larger inputs are refused rather than attempted.
export const MAX_READING_CHARS = 25_000_000;

export const READING_SCOPE = 'A reading packet carries a text, the passages a deterministic method picked from it at each depth, and the reader\'s own keep and leave-out choices. It is unsigned: its hash shows only that the text was not changed after the hash was taken, not who made the packet. Every passage is a span of the included text. Which passages a depth keeps is a word-coverage heuristic; it does not measure importance, meaning or accuracy, and a passage left out may matter more than one kept.';

export class EngineError extends Error {
  constructor(code, message) { super(message); this.name = 'EngineError'; this.code = code; }
}

const hex = buf => Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
export async function sha256Bytes(bytes) { return 'sha256-' + hex(await crypto.subtle.digest('SHA-256', bytes)); }
// Text is hashed as UTF-8. ingest refuses a lone surrogate, which UTF-8 cannot encode (TextEncoder
// would silently turn it into U+FFFD and two different texts would share a hash).
export async function sha256Text(text) { return sha256Bytes(new TextEncoder().encode(text)); }

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
export const isWellFormed = text => (typeof text.isWellFormed === 'function' ? text.isWellFormed() : !LONE_SURROGATE.test(text));

// A browser text box turns each CR LF, and each lone CR, into LF; ingest does the same, as a recorded
// step, so the page and a Node caller hash and count offsets over the same text.
export const normalizeNewlines = text => text.replace(/\r\n?/g, '\n');

const isHtmlName = (name, type) => /\.html?$/i.test(name || '') || type === 'text/html';

/**
 * Turn received input into a Source.
 * @param {object} input
 * @param {string} [input.text] text already decoded (pasted or typed); its original bytes are unknown
 * @param {Uint8Array} [input.bytes] a file's bytes, decoded here as UTF-8
 * @param {string} [input.name] the file name, as received
 * @param {string} [input.mediaType] the file's media type, as received
 * @param {(html: string) => string} [input.htmlToText] needed for an HTML file (the page passes its DOM walk)
 */
export async function ingest({ text, bytes, name = null, mediaType = null, htmlToText = null } = {}) {
  const steps = [];
  let received, decoded;
  if (bytes instanceof Uint8Array) {
    received = { kind: 'file', name, media_type: mediaType || null, byte_length: bytes.length, bytes_sha256: await sha256Bytes(bytes) };
    let replaced = false;
    try { decoded = new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
    catch { decoded = new TextDecoder('utf-8').decode(bytes); replaced = true; }
    steps.push({ id: UTF8_DECODE_ID, bom_removed: bytes[0] === 0xEF && bytes[1] === 0xBB && bytes[2] === 0xBF, invalid_bytes_replaced: replaced });
    if (decoded.includes('\u0000')) throw new EngineError('unsupported_input', `${name || 'The file'} looks like a binary file, not text.`);
    if (isHtmlName(name, mediaType)) {
      if (typeof htmlToText !== 'function') throw new EngineError('unsupported_input', 'An HTML file needs an HTML-to-text step; open it in the page, or convert it to text first.');
      decoded = htmlToText(decoded);
      steps.push({ id: HTML_TEXT_ID });
    }
  } else if (typeof text === 'string') {
    received = { kind: 'text' };
    decoded = text;
  } else throw new EngineError('unsupported_input', 'Give a text or a file\'s bytes.');
  if (!isWellFormed(decoded)) throw new EngineError('malformed_text', 'The text holds an unpaired UTF-16 surrogate, which cannot be hashed or exported faithfully.');
  const lf = normalizeNewlines(decoded);
  steps.push({ id: NEWLINES_ID, changed: lf !== decoded });
  if (!lf.trim()) throw new EngineError('empty_input', 'The text is empty.');
  if (lf.length > MAX_READING_CHARS) throw new EngineError('too_large', `The text has ${lf.length.toLocaleString('en')} characters; the reader handles at most ${MAX_READING_CHARS.toLocaleString('en')}.`);
  return { text: lf, text_sha256: await sha256Text(lf), representation: steps, received };
}

// UTF-16 offsets to code points and UTF-8 bytes, for a reader in another runtime.
function otherUnits(text, start, end) {
  const before = text.slice(0, start), inside = text.slice(start, end);
  const cp = s => { let n = 0; for (const _ of s) n++; return n; };
  const enc = new TextEncoder();
  const cps = cp(before), bytes = enc.encode(before).length;
  return { codepoints: [cps, cps + cp(inside)], utf8_bytes: [bytes, bytes + enc.encode(inside).length] };
}

const isInt = v => Number.isSafeInteger(v) && v >= 0;
const splitsPair = (text, i) => i > 0 && i < text.length && /[\uD800-\uDBFF]/.test(text[i - 1]) && /[\uDC00-\uDFFF]/.test(text[i]);

// A span is a non-empty half-open range inside the text that does not cut a surrogate pair. Constant
// time, so a packet's every passage can be checked.
function checkSpan(text, start, end) {
  if (!isInt(start) || !isInt(end) || start >= end || end > text.length) throw new EngineError('span_invalid', `Span [${start}, ${end}) is not a non-empty range inside the text.`);
  if (splitsPair(text, start) || splitsPair(text, end)) throw new EngineError('span_invalid', `Span [${start}, ${end}) cuts a character in half.`);
}

/** The text at a half-open UTF-16 span, with its offsets in code points and UTF-8 bytes (linear in the
 * span's start); with `quote`, also that it matches. */
export function resolveSpan(text, { start, end, quote } = {}) {
  checkSpan(text, start, end);
  const value = text.slice(start, end);
  if (quote !== undefined && quote !== value) throw new EngineError('span_mismatch', `The text at [${start}, ${end}) is not the quoted text.`);
  return { text: value, utf16: [start, end], ...otherUnits(text, start, end) };
}

// Reader choices are keyed by depth and passage: 'add' keeps a passage the method leaves out at that
// depth, 'drop' leaves out one it keeps.
function choiceMap(choices) {
  const map = new Map();
  for (const c of choices || []) map.set(`${c.depth_index}:${c.passage}`, c.choice);
  return map;
}

// A cue to review the original, independent of ranking, packet verification and Sentinel.
// Look only for explicit English labels, the first passage after a correction heading, or
// language about a changed deadline. Neither the order of two dates nor this cue settles a dispute.
const CORRECTION_LABEL = /^(?:\*\*|__)?(?:corrections?|errat(?:a|um)|amendment)(?:\*\*|__)?(?=[.:\s-]|$)/i;
const CHANGED_DATE = /\b(?:deadline|due date|filing date|appointment|hearing)\s+(?:(?:was|is|has been)\s+)?(?:moved|extended|postponed|rescheduled|changed|revised)\b/i;
export function correctionSpans(text, record) {
  const spans = [];
  let afterHeading = false;
  record.passages.forEach(([start, end], index) => {
    const passage = text.slice(start, end);
    const heading = /^#{1,6}\s+/.exec(passage);
    const line = heading ? passage.slice(heading[0].length) : passage;
    const label = CORRECTION_LABEL.exec(line);
    const rest = label && line.slice(label[0].length).trim();
    const inline = label && /^[:-]/.test(rest);
    // A heading can itself contain the correction. Only a section title or a bare label
    // carries forward to the next passage. An unrelated heading ends the previous section.
    if (label && (/^[:\-]?(?:\*\*|__)?$/.test(rest) || (heading && !inline))) {
      afterHeading = true;
      return;
    }
    if ((!heading && afterHeading) || inline || CHANGED_DATE.test(line))
      spans.push({ index, start, end });
    afterHeading = false;
  });
  return spans;
}

/** One depth of a record, with the reader's changes, as the reader sees it. */
export function readingView(text, record, depthIndex, choices = []) {
  const depth = record.depths[depthIndex];
  if (!depth) throw new EngineError('depth_invalid', `There is no depth ${depthIndex}.`);
  const included = new Uint8Array(record.passages.length);
  for (let r = 0; r < depth.count; r++) included[record.ranking[r]] = 1;
  const chosen = choiceMap(choices);
  const kept = [], left_out = [];
  record.passages.forEach(([start, end, words], index) => {
    const choice = chosen.get(`${depthIndex}:${index}`);
    const state = included[index] ? (choice === 'drop' ? 'dropped' : 'kept') : (choice === 'add' ? 'mine' : 'out');
    included[index] = state === 'kept' || state === 'mine';
    const p = { index, start, end, words, text: text.slice(start, end), state };
    (included[index] ? kept : left_out).push(p);
  });
  const sum = (list, f) => list.reduce((a, p) => a + f(p), 0);
  return { label: depth.label, budget: depth.budget, method_count: depth.count, kept, left_out,
    omitted_corrections: correctionSpans(text, record).filter(p => !included[p.index]),
    kept_words: sum(kept, p => p.words), total_words: sum(record.passages.map(([s, e, w]) => ({ w })), p => p.w),
    kept_chars: sum(kept, p => p.end - p.start), total_chars: sum(record.passages.map(([s, e]) => ({ n: e - s })), p => p.n) };
}

/**
 * Pinned passages first, then the method's ranking, within a word budget. Views stay nested: past the
 * pins the ranking is taken as a prefix and stops at the first passage that does not fit.
 * A soft budget always keeps at least the pins (and one passage when nothing is pinned) and reports
 * any overrun; a hard budget is never exceeded, and pins that cannot fit make the result
 * 'infeasible', with the words they need, rather than dropping any of them.
 * @param {object} opts
 * @param {number} opts.words the budget, in words as the method counts them
 * @param {Array<{start:number,end:number}>} [opts.pins] passages to keep, by their exact spans
 * @param {boolean} [opts.hard] true for a hard limit
 */
export function fitWithin(text, record, { words, pins = [], hard = false } = {}) {
  if (!isInt(words) || words < 1) throw new EngineError('budget_invalid', 'The budget must be a positive whole number of words.');
  const byStart = new Map(record.passages.map(([s, e], i) => [`${s}:${e}`, i]));
  const pinned = [];
  for (const pin of pins) {
    const i = byStart.get(`${pin.start}:${pin.end}`);
    if (i === undefined) throw new EngineError('span_unknown', `No passage spans [${pin.start}, ${pin.end}); a pin must be a whole passage.`);
    if (!pinned.includes(i)) pinned.push(i);
  }
  const wordsOf = i => record.passages[i][2];
  const pinnedWords = pinned.reduce((a, i) => a + wordsOf(i), 0);
  const base = { method: record.method, budget: { unit: 'words', amount: words, hard }, pinned_words: pinnedWords };
  if (hard && pinnedWords > words) {
    return { ...base, status: 'infeasible', needed_words: pinnedWords, reason: `The pinned passages need ${pinnedWords} words; the hard limit is ${words}. Raise the limit, pin less, or keep references to the pinned passages instead of their text.` };
  }
  const take = new Set(pinned);
  let used = pinnedWords;
  for (const i of record.ranking) {
    if (take.has(i)) continue;
    if (used + wordsOf(i) > words && (hard || take.size > 0)) break;
    take.add(i); used += wordsOf(i);
  }
  const kept = [...take].sort((a, b) => a - b).map(i => { const [start, end, w] = record.passages[i]; return { index: i, start, end, words: w, text: text.slice(start, end), pinned: pinned.includes(i) }; });
  return { ...base, status: 'fits', used_words: used, over_budget_words: Math.max(0, used - words), kept,
    omitted_corrections: correctionSpans(text, record).filter(p => !take.has(p.index)) };
}

// ---- reading packets -------------------------------------------------------------------------

const GUIDE = 'Open this file in the SUM workbench (the packet verifier accepts it), or in Node: import { verifyReadingPacket } from single_file_demo/engine.js, or run node scripts/sum_read.mjs verify <file>. Verification recomputes the text hash, checks that every passage is a span of the included text, and, where the verifier has the same method, runs the method again and compares. The packet is unsigned and nothing in it establishes who made it.';

/**
 * Build a reading packet from what the reader has on screen. Nothing is recomputed here: the record
 * and choices are written as given, so the packet holds exactly the views that were displayed.
 */
export function makeReadingPacket({ source, record, depthIndex = 0, choices = [], createdAt = new Date().toISOString() }) {
  if (!source || typeof source.text !== 'string') throw new EngineError('malformed', 'A packet needs a source.');
  return {
    schema: READING_SCHEMA, verification_guide: GUIDE, created_at: createdAt,
    source: { text: source.text, text_sha256: source.text_sha256, representation: structuredClone(source.representation), received: structuredClone(source.received) },
    distillation: structuredClone(record),
    reader: { depth_index: depthIndex, choices: choices.map(c => ({ depth_index: c.depth_index, passage: c.passage, start: c.start, end: c.end, choice: c.choice })) },
    disclosure: READING_SCOPE,
  };
}

const fail = (code, message) => { throw new EngineError(code, message); };

/** Read a packet file's bytes: UTF-8 JSON without a byte order mark, as every verifier requires. */
export function parsePacketBytes(bytes, name = 'The packet') {
  if (bytes[0] === 0xEF && bytes[1] === 0xBB && bytes[2] === 0xBF) fail('malformed', `${name} starts with a byte order mark; a packet is UTF-8 JSON without one.`);
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); } catch { fail('malformed', `${name} is not UTF-8.`); }
  try { return JSON.parse(text); } catch (e) { fail('malformed', `${name} is not JSON: ${e.message}`); }
}
// The size every verifier reads by default; export says so when a packet is larger.
export const MAX_PACKET_BYTES = 128 * 1024 * 1024;
const isObj = v => v !== null && typeof v === 'object' && !Array.isArray(v);
// Packets are closed: a field this version does not define is refused, so nothing unchecked can ride
// along under a verified result. Strings other than the text are bounded.
const MAX_FIELD_CHARS = 10_000;
function closed(obj, required, optional, where) {
  if (!isObj(obj)) fail('malformed', `${where} is not an object.`);
  for (const k of Object.keys(obj)) if (!required.includes(k) && !optional.includes(k)) fail('field_unknown', `${where} has no field ${JSON.stringify(k.slice(0, 40))} in this version.`);
  for (const k of required) if (!Object.hasOwn(obj, k)) fail('malformed', `${where} is missing ${k}.`);
}
const str = (v, where, { nullable = false } = {}) => { if ((nullable && v === null)) return; if (typeof v !== 'string' || v.length > MAX_FIELD_CHARS) fail('malformed', `${where} must be a string of at most ${MAX_FIELD_CHARS} characters.`); };
const STEP_FLAGS = { [UTF8_DECODE_ID]: ['bom_removed', 'invalid_bytes_replaced'], [HTML_TEXT_ID]: [], [NEWLINES_ID]: ['changed'] };
function checkProvenance(src) {
  if (!Array.isArray(src.representation)) fail('malformed', 'The representation steps are malformed.');
  for (const step of src.representation) {
    if (!isObj(step) || typeof step.id !== 'string' || !Object.hasOwn(STEP_FLAGS, step.id)) fail('malformed', 'A representation step is malformed or unknown.');
    closed(step, ['id', ...STEP_FLAGS[step.id]], [], `Representation step ${step.id}`);
    for (const f of STEP_FLAGS[step.id]) if (typeof step[f] !== 'boolean') fail('malformed', `${step.id}.${f} must be true or false.`);
  }
  const r = src.received;
  if (isObj(r) && r.kind === 'text') closed(r, ['kind'], [], 'source.received');
  else if (isObj(r) && r.kind === 'file') {
    closed(r, ['kind', 'name', 'media_type', 'byte_length', 'bytes_sha256'], [], 'source.received');
    str(r.name, 'source.received.name', { nullable: true }); str(r.media_type, 'source.received.media_type', { nullable: true });
    if (!isInt(r.byte_length) || typeof r.bytes_sha256 !== 'string' || !/^sha256-[0-9a-f]{64}$/.test(r.bytes_sha256)) fail('malformed', 'source.received is malformed.');
  } else fail('malformed', 'source.received must say whether a text or a file was received.');
}

/**
 * Check a reading packet. Two levels, reported apart: (1) structure, the text hash and every span, in
 * any runtime; (2) the selection, recomputed only when this verifier has the packet's method.
 * Throws EngineError with a code on any failure.
 * @param {object} packet
 * @param {object} [options]
 * @param {Record<string, (text: string) => object>} [options.methods] method id to record function
 */
export async function verifyReadingPacket(packet, { methods = { [DISTILLER_ID]: distillRecord } } = {}) {
  if (!isObj(packet)) fail('malformed', 'A reading packet is a JSON object.');
  if (packet.schema !== READING_SCHEMA) fail('schema_unknown', `Unsupported packet schema ${JSON.stringify(String(packet.schema)).slice(0, 80)}.`);
  closed(packet, ['schema', 'source', 'distillation', 'reader'], ['verification_guide', 'created_at', 'disclosure'], 'The packet');
  for (const k of ['verification_guide', 'created_at', 'disclosure']) if (Object.hasOwn(packet, k)) str(packet[k], k);
  const src = packet.source;
  if (!isObj(src) || typeof src.text !== 'string' || typeof src.text_sha256 !== 'string') fail('malformed', 'The packet has no source text and hash.');
  closed(src, ['text', 'text_sha256', 'representation', 'received'], [], 'source');
  if (src.text.length > MAX_READING_CHARS) fail('too_large', `The packet's text is over ${MAX_READING_CHARS.toLocaleString('en')} characters.`);
  if (!isWellFormed(src.text)) fail('malformed_text', 'The packet\'s text holds an unpaired surrogate.');
  // ingest gives every text LF line ends; a CR would also be changed by a browser text box on reopening.
  if (src.text.includes('\r')) fail('malformed_text', 'The packet\'s text holds a carriage return; ingest gives every text LF line ends.');
  if (await sha256Text(src.text) !== src.text_sha256) fail('text_hash_mismatch', 'The text does not match its hash.');
  checkProvenance(src);
  const text = src.text, rec = packet.distillation;
  if (!isObj(rec) || typeof rec.method !== 'string' || rec.offset_unit !== 'utf16-code-unit') fail('malformed', 'The distillation record is malformed or uses another offset unit.');
  closed(rec, ['method', 'offset_unit', 'scope', 'passages', 'ranking', 'ranked_count', 'depths', 'tags'], [], 'distillation');
  str(rec.method, 'distillation.method'); str(rec.scope, 'distillation.scope');
  const P = rec.passages;
  if (!Array.isArray(P) || !P.length) fail('malformed', 'The record has no passages.');
  let prevEnd = 0;
  P.forEach((p, i) => {
    if (!Array.isArray(p) || p.length !== 3 || !isInt(p[2])) fail('span_invalid', `Passage ${i} is malformed.`);
    checkSpan(text, p[0], p[1]);
    if (p[0] < prevEnd) fail('span_invalid', `Passage ${i} overlaps or precedes the one before it.`);
    prevEnd = p[1];
  });
  const n = P.length;
  if (!Array.isArray(rec.ranking) || rec.ranking.length !== n || new Set(rec.ranking).size !== n || rec.ranking.some(i => !isInt(i) || i >= n)) fail('ranking_invalid', 'The ranking is not an ordering of the passages.');
  if (!isInt(rec.ranked_count) || rec.ranked_count > n) fail('ranking_invalid', 'ranked_count is out of range.');
  if (!Array.isArray(rec.depths) || !rec.depths.length) fail('depth_invalid', 'The record has no depths.');
  rec.depths.forEach((d, i) => {
    if (!isObj(d) || typeof d.label !== 'string' || d.label.length > 200 || !isInt(d.count) || d.count < 1 || d.count > n || !isObj(d.budget)) fail('depth_invalid', `Depth ${i} is malformed.`);
    closed(d, ['count', 'label', 'budget'], [], `Depth ${i}`);
    closed(d.budget, ['unit', 'amount'], [], `Depth ${i} budget`);
    if (typeof d.budget.unit !== 'string' || d.budget.unit.length > 40 || typeof d.budget.amount !== 'number' || !Number.isFinite(d.budget.amount)) fail('depth_invalid', `Depth ${i} budget is malformed.`);
    if (i && d.count <= rec.depths[i - 1].count) fail('depth_invalid', 'Depths must grow.');
  });
  if (rec.depths[rec.depths.length - 1].count !== n) fail('depth_invalid', 'The last depth must be the full text.');
  if (!Array.isArray(rec.tags) || rec.tags.some(t => !isObj(t) || !isInt(t.passages))) fail('malformed', 'The tags are malformed.');
  for (const t of rec.tags) { closed(t, ['start', 'end', 'passages'], [], 'A tag'); checkSpan(text, t.start, t.end); }
  const reader = packet.reader;
  if (!isObj(reader) || !isInt(reader.depth_index) || reader.depth_index >= rec.depths.length || !Array.isArray(reader.choices)) fail('choice_invalid', 'The reader state is malformed.');
  closed(reader, ['depth_index', 'choices'], [], 'reader');
  const seen = new Set(), rankOf = new Int32Array(n);
  rec.ranking.forEach((p, r) => { rankOf[p] = r; });
  for (const c of reader.choices) {
    if (!isObj(c) || !isInt(c.depth_index) || c.depth_index >= rec.depths.length || !isInt(c.passage) || c.passage >= n) fail('choice_invalid', 'A reader choice names no passage.');
    closed(c, ['depth_index', 'passage', 'start', 'end', 'choice'], [], 'A reader choice');
    const [s, e] = P[c.passage];
    if (c.start !== s || c.end !== e) fail('choice_invalid', `A reader choice's span [${c.start}, ${c.end}) is not passage ${c.passage}'s.`);
    const key = `${c.depth_index}:${c.passage}`;
    if (seen.has(key)) fail('choice_invalid', 'Two reader choices name the same passage at one depth.');
    seen.add(key);
    const kept = rankOf[c.passage] < rec.depths[c.depth_index].count;
    if (!((c.choice === 'add' && !kept) || (c.choice === 'drop' && kept))) fail('choice_invalid', 'A reader choice does not change what the method keeps at its depth.');
  }
  let selection;
  const method = Object.hasOwn(methods, rec.method) ? methods[rec.method] : null;
  if (method) {
    const again = method(text);
    const same = JSON.stringify([again.passages, again.ranking, again.ranked_count, again.depths, again.tags, again.scope])
      === JSON.stringify([rec.passages, rec.ranking, rec.ranked_count, rec.depths, rec.tags, rec.scope]);
    if (!same) fail('selection_differs', `Running ${rec.method} again on the text does not give the packet's passages, ranking or depths.`);
    selection = 'reproduced';
  } else selection = 'not-recomputed';
  return { schema: READING_SCHEMA, method: rec.method, text_hash: 'consistent-not-authenticated', spans: 'resolved',
    selection, reader_choices: 'unsigned', representation: 'recorded-not-rechecked', signature: 'absent', meaning: 'not-measured' };
}

/** A verified packet's text and record, ready for the reader (no method is run). */
export function openReadingPacket(packet) {
  return { text: packet.source.text, distilled: expandRecord(packet.source.text, packet.distillation), record: packet.distillation,
    depthIndex: packet.reader.depth_index, choices: packet.reader.choices, source: packet.source };
}

// ---- what a depth leaves out ---------------------------------------------------------------------

const DETAIL_LISTS = ['dates', 'numbers', 'modals', 'negations', 'qualifiers', 'names'];

/**
 * The passages a depth leaves out that hold a detail the lexical checks recognise (a number, date,
 * negation, modal, condition, exception or name), with each detail's exact span in the text. A passage
 * with none of these may still matter: this is a pointer for the reader, not a judgment of importance.
 * Passages too long for the detail checks are listed as unchecked, never as clear.
 */
export function leftBehind(text, record, depthIndex, choices = []) {
  const view = readingView(text, record, depthIndex, choices);
  const passages = [], unchecked = [];
  for (const p of view.left_out) {
    if (p.end - p.start > MAX_REVIEW_CHARS) { unchecked.push({ index: p.index, start: p.start, end: p.end }); continue; }
    const d = extractDetails(p.text), details = [];
    for (const list of DETAIL_LISTS) for (const it of d[list]) details.push({ category: it.category, start: p.start + it.start, end: p.start + it.end, text: it.text });
    if (details.length) passages.push({ index: p.index, start: p.start, end: p.end, state: p.state, details: details.sort((a, b) => a.start - b.start) });
  }
  return { method: DETAIL_FLAGS_ID, depth_index: depthIndex, label: view.label, left_out: view.left_out.length,
    with_details: passages.length, status: unchecked.length ? 'incomplete' : 'complete', unchecked, passages };
}

// ---- Sentinel: compare a candidate with its source ---------------------------------------------

export const SENTINEL_RESULT = 'sum.sentinel_result.v1';
// v1.1 (after the registered v1 run): protected details match only at word and number boundaries, the
// result counts source sentences with no counterpart, and an incomplete result is labelled as such.
export const SENTINEL_METHOD = 'sum.sentinel.lexical_v1.1';
export const SENTINEL_SCOPE = 'Lexical checks only. Support: a candidate sentence counts as supported only when the same sentence appears in the source; a reworded sentence is reported as changed, not as wrong. Survival: numbers, dates, negations, modals, conditions, exceptions and names found in the source are looked for in the candidate, and each protected detail must appear in it as a whole word or whole number (a dot, comma, slash, dash or sign next to a digit, or a space or apostrophe before three digits, continues a number, so a part of a date, version or list counts as missing). Sentences are split at end punctuation followed by a space or a line end, so a line with a decimal number or an abbreviation can count as one sentence; sentence order is not compared. These checks do not measure entailment, meaning or accuracy: a finding is a place to look, and no finding is not evidence that the candidate is faithful. A check that did not run makes the result incomplete: it is not-checked unless another check found a difference, and never a pass.';

const normSpace = t => t.replace(/\s+/g, ' ').trim();
const WORDISH = /[\p{L}\p{N}]/u;
// A protected number counts only as a whole number. These continue a number past either edge of the protected
// text: a dot, comma, slash, dash or sign next to a digit ("50.75", "0,5%", "₹10,00,000", "1/2", "3-5",
// "-5%"), and a space, no-break space or apostrophe before exactly three digits ("1 200 000", "1'200").
// Punctuation at an edge of the protected text is checked against the digits beyond it ("$50." is not in
// "$50.75"). Errors go to false alarms: a part of a dotted date or a list ("12" in "12.03.2027", "15" in
// "10,15") is reported missing, so protect such a date or list whole.
const DIGIT = /\p{N}/u, SIGN = /[-+‐-–−]/u;
const JOIN = /[.,/٫٬\-+‐-–−]/u, GROUP = /['’   ]/u;
const EDGE = "[.,/\\u066B\\u066C'\\u2019\\-+\\u2010-\\u2013\\u2212]*";
const TAIL = new RegExp(`\\p{N}(${EDGE})$`, 'u'), HEAD = new RegExp(`^(${EDGE})\\p{N}`, 'u'), THREE = /^\p{N}{3}(?!\p{N})/u;
function numberGoesOn(hay, needle, at, end) {
  const before = hay[at - 1] || '', after = hay[end] || '';
  const tail = TAIL.exec(needle), head = HEAD.exec(needle);
  if (tail && (tail[1] ? DIGIT.test(after)
    : JOIN.test(after) && DIGIT.test(hay[end + 1] || '') || GROUP.test(after) && THREE.test(hay.slice(end + 1, end + 6)))) return true;
  if (head) return head[1] ? DIGIT.test(before) || SIGN.test(before)
    : JOIN.test(before) || GROUP.test(before) && DIGIT.test(hay[at - 2] || '') && THREE.test(hay.slice(at, at + 5));
  return !WORDISH.test(needle[0]) && SIGN.test(before); // "-$50" for "$50"
}
// The first occurrence of `needle` that is not part of a longer word or number: "$50" does not match
// inside "$500", nor "12 March 2027" inside "112 March 20270".
function findBounded(hay, needle) {
  const headWord = WORDISH.test(needle[0]), tailWord = WORDISH.test(needle[needle.length - 1]);
  for (let at = hay.indexOf(needle); at >= 0; at = hay.indexOf(needle, at + 1)) {
    const end = at + needle.length, before = at > 0 ? hay[at - 1] : '', after = hay[end] || '';
    if (!numberGoesOn(hay, needle, at, end) && (!headWord || !before || !WORDISH.test(before)) && (!tailWord || !after || !WORDISH.test(after))) return at;
  }
  return -1;
}
const spanOf = (text, s) => (s ? { start: s.start, end: s.end, text: text.slice(s.start, s.end) } : null);

/**
 * Compare a candidate (a summary or rewrite) with its source, in two directions with their own
 * denominators: support (candidate sentences found literally in the source) and survival (source
 * details found in the candidate, and every protected detail present verbatim).
 * @param {string} source
 * @param {string} candidate
 * @param {object} [opts]
 * @param {string[]} [opts.protect] details that must appear in the candidate exactly (whitespace-normalised)
 */
export async function compare(source, candidate, { protect = [] } = {}) {
  if (typeof source !== 'string' || typeof candidate !== 'string') throw new EngineError('usage', 'Source and candidate must be strings.');
  if (!isWellFormed(source) || !isWellFormed(candidate)) throw new EngineError('malformed_text', 'A text holds an unpaired surrogate.');
  if (!Array.isArray(protect) || protect.some(x => typeof x !== 'string' || !normSpace(x))) throw new EngineError('usage', 'Protected details must be non-empty strings.');
  const newlinesChanged = /\r/.test(source) || /\r/.test(candidate);
  source = normalizeNewlines(source); candidate = normalizeNewlines(candidate);
  const findings = [], checks = {}, incomplete = [];
  const support = { candidate_sentences: null, literal: null, changed: null, not_found: null, source_sentences_without_counterpart: null };
  const survival = { source_details: null, missing: null, changed: null, protected: protect.length, protected_missing: 0 };

  // Protected details: always checked, whatever the length.
  const cand = normSpace(candidate);
  for (const x of protect) {
    if (findBounded(cand, normSpace(x)) >= 0) continue;
    survival.protected_missing++;
    const at = findBounded(source, x);
    findings.push({ kind: 'protected-missing', category: 'protected', advisory: false, source: at >= 0 ? { start: at, end: at + x.length, text: x } : null, candidate: null, detail: x });
  }
  checks.protected = protect.length ? 'performed' : 'none-declared';
  if (!cand) findings.push({ kind: 'candidate-empty', category: 'empty', advisory: false, source: null, candidate: null });

  const tooLong = source.length > MAX_REVIEW_CHARS || candidate.length > MAX_REVIEW_CHARS;
  if (tooLong) {
    checks.sentences = checks.details = 'not-performed';
    incomplete.push(`A text is over ${MAX_REVIEW_CHARS.toLocaleString('en-US')} characters, the limit of the sentence and detail checks; split it into sections.`);
  } else {
    try {
      const rows = compareTexts(source, candidate).rows;
      support.candidate_sentences = rows.filter(r => r.output).length;
      support.literal = rows.filter(r => r.kind === 'verbatim').length;
      support.changed = rows.filter(r => r.kind === 'changed-candidate').length;
      support.not_found = rows.filter(r => r.kind === 'output-unmatched').length;
      support.source_sentences_without_counterpart = rows.filter(r => r.kind === 'source-unmatched').length;
      for (const r of rows) {
        if (r.kind === 'verbatim') findings.push({ kind: 'supported-literal', advisory: true, source: spanOf(source, r.source), candidate: spanOf(candidate, r.output) });
        else if (r.kind === 'changed-candidate') findings.push({ kind: 'sentence-changed', advisory: true, source: spanOf(source, r.source), candidate: spanOf(candidate, r.output) });
        else if (r.kind === 'output-unmatched') findings.push({ kind: 'candidate-sentence-not-in-source', advisory: true, source: null, candidate: spanOf(candidate, r.output) });
        else findings.push({ kind: 'source-sentence-not-in-candidate', advisory: true, source: spanOf(source, r.source), candidate: null });
      }
      checks.sentences = 'performed';
    } catch (e) { checks.sentences = 'not-performed'; incomplete.push(e.message); }
    try {
      const d = extractDetails(source);
      survival.source_details = DETAIL_LISTS.reduce((a, k) => a + d[k].length, 0);
      const flags = detailFlags(source, candidate).flags;
      survival.missing = flags.filter(f => f.kind === 'missing').length;
      survival.changed = flags.filter(f => f.kind === 'changed').length;
      for (const f of flags) findings.push({ kind: `detail-${f.kind}`, category: f.category, advisory: true, source: spanOf(source, f.source), candidate: spanOf(candidate, f.output) });
      checks.details = 'performed';
    } catch (e) { checks.details = 'not-performed'; incomplete.push(e.message); }
  }
  const status = incomplete.length ? 'incomplete' : 'complete';
  const differences = findings.filter(f => f.kind !== 'supported-literal');
  const verdict = differences.length ? 'differences-found' : status === 'complete' ? 'no-difference-found-by-these-checks' : 'not-checked';
  return {
    schema: SENTINEL_RESULT, method: SENTINEL_METHOD, detail_method: DETAIL_FLAGS_ID, scope: SENTINEL_SCOPE,
    // Offsets and hashes refer to the texts with LF line ends.
    inputs: { source_sha256: await sha256Text(source), candidate_sha256: await sha256Text(candidate), protect, newlines_normalized: newlinesChanged },
    status, verdict, checks, incomplete_reasons: incomplete, support, survival, findings,
  };
}

/** A short plain-text account of a compare() result, for a person. */
export function describeComparison(r) {
  const lines = [];
  lines.push({ 'differences-found': 'Differences found by the lexical checks.', 'no-difference-found-by-these-checks': 'No difference found by these lexical checks. That is not evidence the candidate is faithful: rewording, entailment, sentence order and meaning are not checked.', 'not-checked': 'Not checked: a required check could not run, so this is not a pass.' }[r.verdict]);
  if (r.status === 'incomplete') for (const why of r.incomplete_reasons) lines.push(`Incomplete: ${why}`);
  const s = r.support, v = r.survival, n = x => (x === null ? 'not checked' : x);
  if (s.candidate_sentences !== null) lines.push(`Support: ${s.literal} of ${s.candidate_sentences} candidate sentences appear literally in the source; ${s.changed} are reworded versions of a source sentence; ${s.not_found} have no close source sentence. Source sentences with no counterpart in the candidate: ${n(s.source_sentences_without_counterpart)}.`);
  else lines.push('Support: not checked.');
  if (v.source_details !== null) lines.push(`Survival: of ${v.source_details} details found in the source, ${n(v.missing)} were not found in the candidate and ${n(v.changed)} differ there.`);
  else lines.push('Survival: not checked.');
  if (v.protected) lines.push(`Protected: ${v.protected - v.protected_missing} of ${v.protected} protected details appear as whole words or numbers.`);
  const shown = r.findings.filter(f => !['supported-literal', 'sentence-changed', 'source-sentence-not-in-candidate'].includes(f.kind));
  const where = f => [f.source && `source [${f.source.start}, ${f.source.end}) "${f.source.text.slice(0, 80)}"`, f.candidate && `candidate [${f.candidate.start}, ${f.candidate.end}) "${f.candidate.text.slice(0, 80)}"`].filter(Boolean).join(' -> ');
  for (const f of shown.slice(0, 40)) lines.push(`- ${f.kind}${f.category ? ` (${f.category})` : ''}${f.advisory ? '' : ', required'}: ${where(f) || f.detail || ''}`);
  if (shown.length > 40) lines.push(`... and ${shown.length - 40} more findings in the JSON result.`);
  if (!shown.length && r.verdict === 'differences-found') {
    // Only sentence-level differences: name them, so the reader has something to look at.
    for (const f of r.findings.filter(f => f.kind === 'sentence-changed' || f.kind === 'source-sentence-not-in-candidate').slice(0, 10)) lines.push(`- ${f.kind}: ${where(f)}`);
    lines.push('No number, date, negation, modal, condition, exception or name differs; the differences are in wording or in sentences left out, which these checks cannot judge.');
  }
  return lines.join('\n');
}
