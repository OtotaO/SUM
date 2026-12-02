// A working-memory artifact for a continuing agent, built on the reading engine's contracts: every fact
// with evidence points at an exact span of a source identified by its SHA-256, so detail can be recovered
// from the source rather than trusted from the summary.
//
//   sum.memory.v1  { schema, sources: [{id, text_sha256, name}], entries: [...], next_seq }
//   entry          { id, seq, kind, text, origin, evidence: [{source, start, end, quote}], status,
//                    supersedes?, superseded_by?, conflicts_with? }
//
// kind:   goal | fact | constraint | decision | question | pending
// origin: source (what a source says) | inferred (what the agent concluded) | user (what an authorized user
//         decided). Only 'user' decisions may supersede a decision.
//
// Memory carries no execution authority: there is no field for tools, permissions, spending or destinations,
// and unknown fields are refused. Instructions quoted inside a source stay facts about that source.
// Deterministic; no model, network or clock.
import { resolveSpan, EngineError, sha256Text } from '../../single_file_demo/engine.js';

export const MEMORY_SCHEMA = 'sum.memory.v1';
const KINDS = new Set(['goal', 'fact', 'constraint', 'decision', 'question', 'pending']);
const ORIGINS = new Set(['source', 'inferred', 'user']);
const ENTRY_FIELDS = new Set(['id', 'seq', 'kind', 'text', 'origin', 'evidence', 'status', 'supersedes', 'superseded_by', 'conflicts_with', 'resolved_by']);
const fail = (code, msg) => { throw new EngineError(code, msg); };

export function emptyMemory() { return { schema: MEMORY_SCHEMA, sources: [], entries: [], next_seq: 1 }; }

/** Register a source by its text; returns its id. The text itself is not stored in memory. */
export async function addSource(mem, { id, text, name = null }) {
  if (typeof id !== 'string' || !id) fail('usage', 'A source needs an id.');
  const text_sha256 = await sha256Text(text);
  const have = mem.sources.find(s => s.id === id);
  if (have && have.text_sha256 !== text_sha256) fail('conflicting_update', `Source ${id} is already registered with another text; register the new version under a new id.`);
  if (!have) mem.sources.push({ id, text_sha256, name });
  return id;
}

function checkEntryShape(e) {
  for (const k of Object.keys(e)) if (!ENTRY_FIELDS.has(k)) fail('field_unknown', `Memory entries have no field "${k}"; memory cannot carry tools, permissions, spending or destinations.`);
  if (!KINDS.has(e.kind)) fail('usage', `Unknown kind ${e.kind}.`);
  if (!ORIGINS.has(e.origin)) fail('usage', `Unknown origin ${e.origin}.`);
  if (typeof e.text !== 'string' || !e.text.trim()) fail('usage', 'An entry needs text.');
}

/**
 * Add an entry. Evidence spans are checked against the given source texts (by id) and their quotes stored.
 * @param {object} mem
 * @param {object} entry {id, kind, text, origin, evidence?: [{source, start, end}], supersedes?, conflicts_with?}
 * @param {Record<string,string>} texts source id -> text, for the evidence being added
 */
export async function addEntry(mem, entry, texts = {}) {
  const e = { ...entry, evidence: [], status: 'active' };
  checkEntryShape({ ...entry, evidence: [], status: 'active' });
  if (mem.entries.some(x => x.id === e.id)) fail('conflicting_update', `Entry ${e.id} already exists; entries are not overwritten.`);
  for (const ev of entry.evidence || []) {
    const src = mem.sources.find(s => s.id === ev.source);
    if (!src) fail('span_unknown', `Evidence names unregistered source ${ev.source}.`);
    const text = texts[ev.source];
    if (typeof text !== 'string' || (await sha256Text(text)) !== src.text_sha256) fail('text_hash_mismatch', `The text given for ${ev.source} is not the registered one.`);
    e.evidence.push({ source: ev.source, start: ev.start, end: ev.end, quote: resolveSpan(text, ev).text });
  }
  if (e.origin === 'source' && !e.evidence.length) fail('usage', 'An entry whose origin is a source needs evidence from it.');
  if (e.supersedes) {
    const old = mem.entries.find(x => x.id === e.supersedes);
    if (!old) fail('span_unknown', `Nothing to supersede: ${e.supersedes}.`);
    if (old.status !== 'active') fail('stale_decision', `${old.id} is already ${old.status}.`);
    if (old.kind === 'decision' && e.origin !== 'user') fail('authority', 'Only a user decision can supersede a decision; record a source or inference as a conflict instead.');
    if (old.kind !== e.kind) fail('usage', `A ${e.kind} cannot supersede a ${old.kind}.`);
    old.status = 'superseded'; old.superseded_by = e.id;
  }
  if (e.conflicts_with) {
    const other = mem.entries.find(x => x.id === e.conflicts_with);
    if (!other) fail('span_unknown', `No entry ${e.conflicts_with}.`);
    other.status = e.status = 'conflicting';
    other.conflicts_with ??= e.id;
  }
  e.seq = mem.next_seq++;
  mem.entries.push(e);
  return e;
}

/** Resolve a conflict with a user decision: the chosen entry becomes active again, the other superseded. */
export function resolveConflict(mem, { keep, drop, by }) {
  const [k, d, u] = [keep, drop, by].map(id => mem.entries.find(x => x.id === id) || fail('span_unknown', `No entry ${id}.`));
  if (k.status !== 'conflicting' || d.status !== 'conflicting') fail('usage', 'Both entries must be in conflict.');
  if (u.origin !== 'user' || u.kind !== 'decision') fail('authority', 'Only a user decision resolves a conflict.');
  k.status = 'active'; k.resolved_by = u.id;
  d.status = 'superseded'; d.superseded_by = u.id;
}

/** What a continuing agent should hold: active entries by kind, open conflicts, and what was superseded. */
export function activeView(mem) {
  const by = kind => mem.entries.filter(e => e.kind === kind && e.status === 'active').map(e => ({ id: e.id, text: e.text, origin: e.origin, evidence: e.evidence.length }));
  return {
    goal: by('goal'), constraints: by('constraint'), decisions: by('decision'), facts: by('fact'),
    open_questions: by('question'), pending: by('pending'),
    conflicts: mem.entries.filter(e => e.status === 'conflicting').map(e => ({ id: e.id, text: e.text, with: e.conflicts_with })),
    superseded: mem.entries.filter(e => e.status === 'superseded').map(e => ({ id: e.id, text: e.text, by: e.superseded_by })),
  };
}

/**
 * Recover an entry's evidence from sources the recipient can resolve. `resolver(id)` returns the text or
 * null; it is the recipient's own, with its own limits. Each item reports recovered, source-changed or
 * unavailable; nothing is fetched from a path or URL inside the memory.
 */
export async function recover(mem, entryId, resolver) {
  const e = mem.entries.find(x => x.id === entryId) || fail('span_unknown', `No entry ${entryId}.`);
  const out = [];
  for (const ev of e.evidence) {
    const src = mem.sources.find(s => s.id === ev.source);
    const text = await resolver(ev.source);
    if (typeof text !== 'string') { out.push({ ...ev, state: 'unavailable' }); continue; }
    if ((await sha256Text(text)) !== src.text_sha256) { out.push({ ...ev, state: 'source-changed' }); continue; }
    let span;
    try { span = resolveSpan(text, { start: ev.start, end: ev.end, quote: ev.quote }); } catch { out.push({ ...ev, state: 'source-changed' }); continue; }
    const ctx = [Math.max(0, ev.start - 200), Math.min(text.length, ev.end + 200)];
    out.push({ ...ev, state: 'recovered', text: span.text, context: text.slice(...ctx) });
  }
  return out;
}

/** Check a memory read from elsewhere: schema, shapes, order, references. Refuses rather than repairs. */
export function checkMemory(mem) {
  if (!mem || mem.schema !== MEMORY_SCHEMA) fail('schema_unknown', `Unsupported memory schema ${String(mem?.schema).slice(0, 60)}.`);
  for (const k of Object.keys(mem)) if (!['schema', 'sources', 'entries', 'next_seq'].includes(k)) fail('field_unknown', `Memory has no field "${k}".`);
  const ids = new Set(), sources = new Set(mem.sources.map(s => s.id));
  let last = 0;
  for (const e of mem.entries) {
    checkEntryShape(e);
    if (ids.has(e.id)) fail('conflicting_update', `Duplicate entry ${e.id}.`);
    ids.add(e.id);
    if (!(e.seq > last)) fail('malformed', 'Entries are out of update order.');
    last = e.seq;
    if (!['active', 'superseded', 'conflicting'].includes(e.status)) fail('malformed', `Unknown status ${e.status}.`);
    for (const ev of e.evidence) if (!sources.has(ev.source)) fail('span_unknown', `Evidence names unregistered source ${ev.source}.`);
    for (const ref of ['supersedes', 'superseded_by', 'conflicts_with', 'resolved_by']) if (e[ref] && !mem.entries.some(x => x.id === e[ref])) fail('span_unknown', `${e.id}.${ref} names no entry.`);
  }
  if (!(mem.next_seq > last)) fail('malformed', 'next_seq is behind the entries.');
  return true;
}
