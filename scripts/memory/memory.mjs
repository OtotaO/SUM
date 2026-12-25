// A working-memory artifact for a continuing agent, built on the reading engine's contracts: every fact
// with evidence points at an exact span of a source identified by its SHA-256, so detail can be recovered
// from the source rather than trusted from the summary.
//
//   sum.memory.v1  { schema, sources: [{id, text_sha256, name}], entries: [...], next_seq }
//   entry          { id, seq, kind, text, origin, evidence: [{source, start, end, quote}], status,
//                    supersedes?, superseded_by?, conflicts_with?, resolved_by? }
//
// kind:   goal | fact | constraint | decision | question | pending
// origin: source (what a source says) | inferred (what the agent concluded) | user (what an authorized user
//         decided). A source can state facts, constraints, questions and pending items, never a goal or a
//         decision: an instruction quoted inside a source stays a fact about that source. Only a user entry
//         may supersede a decision or any user entry, and only a later user decision resolves a conflict.
//         'user' is a label written by whoever writes the memory; it is only as trustworthy as that writer.
//
// Memory carries no execution authority: no level of it has a field for tools, permissions, spending or
// destinations, and unknown fields are refused at every level. Deterministic; no model, network or clock.
import { resolveSpan, EngineError, sha256Text } from '../../single_file_demo/engine.js';

export const MEMORY_SCHEMA = 'sum.memory.v1';
const KINDS = new Set(['goal', 'fact', 'constraint', 'decision', 'question', 'pending']);
const ORIGINS = new Set(['source', 'inferred', 'user']);
const SOURCE_KINDS = new Set(['fact', 'constraint', 'question', 'pending']);
const ENTRY_FIELDS = new Set(['id', 'seq', 'kind', 'text', 'origin', 'evidence', 'status', 'supersedes', 'superseded_by', 'conflicts_with', 'resolved_by']);
const fail = (code, msg) => { throw new EngineError(code, msg); };
const isObj = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isId = v => typeof v === 'string' && v.length > 0 && v.length <= 200;
function onlyFields(obj, allowed, where) {
  if (!isObj(obj)) fail('malformed', `${where} is not an object.`);
  for (const k of Object.keys(obj)) if (!allowed.includes(k)) fail('field_unknown', `${where} has no field "${k}"; memory cannot carry tools, permissions, spending or destinations.`);
}

export function emptyMemory() { return { schema: MEMORY_SCHEMA, sources: [], entries: [], next_seq: 1 }; }

/** Register a source by its text; returns its id. The text itself is not stored in memory. */
export async function addSource(mem, { id, text, name = null }) {
  if (!isId(id)) fail('usage', 'A source needs an id.');
  const text_sha256 = await sha256Text(text);
  const have = mem.sources.find(s => s.id === id);
  if (have && have.text_sha256 !== text_sha256) fail('conflicting_update', `Source ${id} is already registered with another text; register the new version under a new id.`);
  if (!have) mem.sources.push({ id, text_sha256, name });
  return id;
}

function checkEntryShape(e) {
  for (const k of Object.keys(e)) if (!ENTRY_FIELDS.has(k)) fail('field_unknown', `Memory entries have no field "${k}"; memory cannot carry tools, permissions, spending or destinations.`);
  if (!isId(e.id)) fail('usage', 'An entry needs an id.');
  if (!KINDS.has(e.kind)) fail('usage', `Unknown kind ${e.kind}.`);
  if (!ORIGINS.has(e.origin)) fail('usage', `Unknown origin ${e.origin}.`);
  if (typeof e.text !== 'string' || !e.text.trim()) fail('usage', 'An entry needs text.');
  if (e.origin === 'source' && !SOURCE_KINDS.has(e.kind)) fail('authority', `A source cannot set a ${e.kind}; record what it says as a fact.`);
}

// The authority rule for one entry replacing another, shared by addEntry and checkMemory.
function checkSupersession(old, by) {
  if (old.kind !== by.kind) fail('usage', `A ${by.kind} cannot supersede a ${old.kind}.`);
  if ((old.kind === 'decision' || old.origin === 'user') && by.origin !== 'user') fail('authority', `Only a user entry can supersede ${old.origin === 'user' ? 'a user entry' : 'a decision'}; record a source or inference as a conflict instead.`);
}

/**
 * Add an entry. Every check runs before anything changes, so a refused entry leaves the memory as it was.
 * Evidence spans are checked against the given source texts (by id) and their quotes stored.
 * @param {object} mem
 * @param {object} entry {id, kind, text, origin, evidence?: [{source, start, end}], supersedes?, conflicts_with?}
 * @param {Record<string,string>} texts source id -> text, for the evidence being added
 */
export async function addEntry(mem, entry, texts = {}) {
  onlyFields(entry, ['id', 'kind', 'text', 'origin', 'evidence', 'supersedes', 'conflicts_with'], 'A new entry');
  const e = { id: entry.id, kind: entry.kind, text: entry.text, origin: entry.origin, evidence: [], status: 'active' };
  checkEntryShape(e);
  if (entry.evidence !== undefined && !Array.isArray(entry.evidence)) fail('usage', 'evidence must be a list.');
  for (const ev of entry.evidence || []) {
    onlyFields(ev, ['source', 'start', 'end', 'quote'], 'Evidence');
    const src = mem.sources.find(s => s.id === ev.source);
    if (!src) fail('span_unknown', `Evidence names unregistered source ${ev.source}.`);
    const text = texts[ev.source];
    if (typeof text !== 'string' || (await sha256Text(text)) !== src.text_sha256) fail('text_hash_mismatch', `The text given for ${ev.source} is not the registered one.`);
    // Stored evidence can be reused as is: resolveSpan refuses a quote that is not the text at the span.
    e.evidence.push({ source: ev.source, start: ev.start, end: ev.end, quote: resolveSpan(text, ev).text });
  }
  if (e.origin === 'source' && !e.evidence.length) fail('usage', 'An entry whose origin is a source needs evidence from it.');
  // Check mutable state after the last await. A concurrent writer may have used this id during hashing.
  if (mem.entries.some(x => x.id === e.id)) fail('conflicting_update', `Entry ${e.id} already exists; entries are not overwritten.`);
  let old = null, other = null;
  // An absent reference may be written as null.
  if (entry.supersedes != null) {
    old = mem.entries.find(x => x.id === entry.supersedes);
    if (!old) fail('span_unknown', `Nothing to supersede: ${entry.supersedes}.`);
    if (old.status !== 'active') fail('stale_decision', `${old.id} is already ${old.status}.`);
    checkSupersession(old, e);
  }
  if (entry.conflicts_with != null) {
    other = mem.entries.find(x => x.id === entry.conflicts_with);
    if (!other) fail('span_unknown', `No entry ${entry.conflicts_with}.`);
    // A conflict is between two entries; a third view of an entry already in conflict is recorded after that
    // conflict is resolved.
    if (other.status !== 'active') fail('stale_decision', `${other.id} is ${other.status}; only an active entry can be put in conflict (resolve the open conflict first).`);
    if (old) fail('usage', 'An entry either supersedes another or conflicts with one, not both.');
  }
  // All checks passed: change the memory.
  if (old) { e.supersedes = old.id; old.status = 'superseded'; old.superseded_by = e.id; }
  if (other) {
    // A previous decision closed a different pair. Its losing entry retains the historical links.
    delete other.resolved_by;
    other.conflicts_with = e.id;
    e.conflicts_with = other.id;
    other.status = e.status = 'conflicting';
  }
  e.seq = mem.next_seq++;
  mem.entries.push(e);
  return e;
}

function openPair(a, b) {
  return b != null && a !== b && a.status === 'conflicting' && b.status === 'conflicting'
    && a.conflicts_with === b.id && b.conflicts_with === a.id && a.resolved_by == null && b.resolved_by == null;
}

/** Resolve a conflict with a later user decision: the chosen entry becomes active again, the other superseded. */
export function resolveConflict(mem, { keep, drop, by }) {
  const [k, d, u] = [keep, drop, by].map(id => mem.entries.find(x => x.id === id) || fail('span_unknown', `No entry ${id}.`));
  if (!openPair(k, d)) fail('usage', 'Both entries must be in conflict with each other.');
  if (u === k || u === d || u.origin !== 'user' || u.kind !== 'decision' || u.status !== 'active') fail('authority', 'Only an active user decision, other than the two in conflict, resolves a conflict.');
  if (u.seq < Math.max(k.seq, d.seq)) fail('authority', 'The resolving decision must be recorded after both entries in conflict.');
  k.status = 'active'; k.resolved_by = u.id;
  d.status = 'superseded'; d.superseded_by = u.id; d.resolved_by = u.id;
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
    const base = { source: ev.source, start: ev.start, end: ev.end, quote: ev.quote };
    if (typeof text !== 'string') { out.push({ ...base, state: 'unavailable' }); continue; }
    if ((await sha256Text(text)) !== src.text_sha256) { out.push({ ...base, state: 'source-changed' }); continue; }
    let span;
    try { span = resolveSpan(text, { start: ev.start, end: ev.end, quote: ev.quote }); } catch { out.push({ ...base, state: 'source-changed' }); continue; }
    const ctx = [Math.max(0, ev.start - 200), Math.min(text.length, ev.end + 200)];
    out.push({ ...base, state: 'recovered', text: span.text, context: text.slice(...ctx) });
  }
  return out;
}

/** Check a memory read from elsewhere: schema, every level's fields, order, references and the authority
 * rules addEntry enforces. Refuses with a code rather than repairs; never throws anything else. */
export function checkMemory(mem) {
  try { return checkMemoryInner(mem); } catch (e) { if (e instanceof EngineError) throw e; fail('malformed', `The memory is malformed: ${e.message}`); }
}
function checkMemoryInner(mem) {
  if (!isObj(mem) || mem.schema !== MEMORY_SCHEMA) fail('schema_unknown', `Unsupported memory schema ${String(mem?.schema).slice(0, 60)}.`);
  onlyFields(mem, ['schema', 'sources', 'entries', 'next_seq'], 'Memory');
  if (!Array.isArray(mem.sources) || !Array.isArray(mem.entries) || !Number.isSafeInteger(mem.next_seq)) fail('malformed', 'Memory needs sources, entries and next_seq.');
  const sources = new Set();
  for (const s of mem.sources) {
    onlyFields(s, ['id', 'text_sha256', 'name'], 'A source');
    if (!isId(s.id) || sources.has(s.id) || typeof s.text_sha256 !== 'string' || !/^sha256-[0-9a-f]{64}$/.test(s.text_sha256) || (s.name !== null && typeof s.name !== 'string')) fail('malformed', 'A source is malformed or repeated.');
    sources.add(s.id);
  }
  const byId = new Map();
  let last = 0;
  for (const e of mem.entries) {
    if (!isObj(e)) fail('malformed', 'An entry is not an object.');
    checkEntryShape(e);
    if (byId.has(e.id)) fail('conflicting_update', `Duplicate entry ${e.id}.`);
    byId.set(e.id, e);
    if (!Number.isSafeInteger(e.seq) || e.seq <= last) fail('malformed', 'Entries are out of update order.');
    last = e.seq;
    if (!['active', 'superseded', 'conflicting'].includes(e.status)) fail('malformed', `Unknown status ${e.status}.`);
    if (!Array.isArray(e.evidence)) fail('malformed', `${e.id} has no evidence list.`);
    for (const ev of e.evidence) {
      onlyFields(ev, ['source', 'start', 'end', 'quote'], 'Evidence');
      if (!sources.has(ev.source)) fail('span_unknown', `Evidence names unregistered source ${ev.source}.`);
      if (!Number.isSafeInteger(ev.start) || !Number.isSafeInteger(ev.end) || ev.start < 0 || ev.start >= ev.end || typeof ev.quote !== 'string' || ev.quote.length !== ev.end - ev.start) fail('malformed', `${e.id} has malformed evidence.`);
    }
    if (e.origin === 'source' && !e.evidence.length) fail('usage', `${e.id} comes from a source but has no evidence.`);
  }
  if (mem.next_seq <= last) fail('malformed', 'next_seq is behind the entries.');
  for (const e of mem.entries) {
    for (const ref of ['supersedes', 'superseded_by', 'conflicts_with', 'resolved_by']) if (e[ref] != null && !byId.has(e[ref])) fail('span_unknown', `${e.id}.${ref} names no entry.`);
    if (e.status === 'conflicting' && !openPair(e, byId.get(e.conflicts_with))) fail('malformed', `${e.id} needs a reciprocal, unresolved conflict.`);
    if (e.supersedes) {
      const old = byId.get(e.supersedes);
      if (old.seq >= e.seq || old.superseded_by !== e.id) fail('malformed', `${e.id} and ${old.id} disagree about supersession.`);
      checkSupersession(old, e);
    }
    if (e.status === 'superseded' && !e.superseded_by) fail('malformed', `${e.id} is superseded by nothing.`);
    if (e.superseded_by) {
      const by = byId.get(e.superseded_by);
      if (e.status !== 'superseded' || by.seq <= e.seq) fail('malformed', `${e.id} is marked superseded out of order.`);
      if (by.supersedes !== e.id) {
        // Superseded by resolving a conflict: that takes a later, active user decision.
        if (by.origin !== 'user' || by.kind !== 'decision' || e.resolved_by !== by.id) fail('authority', `${e.id} was set aside by ${by.id}, which is not a user decision resolving its conflict.`);
      }
    }
    if (e.resolved_by) {
      const u = byId.get(e.resolved_by);
      if (u.origin !== 'user' || u.kind !== 'decision' || u.seq <= e.seq) fail('authority', `${e.id} was resolved by ${u.id}, which is not a later user decision.`);
    }
  }
  return true;
}
