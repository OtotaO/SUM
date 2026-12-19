#!/usr/bin/env node
// Command line for the reading engine (single_file_demo/engine.js): the same operations the page uses,
// with no network, model or API key. Tested with Node 22.
//
//   node scripts/sum_read.mjs read   <file> [--depth N] [--json]
//   node scripts/sum_read.mjs span   <file> START:END
//   node scripts/sum_read.mjs fit    <file> --words N [--hard] [--pin START:END]... [--json]
//   node scripts/sum_read.mjs export <file> --out PACKET [--depth N] [--keep START:END]... [--drop START:END]... [--created-at ISO]
//   node scripts/sum_read.mjs verify <packet> [--max-bytes N] [--json]
//   node scripts/sum_read.mjs view   <packet> [--depth N] [--max-bytes N] [--json]
//   node scripts/sum_read.mjs left-out <file> [--depth N] [--json]
//   node scripts/sum_read.mjs compare <source> --candidate FILE [--protect TEXT]... [--json]
//
// <file> is plain text or Markdown, read as UTF-8 (HTML needs the page's HTML-to-text step). Spans are
// half-open UTF-16 offsets into the text after ingest, as `read` prints them. Exit status: 0 done (for
// compare: no difference found by its lexical checks, which is not a finding of faithfulness), 1 a
// verification failed, a hard budget is infeasible, or compare found differences, 2 bad input or usage,
// 3 compare could not run a required check (not checked, never a pass).
import { readFileSync, writeFileSync, statSync } from 'node:fs';
import { basename } from 'node:path';

// The page's modules are ES modules in a folder whose package.json (test tooling) declares no module
// type, so Node warns once on import. That warning is not about the input; every other warning prints.
process.removeAllListeners('warning');
process.on('warning', w => { if (w.code !== 'MODULE_TYPELESS_PACKAGE_JSON') console.error(`${w.name}: ${w.message}`); });
const {
  ingest, distillRecord, readingView, fitWithin, resolveSpan, makeReadingPacket, verifyReadingPacket, openReadingPacket, EngineError,
  leftBehind, compare, describeComparison, parsePacketBytes, MAX_PACKET_BYTES,
} = await import('../single_file_demo/engine.js');

const invocation = basename(process.argv[1]) === 'sum-read' ? 'sum-read' : 'node scripts/sum_read.mjs';
const USAGE = readFileSync(new URL(import.meta.url), 'utf8').split('\n').filter(l => l.startsWith('//   node '))
  .map(l => l.slice(5).replace('node scripts/sum_read.mjs', invocation)).join('\n');
const TYPES = { '.md': 'text/markdown', '.markdown': 'text/markdown', '.txt': 'text/plain', '.text': 'text/plain', '.html': 'text/html', '.htm': 'text/html' };

function parse(argv) {
  const [cmd, target, ...rest] = argv;
  const opts = { keep: [], drop: [], pin: [], protect: [] };
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--json' || a === '--hard') opts[a.slice(2)] = true;
    else if (['--depth', '--words', '--out', '--created-at', '--keep', '--drop', '--pin', '--candidate', '--protect', '--max-bytes'].includes(a)) {
      const v = rest[++i];
      if (v === undefined) throw new EngineError('usage', `${a} needs a value.`);
      const key = a.slice(2).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      if (Array.isArray(opts[key])) opts[key].push(v); else opts[key] = v;
    } else if (/^\d+:\d+$/.test(a) && cmd === 'span') opts.span = a;
    else throw new EngineError('usage', `Unknown argument ${a}.`);
  }
  return { cmd, target, opts };
}
const spanArg = s => { const m = /^(\d+):(\d+)$/.exec(s || ''); if (!m) throw new EngineError('usage', `A span is START:END, not ${s}.`); return { start: +m[1], end: +m[2] }; };
const intArg = (s, name) => { if (!/^\d+$/.test(s || '')) throw new EngineError('usage', `${name} must be a whole number.`); return +s; };

async function load(file) {
  const bytes = new Uint8Array(readFileSync(file));
  const ext = (/\.[^.]+$/.exec(file) || [''])[0].toLowerCase();
  return ingest({ bytes, name: basename(file), mediaType: TYPES[ext] || null });
}
const out = (json, value, text) => console.log(json ? JSON.stringify(value, null, 2) : text);
const passageLine = p => `[${p.start}-${p.end}]${p.state === 'mine' ? ' (kept by reader)' : ''} ${p.text}`;

// Keep advice apart from the selected text. A fit reports only references, so a hard budget
// never acquires extra source text. Do not print excerpts a packet's reader chose to drop.
function correctionNote(spans, text = null) {
  if (!spans.length) return '';
  const lines = spans.slice(0, 3).map(({ start, end }) => {
    let cut = Math.min(end, start + 240);
    if (text !== null && cut < end && /[\uD800-\uDBFF]/.test(text[cut - 1])) cut--;
    const excerpt = text === null ? '' : ' ' + text.slice(start, cut) + (cut < end ? '…' : '');
    return `  ${start}:${end}${excerpt}`;
  });
  if (spans.length > 3) lines.push('  See --json for all spans.');
  return `\n\nPossible corrections left out (${spans.length}). Review these source spans before relying on this view.\n${lines.join('\n')}`;
}

function printView(text, record, depth, choices, json, verification = null) {
  const v = readingView(text, record, depth, choices);
  const head = `Depth ${depth} of ${record.depths.length - 1}, "${v.label}": ${v.kept.length} of ${record.passages.length} passages, ${v.kept_words} of ${v.total_words} words, ${v.kept_chars} of ${v.total_chars} characters kept (counts, not a measure of meaning).`;
  const depthList = record.depths.map((d, i) => `  ${i}: ${d.label} (${d.count} passages)`).join('\n');
  out(json, { ...(verification ? { verification } : {}), depths: record.depths, view: v }, `${head}\nMethod: ${record.method}\nDepths:\n${depthList}\n\n${v.kept.map(passageLine).join('\n')}\n\nLeft out at this depth: ${v.left_out.length} passages.` + correctionNote(v.omitted_corrections, verification ? null : text));
}

async function main() {
  if (process.argv.length === 3 && ['--help', '-h'].includes(process.argv[2])) {
    console.log(`Read UTF-8 text or Markdown locally. Exported packets include the entire source, even passages you leave out.\n\n${USAGE}`);
    return;
  }
  const { cmd, target, opts } = parse(process.argv.slice(2));
  if (!cmd || !target) throw new EngineError('usage', 'Give a command and a file.');
  if (cmd === 'read') {
    const source = await load(target);
    const record = distillRecord(source.text);
    printView(source.text, record, opts.depth === undefined ? 0 : intArg(opts.depth, '--depth'), [], opts.json);
  } else if (cmd === 'span') {
    const source = await load(target);
    out(true, resolveSpan(source.text, spanArg(opts.span)));
  } else if (cmd === 'fit') {
    const source = await load(target);
    const r = fitWithin(source.text, distillRecord(source.text), { words: intArg(opts.words, '--words'), pins: opts.pin.map(spanArg), hard: Boolean(opts.hard) });
    out(opts.json, r, r.status === 'infeasible' ? `INFEASIBLE: ${r.reason}` : `Fits: ${r.used_words} words used of ${r.budget.amount}${r.over_budget_words ? ` (${r.over_budget_words} over the soft budget, for the pins)` : ''}.\n\n${r.kept.map(p => `[${p.start}-${p.end}]${p.pinned ? ' (pinned)' : ''} ${p.text}`).join('\n')}` + correctionNote(r.omitted_corrections));
    if (r.status === 'infeasible') process.exitCode = 1;
  } else if (cmd === 'export') {
    if (!opts.out) throw new EngineError('usage', 'export needs --out PACKET.');
    const source = await load(target);
    const record = distillRecord(source.text);
    const depth = opts.depth === undefined ? 0 : intArg(opts.depth, '--depth');
    const view = readingView(source.text, record, depth);
    const at = new Map([...view.kept, ...view.left_out].map(p => [`${p.start}:${p.end}`, p]));
    const choices = [];
    for (const [list, choice, wantState] of [[opts.keep, 'add', 'out'], [opts.drop, 'drop', 'kept']]) {
      for (const s of list) {
        const sp = spanArg(s), p = at.get(`${sp.start}:${sp.end}`);
        if (!p) throw new EngineError('span_unknown', `No passage spans ${s}.`);
        if (p.state !== wantState) throw new EngineError('choice_invalid', `${s} is already ${choice === 'add' ? 'kept' : 'left out'} at depth ${depth}.`);
        // Every verifier refuses two choices on one passage at one depth, so the export refuses them first.
        if (choices.some(c => c.passage === p.index)) throw new EngineError('choice_invalid', `${s} is named twice.`);
        choices.push({ depth_index: depth, passage: p.index, start: p.start, end: p.end, choice });
      }
    }
    // In depth then passage order, as the page writes them.
    choices.sort((a, b) => a.depth_index - b.depth_index || a.passage - b.passage);
    const packet = makeReadingPacket({ source, record, depthIndex: depth, choices, ...(opts.createdAt ? { createdAt: opts.createdAt } : {}) });
    const body = JSON.stringify(packet, null, 2) + '\n';
    writeFileSync(opts.out, body);
    const size = Buffer.byteLength(body);
    console.log(`Wrote ${opts.out}: ${record.passages.length} passages, ${record.depths.length} depths, ${choices.length} reader choices, text ${source.text_sha256}.${size > MAX_PACKET_BYTES ? ` It is ${size} bytes, over the ${MAX_PACKET_BYTES}-byte default every verifier reads; a recipient needs --max-bytes, and the page cannot open it.` : ''}`);
  } else if (cmd === 'verify' || cmd === 'view') {
    let result, packet;
    try {
      const maxBytes = opts.maxBytes === undefined ? MAX_PACKET_BYTES : intArg(opts.maxBytes, '--max-bytes');
      if (statSync(target).size > maxBytes) throw new EngineError('too_large', `${basename(target)} is ${statSync(target).size} bytes; this recipient reads at most ${maxBytes}.`);
      packet = parsePacketBytes(new Uint8Array(readFileSync(target)), basename(target));
      result = await verifyReadingPacket(packet);
    }
    catch (e) {
      if (!(e instanceof EngineError)) throw e;
      out(opts.json, { ok: false, code: e.code, message: e.message }, `NOT VERIFIED (${e.code}): ${e.message}`);
      process.exitCode = 1; return;
    }
    if (cmd === 'verify') {
      out(opts.json, { ok: true, ...result }, `Verified at the span level; selection ${result.selection === 'reproduced' ? `reproduced by running ${result.method} again` : `not recomputed (this verifier does not have ${result.method})`}.\n${JSON.stringify(result, null, 2)}\nThe packet is unsigned: this shows the text matches its hash and every passage is a span of it, not who made it.`);
    } else {
      const o = openReadingPacket(packet);
      if (!opts.json) console.log(result.selection === 'reproduced'
        ? `Drawn from the packet's stored record after verification, which ran ${result.method} again and got the same selection. Unsigned.`
        : `Drawn as stored in the packet; NOT recomputed: this verifier does not have ${JSON.stringify(result.method)}, so the depths, labels and word counts below are the packet's own claims. Unsigned.`);
      printView(o.text, o.record, opts.depth === undefined ? o.depthIndex : intArg(opts.depth, '--depth'), o.choices, opts.json, result);
    }
  } else if (cmd === 'left-out') {
    const source = await load(target);
    const depth = opts.depth === undefined ? 0 : intArg(opts.depth, '--depth');
    const r = leftBehind(source.text, distillRecord(source.text), depth);
    out(opts.json, r, `Depth ${depth}, "${r.label}", leaves out ${r.left_out} passages; ${r.with_details} hold a number, date, negation, modal, condition, exception or name${r.status === 'incomplete' ? ` (${r.unchecked.length} too long to check)` : ''}. A passage without one may still matter.\n\n${r.passages.map(p => `[${p.start}-${p.end}] ${p.details.map(d => `${d.category} "${d.text}"`).join(', ')}\n    ${source.text.slice(p.start, p.end).slice(0, 200)}`).join('\n')}`);
  } else if (cmd === 'compare') {
    if (!opts.candidate) throw new EngineError('usage', 'compare needs --candidate FILE.');
    const [source, candidate] = [await load(target), await load(opts.candidate)];
    // Bytes that are not UTF-8 were replaced on reading, so two different files can read the same:
    // the comparison would not see the difference, so it is not run.
    const replaced = [[target, source], [opts.candidate, candidate]].filter(([, s]) => s.representation.some(st => st.invalid_bytes_replaced)).map(([f]) => f);
    if (replaced.length) {
      const why = `${replaced.join(' and ')} ${replaced.length === 1 ? 'is' : 'are'} not valid UTF-8; the invalid bytes were replaced on reading, so a difference in them cannot be seen. Convert the file${replaced.length === 1 ? '' : 's'} to UTF-8 first.`;
      out(opts.json, { verdict: 'not-checked', status: 'incomplete', incomplete_reasons: [why] }, `Not checked: ${why}`);
      process.exitCode = 3; return;
    }
    const r = await compare(source.text, candidate.text, { protect: opts.protect });
    out(opts.json, r, describeComparison(r));
    process.exitCode = { 'differences-found': 1, 'not-checked': 3 }[r.verdict] ?? 0;
  } else throw new EngineError('usage', `Unknown command ${cmd}.`);
}

main().catch(e => {
  if (e instanceof EngineError) { console.error(`${e.code}: ${e.message}${e.code === 'usage' ? `\n\n${USAGE}` : ''}`); process.exitCode = 2; }
  else if (e?.code === 'ENOENT') { console.error(`Not found: ${e.path}`); process.exitCode = 2; }
  else { console.error(e); process.exitCode = 2; }
});
