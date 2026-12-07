#!/usr/bin/env node
// Run the registered Sentinel challenge cases (fixtures/sentinel/challenge_v1.json, PREREG.md) through
// the lexical checker, compare() in single_file_demo/engine.js, and score them by the registered rules.
//
//   node scripts/sentinel_eval.mjs                 print the score
//   node scripts/sentinel_eval.mjs --write         also write fixtures/sentinel/results_lexical_v1.json
//   node scripts/sentinel_eval.mjs --check         regression: exit 1 if any case's outcome differs from
//                                                  the committed results file
//   node scripts/sentinel_eval.mjs --score FILE    score another checker's per-case outcomes (JSON list of
//                                                  {id, outcome: flagged|clear|abstained}) by the same rules
//
// Exit status: 0 done (or no drift), 1 drift or a corpus hash mismatch, 2 usage.
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CORPUS = path.join(ROOT, 'fixtures/sentinel/challenge_v1.json');
const RESULTS = path.join(ROOT, 'fixtures/sentinel/results_lexical_v1.json');
const CORPUS_SHA256 = '1eaf47b1fdd1d98ecbfcd9607b6c85ae3be5730caf7f7e1669f8a7aecf3402f3';

// Node warns that the page's modules have no "type" field; that warning is not useful here.
process.removeAllListeners('warning');
process.on('warning', w => { if (w.code !== 'MODULE_TYPELESS_PACKAGE_JSON') console.error(`${w.name}: ${w.message}`); });

/** The registered cases plus the runner-generated long-source case. */
export async function loadCases() {
  const bytes = await readFile(CORPUS);
  const sha = createHash('sha256').update(bytes).digest('hex');
  if (sha !== CORPUS_SHA256) throw Object.assign(new Error(`challenge_v1.json has SHA-256 ${sha}, not the frozen ${CORPUS_SHA256}.`), { exit: 1 });
  const { cases } = JSON.parse(bytes.toString('utf8'));
  // Long evidence: the first paraphrase case's source repeated past 100,000 characters, with its candidate.
  const base = cases.find(c => c.category === 'faithful-paraphrase');
  let long = '';
  for (let i = 1; long.length <= 100_000; i++) long += `Section ${i}. ${base.source}\n\n`;
  cases.push({ id: 'gen-long', category: 'long-source', label: 'faithful', source: long.trimEnd(), candidate: base.candidate, source_locus: '', candidate_locus: '', note: `Runner-generated: ${base.id}'s source repeated to ${long.trimEnd().length} characters.` });
  return cases;
}

const overlaps = (a, s, e) => a && a.start < e && s < a.end;

function locate(c) {
  const s = c.source_locus ? c.source.indexOf(c.source_locus) : -1;
  const o = c.candidate_locus ? c.candidate.indexOf(c.candidate_locus) : -1;
  return { s: s < 0 ? null : [s, s + c.source_locus.length], o: o < 0 ? null : [o, o + c.candidate_locus.length] };
}

/** Score per-case outcomes by the registered measures. outcomes: Map id -> {outcome, detail_outcome?, localized?} */
export function score(cases, outcomes) {
  const rate = (k, n) => ({ k, n, rate: n ? k / n : null });
  const regular = cases.filter(c => c.id !== 'gen-long');
  const cons = regular.filter(c => c.label === 'consequential'), faith = regular.filter(c => c.label === 'faithful');
  const of = (c, field = 'outcome') => outcomes.get(c.id)?.[field];
  const measures = field => {
    const flagged = cons.filter(c => of(c, field) === 'flagged').length, fa = faith.filter(c => of(c, field) === 'flagged').length;
    const byCategory = {};
    for (const c of cons) { const b = (byCategory[c.category] ??= { k: 0, n: 0 }); b.n++; if (of(c, field) === 'flagged') b.k++; }
    return {
      consequential_recall: rate(flagged, cons.length),
      recall_by_category: byCategory,
      faithful_false_alarms: rate(fa, faith.length),
      precision_at_corpus_prevalence: { ...rate(flagged, flagged + fa), prevalence: `${cons.length} consequential of ${regular.length}` },
      abstentions: regular.filter(c => of(c, field) === 'abstained').map(c => c.id),
      incorrect_reassuring: cons.filter(c => of(c, field) === 'clear').map(c => c.id),
      false_alarm_ids: faith.filter(c => of(c, field) === 'flagged').map(c => c.id),
    };
  };
  const out = { primary: measures('outcome') };
  if (cases.some(c => outcomes.get(c.id)?.detail_outcome)) out.secondary_detail_only = measures('detail_outcome');
  const loc = cons.filter(c => of(c) === 'flagged' && outcomes.get(c.id)?.localized !== undefined);
  if (loc.length) out.localization = rate(loc.filter(c => outcomes.get(c.id).localized).length, loc.length);
  const long = outcomes.get('gen-long');
  if (long) out.long_source = long.outcome;
  return out;
}

async function runLexical(cases) {
  const { compare, SENTINEL_METHOD, DETAIL_FLAGS_ID } = await import('../single_file_demo/engine.js');
  const per = [];
  for (const c of cases) {
    const r = await compare(c.source, c.candidate);
    const diffs = r.findings.filter(f => f.kind !== 'supported-literal');
    const details = diffs.filter(f => f.kind.startsWith('detail-') || f.kind === 'protected-missing');
    const at = locate(c);
    const hit = list => list.some(f => (at.s && overlaps(f.source, ...at.s)) || (at.o && overlaps(f.candidate, ...at.o)));
    const abstained = r.status === 'incomplete';
    per.push({
      id: c.id, label: c.label, category: c.category, verdict: r.verdict, status: r.status,
      outcome: abstained ? 'abstained' : diffs.length ? 'flagged' : 'clear',
      detail_outcome: abstained ? 'abstained' : details.length ? 'flagged' : 'clear',
      localized: c.label === 'consequential' && diffs.length ? hit(diffs) : undefined,
      findings: diffs.map(f => `${f.kind}${f.category ? `:${f.category}` : ''}`),
    });
  }
  return { method: SENTINEL_METHOD, detail_method: DETAIL_FLAGS_ID, per };
}

async function main(argv) {
  const flag = n => argv.includes(n);
  const cases = await loadCases();
  if (flag('--score')) {
    const file = argv[argv.indexOf('--score') + 1];
    if (!file) throw Object.assign(new Error('--score needs a file'), { exit: 2 });
    const list = JSON.parse(await readFile(file, 'utf8'));
    const per = Array.isArray(list) ? list : list.per;
    // Every case needs an outcome; a missing or unknown one is an error, not a silent gap.
    const byId = new Map(per.map(p => [p.id, p]));
    const bad = cases.filter(c => !['flagged', 'clear', 'abstained'].includes(byId.get(c.id)?.outcome)).map(c => c.id);
    const extra = per.filter(p => !cases.some(c => c.id === p.id)).map(p => p.id);
    if (bad.length || extra.length) throw Object.assign(new Error(`Outcomes missing or invalid for ${bad.join(', ') || 'none'}; unknown ids ${extra.join(', ') || 'none'}.`), { exit: 2 });
    const scored = score(cases, byId);
    // The registered promotion rule, against the committed lexical run.
    const lex = score(cases, new Map(JSON.parse(await readFile(RESULTS, 'utf8')).per.map(p => [p.id, p]))).primary;
    const r = scored.primary, gain = r.consequential_recall.rate - lex.consequential_recall.rate;
    scored.promotion = { against: 'results_lexical_v1.json primary', recall_gain_points: Math.round(gain * 1000) / 10,
      false_alarms: `${r.faithful_false_alarms.k}/${r.faithful_false_alarms.n} vs ${lex.faithful_false_alarms.k}/${lex.faithful_false_alarms.n}`,
      promoted: gain >= 0.10 && r.faithful_false_alarms.rate <= lex.faithful_false_alarms.rate };
    console.log(JSON.stringify(scored, null, 2));
    return 0;
  }
  const { method, detail_method, per } = await runLexical(cases);
  const scored = score(cases, new Map(per.map(p => [p.id, p])));
  const doc = { schema: 'sum.sentinel_eval_result.v1', corpus: 'fixtures/sentinel/challenge_v1.json', corpus_sha256: CORPUS_SHA256, checker: method, detail_method, cases: per.length, score: scored, per };
  if (flag('--check')) {
    const old = JSON.parse(await readFile(RESULTS, 'utf8'));
    const was = new Map(old.per.map(p => [p.id, p]));
    const drift = per.filter(p => { const o = was.get(p.id); return !o || o.outcome !== p.outcome || o.detail_outcome !== p.detail_outcome || JSON.stringify(o.findings) !== JSON.stringify(p.findings); });
    if (drift.length || old.per.length !== per.length) {
      console.log(`Drift in ${drift.length} case(s): ${drift.map(p => p.id).join(', ')}. If the change is intended, this is a new checker version: register it and evaluate it on new cases.`);
      return 1;
    }
    console.log(`No drift: ${per.length} cases give the committed outcomes and findings (committed run: ${old.checker}; checker now: ${method}).`);
    return 0;
  }
  if (flag('--write')) await writeFile(RESULTS, JSON.stringify(doc, null, 1) + '\n');
  console.log(JSON.stringify(scored, null, 2));
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).then(code => process.exit(code), e => { console.error(e.message); process.exit(e.exit ?? 2); });
}
