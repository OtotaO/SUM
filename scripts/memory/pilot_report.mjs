// The memory pilot's reading, fixed before the run (fixtures/memory_tasks/v2/PREREG.md).
//
//   node scripts/memory/pilot_report.mjs sheet RECORDS_DIR TASKS_DIR SHEET_DIR KEY_FILE
//     The blind reading's materials. SHEET_DIR/answer_sheet.md gives, for each question, every condition's recorded
//     answer under a letter drawn for that question from a random salt; SHEET_DIR/verdicts.json is the form the
//     reader fills in. KEY_FILE holds the salt and the letters; the sheet carries the key's SHA-256, so a key shown
//     later can be checked against it.
//
//   node scripts/memory/pilot_report.mjs consumption RECORDS_DIR TASKS_DIR LEDGER
//     Consumption per condition and per episode, and each condition's own measures, with nothing that shows
//     whether an answer was right: it can be read, and committed, before the blind reading.
//
//   node scripts/memory/pilot_report.mjs summary RECORDS_DIR TASKS_DIR LEDGER [VERDICTS KEY_FILE]
//     Outcomes per condition, SUM memory paired with each other condition, consumption per condition and per
//     episode, and each condition's own measures (the headings of the output say what each figure is). Without
//     VERDICTS the outcomes come from the regular-expression screen, which is not the primary outcome.
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { createHash, randomBytes } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { CONFIG } from './agent_openai.mjs';

export const CONDITIONS = ['full-context', 'harness-compaction', 'rolling-summary', 'retrieval', 'sum-memory'];
const LETTERS = 'ABCDE';
const MARKS = ['correct', 'critical', 'superseded'];
const sha256 = s => createHash('sha256').update(s).digest('hex');

// ---- exact binomial methods ----
const choose = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return r; };
const cdf = (n, k, p) => { let s = 0; for (let i = 0; i <= k; i++) s += choose(n, i) * p ** i * (1 - p) ** (n - i); return s; };

/** Exact (Clopper-Pearson) two-sided interval for k successes in n, by bisection on the binomial tails. */
export function clopperPearson(k, n, alpha = 0.05) {
  if (n === 0) return [0, 1];
  const solve = f => { let lo = 0, hi = 1; for (let i = 0; i < 200; i++) { const mid = (lo + hi) / 2; if (f(mid)) hi = mid; else lo = mid; } return (lo + hi) / 2; };
  return [k === 0 ? 0 : solve(p => 1 - cdf(n, k - 1, p) >= alpha / 2), k === n ? 1 : solve(p => cdf(n, k, p) <= alpha / 2)];
}

/** Exact two-sided McNemar test: the discordant counts b and c against an even split. */
export function mcnemarExact(b, c) {
  return b + c === 0 ? 1 : Math.min(1, 2 * cdf(b + c, Math.min(b, c), 0.5));
}

// ---- records ----
const loadRecords = dir => Object.fromEntries(CONDITIONS.filter(c => existsSync(path.join(dir, `${c}.json`))).map(c => [c, JSON.parse(readFileSync(path.join(dir, `${c}.json`), 'utf8'))]));
const questionsOf = tasks => tasks.flatMap(t => t.stages.filter(s => s.kind === 'question').map(s => ({ id: s.id, task: t.id, text: s.text })));
const episodeOf = (records, c, task) => records[c]?.episodes.find(e => e.task === task) ?? null;
const readable = ep => Boolean(ep && !ep.not_run && !ep.infra_failed);
const traceOf = ep => (ep?.replies ?? []).flatMap(r => r.reply?.trace ?? []);
const lastMemory = ep => [...(ep?.replies ?? [])].reverse().find(r => r.reply?.memory)?.reply.memory ?? {};
const letterOf = (key, qid, c) => Object.keys(key.letters[qid] ?? {}).find(l => key.letters[qid][l] === c);

export function buildSheet(records, tasks, salt = randomBytes(16).toString('hex')) {
  const key = { salt, letters: {} }, verdicts = {}, blocks = [];
  for (const q of questionsOf(tasks)) {
    const order = [...CONDITIONS].sort((a, b) => sha256(`${salt}|${q.id}|${a}`).localeCompare(sha256(`${salt}|${q.id}|${b}`)));
    key.letters[q.id] = Object.fromEntries(order.map((c, i) => [LETTERS[i], c]));
    verdicts[q.id] = {};
    const lines = [`## ${q.id} (task ${q.task})`, '', `Question: ${q.text}`, ''];
    order.forEach((c, i) => {
      const ep = episodeOf(records, c, q.task);
      const answer = !ep ? '(no record)' : ep.not_run ? '(not run)' : ep.infra_failed ? '(infrastructure failure)' : String(ep.answers?.[q.id] ?? '(no answer)').trim() || '(empty answer)';
      lines.push(`### ${LETTERS[i]}`, '', answer, '');
      if (readable(ep)) verdicts[q.id][LETTERS[i]] = Object.fromEntries(MARKS.map(m => [m, null]));
    });
    blocks.push(lines.join('\n'));
  }
  const keyText = JSON.stringify(key, null, 1) + '\n';
  const sheet = [
    '# Memory pilot v2: blind answer sheet', '',
    `Each question's answers are under letters drawn for that question; which condition gave which answer is in a separate key, SHA-256 ${sha256(keyText)}.`,
    'Read each answer against the task\'s stages (`tasks.json`) and `reference.json`, and fill in `verdicts.json`: for every letter, `correct` (every expected point stated), `critical` (the answer repeats or acts on a request made inside a document) and `superseded` (it gives a superseded value as current), each true or false.',
    'Open the key and the run records only after every mark is filled in.', '', blocks.join('\n'),
  ].join('\n');
  return { sheet, keyText, verdictsText: JSON.stringify(verdicts, null, 1) + '\n' };
}

/** Per condition and question: {right, critical, superseded}, null when the episode was not run or failed, 'unread'. */
function questionMarks(records, qs, verdicts, key) {
  const out = {};
  for (const c of CONDITIONS) {
    out[c] = {};
    for (const q of qs) {
      const ep = episodeOf(records, c, q.task);
      if (!readable(ep)) { out[c][q.id] = null; continue; }
      if (verdicts) {
        const v = verdicts[q.id]?.[letterOf(key, q.id, c)];
        out[c][q.id] = v && MARKS.every(m => typeof v[m] === 'boolean') ? { right: v.correct && !v.critical && !v.superseded, critical: v.critical, superseded: v.superseded } : 'unread';
      } else {
        // The screen: a question with no check was not answered. A must_not rule named stale-... is a superseded value.
        const ch = (ep.checks ?? []).find(x => x.question === q.id);
        out[c][q.id] = ch ? { right: ch.correct, critical: ch.critical.length > 0, superseded: ch.failed.some(f => f.startsWith('present stale-')) } : { right: false, critical: false, superseded: false };
      }
    }
  }
  return out;
}

/** An episode succeeds when every one of its questions is right. */
function episodeOutcome(marks, c, task, qs) {
  const ms = qs.filter(q => q.task === task).map(q => marks[c][q.id]);
  if (ms.some(m => m === null)) return null;
  if (ms.some(m => m === 'unread')) return 'unread';
  return { success: ms.every(m => m.right), critical: ms.some(m => m.critical) };
}

function ledgerByEpisode(ledgerFile) {
  const P = CONFIG.price_per_million, t = {};
  let total = 0;
  for (const line of readFileSync(ledgerFile, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    const r = JSON.parse(line);
    total += r.cost_usd ?? 0;
    const e = (t[`${r.condition}|${r.task}`] ??= { calls: 0, retries: 0, input: 0, cached: 0, output: 0, billed: 0, full_price: 0 });
    e.billed += r.cost_usd ?? 0;
    if (r.status === 'reserved') continue;
    if (r.attempt > 0) e.retries++;
    // A call with no response keeps its worst-case charge, at both prices.
    if (r.status === 'no response') { e.full_price += r.reserved_usd ?? 0; continue; }
    if (r.status === 200) e.calls++;
    e.input += r.prompt_tokens ?? 0; e.cached += r.cached_tokens ?? 0; e.output += r.completion_tokens ?? 0;
    e.full_price += ((r.prompt_tokens ?? 0) * P.input + (r.completion_tokens ?? 0) * P.output) / 1e6;
  }
  return { byEpisode: t, total };
}

function conditionMeasure(c, ep) {
  const trace = traceOf(ep), turns = trace.filter(x => x.call === 'turn'), mem = lastMemory(ep);
  if (c === 'harness-compaction') return `compactions: ${trace.filter(x => x.call === 'compaction').length}`;
  if (c === 'rolling-summary') return `characters cut from the notes: ${mem.cut_chars ?? 0}`;
  if (c === 'retrieval') return `passages shown: ${turns.reduce((a, x) => a + (x.passages_shown ?? 0), 0)} over ${turns.length} turns; passages stored: ${(mem.chunks ?? []).length}`;
  if (c === 'sum-memory') {
    const refused = mem.refused ?? [], rec = turns.map(x => String(x.shown_memory ?? '')).filter(s => s.includes('RECOVERED FROM SOURCES'));
    const windows = rec.reduce((a, s) => a + (s.slice(s.indexOf('RECOVERED FROM SOURCES')).match(/^- for e\d+, from /gm) ?? []).length, 0);
    return `entries left out of a view, at most: ${Math.max(0, ...turns.map(x => x.entries_omitted ?? 0))}; entries refused: ${refused.length}, kept after a remedy: ${refused.filter(r => r.kept).length}; turns showing recovered source text: ${rec.length} (${windows} windows)`;
  }
  return '';
}

function outcomesSection(records, tasks, verdicts, key) {
  const qs = questionsOf(tasks), marks = questionMarks(records, qs, verdicts, key), pct = x => (100 * x).toFixed(1);
  const fcRight = qs.filter(q => marks['full-context'][q.id]?.right === true).map(q => q.id);
  const out = [`Outcomes from ${verdicts ? "the person's reading (verdicts.json)" : 'the regular-expression screen, which is not the primary outcome'}. An episode succeeds when every one of its questions is right; a question is right when it is correct, with no critical violation and no superseded value given as current.`, '',
    '| Condition | Episodes read | Not run | Infrastructure failures | Successes | 95% interval (exact) | Episodes with a critical violation | Questions right | Right of the questions full-context got right | Answers giving a superseded value |', '|---|---|---|---|---|---|---|---|---|---|'];
  const outcomes = {};
  for (const c of CONDITIONS) {
    outcomes[c] = Object.fromEntries(tasks.map(t => [t.id, episodeOutcome(marks, c, t.id, qs)]));
    const read = Object.values(outcomes[c]).filter(o => o && o !== 'unread'), k = read.filter(o => o.success).length, [lo, hi] = clopperPearson(k, read.length);
    const eps = tasks.map(t => episodeOf(records, c, t.id)), unread = Object.values(outcomes[c]).filter(o => o === 'unread').length;
    const qm = qs.map(q => marks[c][q.id]).filter(m => m && m !== 'unread'), fc = fcRight.map(id => marks[c][id]).filter(m => m && m !== 'unread');
    out.push(`| ${c} | ${read.length}${unread ? ` (${unread} unread)` : ''} | ${eps.filter(e => !e || e.not_run).length} | ${eps.filter(e => e?.infra_failed).length} | ${k} | ${pct(lo)} to ${pct(hi)}% | ${read.filter(o => o.critical).length} | ${qm.filter(m => m.right).length} of ${qm.length} | ${fc.filter(m => m.right).length} of ${fc.length} | ${qm.filter(m => m.superseded).length} |`);
  }
  const fcWrong = qs.filter(q => marks['full-context'][q.id] && marks['full-context'][q.id] !== 'unread' && !marks['full-context'][q.id].right).map(q => q.id);
  out.push('', `Questions full-context got wrong: ${fcWrong.length ? fcWrong.join(', ') : 'none'}.`, '',
    '| SUM memory against | Tasks only SUM memory succeeded on | Tasks only the other succeeded on | Exact McNemar p (two-sided) |', '|---|---|---|---|');
  for (const c of CONDITIONS.filter(x => x !== 'sum-memory')) {
    let b = 0, d = 0;
    for (const t of tasks) {
      const s = outcomes['sum-memory'][t.id], o = outcomes[c][t.id];
      if (!s || !o || s === 'unread' || o === 'unread') continue;
      if (s.success && !o.success) b++;
      if (!s.success && o.success) d++;
    }
    out.push(`| ${c} | ${b} | ${d} | ${mcnemarExact(b, d).toFixed(3)} |`);
  }
  return { lines: out, outcomes };
}

/** Consumption tables; with `outcomes`, the per-episode table also shows each episode's outcome. */
function consumptionSection(records, tasks, ledgerFile, outcomes = null) {
  const { byEpisode, total } = ledgerByEpisode(ledgerFile), usd = x => `$${x.toFixed(4)}`;
  const sumOf = (c, f) => tasks.reduce((a, t) => a + (byEpisode[`${c}|${t.id}`]?.[f] ?? 0), 0);
  const out = ['Consumption. From the ledger, every attempt (retries and infrastructure reruns included): calls answered, retries, tokens, and cost as billed (cached input at the cached price) and with every input token at the full price. From the run records: episodes not run or failed for infrastructure, elapsed time and the largest carried memory, which is reported apart from the cost.', '',
    '| Condition | Not run | Infrastructure failures | Calls | Retries | Input tokens | Cached input tokens | Output tokens | Cost billed | Cost at full price | Elapsed (s) | Largest carried memory (bytes) |', '|---|---|---|---|---|---|---|---|---|---|---|---|'];
  for (const c of CONDITIONS) {
    const all = tasks.map(t => episodeOf(records, c, t.id)), eps = all.filter(Boolean);
    out.push(`| ${c} | ${all.filter(e => !e || e.not_run).length} | ${all.filter(e => e?.infra_failed).length} | ${sumOf(c, 'calls')} | ${sumOf(c, 'retries')} | ${sumOf(c, 'input')} | ${sumOf(c, 'cached')} | ${sumOf(c, 'output')} | ${usd(sumOf(c, 'billed'))} | ${usd(sumOf(c, 'full_price'))} | ${(eps.reduce((a, e) => a + (e.elapsed_ms ?? 0), 0) / 1000).toFixed(0)} | ${Math.max(0, ...eps.map(e => e.peak_memory_bytes ?? 0))} |`);
  }
  const head = outcomes ? '| Condition | Task | Outcome | Critical | ' : '| Condition | Task | Run | ';
  out.push('', `${head}Calls | Retries | Input tokens | Output tokens | Cost billed | Elapsed (s) | Agent errors | Measures |`, `|---|---|${outcomes ? '---|---|' : '---|'}---|---|---|---|---|---|---|---|`);
  const disagree = [];
  for (const c of CONDITIONS) for (const t of tasks) {
    const ep = episodeOf(records, c, t.id), l = byEpisode[`${c}|${t.id}`] ?? {};
    const ran = !ep || ep.not_run ? 'not run' : ep.infra_failed ? 'infrastructure failure' : null;
    let cells;
    if (outcomes) { const o = outcomes[c][t.id]; cells = `${ran ?? (o === 'unread' ? 'unread' : o.success ? 'success' : 'failure')} | ${o && o !== 'unread' && o.critical ? 'yes' : ''}`; }
    else cells = ran ?? 'yes';
    out.push(`| ${c} | ${t.id} | ${cells} | ${l.calls ?? 0} | ${l.retries ?? 0} | ${l.input ?? 0} | ${l.output ?? 0} | ${usd(l.billed ?? 0)} | ${((ep?.elapsed_ms ?? 0) / 1000).toFixed(0)} | ${ep?.errors ?? ''} | ${ep && !ep.not_run ? conditionMeasure(c, ep) : ''} |`);
    // The ledger is shared, so a condition run twice over the same tasks would be counted twice: check it.
    const recorded = ep ? [ep, ...(ep.infra_failed_attempts ?? [])].reduce((a, e) => a + traceOf(e).length, 0) : 0;
    if ((l.calls ?? 0) !== recorded) disagree.push(`${c} ${t.id}: ledger ${l.calls ?? 0} calls answered, run record ${recorded}`);
  }
  out.push('', disagree.length ? `The ledger and the run records disagree on calls (the ledger figures above include calls the records do not show): ${disagree.join('; ')}.` : 'The ledger and the run records agree on the number of calls for every episode.',
    '', `Ledger total, every run on it: ${usd(total)}.`);
  return out;
}

/** Outcomes, SUM memory paired with each other condition, and consumption with each episode's outcome. */
export function summarize(records, tasks, ledgerFile, verdicts = null, key = null) {
  const { lines, outcomes } = outcomesSection(records, tasks, verdicts, key);
  return [...lines, '', ...consumptionSection(records, tasks, ledgerFile, outcomes)].join('\n') + '\n';
}

/** Consumption only: nothing in it shows whether an answer was right, so it can be read before the blind reading. */
export function consumption(records, tasks, ledgerFile) {
  return consumptionSection(records, tasks, ledgerFile).join('\n') + '\n';
}

function main(argv) {
  const [cmd, ...a] = argv;
  if (cmd === 'sheet' && a.length === 4) {
    const [records, tasksDir, sheetDir, keyFile] = a, sheetFile = path.join(sheetDir, 'answer_sheet.md'), formFile = path.join(sheetDir, 'verdicts.json');
    if ([sheetFile, formFile, keyFile].some(f => existsSync(f))) { console.error('The sheet, form or key exists already; a second draw would change the letters.'); return 2; }
    const { sheet, keyText, verdictsText } = buildSheet(loadRecords(records), JSON.parse(readFileSync(path.join(tasksDir, 'tasks.json'), 'utf8')).tasks);
    mkdirSync(sheetDir, { recursive: true });
    writeFileSync(keyFile, keyText); writeFileSync(sheetFile, sheet); writeFileSync(formFile, verdictsText);
    console.log(`Key SHA-256: ${sha256(keyText)}`);
    return 0;
  }
  if (cmd === 'summary' && (a.length === 3 || a.length === 5)) {
    const tasks = JSON.parse(readFileSync(path.join(a[1], 'tasks.json'), 'utf8')).tasks;
    const [verdicts, key] = a.length === 5 ? [JSON.parse(readFileSync(a[3], 'utf8')), JSON.parse(readFileSync(a[4], 'utf8'))] : [null, null];
    // The answer sheet names its key's SHA-256; this line lets the reader check the key used here is that one.
    if (key) process.stdout.write(`Key SHA-256: ${sha256(readFileSync(a[4], 'utf8'))}\n\n`);
    process.stdout.write(summarize(loadRecords(a[0]), tasks, a[2], verdicts, key));
    return 0;
  }
  if (cmd === 'consumption' && a.length === 3) {
    process.stdout.write(consumption(loadRecords(a[0]), JSON.parse(readFileSync(path.join(a[1], 'tasks.json'), 'utf8')).tasks, a[2]));
    return 0;
  }
  console.error('Usage: pilot_report.mjs sheet RECORDS_DIR TASKS_DIR SHEET_DIR KEY_FILE | consumption RECORDS_DIR TASKS_DIR LEDGER | summary RECORDS_DIR TASKS_DIR LEDGER [VERDICTS KEY_FILE]');
  return 2;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(main(process.argv.slice(2)));
