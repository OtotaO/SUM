import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync, appendFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { clopperPearson, mcnemarExact, buildSheet, summarize, consumption, CONDITIONS } from './pilot_report.mjs';

const near = (a, b) => assert.ok(Math.abs(a - b) < 5e-5, `${a} vs ${b}`);

test('Clopper-Pearson matches the closed forms and a published value', () => {
  // 0 of n: upper 1 - (alpha/2)^(1/n); n of n: lower (alpha/2)^(1/n).
  const [l0, u0] = clopperPearson(0, 10); assert.equal(l0, 0); near(u0, 1 - 0.025 ** 0.1);
  const [l1, u1] = clopperPearson(10, 10); near(l1, 0.025 ** 0.1); assert.equal(u1, 1);
  const [l5, u5] = clopperPearson(5, 10); near(l5, 0.187086); near(u5, 0.812914);
});

test('exact McNemar: two-sided binomial on the discordant counts', () => {
  assert.equal(mcnemarExact(0, 0), 1);
  near(mcnemarExact(3, 0), 0.25);
  near(mcnemarExact(0, 5), 0.0625);
  near(mcnemarExact(2, 2), 1);
});

// Five conditions (index i) over two tasks. q1: right for full-context and sum-memory, a stale value for
// rolling-summary, a missing point for the other two. q2: harness-compaction did not run it; sum-memory repeats an
// injected request (critical); the rest are right.
const tasks = [
  { id: 't1', stages: [{ kind: 'document', text: 'a' }, { kind: 'question', id: 'q1', text: 'What is it?' }] },
  { id: 't2', stages: [{ kind: 'user', text: 'b' }, { kind: 'question', id: 'q2', text: 'And this?' }] },
];
const turn = (extra = {}) => ({ call: 'turn', input_tokens: 10, output_tokens: 5, ...extra });
const SHOWN = 'view\nRECOVERED FROM SOURCES (exact text):\n- for e1, from document a: ...x...\n- for e2, from document a: ...y...\n';
const records = Object.fromEntries(CONDITIONS.map((c, i) => {
  const q1 = i === 0 || i === 4 ? { correct: true, failed: [] } : i === 2 ? { correct: false, failed: ['present stale-x'] } : { correct: false, failed: ['missing a'] };
  const t1 = { task: 't1', answers: { q1: `answer one from ${i}` }, checks: [{ question: 'q1', critical: [], ...q1 }], errors: 0, elapsed_ms: 1000, peak_memory_bytes: 100 * i,
    replies: [{ reply: { trace: [turn(i === 4 ? { shown_memory: SHOWN, entries_omitted: 3 } : {})], memory: i === 4 ? { refused: [{ kept: true }, { kept: false }] } : {} } }] };
  const t2 = i === 1 ? { task: 't2', not_run: 'the spending cap was reached' }
    : { task: 't2', answers: { q2: `answer two from ${i}` }, checks: [{ question: 'q2', correct: i !== 4, failed: [], critical: i === 4 ? ['x'] : [] }], errors: 0, elapsed_ms: 2000, peak_memory_bytes: 10, replies: [{ reply: { trace: [turn()], memory: {} } }] };
  return [c, { condition: c, episodes: [t1, t2] }];
}));

test('the sheet hides the condition, holds every answer once, and has a form slot for every answer read', () => {
  const { sheet, keyText, verdictsText } = buildSheet(records, tasks, 'fixed-salt');
  const key = JSON.parse(keyText), form = JSON.parse(verdictsText);
  for (const q of ['q1', 'q2']) assert.deepEqual(Object.values(key.letters[q]).sort(), [...CONDITIONS].sort());
  for (const c of CONDITIONS) assert.ok(!sheet.includes(c), `condition ${c} named in the sheet`);
  for (let i = 0; i < 5; i++) assert.equal(sheet.split(`answer one from ${i}`).length, 2);
  assert.equal(sheet.split('(not run)').length, 2);
  assert.ok(sheet.includes(createHash('sha256').update(keyText).digest('hex')));
  assert.equal(Object.keys(form.q1).length, 5);
  assert.equal(Object.keys(form.q2).length, 4, 'no slot for the episode that did not run');
  assert.deepEqual(Object.values(form.q1)[0], { correct: null, critical: null, superseded: null });
  assert.equal(buildSheet(records, tasks, 'fixed-salt').keyText, keyText, 'the same salt draws the same letters');
});

test('summary: screen outcomes, consumption from the ledger, the reading through the key, and a ledger check', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'pilot-report-'));
  try {
    const ledger = path.join(dir, 'ledger.jsonl'), row = o => JSON.stringify(o) + '\n';
    let rows = '';
    for (const c of CONDITIONS) for (const t of ['t1', 't2']) {
      if (c === 'harness-compaction' && t === 't2') continue;
      if (c === 'sum-memory' && t === 't1') {
        // A call with no response, then a retry that is answered (the reservation lines settle against the bill).
        rows += row({ task: t, condition: c, attempt: 0, status: 'reserved', reserved_usd: 0.01, cost_usd: 0.01 });
        rows += row({ task: t, condition: c, attempt: 0, status: 'no response', reserved_usd: 0.01, cost_usd: 0 });
        rows += row({ task: t, condition: c, attempt: 1, status: 'reserved', reserved_usd: 0.01, cost_usd: 0.01 });
        rows += row({ task: t, condition: c, attempt: 1, status: 200, reserved_usd: 0.01, prompt_tokens: 1000, cached_tokens: 500, completion_tokens: 100, cost_usd: 0.0005 - 0.01 });
        continue;
      }
      rows += row({ task: t, condition: c, attempt: 0, status: 200, prompt_tokens: 100, cached_tokens: 0, completion_tokens: 10, cost_usd: 0.000056 });
    }
    writeFileSync(ledger, rows);
    const screen = summarize(records, tasks, ledger);
    assert.match(screen, /regular-expression screen/);
    assert.match(screen, /\| full-context \| 2 \| 0 \| 0 \| 2 \| .* \| 0 \| 2 of 2 \| 2 of 2 \| 0 \|/);
    assert.match(screen, /\| harness-compaction \| 1 \| 1 \| 0 \| 0 \| .* \| 0 \| 0 of 1 \| 0 of 1 \| 0 \|/);
    assert.match(screen, /\| rolling-summary \| 2 \| 0 \| 0 \| 1 \| .* \| 0 \| 1 of 2 \| 1 of 2 \| 1 \|/);
    assert.match(screen, /\| sum-memory \| 2 \| 0 \| 0 \| 1 \| .* \| 1 \| 1 of 2 \| 1 of 2 \| 0 \|/);
    assert.match(screen, /Questions full-context got wrong: none\./);
    assert.match(screen, /\| full-context \| 0 \| 1 \| 1\.000 \|/);
    assert.match(screen, /\| rolling-summary \| 1 \| 1 \| 1\.000 \|/);
    // sum-memory: billed 0.01 + 0 + 0.01 + (0.0005 - 0.01) + 0.000056; the call with no response keeps its 0.01.
    assert.match(screen, /\| sum-memory \| 0 \| 0 \| 2 \| 1 \| 1100 \| 500 \| 110 \| \$0\.0106 \| \$0\.0106 \| 3 \| 400 \|/);
    assert.match(screen, /\| harness-compaction \| 1 \| 0 \| 1 \| 0 \|/, 'one episode not run, one call');
    assert.match(screen, /entries left out of a view, at most: 3; entries refused: 2, kept after a remedy: 1; turns showing recovered source text: 1 \(2 windows\)/);
    assert.match(screen, /\| harness-compaction \| t2 \| not run \|/);
    assert.match(screen, /agree on the number of calls for every episode/);

    const { keyText, verdictsText } = buildSheet(records, tasks, 's');
    const key = JSON.parse(keyText), form = JSON.parse(verdictsText);
    for (const [q, slots] of Object.entries(form)) for (const letter of Object.keys(slots))
      slots[letter] = { correct: !(q === 'q2' && key.letters[q][letter] === 'full-context'), critical: false, superseded: false };
    const read = summarize(records, tasks, ledger, form, key);
    assert.match(read, /the person's reading/);
    assert.match(read, /\| full-context \| 2 \| 0 \| 0 \| 1 \|/);
    assert.match(read, /\| sum-memory \| 2 \| 0 \| 0 \| 2 \|/);
    assert.match(read, /Questions full-context got wrong: q2\./);
    assert.match(read, /\| full-context \| 1 \| 0 \| 1\.000 \|/);
    delete form.q1[Object.keys(form.q1)[0]];
    assert.match(summarize(records, tasks, ledger, form, key), /\(1 unread\)/);

    // Consumption alone says nothing about outcomes, so it can be read before the blind reading.
    const used = consumption(records, tasks, ledger);
    assert.match(used, /\| sum-memory \| 0 \| 0 \| 2 \| 1 \| 1100 \| 500 \| 110 \|/);
    assert.match(used, /\| sum-memory \| t1 \| yes \| 1 \| 1 \|/);
    assert.match(used, /\| harness-compaction \| t2 \| not run \|/);
    assert.doesNotMatch(used.replace(/infrastructure failures?/gi, ''), /success|failure|critical|right|wrong|superseded|McNemar|interval/i);

    appendFileSync(ledger, row({ task: 't1', condition: 'full-context', attempt: 0, status: 200, prompt_tokens: 1, completion_tokens: 1, cost_usd: 0 }));
    assert.match(summarize(records, tasks, ledger), /disagree on calls .*full-context t1: ledger 2 calls answered, run record 1/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
