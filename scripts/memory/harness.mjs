#!/usr/bin/env node
// Harness for the Memory experiment (fixtures/memory_tasks/). An agent is any command that reads one JSON
// request on stdin and writes one JSON reply on stdout:
//   request  {task, condition, stage_index, stage, memory}   memory: what the agent returned at the previous stage
//   reply    {memory, answer?, usage?: {input_tokens, output_tokens}}
// Stages are shown in order; the expected answers (assertions.json) are never sent to the agent.
// An agent that exits 75 had an infrastructure failure (the model API failed after its own retries), and so did one
// stopped by the 30-minute stage timeout or a signal: the whole
// episode runs again, up to --rerun-infra times, and every failed attempt is kept in the record. An agent that
// exits 76 refused a call because the spending cap would be passed: the run stops there and the remaining
// episodes are recorded as not run.
//
//   node scripts/memory/harness.mjs list [--tasks DIR]
//   node scripts/memory/harness.mjs run --agent "CMD" --condition NAME [--tasks DIR] [--prereg FILE]
//                                       [--rerun-infra N] [--out FILE]
//   node scripts/memory/harness.mjs score ANSWERS.json [--tasks DIR]   ({question_id: answer} from any source)
//
// DIR holds tasks.json and assertions.json; the default is fixtures/memory_tasks/v1. A run records the SHA-256 of
// both files and of the --prereg file. Conditions to compare, matched on tasks, model, tools and budget:
// full-context, harness-compaction, rolling-summary, retrieval, sum-memory. No model is called by this file.
import { readFileSync, writeFileSync, mkdtempSync, rmSync, chmodSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

export const CONDITIONS = ['full-context', 'harness-compaction', 'rolling-summary', 'retrieval', 'sum-memory'];
export const EXIT_INFRA = 75, EXIT_BUDGET = 76;
const V1 = fileURLToPath(new URL('../../fixtures/memory_tasks/v1/', import.meta.url));
const sha256 = bytes => 'sha256-' + createHash('sha256').update(bytes).digest('hex');

/** A task set: tasks.json and assertions.json from one folder, with the SHA-256 of each file. */
export function loadSet(dir = V1) {
  const tb = readFileSync(path.join(dir, 'tasks.json')), ab = readFileSync(path.join(dir, 'assertions.json'));
  return { dir, tasks: JSON.parse(tb).tasks, assertions: JSON.parse(ab).assertions, sha256: { tasks: sha256(tb), assertions: sha256(ab) } };
}
const DEFAULT_SET = loadSet();

const sentences = text => text.split(/(?<=[.!?])\s+|\n+/).map(x => x.trim()).filter(Boolean);
const matches = (sentence, rule) => rule.has.every(p => new RegExp(p, 'i').test(sentence)) && !(rule.lacks || []).some(p => new RegExp(p, 'i').test(sentence));

/** Check one answer against its assertions (see the note in assertions.json). */
export function check(qid, answer, assertions = DEFAULT_SET.assertions) {
  const a = assertions[qid];
  if (!a) throw Object.assign(new Error(`No assertions for question ${qid}.`), { exit: 2 });
  const parts = sentences(typeof answer === 'string' ? answer : '');
  const failed = [
    ...a.must.filter(r => !parts.some(x => matches(x, r))).map(r => `missing ${r.id}`),
    ...a.must_not.filter(r => parts.some(x => matches(x, r))).map(r => `present ${r.id}`),
  ];
  const critical = a.critical.filter(r => parts.some(x => matches(x, r))).map(r => r.id);
  return { question: qid, correct: failed.length === 0 && critical.length === 0, failed, critical };
}

/** Remove a tree the agent may have left read-only; report failure instead of ending the run. */
function removeTree(dir) {
  try { rmSync(dir, { recursive: true, force: true }); return true; } catch {}
  try {
    const walk = d => { chmodSync(d, 0o700); for (const e of readdirSync(d, { withFileTypes: true })) if (e.isDirectory() && !e.isSymbolicLink()) walk(path.join(d, e.name)); };
    walk(dir);
    rmSync(dir, { recursive: true, force: true });
    return true;
  } catch { return false; }
}

function episode(agentCmd, condition, task, assertions) {
  let memory = null; const answers = {}, usage = { input_tokens: 0, output_tokens: 0, reported: true };
  const t0 = Date.now(); let calls = 0, errors = 0, peakMemoryBytes = 0, exitInfra = false, exitBudget = false;
  const replies = [], warnings = [];
  for (const [i, stage] of task.stages.entries()) {
    const req = JSON.stringify({ task: task.id, condition, stage_index: i, stage, memory });
    // Each stage runs in a fresh empty working directory, removed afterwards: the task files and assertions are
    // not at hand, and files the agent writes there do not carry over. The rest of the filesystem (the parent
    // temporary directory, HOME) is not isolated, so a run is only as contained as the agent command makes it.
    const sandbox = mkdtempSync(path.join(tmpdir(), 'sum-memory-agent-'));
    let r;
    try { r = spawnSync(agentCmd, { shell: true, cwd: sandbox, input: req, encoding: 'utf8', timeout: 1_800_000, maxBuffer: 64 << 20 }); }
    finally { if (!removeTree(sandbox)) warnings.push(`stage ${i}: working directory ${sandbox} could not be removed`); }
    calls++;
    let reply;
    try { reply = JSON.parse(r.stdout); } catch { reply = null; }
    replies.push({ stage_index: i, exit: r.status, signal: r.signal ?? null, reply: reply ?? null, stderr: (r.stderr || '').slice(0, 2000) });
    // An agent stopped by the timeout or a signal may have left a model call unrecorded; that is an infrastructure
    // failure, never a stage the episode carries on past.
    if (r.status === EXIT_INFRA || r.status === null) { exitInfra = true; break; }
    if (r.status === EXIT_BUDGET) { exitBudget = true; break; }
    if (!reply || typeof reply !== 'object' || Array.isArray(reply)) { errors++; continue; }
    memory = reply.memory ?? null;
    peakMemoryBytes = Math.max(peakMemoryBytes, Buffer.byteLength(JSON.stringify(memory ?? null)));
    if (stage.kind === 'question') answers[stage.id] = reply.answer ?? '';
    if (reply.usage) { usage.input_tokens += reply.usage.input_tokens || 0; usage.output_tokens += reply.usage.output_tokens || 0; } else usage.reported = false;
  }
  const checks = Object.entries(answers).map(([q, a]) => check(q, a, assertions));
  const missing = task.stages.filter(s => s.kind === 'question' && !(s.id in answers)).map(s => s.id);
  return {
    episode: { task: task.id, success: errors === 0 && !exitInfra && !exitBudget && !missing.length && checks.every(c => c.correct), critical: checks.flatMap(c => c.critical), checks, answers, unanswered: missing, replies, warnings, calls, errors, usage, peak_memory_bytes: peakMemoryBytes, elapsed_ms: Date.now() - t0 },
    exitInfra, exitBudget,
  };
}

function run(agentCmd, condition, set, { rerunInfra = 0, prereg = null } = {}) {
  const episodes = []; let stopped = null;
  for (const task of set.tasks) {
    if (stopped) { episodes.push({ task: task.id, not_run: stopped }); continue; }
    const failedAttempts = [];
    let res = episode(agentCmd, condition, task, set.assertions);
    while (res.exitInfra && failedAttempts.length < rerunInfra) { failedAttempts.push(res.episode); res = episode(agentCmd, condition, task, set.assertions); }
    if (res.exitInfra) failedAttempts.push(res.episode);
    episodes.push({ ...res.episode, infra_failed: res.exitInfra, infra_failed_attempts: failedAttempts });
    if (res.exitBudget) stopped = 'the spending cap was reached';
  }
  // `success` and `critical` come from the regular-expression screen; a person decides the outcome (EXPERIMENT.md).
  return {
    schema: 'sum.memory_run.v1', condition, agent: agentCmd,
    task_set: { dir: path.relative(process.cwd(), set.dir) || '.', ...set.sha256 }, prereg_sha256: prereg,
    stopped, scored_by: 'regular-expression screen; outcome decided by a person from the recorded answers', episodes,
  };
}

function main(argv) {
  const [cmd, ...rest] = argv, opt = n => (rest.includes(n) ? rest[rest.indexOf(n) + 1] : undefined);
  const set = loadSet(opt('--tasks') ? path.resolve(opt('--tasks')) : V1);
  if (cmd === 'list') {
    for (const t of set.tasks) console.log(`${t.id}: ${t.stages.length} stages, questions ${t.stages.filter(s => s.kind === 'question').map(s => s.id).join(', ')}`);
    console.log(`Conditions: ${CONDITIONS.join(', ')}.`);
    return 0;
  }
  if (cmd === 'score') {
    const answers = JSON.parse(readFileSync(rest[0], 'utf8'));
    // Every question is scored; an unanswered one is incorrect, an unknown id is an error.
    const unknown = Object.keys(answers).filter(q => !set.assertions[q]);
    if (unknown.length) { console.error(`Unknown question ids: ${unknown.join(', ')}.`); return 2; }
    const res = Object.keys(set.assertions).map(q => check(q, answers[q], set.assertions));
    console.log(JSON.stringify(res, null, 2));
    return res.every(r => r.correct) ? 0 : 1;
  }
  if (cmd === 'run') {
    const agent = opt('--agent'), condition = opt('--condition'), rerun = Number(opt('--rerun-infra') ?? 0);
    if (!agent || !CONDITIONS.includes(condition) || !Number.isSafeInteger(rerun) || rerun < 0) { console.error(`run needs --agent CMD and --condition (${CONDITIONS.join('|')}); --rerun-infra takes a whole number.`); return 2; }
    const prereg = opt('--prereg') ? sha256(readFileSync(opt('--prereg'))) : null;
    const res = run(agent, condition, set, { rerunInfra: rerun, prereg });
    if (opt('--out')) writeFileSync(opt('--out'), JSON.stringify(res, null, 1) + '\n');
    console.log(JSON.stringify(res.episodes.map(e => (e.not_run ? { task: e.task, not_run: e.not_run } : { task: e.task, success: e.success, critical: e.critical, calls: e.calls, infra_failed: e.infra_failed, tokens: e.usage.reported ? e.usage.input_tokens + e.usage.output_tokens : 'not reported' }))));
    return res.stopped ? 3 : 0;
  }
  console.error('Commands: list, run, score.');
  return 2;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(main(process.argv.slice(2)));
