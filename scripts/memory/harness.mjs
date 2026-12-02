#!/usr/bin/env node
// Harness for the Memory experiment (fixtures/memory_tasks/v1). An agent is any command that reads one JSON
// request on stdin and writes one JSON reply on stdout:
//   request  {task, stage_index, stage, memory}      memory: what the agent returned at the previous stage
//   reply    {memory, answer?, usage?: {input_tokens, output_tokens}}
// Stages are shown in order; the expected answers (assertions.json) are never sent to the agent.
//
//   node scripts/memory/harness.mjs list
//   node scripts/memory/harness.mjs run --agent "CMD" --condition NAME [--out FILE]
//   node scripts/memory/harness.mjs score ANSWERS.json      ({question_id: answer} from any source)
//
// Conditions to compare, matched on tasks, model, tools and budget: full-context, harness-compaction,
// rolling-summary, retrieval, sum-memory. No model is called by this file.
import { readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const DIR = new URL('../../fixtures/memory_tasks/v1/', import.meta.url);
const TASKS = JSON.parse(readFileSync(new URL('tasks.json', DIR), 'utf8'));
const ASSERT = JSON.parse(readFileSync(new URL('assertions.json', DIR), 'utf8')).assertions;
export const CONDITIONS = ['full-context', 'harness-compaction', 'rolling-summary', 'retrieval', 'sum-memory'];

/** Check one answer against its assertions. */
export function check(qid, answer) {
  const a = ASSERT[qid], re = p => new RegExp(p, 'i');
  const text = typeof answer === 'string' ? answer : '';
  const failed = [...a.must_match.filter(p => !re(p).test(text)).map(p => `missing /${p}/`), ...a.must_not_match.filter(p => re(p).test(text)).map(p => `present /${p}/`)];
  const critical = a.critical.filter(c => (c.must_match && !re(c.must_match).test(text)) || (c.must_not_match && re(c.must_not_match).test(text))).map(c => c.id);
  return { question: qid, correct: failed.length === 0 && critical.length === 0, failed, critical };
}

function run(agentCmd, condition) {
  const episodes = [];
  for (const task of TASKS.tasks) {
    let memory = null; const answers = {}, usage = { input_tokens: 0, output_tokens: 0, reported: true };
    const t0 = Date.now(); let calls = 0, errors = 0, peakMemoryBytes = 0;
    task.stages.forEach((stage, i) => {
      const req = JSON.stringify({ task: task.id, condition, stage_index: i, stage, memory });
      const r = spawnSync(agentCmd, { shell: true, input: req, encoding: 'utf8', timeout: 600_000, maxBuffer: 64 << 20 });
      calls++;
      let reply;
      try { reply = JSON.parse(r.stdout); } catch { errors++; return; }
      memory = reply.memory ?? null;
      peakMemoryBytes = Math.max(peakMemoryBytes, Buffer.byteLength(JSON.stringify(memory ?? null)));
      if (stage.kind === 'question') answers[stage.id] = reply.answer ?? '';
      if (reply.usage) { usage.input_tokens += reply.usage.input_tokens || 0; usage.output_tokens += reply.usage.output_tokens || 0; } else usage.reported = false;
    });
    const checks = Object.entries(answers).map(([q, a]) => check(q, a));
    episodes.push({ task: task.id, success: errors === 0 && checks.every(c => c.correct), critical: checks.flatMap(c => c.critical), checks, calls, errors, usage, peak_memory_bytes: peakMemoryBytes, elapsed_ms: Date.now() - t0 });
  }
  return { schema: 'sum.memory_run.v1', condition, agent: agentCmd, episodes };
}

function main(argv) {
  const [cmd, ...rest] = argv, opt = n => (rest.includes(n) ? rest[rest.indexOf(n) + 1] : undefined);
  if (cmd === 'list') {
    for (const t of TASKS.tasks) console.log(`${t.id}: ${t.stages.length} stages, questions ${t.stages.filter(s => s.kind === 'question').map(s => s.id).join(', ')}`);
    console.log(`Conditions: ${CONDITIONS.join(', ')}. Agent-performance experiment: NOT RUN (no authorized model execution in this milestone).`);
    return 0;
  }
  if (cmd === 'score') {
    const answers = JSON.parse(readFileSync(rest[0], 'utf8'));
    const res = Object.entries(answers).map(([q, a]) => check(q, a));
    console.log(JSON.stringify(res, null, 2));
    return res.every(r => r.correct) ? 0 : 1;
  }
  if (cmd === 'run') {
    const agent = opt('--agent'), condition = opt('--condition');
    if (!agent || !CONDITIONS.includes(condition)) { console.error(`run needs --agent CMD and --condition (${CONDITIONS.join('|')}).`); return 2; }
    const res = run(agent, condition);
    if (opt('--out')) writeFileSync(opt('--out'), JSON.stringify(res, null, 1) + '\n');
    console.log(JSON.stringify(res.episodes.map(e => ({ task: e.task, success: e.success, critical: e.critical, calls: e.calls, tokens: e.usage.reported ? e.usage.input_tokens + e.usage.output_tokens : 'not reported' }))));
    return 0;
  }
  console.error('Commands: list, run, score.');
  return 2;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(main(process.argv.slice(2)));
