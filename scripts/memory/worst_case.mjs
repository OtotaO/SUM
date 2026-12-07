// Usage: node scripts/memory/worst_case.mjs TASKS_DIR (for the pilot: fixtures/memory_tasks/v2)
// The most the v2 run could reserve in the ledger, computed from the agent's own reservation rule
// (agent_openai.mjs callModel: input estimated as ceil((system + user characters) / 2) + 50 tokens, output at the
// call's token cap, at CONFIG's prices). Replies are assumed as long as the cap allows at 8 characters a token, so
// full-context's transcript and harness-compaction's compaction input are taken at their largest.
// Prints three totals: every call once; every call in all 4 attempts (3 retries); and that again for 3 runs of every
// episode (--rerun-infra 2).
import { readFileSync } from 'node:fs';
import { CONFIG, PROMPTS } from './agent_openai.mjs';

const dir = process.argv[2];
const { tasks } = JSON.parse(readFileSync(`${dir}/tasks.json`, 'utf8'));
const B = CONFIG.carry_chars;
const P = CONFIG.price_per_million;
const price = (inTok, outTok) => (inTok * P.input + outTok * P.output) / 1e6;
const reserve = (system, userChars, maxTokens) => price(Math.ceil((system.length + userChars) / 2) + 50, maxTokens);
const REPLY = CONFIG.max_output_tokens.turn * 8;
const label = s => `[${s.kind}${s.id ? ' ' + s.id : ''}]`;
const showLen = s => label(s).length + 1 + s.text.length;
const T = CONFIG.max_output_tokens.turn, C = CONFIG.max_output_tokens.compaction;

let once = 0, calls = 0;
const per = {};
for (const cond of ['full-context', 'harness-compaction', 'rolling-summary', 'retrieval', 'sum-memory']) {
  let total = 0;
  for (const task of tasks) {
    let transcript = 0;
    for (const s of task.stages) {
      const stage = showLen(s);
      if (cond === 'full-context') {
        total += reserve(PROMPTS[cond], 'EARLIER STAGES:\n'.length + transcript + '\n\nNEW STAGE:\n'.length + stage, T); calls++;
        transcript += (transcript ? 2 : 0) + stage + '\n[your reply] '.length + REPLY;
      } else {
        // Every bounded condition shows at most B characters of carried memory, plus its header and the stage.
        total += reserve(PROMPTS[cond], 80 + B + stage, T); calls++;
        if (cond === 'harness-compaction') { total += reserve(PROMPTS.compaction, 'CONVERSATION:\n'.length + B + 2 + stage + 14 + REPLY, C); calls++; }
      }
    }
  }
  per[cond] = total; once += total;
}
const attempts = CONFIG.retries + 1;
for (const [k, v] of Object.entries(per)) console.log(`${k}: $${v.toFixed(4)}`);
console.log(`stages: ${tasks.reduce((a, t) => a + t.stages.length, 0)} over ${tasks.length} tasks; calls: ${calls}`);
console.log(`every call once: $${once.toFixed(4)}`);
console.log(`every call in all ${attempts} attempts: $${(once * attempts).toFixed(4)}`);
console.log(`and every episode run 3 times: $${(once * attempts * 3).toFixed(4)}`);
