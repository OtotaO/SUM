# Memory experiment v1: evidence contract (status: used to debug the agent; the pilot runs on v2)

Recorded 2026-12-02, before any agent run. The title, the run budget and the status were revised after the
debugging runs, in fa51f02 (2026-12-07 UTC).

**Hypothesis.** A continuing agent that keeps a `sum.memory.v1` artifact (`scripts/memory/memory.mjs`: entries
with exact source spans, explicit supersession and conflicts, evidence recovered from the source) completes these
tasks at least as well as the comparison conditions while using fewer total tokens per episode.

**Tasks.** `tasks.json`: 2 synthetic multi-stage tasks (a constraint needed late, a renamed entity, a revised
decision, a later correction of a source fact, an instruction quoted inside a source, unrelated noise). Answers are
checked by `assertions.json`, which is never sent to the agent or a compactor. Two tasks are a smoke set only;
a pilot needs more, and more varied, tasks before any conclusion.

**Conditions**, matched on tasks, model, tools, permissions and budget: full context; the harness's own
compaction; a rolling summary; retrieval over the stage texts; SUM memory with source recovery. A condition that
cannot run is reported as unavailable, not dropped.

**Primary outcome.** Episode success (every expected point stated, no superseded value given as current, and no critical violation), decided by a person reading the recorded answers without knowing the condition. The harness's regular-expression scorer is a screen that orders that reading; it is not the outcome. **Cost:** total input and
output tokens per episode, including compaction, retrieval and recovery calls; memory size is reported
separately and is not the cost. **Non-inferiority margin:** SUM memory's success rate no more than 5 points
below the best comparison condition, with zero critical violations; with paired task-level results and
intervals, a margin that cannot be resolved is reported as inconclusive. The 25% cost reduction is a target to
test, not a result.

**Run budget and stopping rule.** Set by the operator on 2026-12-07 (UTC): OpenAI, with a $5.00 hard cap for the
whole pilot. These two tasks, and `../v1_long/` (the same stages with unrelated documents between them), were used to
debug the agent `scripts/memory/agent_openai.mjs`; the pilot runs once on a held-out set under
`../v2/PREREG.md`, which states its stopping rules. Stop when the result is clearly unpromising, the uncertainty
cannot be resolved within budget, or the preset limit is reached.

**Status: used to debug the agent, not for the result.** What exists and is tested:
the memory artifact (10 tests: supersession, origin-keyed authority, conflicts resolved only by a later user
decision, atomic changes, reuse of stored evidence, closed fields at every level on import, recovery only through
the recipient's resolver, refusals) and the harness (its sentence-level scorer agrees with 33
hand-labelled correct and wrong answers, every question is scored, each stage runs the agent in a fresh empty
directory that is removed afterwards, with every reply recorded, and a directory the agent leaves read-only does not
end the run; a removal that still fails is recorded as a warning on the episode). The scorer is a set of regular
expressions validated only on answers its author wrote, and it still mis-scores four known answers (two missed
payments, one false alarm and one real model answer from the debugging runs; listed in the test file), so a person
decides the outcome from the recorded answers. A conflict is between
two entries; a third view of an entry already in conflict can be recorded only after that conflict is resolved.
These test the harness, not any agent; no mock model stands in for one.

    node scripts/memory/harness.mjs list
    node --test scripts/memory/test_memory.mjs scripts/memory/test_harness.mjs
    node scripts/memory/harness.mjs run --agent "<command>" --condition sum-memory --out run.json
