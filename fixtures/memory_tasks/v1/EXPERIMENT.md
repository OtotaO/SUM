# Memory experiment v1: evidence contract (status: NOT RUN)

Recorded 2026-12-02, before any agent run.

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

**Primary outcome.** Episode success (every assertion holds and no critical violation). **Cost:** total input and
output tokens per episode, including compaction, retrieval and recovery calls; memory size is reported
separately and is not the cost. **Non-inferiority margin:** SUM memory's success rate no more than 5 points
below the best comparison condition, with zero critical violations; with paired task-level results and
intervals, a margin that cannot be resolved is reported as inconclusive. The 25% cost reduction is a target to
test, not a result.

**Run budget and stopping rule.** To be set by the operator when model execution is authorized; stop when the
result is clearly unpromising, the uncertainty cannot be resolved within budget, or the preset limit is reached.

**Status: NOT RUN.** No authorized model execution was available in this milestone. What exists and is tested:
the memory artifact (5 tests: supersession, conflicts resolved only by a user decision, no authority fields,
recovery only through the recipient's resolver, refusals) and the harness (3 tests of its assertions and run
loop with hand-written answers and a scripted command, which are tests of the harness, not evidence about any
agent). No agent was run, and no mock model stands in for one.

    node scripts/memory/harness.mjs list
    node --test scripts/memory/test_memory.mjs scripts/memory/test_harness.mjs
    node scripts/memory/harness.mjs run --agent "<command>" --condition sum-memory --out run.json
