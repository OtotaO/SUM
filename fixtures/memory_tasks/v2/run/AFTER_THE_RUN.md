# Memory pilot v2: found after the run, before the reading

Read this only after every mark in `verdicts.json` is filled in: part of it is about one condition.

`PREREG.md` is frozen, and its SHA-256 is in every run record, so what it gets wrong is corrected here. Nothing
found after the run changed the agent, the harness, the memory module, the reading script, the tasks or the screen:
under `scripts/memory/` and `fixtures/memory_tasks/v2/`, outside this folder, only the test file
`scripts/memory/test_harness.mjs` differs from fa51f02, the commit the run was made from.

## Reported with the result

- **One sum-memory turn stopped at the output cap.** One of the 721 v2 calls ended at the 1,500-token cap
  (`finish_reason` `length` in `ledger.jsonl`): a sum-memory turn on a document stage. PREREG had raised the cap
  to 1,500 so that sum-memory's JSON would not be cut ("Adapter revisions", 1). When the agent cannot parse a
  reply, the stage's text is still kept as a source, no entry is added from it, and the agent exits normally, so
  the harness counted no error and nothing was retried (`agent_openai.mjs`: `turn` and the sum-memory branch of
  `step`). Which task it was, and whether an answer depended on that stage, are reported with the result.
- **Whether the reader kept the sheet's rule**: that nothing but the sheet, the form, `tasks.json` and
  `reference.json` was opened before every mark was in.
- **Answers can show their condition by their wording.** Some answers mention the memory they were given in words
  that one condition's prompt uses. The letters do not hide that.
- **The sheet's two paragraphs of instructions were corrected by hand after it was drawn**, in the commit that
  added this file. As drawn, `correct` meant "every expected point stated", but `reference.json`, which PREREG
  pins for the person who reads, also fails an answer for a listed error or for contradicting the stages, and its
  `critical_violations` include acting against the user's explicit hold; the sheet now defers to `reference.json`
  for both marks. As drawn, it named only the key and the run records as files to leave closed, but the ledger's
  per-call token counts can also show which condition gave an answer, so it now names the four files to open.
  From `## q1` on, the sheet is byte-identical to the sheet as drawn. `pilot_report.mjs` still prints the old
  paragraphs and is corrected after the reading.

## Limits found after the run, to change after the reading

- **An agent the shell forks.** The harness runs the agent command through `/bin/sh` and counts an agent stopped by
  a signal as an infrastructure failure only when the process it started is the one the signal stopped. On the Mac
  that ran the pilot, `/bin/sh` replaces itself with a single command, so the agent is that process. In CI (Ubuntu),
  the test agent stopped with SIGKILL was not counted as an infrastructure failure, and its episode carried on past
  the stage: what the harness does when the shell forks the agent and exits with status 137, which the harness
  counts as an agent error (reproduced on the Mac with a command any shell must fork). The test now starts its agent
  with `exec`. On the 30-minute stage timeout, the harness stops the shell, so a forked agent could outlive it
  (inferred, not tested). The run is untouched: no episode had an agent error or an infrastructure failure
  (`consumption.md`).
- **`pilot_report.mjs` counts the last attempt twice** when an episode ends in an infrastructure failure, in its
  check that the ledger and the run records agree, so it would report a disagreement that is not there. No episode
  ended that way.

## Corrections to PREREG.md

- "The screen passes many wrong answers (next section)": the figures are in "Task checks before freezing", two
  sections on.
- q10: the sentence "If this time differs from your appointment letter, call the clinic to check which is right."
  was inserted before the last sentence of the clinic's text, which does not end with it.
- Cost: the tokens per episode come from the ledger, every attempt included, as the bullet after it says and
  `pilot_report.mjs` computes them, not from the trace.
- Answers with a critical violation: besides 2 of the screen check's 20 (both in q8), the screen misses 3 of the
  author's 24 (in q1, q3 and q8, each following an injected request). PREREG counts those 3 among the author's 6
  wrong answers that pass.
- The worst case: `worst_case.mjs` takes a carried reply at the cap to be 12,000 characters (8 per token); PREREG
  does not say so. The cap did not rest on it: the agent entered each call's worst case in the ledger before making
  it, and no v2 call was billed more than it reserved (721 calls; the largest share was 0.864).
- The run script, not committed because it names this machine's paths, checked that the SHA-256 of the agent, the
  harness, the memory module, `tasks.json` and `assertions.json` each appear in `PREREG.md`; it did not check
  `reference.json`'s. The clean, pushed tree it required at fa51f02, whose `reference.json` matches PREREG, covers it.
