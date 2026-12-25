# The reading engine

The page and Node share `single_file_demo/engine.js`. It selects exact spans of the text without a model
or network request. A reading exports to a packet that reopens to the same views in another process.

## Commands

Run from the checkout with Node 22.22+ and Python 3.10+ (standard library). For a private, offline Node install on macOS or Linux, run
`node scripts/pack_reader.mjs`, then `npm install --offline --ignore-scripts ./sum-reader-local-0.0.0.tgz` in a project with the tarball.
Use `./node_modules/.bin/sum-read --help` for commands. The package exposes the engine and experimental Memory.

    bash scripts/engine_demo.sh                                  # the whole walkthrough below, on the lease example
    node scripts/sum_read.mjs read FILE [--depth N]              # depths; each passage with its [start-end] span
    node scripts/sum_read.mjs left-out FILE --depth N            # left-out passages that hold a number, date, negation, modal, condition, exception or name
    node scripts/sum_read.mjs span FILE START:END                # the text at a span, in UTF-16, code point and UTF-8 offsets
    node scripts/sum_read.mjs fit FILE --words N [--hard] [--pin START:END]...
    node scripts/sum_read.mjs export FILE --out P.json [--depth N] [--keep S:E]... [--drop S:E]...
    node scripts/sum_read.mjs verify P.json [--max-bytes N]      # span level, and the selection recomputed
    node scripts/sum_read.mjs view P.json [--depth N]            # verified (as verify), then drawn from the stored record
    python3 scripts/reading_packet_check.py P.json [--max-bytes N] [--expect-sha256 sha256-HEX] [--depth N]
    node scripts/sum_read.mjs compare SOURCE --candidate FILE [--protect TEXT]...

On the page, open a file and choose a depth. Review any possible correction in context, keep or leave out
passages and select "Export this reading". Open the saved file in the packet verifier to resume the reading.

Tests: `cd single_file_demo && npm ci && npm test` (page, engine and the memory tests; `npm ci` installs jsdom for the page tests), `python -m pytest Tests/test_reading_packet_check.py`
(Node and Python agree on spans, and on refusal codes for every tested case), and `node scripts/sentinel_eval.mjs --check`
(Sentinel regression).

## Contracts

- **Source.** `ingest()` decodes UTF-8 (recording a removed BOM and any replaced invalid bytes), turns HTML into
  text on the page only, and gives every text LF line ends, recording each step. A pasted text and the same text
  in a CR LF file give the same text and hash. Offsets are half-open UTF-16 code units of that text.
- **Reading packet** `sum.reading_packet.v1`: the text, its SHA-256, the method's record (passages, ranking,
  depths, tags) and the reader's changes, each bound to exact offsets. It is unsigned: the hash shows the text was
  not changed after hashing, not who made the packet. Verification is span level in any runtime (hash, every
  passage, tag and change is a span, ranking and depths well formed); only a verifier with the method recomputes
  the selection, and the Python checker says it did not. Packets are closed: an unknown field at any level is
  refused (`field_unknown`), so nothing unchecked rides along. Files must be UTF-8 JSON without a byte order mark;
  every verifier reads at most 128 MiB by default, a cap rather than a measured capacity: the page was not timed on
  packets near it (Node and Python take `--max-bytes`; `export` says when a packet is larger). On every tested case both runtimes refuse the same packets with the same code; for an integer longer than 4,300 digits or nesting deeper than
  Python's recursion limit, Python refuses at parsing (`malformed`) where Node may give a later code. Reopening draws the stored
  record after verification; when the verifier does not have the method, the page and `view` say the depths,
  names and word counts are the packet's claims, not computed there.
- **Pins and budgets.** `fitWithin` keeps pinned passages first, then the ranking. A hard budget is never exceeded:
  pins that cannot fit return `infeasible` with the words they need, rather than dropping any.
- **Sentinel result** `sum.sentinel_result.v1`: support (candidate sentences found literally in the source,
  reworded, or with no close source sentence) and survival (source numbers, dates, negations, modals,
  conditions, exceptions and names missing or changed in the candidate; protected details must appear as whole
  words or whole numbers: a dot, comma, slash, dash or sign next to a digit, or a space or apostrophe before
  three digits, continues a number, and punctuation at the edge of a protected detail is checked against the digits
  beyond it, so `$50` is not found inside `$500`, `$50,000`, `$50.75`, `$50,75` or `-$50`, `€1 200` not inside
  `€1 200 000`, and `clause 3.2` not inside `clause 3.2.1`. Errors go to false alarms: a part of a date, version
  or list, such as `12` in `12.03.2027` or `15` in `10,15`, is reported missing, so protect such a date or list
  whole), each finding with the spans it has (source, candidate or
  both). A check that did not run makes the result incomplete: `not-checked` (exit 3) unless another check found a
  difference (exit 1), never a pass. The CLI does not compare a file that is not valid UTF-8 (exit 3), since the
  replaced bytes could hide a difference. Sentence order is not compared, and no finding is not evidence of
  faithfulness.
- **Memory** `sum.memory.v1` (`scripts/memory/memory.mjs`) records origins, spans, supersession and conflicts.
  A source cannot set a goal or decision. Only a user entry replaces a decision or user entry. Only a later user
  decision resolves a conflict. A new dispute replaces the live pair. The losing entry preserves each resolution.
  Import refuses one-sided or already resolved open pairs, including stale links written by earlier versions.
  Failed updates leave memory intact. Unknown fields are refused at every level. Evidence recovery uses the
  recipient's resolver. Trust in a user label depends on the writer.

## Measured limits

Apple M3 Pro; Chrome 158 headless; Node 22.22; Python 3.10. Node and Python figures come from `/usr/bin/time -l`
on the commands above, over repository text repeated to size; the page figures come from a headless-Chrome
timing page that is not in the repository.

| Text | Page: paste and distil | Page: export | Page: verify | Page: reopen | Node: export / verify | Python check |
|---|---|---|---|---|---|---|
| 4.9 million characters | 1.1 s | 0.1 s | 1.9 s | 0.5 s | 0.7 s / 0.7 s | 0.6 s |
| 24.6 million characters | 4.6 s | 0.7 s | 10.9 s | 4.0 s | 3.7 s / 3.3 s | 1.1 s |

The 24.6 million character packet is 44 MB; Node uses up to 979 MB to export it and 622 MB to verify it. Texts
over 25 million characters are refused. Sentinel's sentence and detail checks stop at 100,000 characters per
text and report `not-checked` past that. The page is busy during these steps.

## What it does not do

Word coverage can miss important passages. The lease summary still selects 5 March. The page, `read`, `view`
and `fit` flag possible omissions (`omitted_corrections`) from explicit English labels, the first passage after
a correction heading or changed-date wording. Check against the source. These cues can miss changes or flag
unrelated text. Ranking and packets stay unchanged. Sentinel's checks are lexical. On the
registered challenge cases they flag nearly every faithful paraphrase (`fixtures/sentinel/RESULTS.md`). The
Memory experiment's pilot ran once on held-out tasks and waits for a person's reading
(`fixtures/memory_tasks/v2/PREREG.md`); with 10 episodes per condition, no claim that SUM memory helps, or does
not, follows from it alone. Nothing here is signed.
