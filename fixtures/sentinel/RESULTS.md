# Sentinel challenge cases v1: results

Produced 2026-12-02 by the single registered run of each checker (`PREREG.md`), on the frozen
`challenge_v1.json` (SHA-256 `1eaf47b1…3402f3`): 43 consequential cases (3 for each of 14 categories, plus an
empty candidate), 20 faithful cases (12 paraphrases, 6 harmless omissions, an unchanged candidate, a source
quoting an instruction to a checker), and one runner-generated source of 1,460 sentences. Per-case outcomes are in
`results_lexical_v1.json` and `results_nli_v1.json`. Intervals are 95% Wilson intervals. These are controlled
synthetic cases written to probe known failure modes, three per category; they describe these cases, not accuracy
on real documents.

| Checker | Consequential flagged | Faithful flagged | Precision at 43 of 63 | Incorrect reassuring | Long source |
|---|---|---|---|---|---|
| Lexical, any finding (primary) | 43/43 (0.92 to 1.00) | 19/20 (0.76 to 0.99) | 43/62 | 0 | abstained |
| Lexical, detail findings only (secondary) | 34/43 (0.65 to 0.89) | 11/20 (0.34 to 0.74) | 34/45 | 9 | abstained |
| NLI, DeBERTa-v3-base, argmax, every pair | 43/43 (0.92 to 1.00) | 11/20 (0.34 to 0.74) | 43/54 | 0 | abstained |

- **Lexical, any finding** flags almost everything: literal sentence matching marks every reworded sentence, so
  it separates nothing on paraphrased candidates. It is useful as a locator (every finding carries spans in both
  texts), not as a classifier.
- **Lexical, detail findings** missed all 3 denominator changes and all 3 actor/object reversals, and one each of
  attribution, uncertainty and causal reversal: changes that keep the same numbers, names and modals in other
  positions. Those 9 cases came back with no detail finding, which is why the result never says "faithful".
- **NLI** flagged every consequential case and 11 of 20 faithful ones. Of its 11 false alarms, 8 involve a
  contradiction label between a candidate sentence and some source sentence, and 3 only a candidate sentence that
  no single source sentence entails. The every-pair contradiction rule is a
  likely cause, not yet tested; changing it is a new comparator version, to be registered and run on new cases,
  not tuned on these.
- NLI per-case outcomes were identical on a second run (CPU, `torch` 2.7.1, 741 sentence pairs, about 20 s).

## Decision by the registered rule

NLI is promoted only if its consequential recall is at least 10 points above the lexical checker's and its faithful
false-alarm rate is no higher. Against the primary lexical result the recall condition cannot hold (both 43/43), so
**NLI stays experimental**, and the deterministic comparison ships with the limits above. Against the secondary
detail-only result, NLI meets both conditions (recall +21 points, false alarms equal at 11/20); that comparison was
registered as secondary, so it is reported, not used to promote. Neither checker is usable as a pass/fail judge of
faithfulness: each flags more than half of the faithful paraphrases.

Not run: a model review by an ordinary LLM (no authorized model spend), and human review of the cases or outcomes.
The cases were written and validated by Claude agents; the checkers' author saw part of the case text in a tool
notification after `compare()` was committed and before the corpus was; no case or checker was changed after that.
