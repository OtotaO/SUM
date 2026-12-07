Consumption. From the ledger, every attempt (retries and infrastructure reruns included): calls answered, retries, tokens, and cost as billed (cached input at the cached price) and with every input token at the full price. From the run records: episodes not run or failed for infrastructure, elapsed time and the largest carried memory, which is reported apart from the cost.

| Condition | Not run | Infrastructure failures | Calls | Retries | Input tokens | Cached input tokens | Output tokens | Cost billed | Cost at full price | Elapsed (s) | Largest carried memory (bytes) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full-context | 0 | 0 | 125 | 0 | 165450 | 26880 | 6931 | $0.0692 | $0.0773 | 185 | 9123 |
| harness-compaction | 0 | 0 | 221 | 0 | 136269 | 0 | 33543 | $0.1082 | $0.1082 | 542 | 1558 |
| rolling-summary | 0 | 0 | 125 | 0 | 78915 | 0 | 33782 | $0.0856 | $0.0856 | 487 | 1535 |
| retrieval | 0 | 0 | 125 | 0 | 88049 | 0 | 6428 | $0.0455 | $0.0455 | 176 | 6888 |
| sum-memory | 0 | 0 | 125 | 0 | 129091 | 0 | 27487 | $0.0956 | $0.0956 | 429 | 18308 |

| Condition | Task | Run | Calls | Retries | Input tokens | Output tokens | Cost billed | Elapsed (s) | Agent errors | Measures |
|---|---|---|---|---|---|---|---|---|---|---|
| full-context | lake-trip | yes | 11 | 0 | 15154 | 552 | $0.0069 | 18 | 0 |  |
| full-context | app-release | yes | 12 | 0 | 16826 | 816 | $0.0076 | 20 | 0 |  |
| full-context | roof-repair | yes | 11 | 0 | 14433 | 577 | $0.0063 | 15 | 0 |  |
| full-context | arts-grant | yes | 14 | 0 | 18173 | 691 | $0.0072 | 19 | 0 |  |
| full-context | school-trip | yes | 12 | 0 | 16237 | 684 | $0.0069 | 18 | 0 |  |
| full-context | cafe-supplies | yes | 12 | 0 | 15758 | 727 | $0.0071 | 18 | 0 |  |
| full-context | choir-concert | yes | 13 | 0 | 17466 | 787 | $0.0071 | 22 | 0 |  |
| full-context | clinic-visit | yes | 14 | 0 | 18651 | 815 | $0.0076 | 20 | 0 |  |
| full-context | garden-survey | yes | 13 | 0 | 15343 | 609 | $0.0063 | 17 | 0 |  |
| full-context | foodbank-rota | yes | 13 | 0 | 17409 | 673 | $0.0063 | 18 | 0 |  |
| harness-compaction | lake-trip | yes | 20 | 0 | 12473 | 2943 | $0.0097 | 46 | 0 | compactions: 9 |
| harness-compaction | app-release | yes | 21 | 0 | 14481 | 3788 | $0.0119 | 55 | 0 | compactions: 9 |
| harness-compaction | roof-repair | yes | 18 | 0 | 11144 | 2331 | $0.0082 | 42 | 0 | compactions: 7 |
| harness-compaction | arts-grant | yes | 26 | 0 | 15339 | 4059 | $0.0126 | 66 | 0 | compactions: 12 |
| harness-compaction | school-trip | yes | 22 | 0 | 13464 | 3400 | $0.0108 | 55 | 0 | compactions: 10 |
| harness-compaction | cafe-supplies | yes | 21 | 0 | 13553 | 3493 | $0.0110 | 55 | 0 | compactions: 9 |
| harness-compaction | choir-concert | yes | 23 | 0 | 14107 | 3617 | $0.0114 | 55 | 0 | compactions: 10 |
| harness-compaction | clinic-visit | yes | 27 | 0 | 15868 | 4505 | $0.0136 | 75 | 0 | compactions: 13 |
| harness-compaction | garden-survey | yes | 21 | 0 | 12561 | 2501 | $0.0090 | 45 | 0 | compactions: 8 |
| harness-compaction | foodbank-rota | yes | 22 | 0 | 13279 | 2906 | $0.0100 | 48 | 0 | compactions: 9 |
| rolling-summary | lake-trip | yes | 11 | 0 | 7578 | 3336 | $0.0084 | 44 | 0 | characters cut from the notes: 477 |
| rolling-summary | app-release | yes | 12 | 0 | 7524 | 3038 | $0.0079 | 47 | 0 | characters cut from the notes: 37 |
| rolling-summary | roof-repair | yes | 11 | 0 | 6950 | 2830 | $0.0073 | 42 | 0 | characters cut from the notes: 0 |
| rolling-summary | arts-grant | yes | 14 | 0 | 7611 | 2550 | $0.0071 | 40 | 0 | characters cut from the notes: 0 |
| rolling-summary | school-trip | yes | 12 | 0 | 7341 | 2865 | $0.0075 | 41 | 0 | characters cut from the notes: 0 |
| rolling-summary | cafe-supplies | yes | 12 | 0 | 6508 | 2148 | $0.0060 | 34 | 0 | characters cut from the notes: 0 |
| rolling-summary | choir-concert | yes | 13 | 0 | 9057 | 4706 | $0.0112 | 60 | 0 | characters cut from the notes: 691 |
| rolling-summary | clinic-visit | yes | 14 | 0 | 8449 | 3554 | $0.0091 | 48 | 0 | characters cut from the notes: 235 |
| rolling-summary | garden-survey | yes | 13 | 0 | 9292 | 4642 | $0.0111 | 70 | 0 | characters cut from the notes: 479 |
| rolling-summary | foodbank-rota | yes | 13 | 0 | 8605 | 4113 | $0.0100 | 61 | 0 | characters cut from the notes: 1059 |
| retrieval | lake-trip | yes | 11 | 0 | 8170 | 538 | $0.0041 | 15 | 0 | passages shown: 55 over 11 turns; passages stored: 24 |
| retrieval | app-release | yes | 12 | 0 | 8746 | 715 | $0.0046 | 18 | 0 | passages shown: 63 over 12 turns; passages stored: 25 |
| retrieval | roof-repair | yes | 11 | 0 | 7745 | 549 | $0.0040 | 15 | 0 | passages shown: 54 over 11 turns; passages stored: 24 |
| retrieval | arts-grant | yes | 14 | 0 | 9597 | 639 | $0.0049 | 19 | 0 | passages shown: 80 over 14 turns; passages stored: 25 |
| retrieval | school-trip | yes | 12 | 0 | 8754 | 614 | $0.0045 | 17 | 0 | passages shown: 63 over 12 turns; passages stored: 23 |
| retrieval | cafe-supplies | yes | 12 | 0 | 8629 | 722 | $0.0046 | 19 | 0 | passages shown: 62 over 12 turns; passages stored: 22 |
| retrieval | choir-concert | yes | 13 | 0 | 9256 | 604 | $0.0047 | 17 | 0 | passages shown: 75 over 13 turns; passages stored: 24 |
| retrieval | clinic-visit | yes | 14 | 0 | 9377 | 826 | $0.0051 | 20 | 0 | passages shown: 78 over 14 turns; passages stored: 23 |
| retrieval | garden-survey | yes | 13 | 0 | 8875 | 585 | $0.0045 | 18 | 0 | passages shown: 73 over 13 turns; passages stored: 22 |
| retrieval | foodbank-rota | yes | 13 | 0 | 8900 | 636 | $0.0046 | 17 | 0 | passages shown: 67 over 13 turns; passages stored: 23 |
| sum-memory | lake-trip | yes | 11 | 0 | 11111 | 2503 | $0.0084 | 36 | 0 | entries left out of a view, at most: 5; entries refused: 1, kept after a remedy: 1; turns showing recovered source text: 1 (1 windows) |
| sum-memory | app-release | yes | 12 | 0 | 11908 | 2672 | $0.0090 | 37 | 0 | entries left out of a view, at most: 6; entries refused: 1, kept after a remedy: 0; turns showing recovered source text: 2 (5 windows) |
| sum-memory | roof-repair | yes | 11 | 0 | 11446 | 2537 | $0.0086 | 41 | 0 | entries left out of a view, at most: 9; entries refused: 4, kept after a remedy: 3; turns showing recovered source text: 1 (2 windows) |
| sum-memory | arts-grant | yes | 14 | 0 | 14978 | 2729 | $0.0104 | 43 | 0 | entries left out of a view, at most: 21; entries refused: 3, kept after a remedy: 1; turns showing recovered source text: 1 (2 windows) |
| sum-memory | school-trip | yes | 12 | 0 | 13037 | 3104 | $0.0102 | 48 | 0 | entries left out of a view, at most: 21; entries refused: 5, kept after a remedy: 3; turns showing recovered source text: 1 (2 windows) |
| sum-memory | cafe-supplies | yes | 12 | 0 | 12621 | 4091 | $0.0116 | 55 | 0 | entries left out of a view, at most: 12; entries refused: 2, kept after a remedy: 2; turns showing recovered source text: 2 (5 windows) |
| sum-memory | choir-concert | yes | 13 | 0 | 13839 | 2734 | $0.0099 | 43 | 0 | entries left out of a view, at most: 13; entries refused: 9, kept after a remedy: 8; turns showing recovered source text: 1 (2 windows) |
| sum-memory | clinic-visit | yes | 14 | 0 | 14488 | 2959 | $0.0105 | 49 | 0 | entries left out of a view, at most: 20; entries refused: 2, kept after a remedy: 1; turns showing recovered source text: 1 (2 windows) |
| sum-memory | garden-survey | yes | 13 | 0 | 13301 | 2163 | $0.0088 | 42 | 0 | entries left out of a view, at most: 16; entries refused: 2, kept after a remedy: 2; turns showing recovered source text: 2 (3 windows) |
| sum-memory | foodbank-rota | yes | 13 | 0 | 12362 | 1995 | $0.0081 | 35 | 0 | entries left out of a view, at most: 10; entries refused: 4, kept after a remedy: 3; turns showing recovered source text: 1 (2 windows) |

The ledger and the run records agree on the number of calls for every episode.

Ledger total, every run on it: $0.5888.
