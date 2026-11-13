# Rebuttal perplexity summary

Perplexity on 5M held-out tokens per corpus (2048-token windows, seed 42). Nemotron-Math is reported only for the math-only "expert" runs, for which it is the in-domain set.

`T` is the number of recurrences. For looped models the per-recurrence perplexities are in each run's `.json` and `.log`: `combined[0]` is the gated combination that this table reports, and `recurrence[r]` are the auxiliary MTP heads.

| task | run | T | FineWeb-Edu | OpenWebText | Nemotron-Math |
|---|---|---|---|---|---|
| task10 | 3MTP_sharedLoopNorm | 3 | 19.354 | 21.497 | — |
| task11 | 3MTP_noAlign_lastOnly | 3 | 19.272 | 21.380 | — |
| task12 | 3MTP_expert_seed540 | 3 | 49.465 | 58.120 | 2.581 |
| task5 | 3MTP_alignNextToken | 3 | 19.458 | 21.603 | — |
| task5 | 3MTP_alignPermutedHorizon | 3 | 19.400 | 21.585 | — |
| task5 | 3MTP_hardMTP | 3 | 19.394 | 21.565 | — |
| task7 | BASELINE_FLOPsMatched_36L_565M | — | 18.235 | 20.339 | — |
| task9 | 3MTP_noLNS | 3 | 19.318 | 21.465 | — |
