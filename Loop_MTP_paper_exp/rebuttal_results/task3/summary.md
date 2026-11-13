# task3 — pass@k / exact-match on generated answers

Answers the reviewer comment that the paper reports BPB rather than
generated-answer correctness (R2 W2, R3 Q1). Sampled decoding, **n = 16**
samples per document, temperature 0.7, top_p 0.95; pass@k is the unbiased
Chen et al. (2021) estimator over those 16 samples. `k` stops at 8 = n/2:
k = 16 would be the degenerate "did any of the 16 samples pass", one Bernoulli
draw per document. **The draft reply tables ask for pass@16 — that column does
not exist and should be changed to pass@8.**

All five checkpoints share seed 540, so the T sweep is not confounded with seed
noise. Final checkpoint, step 27,864, max_length 2048 (the trained
`sequence_length`), 512-token generation cap on the math tasks.

> **Updated 2026-09-20.** The gap-fill arrays landed. T=5 is now complete on
> every benchmark and T=9 GSM8K is in. Two numbers moved enough to change what
> the reply can claim, both in the conservative direction:
>
> * **T=5 MATH-500 fell** from 0.0269 (the 384-document partial) to **0.0260**
>   on the full 500, which puts it *below* T=3 (0.0274). MATH-500 is no longer
>   monotone in T, and T=5 there is no longer significant (p = 0.065).
> * **T=9 GSM8K is flat against T=7** — pass@1 +0.0004, pass@8 +0.00005. The
>   GSM8K gain saturates at T=7 rather than continuing to grow.
>
> Four T=9 shards died of CUDA OOM, so T=9 MATH-500 and HumanEval are still
> incomplete. See *Outstanding runs*.

## GSM8K (8-shot, 1319 documents) — all five checkpoints complete

| Model | pass@1 | pass@2 | pass@4 | pass@8 | maj@8 | exact_match |
|---|---|---|---|---|---|---|
| Baseline (266M, no loop) | 0.0177 | 0.0341 | 0.0633 | 0.1109 | 0.0182 | 0.0197 |
| LoopMTP T=3 | 0.0210 | 0.0400 | 0.0732 | 0.1269 | 0.0174 | 0.0174 |
| LoopMTP T=5 | 0.0235 | 0.0446 | 0.0812 | 0.1388 | 0.0227 | 0.0243 |
| LoopMTP T=7 | 0.0265 | 0.0502 | 0.0908 | 0.1538 | 0.0273 | 0.0371 |
| LoopMTP T=9 | 0.0269 | 0.0508 | 0.0915 | 0.1538 | 0.0311 | 0.0197 |

pass@k rises monotonically with recurrence depth at every k **up to T=7, then
saturates**. T=9 minus T=7 is +0.0003 at pass@1 and +0.00005 at pass@8 — far
inside the bootstrap CI half-width (~0.003 and ~0.016 respectively), so T=7 and
T=9 are indistinguishable here. This is the useful framing for the reply: the
benefit is real and grows with depth over the range the paper sweeps, and it
plateaus rather than growing without bound. Do not present T=9 as a further
gain.

Two metric caveats, both of which look like model differences and are not:

* `exact_match_flex` is 0.0000 for every model on GSM8K, including the
  baseline. That is an extraction artefact of the flex matcher on this task, so
  report `exact_match` instead.
* `exact_match` is numerically identical to `maj@1` in every row — it is the
  correctness of a *single* sampled draw, not a 16-sample statistic. That is why
  it wanders non-monotonically (T=9's 0.0197 vs T=7's 0.0371) while pass@k does
  not. Quote pass@k or maj@8; do not read the exact_match column as a T trend.

## MATH-500 (minerva_math_500, 4-shot, 500 documents)

| Model | pass@1 | pass@2 | pass@4 | pass@8 | maj@8 | exact_match_flex |
|---|---|---|---|---|---|---|
| Baseline (266M, no loop) | 0.0224 | 0.0411 | 0.0719 | 0.1173 | 0.0360 | 0.0300 |
| LoopMTP T=3 | 0.0274 | 0.0506 | 0.0898 | 0.1490 | 0.0440 | 0.0260 |
| LoopMTP T=5 | 0.0260 | 0.0476 | 0.0830 | 0.1359 | 0.0360 | 0.0260 |
| LoopMTP T=7 | 0.0294 | 0.0542 | 0.0950 | 0.1560 | 0.0480 | 0.0260 |
| LoopMTP T=9 | — | — | — | — | — | — |

**The T=5 row is the corrected one.** The 384-document partial in the previous
version of this file read 0.0269 / 0.1423; on the full 500 it is 0.0260 /
0.1359. Every LoopMTP depth still beats the baseline, but the ordering within
LoopMTP is **not** monotone: T=3 > T=5 at every k. Only T=7 is individually
significant here (see below). For the reply, claim "all recurrent depths beat
the baseline on MATH-500, with T=7 strongest" and do not claim a monotone trend
on this benchmark.

T=9 covers 164 of 500 documents and is not in the table; its partial number
appears in the significance section flagged, and must not be quoted.

## HumanEval (codex_humaneval:3shot, 164 documents)

| Model | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| Baseline (266M, no loop) | 0.0011 | 0.0022 | 0.0043 | 0.0077 |
| LoopMTP T=3 | 0.0019 | 0.0037 | 0.0070 | 0.0124 |
| LoopMTP T=5 | 0.0023 | 0.0043 | 0.0075 | 0.0120 |
| LoopMTP T=7 | 0.0065 | 0.0109 | 0.0161 | 0.0207 |
| LoopMTP T=9 | — | — | — | — |

T=5 is now merged over all 164 documents. Absolute numbers are at the floor —
pass@1 = 0.0011 on the baseline is roughly "one passing sample out of
164 x 16" — which is exactly the floor effect the reply's W2 answer predicts
for a 266M model at this token budget. T=3 and T=5 are within noise of each
other and cross at pass@8 (0.0124 vs 0.0120). Quote this benchmark as
directional at most; the significance section is the reason not to lean on it
at all.

## MBPP (mbpp:3shot)

Not run for any checkpoint, and still blocked — unchanged from the previous
version of this file. The base config `mbpp:3shot::olmo3:n32` sets
`"compute_gold_bpb": true` (HumanEval's does not), which makes every request
`generate_until_and_loglikelihood` instead of `generate_until`.
`olmes_evaluator.py` implements that request type as a stub that returns
`self.loglikelihood_verbose(requests)` and never generates, so the result rows
carry no `model_resps` and the code metric raises `KeyError: 'model_resps'`.
That is our stub, not an OLMES bug, and it is why the 10 failed jobs of
57979066 died after 4.5 minutes having run only a loglikelihood pass.

One-line fix when it is wanted: drop `compute_gold_bpb` in
`_register_sampled`/`_register_greedy` in `passk_tasks.py`. The paper already
reports code BPB from `modalities:base_easy:code_bpb`, so the pass@k run has no
use for gold BPB. Left unapplied deliberately — MBPP is excluded from the
gap-fill list.

## Status

| Model | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| Baseline | complete | complete | complete | missing |
| T=3 | complete | complete | complete | missing |
| T=5 | complete | complete | complete | missing |
| T=7 | complete | complete | complete | missing |
| T=9 | complete | **partial 164/500** | **missing 0/164** | missing |

Every cell marked complete has been checked by reading `num_instances` back out
of the merged file and comparing it to the benchmark's document count
(GSM8K 1319, MATH-500 500, HumanEval 164), not by trusting `--require-complete`.

### Outstanding runs — the T=9 OOMs

Gap-fill ran as two arrays: `58226798` (T=5, indices 0-3, all COMPLETED) and
`58226318` (T=9, indices 4-19). Of the T=9 half, the seven GSM8K shards all
completed, and **four shards died of `torch.OutOfMemoryError`**:

| Array idx | Shard | Elapsed | Failed allocation |
|---|---|---|---|
| 12 | MATH-500 1/5 | 10.2 h | 18.05 GiB |
| 14 | MATH-500 3/5 | 10.8 h | 15.67 GiB |
| 15 | MATH-500 4/5 | 11.2 h | 17.32 GiB |
| 17 | HumanEval 1/4 | 15.2 h | 12.11 GiB |

All four died in the same place: `lm_head` inside `_get_logits`. The cause is
structural, not a bad node. `_generate_batch` in `olmes_evaluator.py` keeps no
KV cache — each decoding step re-runs the whole prefix and materialises logits
of shape `[rows_alive, seq_len, vocab]`, so the allocation *grows as generation
proceeds*. Job 12 got 94% of the way through a chunk (960/1024 steps) before it
blew up. T=9 is what makes this fatal rather than merely wasteful: nine
recurrences of retained activations leave only ~10-17 GiB of the 64 GiB card
free by the time the sequence is long enough to need a 15+ GiB logits tensor.
The logs also show 17-31 GiB "reserved but unallocated", i.e. heavy
fragmentation on top.

Two independent mitigations, neither applied yet:

* `--batch-size 32` for T=9 only (it is hardcoded to 64 at
  `evaluate_passk.sbatch:231`), which halves `rows_alive` and so halves the
  logits tensor. This is the reliable fix.
* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which addresses the
  fragmentation but not the underlying growth. Cheap to add; not sufficient
  alone.

Four jobs were still running at the time of writing — array 11 (MATH-500 shard
0/5) and 16, 18, 19 (HumanEval shards 0, 2, 3 of 4) — all at ~17.2 h of a
23:59 walltime. Index 17 OOM'd at 15.2 h, so the surviving HumanEval shards are
in the window where the same failure occurs; they may yet die. Assume T=9
MATH-500 and HumanEval need a resubmission at `--batch-size 32` regardless.

### `--require-complete` does not catch a partial merge

`merge_shards.py --require-complete` checks that the shard/chunk *directories*
exist, not that each one holds a `task-*-metrics.json`. A job killed after
`mkdir` and before the write therefore passes the check and yields a silently
partial merge — which is how the T=5 MATH-500 number came out as a
clean-looking 0.0269 that was wrong by 0.0009 in the favourable direction.
Verify `num_instances` against the benchmark's document count before quoting
any number here. `collect_passk_results.py` now does this automatically and
labels any shortfall `partial`.

## Significance (paired bootstrap)

`../passk_bootstrap.py`, 10,000 replicates, seed 0. Each replicate resamples
documents with replacement and scores **both** models on the same resampled set,
so the "some problems are just hard" variance cancels. The parenthesised second
interval additionally re-draws each document's 16 samples, adding generation
noise on top of document noise; it is the conservative reading. `p` is one-sided:
the fraction of replicates in which the improvement vanished. Raw numbers in
`bootstrap.json` (44 comparisons).

Differences vs the 266M baseline, pass@1 and pass@8:

| Benchmark | Model | pass@1 diff | 95% CI | p | pass@8 diff | 95% CI | p |
|---|---|---|---|---|---|---|---|
| GSM8K | T=3 | +0.0033 | [+0.0004, +0.0063] | 0.0133 | +0.0160 | [+0.0005, +0.0317] | 0.0212 |
| GSM8K | T=5 | +0.0058 | [+0.0027, +0.0089] | 0.0001 | +0.0279 | [+0.0121, +0.0438] | <0.0001 |
| GSM8K | T=7 | +0.0088 | [+0.0055, +0.0122] | <0.0001 | +0.0429 | [+0.0261, +0.0597] | <0.0001 |
| GSM8K | T=9 | +0.0091 | [+0.0060, +0.0124] | <0.0001 | +0.0430 | [+0.0269, +0.0592] | <0.0001 |
| MATH-500 | T=3 | +0.0050 | [-0.0003, +0.0102] | 0.0316 | +0.0317 | [+0.0064, +0.0570] | 0.0067 |
| MATH-500 | T=5 | +0.0036 | [-0.0009, +0.0084] | 0.0651 | +0.0186 | [-0.0039, +0.0418] | 0.0579 |
| MATH-500 | T=7 | +0.0070 | [+0.0019, +0.0123] | 0.0041 | +0.0387 | [+0.0147, +0.0633] | 0.0006 |
| MATH-500 | T=9 *(164 docs — do not quote)* | +0.0076 | [-0.0030, +0.0194] | 0.0832 | +0.0397 | [-0.0033, +0.0841] | 0.0364 |
| HumanEval | T=3 | +0.0008 | [-0.0008, +0.0027] | 0.2886 | +0.0047 | [-0.0061, +0.0185] | 0.2886 |
| HumanEval | T=5 | +0.0011 | [-0.0019, +0.0053] | 0.3202 | +0.0042 | [-0.0138, +0.0237] | 0.3400 |
| HumanEval | T=7 | +0.0053 | [+0.0000, +0.0133] | 0.0342 | +0.0129 | [-0.0030, +0.0337] | 0.0742 |

**What is safe to claim.**

* **GSM8K T=5, T=7 and T=9** are the strong results: significant at every k, and
  they survive the sample-resampling check comfortably (nested p <= 0.0016,
  <= 0.0001 and <= 0.0001 respectively). These carry the reply. Note that T=9's
  advantage over the baseline is statistically the same as T=7's (+0.0091 vs
  +0.0088 at pass@1) — cite it as evidence that the effect saturates, not as a
  bigger effect.
* **MATH-500 T=7** likewise (p <= 0.0041 document-level, <= 0.0226 nested).
* **GSM8K T=3 and MATH-500 T=3** are significant on document noise alone but sit
  on the 0.05 boundary once sampling noise is added (GSM8K T=3 pass@8: p=0.0212
  -> 0.0516; MATH-500 T=3 pass@1: p=0.0316 -> 0.0761). Report the ordering, do
  not call these individually significant.
* **MATH-500 T=5 is not significant** (p = 0.058-0.065 document-level,
  0.11-0.13 nested). This is a change from the previous version of this file,
  which had it flagged only as partial; the completed run does not rescue it.
  The reply should not cite a MATH-500 T=5 gap.
* **HumanEval proves nothing.** T=3 and T=5 are both indistinguishable from the
  baseline (p = 0.29 and p = 0.32-0.34), and T=5 does not separate from T=3.
  Even T=7 fails the nested test at pass@1 (p=0.051) and fails outright at
  pass@8 (p=0.074). At 164 documents and a baseline of roughly one passing
  sample in 164x16, the benchmark has no resolution at this scale — which is
  exactly the floor effect the reply's own A2 paragraph argues for. Quoting it
  as evidence of improvement would hand the reviewer a counter-example.

**Caveats.** The four k values per row are nested views of the same 16 samples,
not independent tests. Across 44 comparisons some of the marginal ones would not
survive a multiple-comparison correction; the GSM8K T=5/T=7/T=9 and MATH-500
T=7 results would. The MATH-500 T=9 row is computed on 164 of 500 documents and
is listed only so it is not silently absent.

## Closing the remaining gaps

What is left is T=9 on MATH-500 and HumanEval, plus MBPP if it is ever wanted.
`src/modalities/sbatch/passk_gapfill.jobs` still holds the original 20-job list;
the T=5 entries (indices 0-3) and the T=9 GSM8K entries (4-10) are now done and
should not be resubmitted. The nine jobs still needed are the T=9 MATH-500 and
HumanEval entries, and they must not be rerun unchanged — at `--batch-size 64`
they will OOM again in the same place. Halve the batch for T=9 first:

```bash
# in evaluate_passk.sbatch:231, for the T=9 checkpoint only
    --batch-size 32 \
```

Chunk-level `_complete_task000.json` markers mean a resubmission recomputes only
what is missing, so the shards that did land (MATH-500 shard 2 and half of
shard 0) are not repeated.

Walltime, separately from the OOMs: the commented plan in
`evaluate_passk.sbatch` runs about 40% optimistic. T=9 GSM8K needed 8.3-9.3 h
per shard at 7-way sharding and fitted comfortably; the T=9 MATH-500 and
HumanEval shards were still running at 17 h of 23:59 when they were not OOMing.
Shard those two at least as hard as the current 5-way and 4-way splits.

## Reproducing

```bash
# 1. generate (array 0-22 for the main sweep; gap-fill via JOBS_LIST)
sbatch src/modalities/sbatch/evaluate_passk.sbatch

# 2. merge each run's shard tree into one all_results.json
python src/modalities/evaluation/merge_shards.py \
    /leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6/<eval_tag>/<run_id>/step_27864/

# 3. gather the merged files into this directory + summary.{json,csv}
python Loop_MTP_paper_exp/collect_passk_results.py

# 4. significance
python Loop_MTP_paper_exp/passk_bootstrap.py --reps 10000 --seed 0
```

Step 3 is `collect_passk_results.py`, added 2026-09-20 — the earlier tables were
built ad hoc and could not be regenerated. It derives each cell's status from
disk (`complete` / `partial` / `unmerged` / `missing`) by comparing the merged
`num_instances` against the benchmark's true size, which is the check
`--require-complete` misses.

`passk_bootstrap.py` was also changed on 2026-09-20: `pass_at_k` now looks the
estimator up in a 17-entry table instead of recomputing `comb()` per document
per replicate. Output is bit-identical (verified against the old implementation
over all 17 possible counts and 5,000 random ones); a full run went from roughly
half an hour to about a minute, which is what makes rerunning it on every merge
practical.

Raw results stay in `benchmarks_v6/passk_*/<run_id>/step_27864/`; this directory
holds one `<model>__<benchmark>.json` per merged run plus `summary.{json,csv}`
and `bootstrap.json`.

| checkpoint | model | W&B |
|---|---|---|
| `2026-07-23__01-35-09_5ede711f63427265` | BASELINE_266M_seed540 | `m0x4lpif` |
| `2026-07-02__02-39-05_f1d2617843ed5124` | 3MTP_align0.01_seed540 | `ofswku5a` |
| `2026-07-02__02-23-06_214654766c13a8e9` | 5MTP_align0.01_seed540 | `v6xhkbsy` |
| `2026-07-03__15-56-33_0f021f0f5a1a9dcd` | 7MTP_align0.05_seed540 | `cup1kxkr` |
| `2026-07-03__16-00-00_14da840436bab578` | 9MTP_align0.15_seed540 | `3uc8vgsu` |
