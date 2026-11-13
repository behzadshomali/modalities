# Rebuttal results

One sub-directory per rebuttal task, holding the evaluation artifacts for that
task's checkpoints and nothing else.

```
rebuttal_results/
  <taskN>/
    <run>.json     # metrics for one checkpoint
    <run>.log      # raw log of the run that produced it
  summary.json     # every checkpoint, collected
  summary.csv
  summary.md       # readable table
```

`<run>` is the config path below `rebuttal/<taskN>/` with `/` replaced by `__`,
so `task11/mathonly/7MTP_noAlign_lastOnly.yaml` becomes
`task11/mathonly__7MTP_noAlign_lastOnly.json`.

## Perplexity

Produced by `../perplexity_rebuttal.py`, sharded over the 4 GPUs of one node by
`../../src/modalities/sbatch/ppl_rebuttal.sbatch`:

```bash
sbatch src/modalities/sbatch/ppl_rebuttal.sbatch                    # everything outstanding
sbatch --export=ALL,PPL_TASK=task5 src/modalities/sbatch/ppl_rebuttal.sbatch
sbatch src/modalities/sbatch/ppl_rebuttal_dbg.sbatch                # cheap runs, dbg queue
python Loop_MTP_paper_exp/collect_rebuttal_results.py               # rebuild the summary
```

`ppl_rebuttal.sbatch` takes one node and shards over its 4 GPUs (6h, `normal`).
`ppl_rebuttal_dbg.sbatch` exists because `boost_qos_dbg` has priority 80 against
`normal`'s 40 and schedules in seconds, but caps at 30 min: it front-loads the
low-recurrence runs, one per GPU, while the big job waits. Cost per batch is
dominated by the K+1 lm_head projections (1024 x 50304 per token, about as much
as all 12 blocks together), so a 9-loop run is roughly 3.7x a 3-loop one and only
the latter fit in 30 minutes.

The protocol is identical to `../perplexity.py` and `../perplexity_expert.py` —
the same cached 5M-token FineWeb-Edu (`sample-10BT`), OpenWebText and
Nemotron-CC-Math buffers in `../.ppl_cache/`, `STREAM_SEED=42`, 2048-token
non-overlapping windows, final checkpoint of each run. Numbers are therefore
directly comparable with the existing logs in `../ppl_logs/`.

For looped models the log also reports per-recurrence perplexity. Index
`combined[0]` is the gated combination and is what the summary table reports;
`recurrence[r]` for r>=1 are the auxiliary heads.

**Read the per-recurrence rows with care.** Every head is scored against the
*next* token, because that is what `perplexity.py` has always done and changing it
would break comparability with `ppl_logs/`. But these runs use
`align_first_head=False`, so the heads are not trained on that target:
`recurrence[1]` gets no alignment loss and no auxiliary CE at all — it is the
attention query that decides the combination — and `recurrence[r]` for r>=2 is
trained to predict t+r, not t+1. So the ladder those rows show (e.g. 4141 -> 430
-> 136 for a T=3 model) is the heads' *next-token* opinion, which is off-target by
construction and should not be read as "later recurrences are better heads". Only
`combined[0]` is scored against the objective it was trained on.

### Checkpoint discovery

Nothing is hardcoded. `perplexity_rebuttal.py` content-hashes every yaml under
`config_files/training/loop_MTP_paper/rebuttal/` and matches it against the
config each run copied into its checkpoint directory, then keeps the runs that
reached their target step. Two step schedules are in play and both are read off
the checkpoint directory name rather than assumed:

| training mix | steps | tokens |
|---|---|---|
| Nemotron-CC + math | 27,868 | 6,848,839,680 |
| math only ("expert") | 27,964 | 6,872,432,640 |

`python ../perplexity_rebuttal.py --list` prints the inventory without touching a
GPU. Re-running skips checkpoints that already have a `.json`, so the sbatch can
simply be resubmitted as the still-training runs finish.

### Claims

Before evaluating a checkpoint a worker takes an `O_EXCL` `<run>.claim` file, so
two jobs never evaluate the same checkpoint even when a resubmitted sbatch
overlaps with one that is still running. The claim records the SLURM job id; if
that job has left the queue the claim is stale and the next worker takes it over,
which is what keeps a walltime-killed dbg worker from silently making later jobs
skip its checkpoint. The claim is released as soon as the result is written.
`--clear-claims` removes them all by hand, and `--only <slug> ...` restricts a run
to named checkpoints.

### Which datasets each run gets

The math-only "expert" runs (task6, task12, and `task11/mathonly/*`) train on
Nemotron-CC-Math alone, so they are additionally scored on the held-out math
shard (`Nemotron-CC-Math-v1_train_4plus_part1.pbin`, not in any training mix) —
the dataset `perplexity_expert.py` uses. Every other run reports FineWeb-Edu and
OpenWebText only, matching `perplexity.py`.

## Tasks

`task3` is the odd one out: it holds pass@k / exact-match downstream evals of the
main-run checkpoints rather than perplexity of a rebuttal config, so it is
produced by `evaluate_passk.sbatch` + `merge_shards.py` and carries its own
`summary.md`. `collect_rebuttal_results.py` skips it.

| task | what it is | configs |
|---|---|---|
| task3 | pass@k / exact-match on GSM8K, MATH-500, HumanEval for the seed540 T sweep — see `task3/summary.md` | main runs, no rebuttal configs |
| task5 | alignment-target ablations at T=3/5/7/9: `alignNextToken`, `alignPermutedHorizon`, `hardMTP` | `rebuttal/task5/` |
| task6 | `9MTP_align0` — zero alignment weight, math-only mix | `rebuttal/task6/` |
| task7 | FLOPs-matched non-looped baseline: 36 blocks x 1 pass, 565M params, matched against the T=3 looped model (12 blocks x 3 recurrences, 260M params) | `rebuttal/task7/` |
| task9 | `noLNS` — loop norm scaling removed, T=3/5/7/9 | `rebuttal/task9/` |
| task10 | `sharedLoopNorm` — norm shared across recurrences, T=3/5/7/9 | `rebuttal/task10/` |
| task11 | no-MTP/no-gate control (`noAlign_lastOnly`) on both data mixes | `rebuttal/task11/` |
| task12 | expert (math-only) seed reruns | `rebuttal/task12/` |
