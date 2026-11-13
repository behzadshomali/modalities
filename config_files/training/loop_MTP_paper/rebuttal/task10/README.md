# Rebuttal task 10 — how much of the result is the loop-specific normalization?

Question this answers: how much each architectural component (loop-specific
normalization, state aggregation) contributes on its own.

This directory covers the **loop-specific normalization** half. The state-aggregation
half is a separate ablation (the WS gate / `ws_gate_ablation_mode` path).

## What the ablation changes

Inside `GroupRecursiveGPT2MTPBlock`, the state carried from iteration `r-1` into
iteration `r` is normalized before it is concatenated with the token embeddings and
projected back to `n_embd`:

```python
# GroupRecursiveGPT2MTPBlock._recurrence_step
if self.use_per_iter_norms:
    prev_iter_embd = self.prev_iter_embd_norm[step_idx](prev_iter_embd)   # main runs
else:
    prev_iter_embd = self.prev_iter_embd_norm(prev_iter_embd)             # this ablation
```

`use_per_iter_norms: true` (the main runs) builds
`nn.ModuleList([nn.LayerNorm(norm_dim) for _ in range(max_recurrence)])`, i.e. **one
LayerNorm per loop iteration**, each free to learn its own gain/bias for the statistics
that iteration actually sees. `use_per_iter_norms: false` builds a **single shared
`nn.LayerNorm`** that every iteration reuses — the ordinary weight-tied-across-time
recurrent setup.

Everything else (data, seed 42, 27,868 steps, LR schedule, optimizer, gating,
`hidden_state_alignment_weight`, model shape, LNS) is copied verbatim from the
corresponding reference config in `../`, so the diff is one flag plus the W&B identity.

| config | `L` | `use_per_iter_norms` | align weight | reference |
|---|---|---|---|---|
| `5MTP_sharedLoopNorm.yaml` | 5 | **false** | 0.01 | `../5MTP_align0.01.yaml` |
| `9MTP_sharedLoopNorm.yaml` | 9 | **false** | 0.15 | `../9MTP_align0.15.yaml` |

## Why this flag alone is the right knob

`use_per_iter_norms` is the only per-iteration norm active in the main runs. The sibling
flag `use_per_iter_norms_tokens_embds` (which would per-iteration-ize `embd_norm` on the
token embeddings) is already `false` in the reference configs, so `embd_norm` is shared
there too and needs no change. Nothing else in the block is indexed by `step_idx`.

Note this is *not* the same ablation as task 9: task 9 removes the **LNS residual-branch
scaling** (`use_LNS`), which is a fixed scalar multiply on the residual stream. Task 10
keeps LNS exactly as in the main runs and only unties the loop LayerNorms' parameters.

## Parameter count

Untying costs `(L-1)` extra LayerNorms of `norm_dim = n_embd + 1 = 1025` (the `+1` is
the recurrence-step feature concatenated when `use_recurrence_embedding: true`), i.e.
`2 * 1025 = 2050` params each. Measured by building both models:

| | main run | ablation | delta |
|---|---|---|---|
| L=5 | 260,355,856 (5 norms) | 260,347,656 (1 norm) | **-8,200 (-0.0031%)** |
| L=9 | 260,368,156 (9 norms) | 260,351,756 (1 norm) | **-16,400 (-0.0063%)** |

That is well under 0.01%, and the FLOPs are identical (the same number of LayerNorm
applications runs either way — only their parameters are shared). A loss difference is
therefore attributable to the untying, not to capacity.

## Code verification

No config in the repo had ever set `use_per_iter_norms: false` before this task (257
configs set it to `true`, 0 to `false`), so the branch was exercised end to end before
submitting. All four configs (both references, both ablations) were built through the
real `ComponentFactory` and run forward + backward on CPU. Every check passed for both
k=5 and k=9:

- the module is a single `nn.LayerNorm`, contributing **2** state-dict entries instead
  of `2L` (`prev_iter_embd_norm.weight` / `.bias` instead of `.0.weight` ... `.{L-1}.bias`);
- the forward returns finite `logits` `(1, 16, 50304)` and a finite
  `each_recurrence_logits` stack of **L+1** entries — index 0 is the combined/aggregated
  output, then one per iteration — i.e. the aggregation path is untouched;
- after backward, the shared norm's weight *and* bias both carry non-zero finite
  gradients (they receive gradient from all L iterations, as intended);
- the parameter names still contain `.prev_iter_embd_norm`, so the optimizer's
  `weight_decay_groups_excluded: [embedding, layernorm, pytorch_rms_norm]` still excludes
  them from weight decay. That matching is by substring against the `layernorm` group's
  `.prev_iter_embd_norm` entry, so it holds for both the tied and untied naming.

## Caveat worth stating in the rebuttal

Per-iteration norms are the only thing that lets the block treat iteration `r` differently
at the normalization stage; the recurrence embedding still tells it which iteration it is
on, so the shared-norm model is not blind to loop depth. If the degradation is small, the
honest reading is "loop depth is mostly carried by the recurrence embedding and the
gating, not by untied norm statistics", not "normalization does not matter".

## Running

```bash
src/modalities/sbatch/submit_task10.sh        # both runs (k=5, k=9)
src/modalities/sbatch/submit_task10.sh 9      # only k=9
DRY_RUN=1 src/modalities/sbatch/submit_task10.sh   # print sbatch commands, submit nothing
```

`--nodes` must stay at 30: `num_target_tokens` (6,848,839,680) is exactly
27,868 x 2048 x 120 GPUs, and any other node count trips
`enforce_tokens_per_step_consistency` at startup.

W&B: project `loop_MTP_paper`, tags `rebuttal` + `task10` + `shared_loop_norm` + `{5,9}loop`.
