# Rebuttal task 9 — how much of the result is the LNS residual scaling?

The main runs scale the *normalized* input of every residual branch by an LNS factor
before it enters attention / MLP:

```python
# GPT2Block.forward
x = self.attention_norm(x); x = self._lns_getter() * x; x = residual + self.attn(x)
x = self.ffn_norm(x);       x = self._lns_getter() * x; x = residual + self.mlp(x)
```

For the looped MTP block that factor is the constant `1/L` (`use_loop_lns: true`,
`L = recurrent_blocks_max_recurrences`), which keeps the residual stream from growing
with the number of recurrences. These runs remove the scaling entirely: every block
multiplies by `1.0`, i.e. the plain unscaled residual stream.

Everything else (data, seed 42, 27,868 steps, LR schedule, optimizer, gating,
`hidden_state_alignment_weight`, model shape) is copied verbatim from the corresponding
reference config in `../`, so the diff is two flags plus the W&B identity.

| config | `L` | `use_LNS` | `use_loop_lns` | align weight | reference |
|---|---|---|---|---|---|
| `5MTP_noLNS.yaml` | 5 | **false** | false | 0.01 | `../5MTP_align0.01.yaml` |
| `9MTP_noLNS.yaml` | 9 | **false** | false | 0.15 | `../9MTP_align0.15.yaml` |

## Which flag actually does the work

`use_LNS` is the master switch — with it `false`, **both** scale-factor getters return
`1.0` regardless of `use_loop_lns`, so `use_loop_lns` is inert here:

```python
def get_LNS_factor(self):                       # standard blocks
    if not self.use_LNS: return 1.0
    return 1.0 / (self.get_processed_layers_cnt() + 1)

loop_lns_getter = lambda _f=loop_factor: _f if self.use_LNS else 1.0   # looped MTP blocks
```

`use_loop_lns: false` is set alongside it only so the config reads unambiguously. Note
that it is *not* an alternative way to run this ablation: with `use_LNS: true` and
`use_loop_lns: false`, the looped blocks would fall back to the depth-accumulating
`1/(n+1)` factor, which is a different scaling, not the absence of one.

This was verified by building both configs and reading back the factor every block
applies (`{1.0}` for these two, `{0.2, 1.0, 0.5, ...}` for the reference).

## Caveat worth stating in the rebuttal

Removing LNS changes the residual-stream scale, which interacts with the learning rate;
`max_lr` is deliberately left at the reference value (0.0019) so the comparison is
single-variable. A degradation therefore shows "LNS matters *at the LR tuned for the
main runs*", not "no unscaled model can reach this loss". If a reviewer presses on it,
that is the honest framing.

## Running

```bash
src/modalities/sbatch/submit_task9.sh        # both runs (k=5, k=9)
src/modalities/sbatch/submit_task9.sh 9      # only k=9
DRY_RUN=1 src/modalities/sbatch/submit_task9.sh   # print sbatch commands, submit nothing
```

`--nodes` must stay at 30: `num_target_tokens` (6,848,839,680) is exactly
27,868 x 2048 x 120 GPUs, and any other node count trips
`enforce_tokens_per_step_consistency` at startup.

W&B: project `loop_MTP_paper`, tags `rebuttal` + `task9` + `no_lns` + `{5,9}loop`.
