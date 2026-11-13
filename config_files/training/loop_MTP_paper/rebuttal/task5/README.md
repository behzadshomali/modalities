# Rebuttal task 5 — what is the alignment loss actually buying?

The main runs align recurrence iteration `r` to the LM-head embedding row of token
`x_{t+r+1}` (`hidden_state_alignment_weight > 0`, `alignment_schedule: shifted`).
With `align_first_head: false`, `r1` is unsupervised (it is the attention query) and the
trained pairs are `combined -> t+1` and `r2..rK -> t+2..t+K`.

These three controls each break exactly one property of that objective. Everything else
(data, seed 42, 27,868 steps, LR schedule, optimizer, gating, model shape) is copied
verbatim from the corresponding reference config in `../`.

| variant | `mtp_lambda` | `hidden_state_alignment_weight` | `alignment_schedule` | `need_mtp_logits` | question it answers |
|---|---|---|---|---|---|
| `*_hardMTP` | per-k (0.01/0.01/0.05/0.15) | 0 | shifted (unused) | **true** | soft alignment vs. hard MTP — does the vocab projection matter? |
| `*_alignNextToken` | 0 | per-k | `next_token` | false | is it intermediate supervision per se, rather than the multi-token horizon? |
| `*_alignPermutedHorizon` | 0 | per-k | `permuted` | false | does the *monotone* iteration→horizon assignment matter, or just the set of horizons? |

Per-k weights follow the reference configs: `3MTP_align0.01`, `5MTP_align0.01`,
`7MTP_align0.05`, `9MTP_align0.15`.

## Variant notes

**`hardMTP`** replaces the cosine pull towards embedding rows with a real cross-entropy on
`r2..rK` through the LM head, targeting `t+2..t+K`. Two settings are load-bearing:

- `need_mtp_logits: true` on the model. With it `false` (the reference configs' value,
  correct there because `mtp_lambda: 0`) the model fills `each_recurrence_logits[1..K]`
  with a `-1000` constant, and the CE would train against garbage. See
  `gpt2_model.py` in the `else` branch after `if self.need_mtp_logits:`.
- `detach_lm_head_for_mtp: true`, so the MTP CE does not update `lm_head`/`lm_head_norm`.
  This matches the alignment loss, which reads the LM-head weights under `torch.no_grad()`.
  Without it the two arms would differ in more than just the vocab projection.

`mtp_lambda` is set numerically equal to the alignment weight the same k used. Note these
scale different quantities — CE in nats vs. cosine distance in [0, 2] — so the arms are
matched by *name*, not by gradient magnitude. If a reviewer presses on that, the honest
framing is "same coefficient, different loss", not "equal-strength auxiliary losses".

**`alignPermutedHorizon`** draws a fresh permutation of the offsets `{1..K-1}` on every
loss call, so each horizon is still supervised exactly once per batch — only the
assignment to iterations is scrambled. `r1` stays unsupervised, as in the main runs.
The permutation comes from a CPU `torch.Generator` seeded with
`alignment_permutation_seed` (42), so it is identical on every rank and reproducible.

## Running

```bash
# per-k walltimes, all 12 runs
src/modalities/sbatch/submit_task5.sh

# a subset
src/modalities/sbatch/submit_task5.sh 3 9
VARIANTS=1,2 src/modalities/sbatch/submit_task5.sh 9
```

W&B: project `loop_MTP_paper`, tags `rebuttal` + `task5` + the variant tag.
