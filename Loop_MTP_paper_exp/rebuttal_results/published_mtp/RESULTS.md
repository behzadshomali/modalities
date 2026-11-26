# Resubmission results: published-MTP baselines, seeds, ponder, scaling

Status as of 2026-11-26. All runs below are trained and evaluated, except as noted here.

- **Stage D** (LoopMTP align 0.01 + DeepSeek-MTP λ0.3, T=5, 3 seeds) finished training on 2026-11-26 as job 65229635 (about 4 h per run). Its BPB jobs (65268045-47) are pending, so there are no results yet.
- **Stage S** (DS λ0.3 and TOP λ0.1 at **1B, T=7, 30% budget**, gate backbone; job 65233113) **crashed at its first evaluation**, after 5 minutes. On 256 ranks with test batch 8 and drop_last, the SMALL_EVAL set (fewer than 2048 samples) gave every rank 0 batches (KeyError NUM_SAMPLES). It is fixed in `gen_stage_s.py` with test batch 4, which keeps the sweep's 1024 eval samples. It needs resubmitting. It will be compared with the 1B LoopMTP λ0.05 30%-sweep run (BPB 0.7021), with λ taken from the 266M T=5 winners and no 1B tuning.

**Metric.** 16-task average BPB from `benchmarks_v4`; lower is better. The 16 tasks are 7 Minerva-math, 2 code (HumanEval, MBPP) and 7 other (ARC-E/C, HellaSwag, WinoGrande, SocialIQA, PIQA, LAMBADA). Each run is scored at its final checkpoint.
- Per-run numbers, including the math/code/other breakdown and W&B IDs, are in [bpb_runs.csv](bpb_runs.csv).
- To regenerate them on the cluster, run `python collect_bpb.py`.
- Configs are in `config_files/training/loop_MTP_paper/published_mtp/` (generator `gen_configs.py`, one directory per stage).

**Methods.**
- **LoopMTP**: our alignment loss. It adds 0 params and about 0 FLOPs.
- **DS**: the DeepSeek-V3 MTP module (D=1). It adds 15M params and +7.1% / +5.2% / +4.0% FLOPs at T=5/7/9.
- **TOP**: Token Order Prediction. It adds a 51.5M head used only in training, and +5.4% / +3.9% / +3.0% FLOPs.
- **no-aux**: the loop + gate model with no auxiliary loss.

Every model shares the same data (one epoch, 27,864 steps at 266M), batch, LR, schedule and ponder term. Only each method's own λ was tuned.

## Headline tables

### 266M, T=5, gate backbone (3 seeds: 42 / 540 / 3812)
| Method | s42 | s540 | s3812 | mean | Δ vs LoopMTP |
|---|---|---|---|---|---|
| LoopMTP (align 0.01) | 0.7960 | 0.8016 | 0.7991 | **0.7989** | — |
| DS λ0.3 | 0.7957 | 0.7883 | 0.7947 | **0.7929** | −0.0060 |
| TOP λ0.1 | 0.7957 | 0.7920 | 0.7933 | **0.7937** | −0.0052 |
| no-aux | 0.8025 | – | – | – | +0.0036 (s42) |

The paired per-seed Δ (MTP − LoopMTP) is −0.0003 / −0.0133 / −0.0044 for DS (t = −1.6) and −0.0003 / −0.0096 / −0.0058 for TOP (t = −1.9).
- **At T=5, published MTP is about 0.005 BPB better than LoopMTP**, at a parameter and FLOP cost.
- Caveat: DS λ0.3 was selected on the seed-42 BPB, so only seeds 540 and 3812 are fresh tests.

### 266M, T=9, gate backbone
| Method | s42 | s540 | s3812 | mean |
|---|---|---|---|---|
| LoopMTP (align 0.15) | 0.7962 | 0.8038 | 0.7942 | **0.7981** |
| no-aux | 0.7990 | 0.8067 / 0.8035* | 0.8130 | 0.8062 / 0.8052* |
| DS λ0.1 | 0.8019 | – | – | – |
| TOP λ0.1 | 0.8039 | 0.7975 | – | 0.8007 |

\*The s540 no-aux run was accidentally trained twice with the same seed. Its run-to-run nondeterminism is about 0.003 BPB (0.012 train CE).
- Paired Δ (LoopMTP − no-aux), using the better copy: −0.0028 / +0.0003 / −0.0188, mean −0.007.
- LoopMTP is **better or tied at every seed**, and its seed spread is lower (0.0096 vs 0.014).
- Iso-FLOP LoopMTP (extra steps on repeated data) scores 0.8009 against DS and 0.8052 against TOP. That is parity at best, so report the base-budget comparison.

### Depth trend, LoopMTP 3-seed mean (gate backbone, 266M)
| T | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| LoopMTP | 0.8106 | 0.7989 | 0.7953 | 0.7981 |
| no-ponder (s42) | 0.8134 | 0.8003 | 0.7997 | 0.7976 |

Removing the ponder term is neutral to slightly worse, so it stays in the method and this table goes to the appendix.

### Scaling (full budget, single seed; LoopMTP vs the loop baseline without alignment, "lastOnly")
| Scale | T | lastOnly | LoopMTP (align 0.05) | Δ |
|---|---|---|---|---|
| 600M | 3 | 0.7144 | 0.7144 | 0.0000 |
| 600M | 7 | 0.7044 | 0.6953 | −0.0091 |
| 1B | 3 | 0.6608 | 0.6592 | −0.0016 |
| 1B | 7 | 0.6466 | 0.6405 | −0.0061 (better on 14/16 tasks) |

The 600M dense baseline scores 0.7518. **The LoopMTP gain grows with T at both scales.**

### Other cells (single seed, s42)
- **Last-only T=5:** none 0.8042; LoopMTP align 0.7990; DS λ0.1 0.7987; TOP λ0.1 0.7996. All three auxiliary losses perform at the same level.
- **Dense:** plain 0.8536 (s540: 0.8517); DS λ0.05 / 0.1 / 0.2 / 0.3 = 0.8502 / 0.8512 / 0.8478 / 0.8485; TOP λ0.05 / 0.1 / 0.3 / 1 = 0.8535 / 0.8535 / 0.8501 / 0.8549. Published MTP has roughly no effect on dense models.
- **Dense LR check (0.5× / 1× / 2×):** plain 0.8609 / 0.8536 / 0.8629; DS λ0.1 0.8612 / 0.8512 / 0.8552. 1× is best, so the shared recipe is not biased against dense.
- **T=5 gate λ grids (s42):** DS 0.05 / 0.1 / 0.2 / 0.3 = 0.7960 / 0.8002 / 0.7998 / 0.7957; TOP 0.05 / 0.1 / 0.3 / 1 = 0.8006 / 0.7957 / 0.7979 / 0.8013. Both grids are non-monotone, so single-seed noise is about 0.004.

## Tuning budget (for the appendix table)
- **LoopMTP:** λ_align sweep over 6 values (from the original paper).
- **DS:** λ ∈ {0.05, 0.1, 0.2, 0.3} on gate and dense, plus an LR check.
- **TOP:** λ ∈ {0.05, 0.1, 0.3, 1} on gate and dense. Any window W ≥ 64 gives the same result, so the window sweep was dropped.

## Noise
- Same-seed reruns differ by 0.007–0.012 in train CE and about 0.003 in BPB.
- Seed spread is about 0.006 BPB at T=5 and about 0.01 at T=9.
- **Single-seed differences below about 0.005 BPB should not be claimed.**

## Suggested framing (agreed 11-20, revised 11-23)
1. The effect depends on depth. At shallow T=5, a separate MTP head (DS/TOP) helps by about 0.005 BPB, at +15–51M params and +4–7% FLOPs. At T=9 those heads stop helping (s42: DS 0.8019 and TOP 0.8039, vs no-aux 0.7990). LoopMTP helps there, at zero extra cost, and lowers seed variance.
2. Scaling: the LoopMTP gain grows with T at 600M and at 1B.
3. Drop the claims "parity with DS/TOP at T5" and "wins at every seed".
4. Stage D (LoopMTP + DS, T=5, 3 seeds) decides whether we can say the two are complementary. The test is whether the combination beats DS alone (mean 0.7929).
