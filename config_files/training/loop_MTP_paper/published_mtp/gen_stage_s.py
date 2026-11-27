"""Stage S: published-MTP baselines at 1B, T=7, 30% budget (DeepSeek-MTP and TOP).

Head-to-head with the 1B scaling sweep's LoopMTP T=7 λ_align=0.05 run at the same 30% budget
(15,666 steps, BPB 0.7021). Each config is derived from that run's config,
../scaling/sweep_30pct/1B/7MTP_align0.05.yaml, by the same text substitutions gen_configs.loop_config
applies at 266M:
- hidden_state_alignment_weight 0.05 -> 0 (no LoopMTP alignment), plus aux_mtp_weight / aux_top_window
- aux_mtp_type on the model. The gate row: the MTP input is the gated combined output z, as in
  the 266M "gate" rows.

λ comes from the 266M T=5 gate grids, confirmed on 3 seeds: DeepSeek 0.3, TOP 0.1. There is no
1B λ tuning (noted in the tuning-budget table).

Layout: one 128-node bprod job (bprod needs >= 65 nodes), 2 lanes of 64 nodes. The global batch
stays at 524,288 tokens/step: 256 GPUs x mbs 1 x gas 1, instead of the sweep's 128 GPUs x gas 2.
The queue runner cannot resume, so each run has to finish within one 24 h allocation.

Warmstart: stage_s/warmstart/*.yaml apply the same substitutions to the sweep's warmstart
counterpart (../scaling/warmstart/sweep_30pct/1B/7MTP_align0.05.yaml), which differs only in the resume
plumbing (training_progress from the checkpoint path, DCP app_state, scheduler last_epoch). Run them with
src/modalities/sbatch/warmstart_pubmtp_single.sbatch. Added after the DeepSeek run hung twice (65282427,
65303713 at step ~6230; resumed from its step-5968 checkpoint).

Usage: python gen_stage_s.py   (writes stage_s/*.yaml, stage_s/warmstart/*.yaml, stage_s/queue.txt and smoke/1B_*.yaml)
"""

from pathlib import Path

from gen_configs import _fmt, _sub

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "scaling" / "sweep_30pct" / "1B" / "7MTP_align0.05.yaml"
WARM_BASE = HERE.parent / "scaling" / "warmstart" / "sweep_30pct" / "1B" / "7MTP_align0.05.yaml"
LAMBDAS = {"deepseek": 0.3, "top": 0.1}
TOP_WINDOW = 4096
# Hour estimate for the queue runner: the 32-node segments ran about 560 steps/h, so 15,666
# steps take about 28 h at 32 nodes. At 64 nodes that is about 14 h if scaling were linear,
# plus the aux head. 20 h leaves room for sublinear scaling and still fits the 24 h wall.
HOURS = 20
GAS_LINE = "    gradient_accumulation_steps: 2 # StepLaw batch: 2048*128*1*2 = 524,288 tokens/step (32 nodes)"


def config(method: str, lam: float, gas: int = 1, base: Path = BASE) -> str:
    t = base.read_text()
    t = _sub(t, "    hidden_state_alignment_weight: 0.05\n",
             "    hidden_state_alignment_weight: 0  # published-MTP baseline: no LoopMTP alignment\n"
             f"    aux_mtp_weight: {_fmt(lam)}  # published-MTP baseline ({method})\n"
             f"    aux_top_window: {TOP_WINDOW}\n")
    t = _sub(t, "    need_mtp_logits: false\n", f"    need_mtp_logits: false\n    aux_mtp_type: {method}\n")
    t = _sub(t, GAS_LINE,
             f"    gradient_accumulation_steps: {gas} # StepLaw batch: 2048*256*1*1 = 524,288 tokens/step (64 nodes)")
    # The SMALL_EVAL test set has fewer than 2048 samples. With drop_last and 256 ranks x batch 8, every
    # rank got 0 eval batches, and the first evaluation crashed (KeyError NUM_SAMPLES, job 65233113).
    # Batch 4 x 256 ranks = 1024 samples per evaluation, the same as the sweep's 8 x 128.
    t = _sub(t, "        batch_size: 8\n", "        batch_size: 4  # 256 ranks; keeps the sweep's 1024 eval samples\n")
    t = _sub(t, "    experiment_id: SCALING_sweep30_1B_WD",
             f"    experiment_id: SCALING_sweep30_1B_PUBMTP_{method}_gate_lam{_fmt(lam)}_WD")
    t = _sub(t, "    tags: [scaling, 1B, sweep, 7loop]", f"    tags: [scaling, 1B, sweep, 7loop, published_mtp, {method}]")
    return t


def smoke(text: str, steps: int = 40) -> str:
    """One debug node (4 GPUs), mbs 1, gas 1: checkpoint and evaluate every 20 steps."""
    t = _sub(text, "    num_target_tokens: 8_213_495_808", f"    num_target_tokens: {2048 * 4 * steps}")
    t = _sub(t, "    evaluation_interval_in_steps: 2611", "    evaluation_interval_in_steps: 20")
    t = _sub(t, "    checkpointing_interval_in_steps: 373", "    checkpointing_interval_in_steps: 20")
    return _sub(t, "    training_log_interval_in_steps: 10", "    training_log_interval_in_steps: 5")


def main() -> None:
    out = HERE / "stage_s"
    out.mkdir(exist_ok=True)
    (out / "warmstart").mkdir(exist_ok=True)
    queue = []
    for method, lam in LAMBDAS.items():
        name = f"1B_7MTP_gate_{method}_lam{_fmt(lam)}_30pct"
        text = config(method, lam)
        (out / f"{name}.yaml").write_text(text)
        (HERE / "smoke" / f"{name}.yaml").write_text(smoke(text))
        (out / "warmstart" / f"{name}.yaml").write_text(config(method, lam, base=WARM_BASE))
        queue.append(f"{out / name}.yaml {HOURS}")
        print(f"stage_s/{name}.yaml  smoke/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


if __name__ == "__main__":
    main()
