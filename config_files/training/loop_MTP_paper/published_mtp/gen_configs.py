"""Generate the published-MTP baseline configs (DeepSeek-V3 MTP, TOP) for the resubmission.

Edit this generator, not the YAMLs. Every config is derived from one of two reference configs,
by text substitutions that must each match exactly once:

- dense: ../multiple_seeds/BASELINE_266M_seed540.yaml with seed 42 (the paper's non-looped
  recipe: WD 0.1, LR 1.9e-3, 6.85B tokens)
- looped T=5: ../rebuttal/5MTP_align0.01.yaml (LoopMTP T=5, seed 42), with
  hidden_state_alignment_weight 0. The "lastonly" row also sets ws_gate_ablation_mode
  last_only (MTP input = x^(T)); the "gate" row keeps the learned gate (MTP input = gated z).

Existing no-MTP references with the same recipe: dense seed 42 (Table 1), loop+gate g3klydul,
loop last-only a3jj3350 / xan93gz4.

Usage: python gen_configs.py   (writes stage_a1/*.yaml next to this file)
"""

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DENSE_BASE = ROOT / "multiple_seeds" / "BASELINE_266M_seed540.yaml"
LOOP_T5_BASE = ROOT / "rebuttal" / "5MTP_align0.01.yaml"
# LoopMTP paper configs (seed 42) per depth T, with each T's tuned alignment weight.
LOOP_BASES = {5: (LOOP_T5_BASE, "0.01"), 9: (ROOT / "rebuttal" / "9MTP_align0.15.yaml", "0.15")}

# Stage A1: the λ sweep, on dense and on loop+gate T=5. TOP's paper default is λ=1 (plain sum).
# DeepSeek-V3 used 0.3, then 0.1. Last-only reuses each method's best λ (stage A2).
LAMBDAS = {"deepseek": [0.1, 0.2, 0.3], "top": [0.1, 0.3, 1.0]}
TOP_WINDOW = 4096  # paper default. Any W >= 64 is numerically identical (see loss_functions.TOP_EFFECTIVE_WINDOW).


def _sub(text: str, old: str, new: str) -> str:
    n = text.count(old)
    if n != 1:
        raise ValueError(f"anchor {old!r} matched {n} times (expected 1)")
    return text.replace(old, new)


def _fmt(lam: float) -> str:
    return f"{lam:g}"


def dense_config(method: str | None, lam: float = 0.0, lr_scale: float = 1.0) -> str:
    """Dense paper recipe (seed 42). method=None gives the plain dense model (no aux head)."""
    t = DENSE_BASE.read_text()
    t = _sub(t, "            seed: 540", "            seed: 42")
    if method is not None:
        t = _sub(t, "    penalty_alpha: 0\n",
                 f"    penalty_alpha: 0\n    aux_mtp_weight: {_fmt(lam)}  # published-MTP baseline ({method})\n"
                 f"    aux_top_window: {TOP_WINDOW}\n")
        t = _sub(t, "    use_LNS: true\n", f"    use_LNS: true\n    aux_mtp_type: {method}\n")
        tag, tags = f"PUBMTP_{method}_lam{_fmt(lam)}", f"[BASELINE, published_mtp, {method}"
    else:
        tag, tags = "DENSE", "[BASELINE, seed"
    if lr_scale != 1.0:
        t = _sub(t, "    max_lr: 0.0019", f"    max_lr: {0.0019 * lr_scale:.6g}  # LR-fairness check ({lr_scale:g}x)")
        tag += f"_lr{lr_scale:g}x"
        tags += ", lr_check"
    t = _sub(t, "    experiment_id: SEED540_266M_BASELINE_k=", f"    experiment_id: {tag}_266M_BASELINE_k=")
    t = _sub(t, "    tags: [BASELINE, seed]", f"    tags: {tags}]")
    return t


def dense_init_control_config() -> str:
    """Paper dense recipe (seed 42), but initialized the way the looped runs effectively were.

    The "gpt2" init regexes never reach looped trunk blocks, so looped models trained with a
    PyTorch-default-init trunk and N(0, 0.02) wte/lm_head. The paper's dense baseline instead had a
    fully N(0, 0.02) + scaled-init trunk. This run gives the dense model the looped init, which
    measures how much of the dense-vs-looped gap the init difference explains.
    """
    t = DENSE_BASE.read_text()
    t = _sub(t, "            seed: 540", "            seed: 42")
    t = _sub(t, "        model_type: gpt2\n",
             "        model_type: gpt2_trunk_default_init  # init control: trunk keeps PyTorch default init, like the looped runs\n")
    t = _sub(t, "    experiment_id: SEED540_266M_BASELINE_k=", "    experiment_id: INITCTRL_trunkDefaultInit_266M_BASELINE_k=")
    t = _sub(t, "    tags: [BASELINE, seed]", "    tags: [BASELINE, init_control]")
    return t


def loop_config(method: str, lam: float, row: str, T: int = 5) -> str:
    assert row in ("gate", "lastonly")
    base, align = LOOP_BASES[T]
    t = base.read_text()
    t = _sub(t, f"    hidden_state_alignment_weight: {align}\n",
             "    hidden_state_alignment_weight: 0  # published-MTP baseline: no LoopMTP alignment\n"
             f"    aux_mtp_weight: {_fmt(lam)}  # published-MTP baseline ({method})\n"
             f"    aux_top_window: {TOP_WINDOW}\n")
    model_extra = f"    aux_mtp_type: {method}\n"
    if row == "lastonly":
        model_extra += '    ws_gate_ablation_mode: "last_only"  # no gate: MTP input is x^(T)\n'
    t = _sub(t, "    need_mtp_logits: false\n", "    need_mtp_logits: false\n" + model_extra)
    t = _sub(t, "    experiment_id: WD${optimizer", f"    experiment_id: PUBMTP_{method}_{row}_lam{_fmt(lam)}_WD${{optimizer")
    t = _sub(t, f"    tags: [{T}loop, alignment_sweep, seed]", f"    tags: [{T}loop, published_mtp, {method}, {row}]")
    return t


SMOKE_GPUS, SMOKE_STEPS = 4, 40  # one debug node


def smoke_config(text: str) -> str:
    """Shrink a run to SMOKE_STEPS steps on one node, checkpointing and evaluating every 20 steps."""
    t = _sub(text, "    num_target_tokens: 6_848_839_680", f"    num_target_tokens: {2048 * SMOKE_GPUS * SMOKE_STEPS}")
    t = _sub(t, "    checkpointing_interval_in_steps: 9288", "    checkpointing_interval_in_steps: 20")
    for old in ("    evaluation_interval_in_steps: 9288", "    evaluation_interval_in_steps: 9200"):
        if t.count(old) == 1:
            t = _sub(t, old, "    evaluation_interval_in_steps: 20")
            break
    else:
        raise ValueError("no evaluation_interval_in_steps anchor")
    return _sub(t, "    training_log_interval_in_steps: 10", "    training_log_interval_in_steps: 5")


def write_smoke() -> list[str]:
    out = HERE / "smoke"
    out.mkdir(exist_ok=True)
    runs = {}
    for method in ("deepseek", "top"):
        runs[f"dense_{method}"] = dense_config(method, 0.3)
        runs[f"5MTP_gate_{method}"] = loop_config(method, 0.3, "gate")
        runs[f"5MTP_lastonly_{method}"] = loop_config(method, 0.3, "lastonly")
    for name, text in runs.items():
        (out / f"{name}.yaml").write_text(smoke_config(text))
    return [f"smoke/{n}.yaml" for n in sorted(runs)]


# Stage A2. λ is picked from A1 by mean train CE over the last 1000 steps (LM loss only; the aux
# term is logged separately). λ=0.1 was lowest in all four A1 cells (dense/gate x deepseek/top), so
# the last-only row and the dense+DeepSeek LR check use 0.1. BPB of A1 must confirm this; if it
# picks another λ, rerun last-only at that λ. No TOP window sweep: with softmax(-j) targets any
# W >= 64 is numerically identical (see loss_functions.TOP_EFFECTIVE_WINDOW).
A2_LAMBDA = {"deepseek": 0.1, "top": 0.1}
A2_LR_SCALES = (0.5, 2.0)
# Hour estimates for the queue runner, from A1 on 30 nodes (gate T=5 4.2-5.2 h, dense 2.2-2.8 h).
A2_HOURS = {"loop": 5.2, "dense": 2.9}


def write_stage_a2() -> None:
    out = HERE / "stage_a2"
    out.mkdir(exist_ok=True)
    runs = []  # (name, text, hours); the queue is written longest-first
    for method, lam in A2_LAMBDA.items():
        runs.append((f"5MTP_lastonly_{method}_lam{_fmt(lam)}", loop_config(method, lam, "lastonly"), A2_HOURS["loop"]))
    for s in A2_LR_SCALES:
        runs.append((f"dense_lr{s:g}x", dense_config(None, lr_scale=s), A2_HOURS["dense"]))
        lam = A2_LAMBDA["deepseek"]
        runs.append((f"dense_deepseek_lam{_fmt(lam)}_lr{s:g}x", dense_config("deepseek", lam, s), A2_HOURS["dense"]))
    queue = []
    for name, text, hours in runs:
        path = out / f"{name}.yaml"
        path.write_text(text)
        queue.append(f"{path} {hours}")
        print(f"stage_a2/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage A3 (90 nodes = 3 lanes, packed so no lane idles):
#   lane: rerun of 5MTP_lastonly_deepseek_lam0.1 (A2 run died on an NCCL ALLTOALL timeout)
#   lane: loop+gate DeepSeek λ=0.05. λ=0.1 was the grid edge and lowest in every A1 cell.
#   lane: plain dense at 1x LR on the current code (the only dense 1x no-MTP reference is the
#         old-code Table 1 run), then dense+DeepSeek λ=0.05 (same grid-edge check on dense).
A3_LAMBDA = 0.05


def write_stage_a3() -> None:
    out = HERE / "stage_a3"
    out.mkdir(exist_ok=True)
    rerun = HERE / "stage_a2" / f"5MTP_lastonly_deepseek_lam{_fmt(A2_LAMBDA['deepseek'])}.yaml"
    queue = [f"{rerun} {A2_HOURS['loop']}"]
    for name, text, hours in (
        (f"5MTP_gate_deepseek_lam{_fmt(A3_LAMBDA)}", loop_config("deepseek", A3_LAMBDA, "gate"), A2_HOURS["loop"]),
        ("dense_lr1x", dense_config(None), A2_HOURS["dense"]),
        (f"dense_deepseek_lam{_fmt(A3_LAMBDA)}", dense_config("deepseek", A3_LAMBDA), A2_HOURS["dense"]),
    ):
        path = out / f"{name}.yaml"
        path.write_text(text)
        queue.append(f"{path} {hours}")
        print(f"stage_a3/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage A4 (90 nodes = 3 lanes):
#   lane: third run of 5MTP_lastonly_deepseek_lam0.1 (A2 and A3 attempts died on NCCL watchdog
#         timeouts at different steps and collectives, i.e. infra)
#   lane: loop+gate TOP λ=0.05. TOP's best λ=0.1 was the low grid edge in both A1 cells, and
#         DeepSeek already got its λ=0.05 check in A3 (equal tuning budget).
#   lane: dense+TOP λ=0.05 (same grid-edge check on dense)
A4_LAMBDA = 0.05


def write_stage_a4() -> None:
    out = HERE / "stage_a4"
    out.mkdir(exist_ok=True)
    rerun = HERE / "stage_a2" / f"5MTP_lastonly_deepseek_lam{_fmt(A2_LAMBDA['deepseek'])}.yaml"
    queue = [f"{rerun} {A2_HOURS['loop']}"]
    for name, text, hours in (
        (f"5MTP_gate_top_lam{_fmt(A4_LAMBDA)}", loop_config("top", A4_LAMBDA, "gate"), A2_HOURS["loop"]),
        (f"dense_top_lam{_fmt(A4_LAMBDA)}", dense_config("top", A4_LAMBDA), A2_HOURS["dense"]),
    ):
        path = out / f"{name}.yaml"
        path.write_text(text)
        queue.append(f"{path} {hours}")
        print(f"stage_a4/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage A5: loop+gate T=5 with no auxiliary loss at all (no LoopMTP alignment, no published MTP),
# on the current code. It replaces the old reference g3klydul, whose checkpoint was purged so it has
# no BPB. It is the "+0" row the gate DeepSeek/TOP cells are compared against.
def loop_noaux_config(T: int = 5) -> str:
    base, align = LOOP_BASES[T]
    t = base.read_text()
    t = _sub(t, f"    hidden_state_alignment_weight: {align}\n",
             "    hidden_state_alignment_weight: 0  # no-aux reference: no LoopMTP alignment, no published MTP\n")
    t = _sub(t, "    experiment_id: WD${optimizer", "    experiment_id: NOAUX_gate_WD${optimizer")
    t = _sub(t, f"    tags: [{T}loop, alignment_sweep, seed]", f"    tags: [{T}loop, published_mtp, noaux_reference, gate]")
    return t


def write_stage_a5() -> Path:
    """The T=5 no-aux reference. It runs as the third lane of Stage B2 (bprod needs >= 65 nodes)."""
    out = HERE / "stage_a5"
    out.mkdir(exist_ok=True)
    path = out / "5MTP_gate_noaux.yaml"
    path.write_text(loop_noaux_config())
    print("stage_a5/5MTP_gate_noaux.yaml")
    return path


# Stage B: the head-to-head at T=9, gate row. There the LoopMTP effect on train CE is -0.026 vs the
# no-aux gate (T=5: -0.001, T=7: -0.0065), about 4x the seed spread, so the comparison can resolve.
# DeepSeek/TOP reuse λ=0.1, their best at T=5 in every cell (no T=9 sweep).
#
# Iso-FLOP LoopMTP: TOP and DeepSeek drop their extra modules at inference, so LoopMTP gets the extra
# training FLOPs they spend as extra tokens. FLOPs/token use the 6N rule on matmul params plus causal
# attention (6 * S * d per block pass). LoopMTP's alignment loss is an embedding lookup plus a cosine,
# so it costs ~0 FLOPs. The token budget exceeds one epoch (27,868 steps), so the sampler takes
# num_passes: 2 and the run repeats 3-4% of samples. Pass 0 has the same order as the paper run.
V, D, S, N_LAYER = 50304, 1024, 2048, 12
TRUNK = 260_355_856 - 2 * V * D  # loop model params (from the training logs) minus wte and lm_head
DS_EXTRA = 275_303_248 - 260_355_856  # DeepSeek MTP block + projection
BASE_STEPS, TOKENS_PER_STEP = 27868, 2048 * 120
B_HOURS = 6.8  # T=9 on 30 nodes is ~6.3 h at the base budget


def flops_per_token(T: int, extra: str | None = None) -> float:
    f = 6 * (T * TRUNK + V * D) + 6 * T * N_LAYER * S * D
    if extra == "top":
        f += 6 * V * D
    elif extra == "deepseek":
        f += 6 * (DS_EXTRA + V * D) + 6 * S * D
    return f


def iso_flop_steps(T: int, method: str) -> int:
    """Steps that give LoopMTP the training FLOPs of `method` at the base budget, rounded up to a
    multiple of 3 so the third checkpoint lands on the final step."""
    steps = math.ceil(BASE_STEPS * flops_per_token(T, method) / flops_per_token(T))
    return steps + (-steps) % 3


def loopmtp_iso_flop_config(T: int, method: str) -> str:
    base, align = LOOP_BASES[T]
    steps = iso_flop_steps(T, method)
    t = base.read_text()
    t = _sub(t, "    checkpointing_interval_in_steps: 9288 # 3 checkpoints",
             f"    checkpointing_interval_in_steps: {steps // 3} # 3 checkpoints, the last one on the final step")
    t = _sub(t, "    evaluation_interval_in_steps: 9288 # 3 evaluations", f"    evaluation_interval_in_steps: {steps // 3}")
    t = _sub(t, "    num_target_tokens: 6_848_839_680 # 27868 x 2048 x 120",
             f"    num_target_tokens: {steps * TOKENS_PER_STEP} # {steps} x 2048 x 120: iso-FLOP with {method}")
    t = _sub(t, "            drop_last: true\n            skip_num_global_samples:",
             "            drop_last: true\n            num_passes: 2  # budget exceeds one epoch\n            skip_num_global_samples:")
    t = _sub(t, "    experiment_id: WD${optimizer", f"    experiment_id: ISOFLOP_{method}_{steps}steps_WD${{optimizer")
    t = _sub(t, f"    tags: [{T}loop, alignment_sweep, seed]", f"    tags: [{T}loop, published_mtp, iso_flop, {method}]")
    return t


def write_stage_b() -> None:
    out = HERE / "stage_b"
    out.mkdir(exist_ok=True)
    lam = 0.1
    b1 = [
        ("9MTP_gate_noaux", loop_noaux_config(9)),
        (f"9MTP_gate_deepseek_lam{_fmt(lam)}", loop_config("deepseek", lam, "gate", T=9)),
        (f"9MTP_gate_top_lam{_fmt(lam)}", loop_config("top", lam, "gate", T=9)),
        # LoopMTP T=9 at the base budget, seed 42: the paper config re-run, because the original
        # run's (0tk75cfh) checkpoint was purged and has no BPB. Gives a same-seed pair for B1/B2.
        ("9MTP_loopmtp_seed42_base", _sub(LOOP_BASES[9][0].read_text(), "    tags: [9loop, alignment_sweep, seed]",
                                          "    tags: [9loop, published_mtp, loopmtp_rerun, seed]")),
    ]
    b2 = [(f"9MTP_loopmtp_isoflop_{m}_{iso_flop_steps(9, m)}steps", loopmtp_iso_flop_config(9, m)) for m in ("top", "deepseek")]
    for qname, runs, extra in (("queue_b1.txt", b1, []), ("queue_b2.txt", b2, [write_stage_a5()])):
        queue = []
        for name, text in runs:
            path = out / f"{name}.yaml"
            path.write_text(text)
            queue.append(f"{path} {B_HOURS}")
            print(f"stage_b/{name}.yaml")
        queue += [f"{p} {A2_HOURS['loop']}" for p in extra]
        (out / qname).write_text("\n".join(queue) + "\n")


# Stage B3: seed replicates at T=9 (gate row). The new no-aux seed-42 run (2.5528) matches LoopMTP
# (2.5526), while the old no-aux run nryl7th7 (same config and seed) degraded from ~5k steps on
# (2.5757). Seeds 540/3812 test whether no-aux at T=9 is unstable. LoopMTP T=9 already has these
# two seeds with BPB (3uc8vgsu, hrj4yxyw). The seed only sets the sampler's data order, as in
# multiple_seeds/. bprod needs >= 65 nodes, so a third 30-node lane is paid for anyway; it runs a
# TOP λ=0.1 seed-540 replicate, TOP being the T=9 published-MTP cell inside seed noise (+0.0065).
B3_SEEDS = (540, 3812)


def with_seed(text: str, seed: int) -> str:
    t = _sub(text, "            seed: 42\n", f"            seed: {seed}\n")
    return _sub(t, "\n    experiment_id: ", f"\n    experiment_id: SEED{seed}_")


def write_stage_b3() -> None:
    out = HERE / "stage_b3"
    out.mkdir(exist_ok=True)
    runs = [(f"9MTP_gate_noaux_seed{s}", with_seed(loop_noaux_config(9), s)) for s in B3_SEEDS]
    runs.append(("9MTP_gate_top_lam0.1_seed540", with_seed(loop_config("top", 0.1, "gate", T=9), 540)))
    queue = []
    for name, text in runs:
        path = out / f"{name}.yaml"
        path.write_text(text)
        queue.append(f"{path} {B_HOURS}")
        print(f"stage_b3/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage P: LoopMTP without the ponder term (KL of the gate distribution to uniform, fixed weight
# 0.05) at every main depth. These are the paper configs, seed 42, base budget, each T at its tuned
# alignment weight. The May ablation (../ponder_loss_ablation/, at alignment 0.3) suggested
# no-ponder hurts at T=3, does nothing at T=5/7, and helps at T>=9. This probe gets the 16-task BPB
# for that on the paper's λ. Same-seed references with ponder: T3 / T5 e3g7yfid / T7 / T9 lbma80m7.
PONDER_PROBE = {3: ("3MTP_align0.01.yaml", 4.5), 5: ("5MTP_align0.01.yaml", 5.2),
                7: ("7MTP_align0.05.yaml", 6.0), 9: ("9MTP_align0.15.yaml", B_HOURS)}


def no_ponder(text: str) -> str:
    t = _sub(text, "    ponder_weight: 0.05 # Initial value (will be overridden by scheduler)\n",
             "    ponder_weight: 0  # stage P: ponder term removed\n")
    t = _sub(t, "\n    experiment_id: WD", "\n    experiment_id: NOPONDER_WD")
    return t.replace("    tags: [", "    tags: [no_ponder, ", 1)


def write_stage_p() -> None:
    out = HERE / "stage_p"
    out.mkdir(exist_ok=True)
    queue = []
    for T, (fname, hours) in sorted(PONDER_PROBE.items(), reverse=True):  # longest first
        path = out / f"{T}MTP_loopmtp_noponder.yaml"
        path.write_text(no_ponder((ROOT / "rebuttal" / fname).read_text()))
        queue.append(f"{path} {hours}")
        print(f"stage_p/{path.name}")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage C: seed replicates (540, 3812) of the two best published-MTP cells at T=5 (gate row):
# TOP λ=0.1 (dc4krv5b, BPB 0.7957) and DeepSeek λ=0.3 (acvj3a3v, 0.7957). Both tie LoopMTP T=5
# (3 seeds 0.7960/0.8016/0.7991), and same-seed reruns differ by 0.007-0.012 train CE, so the
# parity claim needs 3 seeds per side. T=5 LoopMTP takes ~4.3 h; DS/TOP add 5-7% FLOPs.
C_SEEDS = (540, 3812)
C_HOURS = 5.5


def write_stage_c() -> None:
    out = HERE / "stage_c"
    out.mkdir(exist_ok=True)
    queue = []
    for method, lam in (("top", 0.1), ("deepseek", 0.3)):
        for s in C_SEEDS:
            name = f"5MTP_gate_{method}_lam{_fmt(lam)}_seed{s}"
            path = out / f"{name}.yaml"
            path.write_text(with_seed(loop_config(method, lam, "gate"), s))
            queue.append(f"{path} {C_HOURS}")
            print(f"stage_c/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


# Stage D: LoopMTP + DeepSeek-MTP combined at T=5 (gate row), seeds 42/540/3812. Stage C showed
# DS λ=0.3 beats LoopMTP at T=5 by ~0.006 BPB (3 seeds); this tests whether the two are
# complementary. Same as the DS λ=0.3 baseline but with the paper's alignment weight (0.01) kept on.
D_SEEDS = (42, 540, 3812)
D_HOURS = 5.5


def combo_config(lam: float = 0.3, T: int = 5) -> str:
    _, align = LOOP_BASES[T]
    t = loop_config("deepseek", lam, "gate", T)
    t = _sub(t, "    hidden_state_alignment_weight: 0  # published-MTP baseline: no LoopMTP alignment\n",
             f"    hidden_state_alignment_weight: {align}  # stage D: LoopMTP alignment + DeepSeek-MTP\n")
    t = _sub(t, "    experiment_id: PUBMTP_deepseek_gate_", "    experiment_id: COMBO_loopmtp_deepseek_gate_")
    return _sub(t, "    tags: [5loop, published_mtp, deepseek, gate]", "    tags: [5loop, published_mtp, combo_loopmtp_deepseek, gate]")


def write_stage_d() -> None:
    out = HERE / "stage_d"
    out.mkdir(exist_ok=True)
    queue = []
    for s in D_SEEDS:
        name = f"5MTP_combo_loopmtp_deepseek_lam0.3_seed{s}"
        path = out / f"{name}.yaml"
        text = combo_config()
        path.write_text(text if s == 42 else with_seed(text, s))
        queue.append(f"{path} {D_HOURS}")
        print(f"stage_d/{name}.yaml")
    (out / "queue.txt").write_text("\n".join(queue) + "\n")


def main() -> None:
    for name in write_smoke():
        print(name)
    out = HERE / "stage_a1"
    out.mkdir(exist_ok=True)
    written = []
    for method, lams in LAMBDAS.items():
        for lam in lams:
            for name, text in (
                (f"dense_{method}_lam{_fmt(lam)}.yaml", dense_config(method, lam)),
                (f"5MTP_gate_{method}_lam{_fmt(lam)}.yaml", loop_config(method, lam, "gate")),
            ):
                (out / name).write_text(text)
                written.append(name)
    for name in sorted(written):
        print(f"stage_a1/{name}")
    write_stage_a2()
    write_stage_a3()
    write_stage_a4()
    write_stage_b()
    write_stage_b3()
    write_stage_p()
    write_stage_c()
    write_stage_d()
    ctrl = HERE / "controls"
    ctrl.mkdir(exist_ok=True)
    (ctrl / "dense_initcontrol_trunkDefaultInit.yaml").write_text(dense_init_control_config())
    (HERE / "smoke" / "dense_initcontrol.yaml").write_text(smoke_config(dense_init_control_config()))
    print("controls/dense_initcontrol_trunkDefaultInit.yaml")
    print("smoke/dense_initcontrol.yaml")


if __name__ == "__main__":
    main()
