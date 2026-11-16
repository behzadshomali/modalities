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

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DENSE_BASE = ROOT / "multiple_seeds" / "BASELINE_266M_seed540.yaml"
LOOP_T5_BASE = ROOT / "rebuttal" / "5MTP_align0.01.yaml"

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


def loop_config(method: str, lam: float, row: str) -> str:
    assert row in ("gate", "lastonly")
    t = LOOP_T5_BASE.read_text()
    t = _sub(t, "    hidden_state_alignment_weight: 0.01\n",
             "    hidden_state_alignment_weight: 0  # published-MTP baseline: no LoopMTP alignment\n"
             f"    aux_mtp_weight: {_fmt(lam)}  # published-MTP baseline ({method})\n"
             f"    aux_top_window: {TOP_WINDOW}\n")
    model_extra = f"    aux_mtp_type: {method}\n"
    if row == "lastonly":
        model_extra += '    ws_gate_ablation_mode: "last_only"  # no gate: MTP input is x^(T)\n'
    t = _sub(t, "    need_mtp_logits: false\n", "    need_mtp_logits: false\n" + model_extra)
    t = _sub(t, "    experiment_id: WD${optimizer", f"    experiment_id: PUBMTP_{method}_{row}_lam{_fmt(lam)}_WD${{optimizer")
    t = _sub(t, "    tags: [5loop, alignment_sweep, seed]", f"    tags: [5loop, published_mtp, {method}, {row}]")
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
def loop_noaux_config() -> str:
    t = LOOP_T5_BASE.read_text()
    t = _sub(t, "    hidden_state_alignment_weight: 0.01\n",
             "    hidden_state_alignment_weight: 0  # no-aux reference: no LoopMTP alignment, no published MTP\n")
    t = _sub(t, "    experiment_id: WD${optimizer", "    experiment_id: NOAUX_gate_WD${optimizer")
    t = _sub(t, "    tags: [5loop, alignment_sweep, seed]", "    tags: [5loop, published_mtp, noaux_reference, gate]")
    return t


def write_stage_a5() -> None:
    out = HERE / "stage_a5"
    out.mkdir(exist_ok=True)
    path = out / "5MTP_gate_noaux.yaml"
    path.write_text(loop_noaux_config())
    (out / "queue.txt").write_text(f"{path} {A2_HOURS['loop']}\n")
    print("stage_a5/5MTP_gate_noaux.yaml")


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
    write_stage_a5()
    ctrl = HERE / "controls"
    ctrl.mkdir(exist_ok=True)
    (ctrl / "dense_initcontrol_trunkDefaultInit.yaml").write_text(dense_init_control_config())
    (HERE / "smoke" / "dense_initcontrol.yaml").write_text(smoke_config(dense_init_control_config()))
    print("controls/dense_initcontrol_trunkDefaultInit.yaml")
    print("smoke/dense_initcontrol.yaml")


if __name__ == "__main__":
    main()
