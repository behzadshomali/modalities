"""Generate the T=7 scaling reruns with ALL 16 layers looped (600M and 1B).

Why: the original 600M/1B scaling runs (../scaling/) loop only layers 0-11 of 16
(`recurrent_blocks_indices: [[-0,...,-11]]`); layers 12-15 run once, after the loop, and only on
the combined output. The per-loop MTP heads read the layer-11 output and skip layers 12-15. The
266M runs loop all 12 of their 12 layers. These reruns make the 600M/1B models consistent with
266M: one group of all 16 layers is looped.

Every config is derived by text substitution from the already-generated ../scaling/ config of the
same run (cold-start and warmstart variant), so data, batch, LR, schedule, eval and checkpoint
intervals stay identical. Only these lines change:
  - recurrent_blocks_indices: [[-0,...,-11]] -> [[-0,...,-15]]  (looped models)
  - W&B experiment_id: prefixed with ALL16_, "_12Block_" -> "_16Block_"
  - tags: + all16
The baselines being compared against (lastOnly loop, dense non-looped, DeepSeek-MTP and TOP at
1B/30%) are rerun too, on the same cluster, node count and batch layout.

Runs (T=3 is dropped on purpose; lambda_align stays at the old sweep winner 0.05, no new sweep):
  600M (16 nodes):  full/600M/7MTP_align0.05            LoopMTP, 100% budget
                    baselines/600M/7MTP_loop_lastOnly   loop baseline (lambda=0, last_only gate)
                    baselines/600M/BASELINE_600M        dense, non-looped
  1B   (32 nodes):  full/1B/7MTP_align0.05              LoopMTP, 100% budget
                    baselines/1B/7MTP_loop_lastOnly     loop baseline
                    baselines/1B/BASELINE_1B            dense, non-looped (same arch as BASELINE_952M)
                    sweep_30pct/1B/7MTP_align0.05       LoopMTP, 30% budget (reference for the next two)
                    sweep_30pct/1B/7MTP_gate_deepseek_lam0.3   DeepSeek-MTP, 30% budget
                    sweep_30pct/1B/7MTP_gate_top_lam0.1        TOP, 30% budget

The old stage-S DeepSeek/TOP runs used 64 nodes x gas 1 while their LoopMTP reference used
32 nodes x gas 2. Here all three use 32 nodes x gas 2 (same global batch, same layout).

Outputs (all paths relative to this directory):
  <rel>.yaml, warmstart/<rel>.yaml                 for train_mtp_loop_paper_scaling.sbatch
  smoke/<rel>.yaml, smoke/warmstart/<rel>.yaml     60-step smoke versions, same node layout
  manifest_600M.txt, manifest_1B.txt               one line per run: <cold> <warm> <experiment id>
  manifest_smoke_600M.txt, manifest_smoke_1B.txt

Manifest paths are relative to the repository root, so the same manifests work on any cluster:
the launcher (src/modalities/sbatch/train_all16_scaling_portable.sbatch) cd's into the repo before
it reads them. Never reorder a manifest line while its array is running: the sbatch reads the line
by array index on every requeue.

Usage: python gen_all16_configs.py
"""

import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "scaling"
REL_FROM_ROOT = "config_files/training/loop_MTP_paper/scaling_all16"

IDX_12 = "    recurrent_blocks_indices: [[-0,-1,-2,-3,-4,-5,-6,-7,-8,-9,-10,-11]]"
IDX_16 = ("    recurrent_blocks_indices: [[-0,-1,-2,-3,-4,-5,-6,-7,-8,-9,-10,-11,-12,-13,-14,-15]]"
          "  # ALL 16 layers looped (was layers 0-11 only)")

SMOKE_STEPS = 60
SMOKE_INTERVAL = 30
TOKENS_PER_STEP = {"600M": 393_216, "1B": 524_288}
NODES = {"600M": 16, "1B": 32}

# published-MTP baselines at 1B / 30%: lambda from the 266M T=5 gate grids (as in stage S)
PUB_MTP = {"deepseek": 0.3, "top": 0.1}
TOP_WINDOW = 4096


def _sub(text: str, old: str, new: str) -> str:
    n = text.count(old)
    if n != 1:
        raise ValueError(f"anchor {old!r} matched {n} times (expected 1)")
    return text.replace(old, new)


def _load_scaling_generator():
    spec = importlib.util.spec_from_file_location("gen_scaling_configs", OLD / "gen_scaling_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def relabel(text: str, extra_tags: list[str]) -> str:
    """W&B name and tags: mark every run of this campaign."""
    text = _sub(text, "    experiment_id: SCALING_", "    experiment_id: ALL16_SCALING_")
    if "_12Block_" in text:
        text = _sub(text, "_12Block_", "_16Block_")
    m = re.search(r"^    tags: \[(.*)\]$", text, flags=re.MULTILINE)
    if m is None:
        raise ValueError("no tags line")
    tags = [t.strip() for t in m.group(1).split(",")] + ["all16"] + extra_tags
    return text[: m.start()] + "    tags: [" + ", ".join(tags) + "]" + text[m.end():]


def loop_all16(text: str) -> str:
    return _sub(text, IDX_12, IDX_16)


def pub_mtp(text: str, method: str) -> str:
    """Same substitutions gen_stage_s.config applies, minus the 64-node layout change."""
    lam = PUB_MTP[method]
    text = _sub(text, "    hidden_state_alignment_weight: 0.05\n",
                "    hidden_state_alignment_weight: 0  # published-MTP baseline: no LoopMTP alignment\n"
                f"    aux_mtp_weight: {lam:g}  # published-MTP baseline ({method})\n"
                f"    aux_top_window: {TOP_WINDOW}\n")
    text = _sub(text, "    need_mtp_logits: false\n", f"    need_mtp_logits: false\n    aux_mtp_type: {method}\n")
    return _sub(text, "    experiment_id: ALL16_SCALING_sweep30_1B_WD",
                f"    experiment_id: ALL16_SCALING_sweep30_1B_PUBMTP_{method}_gate_lam{lam:g}_WD")


def smoke(text: str, scale: str) -> str:
    text = re.sub(r"^(    evaluation_interval_in_steps:).*$", rf"\1 {SMOKE_INTERVAL} # SMOKE", text,
                  count=1, flags=re.MULTILINE)
    text = re.sub(r"^(    checkpointing_interval_in_steps:).*$", rf"\1 {SMOKE_INTERVAL} # SMOKE", text,
                  count=1, flags=re.MULTILINE)
    tokens = SMOKE_STEPS * TOKENS_PER_STEP[scale]
    text = re.sub(r"^(    num_target_tokens:).*$", rf"\1 {tokens:_} # SMOKE: {SMOKE_STEPS} steps", text,
                  count=1, flags=re.MULTILINE)
    return _sub(text, "    tags: [", "    tags: [smoke, ")


def runs():
    """Yield (scale, rel path, cold text, warm text)."""
    gsc = _load_scaling_generator()

    def old(rel):
        return (OLD / rel).read_text(), (OLD / "warmstart" / rel).read_text()

    for scale in ["600M", "1B"]:
        cold, warm = old(f"full/{scale}/7MTP_align0.05.yaml")
        yield scale, f"full/{scale}/7MTP_align0.05.yaml", *(relabel(loop_all16(t), []) for t in (cold, warm))

        cold, warm = old(f"baselines/{scale}/7MTP_loop_lastOnly.yaml")
        yield scale, f"baselines/{scale}/7MTP_loop_lastOnly.yaml", *(relabel(loop_all16(t), []) for t in (cold, warm))

        if scale == "600M":
            cold, warm = old("baselines/600M/BASELINE_600M.yaml")
        else:
            # ../scaling never generated a 1B dense config (it reused large_scale/BASELINE_952M, run with
            # a different step count). Build it with the scaling generator's own baseline recipe so it
            # matches the looped 1B runs: 52,220 steps, 32 nodes, mbs 2 x gas 1 = 524,288 tokens/step.
            cold_base, warm_base = gsc.BASES["baseline"]
            s = gsc.SCALES["1B"]
            cold, warm = (gsc.baseline_config(p.read_text(), s, "1B") for p in (cold_base, warm_base))
        yield scale, f"baselines/{scale}/BASELINE_{scale}.yaml", *(relabel(t, ["dense"]) for t in (cold, warm))

    cold, warm = old("sweep_30pct/1B/7MTP_align0.05.yaml")
    ref = [relabel(loop_all16(t), []) for t in (cold, warm)]
    yield "1B", "sweep_30pct/1B/7MTP_align0.05.yaml", *ref
    for method in PUB_MTP:
        name = f"sweep_30pct/1B/7MTP_gate_{method}_lam{PUB_MTP[method]:g}.yaml"
        texts = [pub_mtp(t, method) for t in ref]
        texts = [_sub(t, "all16]", f"all16, published_mtp, {method}]") for t in texts]
        yield "1B", name, *texts


def main():
    manifests = {k: [] for k in ["600M", "1B", "smoke_600M", "smoke_1B"]}
    for scale, rel, cold, warm in runs():
        exp_id = "all16_" + rel.removesuffix(".yaml").replace("/", "_")
        outs = [
            (HERE / rel, cold), (HERE / "warmstart" / rel, warm),
            (HERE / "smoke" / rel, smoke(cold, scale)), (HERE / "smoke" / "warmstart" / rel, smoke(warm, scale)),
        ]
        for path, text in outs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        root = REL_FROM_ROOT  # repo-relative
        manifests[scale].append(f"{root}/{rel} {root}/warmstart/{rel} {exp_id}")
        manifests[f"smoke_{scale}"].append(f"{root}/smoke/{rel} {root}/smoke/warmstart/{rel} smoke_{exp_id}")
        print(f"[ok] {rel}  ->  {exp_id}")
    for name, lines in manifests.items():
        (HERE / f"manifest_{name}.txt").write_text("\n".join(lines) + "\n")
        scale = name.removeprefix("smoke_")
        print(f"[ok] manifest_{name}.txt ({len(lines)} runs, --nodes={NODES[scale]} --array=0-{len(lines) - 1})")


if __name__ == "__main__":
    main()
