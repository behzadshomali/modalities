"""Generate the scaling-study configs (600M and 1B) from the 1B large-scale YAMLs.

Produces, for every run, a cold-start config and its warmstart counterpart (same relative
path under warmstart/), plus one SLURM manifest per scale for
src/modalities/sbatch/train_mtp_loop_paper_scaling.sbatch:

  sweep_30pct/<scale>/<T>MTP_align<lambda>.yaml    LoopMTP, WS gate, 30% token budget
  baselines/<scale>/<T>MTP_loop_lastOnly.yaml      plain looped model (lambda=0, last_only gate), full budget
  baselines/<scale>/BASELINE_<scale>.yaml          non-looped baseline, full budget (600M only, 1B exists)
  full/<scale>/<T>MTP_align<lambda>.yaml           LoopMTP at the sweep winner, full budget (see FULL_RUNS)

Full runs go to their own manifest_full_<scale>.txt: the sbatch reads its manifest line by array
index on every requeue, so the sweep/baseline manifests must never be reordered.

See README.md for why the sweep compresses the LR schedule instead of truncating a full one.

A targeted line-based replacement is used (instead of round-tripping through a YAML parser)
so that all comments and formatting in the base files are kept.
"""

import re
from pathlib import Path

# ---- Edit these -------------------------------------------------------------
LOOPS = [3, 7]
ALIGNMENT_WEIGHTS = [0.01, 0.05, 0.1, 0.15, 0.3, 0.4]

# Winner of the 30% sweep per (scale, T). Fill in after the sweep, then re-run this script.
# 2026-11-02: lambda=0.05 had the best 16-task average BPB in every cell evaluated so far.
FULL_RUNS = {
    ("600M", 3): 0.05,
    ("600M", 7): 0.05,
    ("1B", 7): 0.05,
    ("1B", 3): 0.05,
}

SEQ_LEN = 2048
SWEEP_FRACTION = 0.3

# Batch sizes follow StepLaw (https://step-law.github.io/), B = 0.58 * D^0.571 tokens, rounded to a
# sample count the node layout divides: 1B -> 529k -> 256 samples, 600M -> 391k -> 192 samples.

# Token budgets keep the 266M ratio: 6_848_839_680 tokens / 260.4M params = 26.30 tokens/param,
# with params counted on the looped model incl. both (untied) embeddings.
SCALES = {
    "1B": dict(
        n_embd=2048, n_head=32, ffn_hidden=8192,
        make_baseline=False, baseline_ffn_hidden=8576,  # large_scale/BASELINE_952M.yaml already exists
        max_lr=0.0011,  # unchanged from the existing 1B runs
        lr_comment="StepLaw eta = 1.79*N^-0.713*D^0.307, N=834.8M non-vocab, D=27.38B",
        nodes=32, micro_batch_size=1, grad_acc=2,  # 128 GPUs x 1 x 2 = 256 samples = 524,288 tokens/step
        baseline_micro_batch_size=2, baseline_grad_acc=1,
        full_steps=52_220,
        full_eval_interval=3730,  # 14 evaluations
        sweep_steps=15_666,  # 0.3 x 52220
        sweep_eval_interval=2611,  # 6 evaluations
        ckpt_interval=373,  # divides 15666 and 52220, so the last step is always checkpointed
        params_note="1040.83M looped params, 26.30 tokens/param",
    ),
    "600M": dict(
        n_embd=1536, n_head=24, ffn_hidden=6144,
        # 6400 -> SwiGLU hidden 4352 vs 4096 looped: 626.45M vs 614.69M, the same small margin
        # the 266M (4352 vs 4096) and 952M (8576 vs 8192) baselines have over their looped models
        make_baseline=True, baseline_ffn_hidden=6400,
        max_lr=0.0013,
        lr_comment="fixed for the 600M scale",
        # 64 GPUs x 1 x 3 = 192 samples = 393,216 tokens/step; mbs 1 for the looped models as at 1B,
        # the non-looped baseline has the activation headroom for mbs 3
        nodes=16, micro_batch_size=1, grad_acc=3,
        baseline_micro_batch_size=3, baseline_grad_acc=1,
        full_steps=41_100,  # 614.69M x 26.30 = 16.17B tokens = 41113 steps, rounded for clean intervals
        full_eval_interval=3425,  # 12 evaluations
        sweep_steps=12_330,  # 0.3 x 41100
        sweep_eval_interval=2055,  # 6 evaluations
        ckpt_interval=411,  # divides 12330 and 41100, so the last step is always checkpointed
        params_note="614.69M looped params, 26.29 tokens/param",
    ),
}
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
LARGE = HERE.parent / "large_scale"
BASES = {
    "loop": (LARGE / "7MTP.yaml", LARGE / "warmstart" / "7MTP.yaml"),
    "baseline": (LARGE / "BASELINE_952M.yaml", LARGE / "warmstart" / "BASELINE_952M.yaml"),
}


def set_key(text, key, value, comment=None, numeric_only=False):
    """Replace the value of `key:` (exactly one occurrence) and optionally its trailing comment.

    comment=None keeps the existing comment, "" drops it.
    numeric_only skips interpolated occurrences such as `n_embd: ${model_raw.config.n_embd}`.
    """
    value_re = r"[-\d.\[\]_, ]+?" if numeric_only else r"\S.*?"
    pattern = re.compile(
        rf"^(?P<indent>\s*){key}:\s*{value_re}(?P<comment>\s*#.*)?$", flags=re.MULTILINE
    )

    def repl(m):
        if comment is None:
            tail = m.group("comment") or ""
        else:
            tail = f" # {comment}" if comment else ""
        return f"{m.group('indent')}{key}: {value}{tail}"

    new_text, n = pattern.subn(repl, text)
    if n != 1:
        raise ValueError(f"expected exactly one '{key}' line, found {n}")
    return new_text


def insert_after(text, anchor_key, line):
    pattern = re.compile(rf"^(?P<indent>\s*){anchor_key}:.*$", flags=re.MULTILINE)
    new_text, n = pattern.subn(lambda m: f"{m.group(0)}\n{m.group('indent')}{line}", text)
    if n != 1:
        raise ValueError(f"expected exactly one '{anchor_key}' line, found {n}")
    return new_text


def tokens_per_step(s, mbs, gas):
    return s["nodes"] * 4 * mbs * gas * SEQ_LEN


def common(text, s, steps, eval_interval, wandb_prefix, tags, mbs, gas):
    step_tokens = tokens_per_step(s, mbs, gas)
    tokens = steps * step_tokens
    text = set_key(text, "evaluation_interval_in_steps", eval_interval,
                   f"{steps // eval_interval} evaluations, divides {steps} exactly")
    text = set_key(text, "checkpointing_interval_in_steps", s["ckpt_interval"],
                   f"divides {steps}, so the final step is checkpointed for the downstream evals")
    gpus = s["nodes"] * 4
    text = set_key(text, "gradient_accumulation_steps", gas,
                   f"StepLaw batch: {SEQ_LEN}*{gpus}*{mbs}*{gas} = {step_tokens:,} tokens/step"
                   f" ({s['nodes']} nodes)", numeric_only=True)
    text = set_key(text, "local_train_micro_batch_size", mbs, "", numeric_only=True)
    text = set_key(text, "num_target_tokens", f"{tokens:_}",
                   f"{steps} x {step_tokens:,} -- {s['params_note']}")
    text = set_key(text, "n_head_q", s["n_head"])
    text = set_key(text, "n_head_kv", s["n_head"])
    text = set_key(text, "n_embd", s["n_embd"], numeric_only=True)
    # head dim n_embd / n_head is 64 at both scales, so the qk-norm `normalized_shape: 64` stays
    assert s["n_embd"] // s["n_head"] == 64
    text = set_key(text, "max_lr", s["max_lr"], s["lr_comment"])
    text = set_key(text, "lr", s["max_lr"], "", numeric_only=True)
    text = re.sub(r"(experiment_id: )(TunedAlign_LARGE|952M_BASELINE)", rf"\g<1>{wandb_prefix}", text)
    text = set_key(text, "tags", "[" + ", ".join(tags) + "]")
    return text


def loop_config(text, s, scale, loops, weight, steps, eval_interval, kind):
    text = set_key(text, "ffn_hidden", s["ffn_hidden"])
    text = set_key(text, "recurrent_blocks_max_recurrences", loops)
    gates = ", ".join(["0.5"] + ["-3.0"] * (loops - 1))
    text = set_key(text, "gates_bias", f"[{gates}]", "Set the biases for the gates (one for each gate).")
    text = set_key(text, "hidden_state_alignment_weight", weight)
    if kind == "loop_lastOnly":
        text = insert_after(text, "need_mtp_logits",
                            'ws_gate_ablation_mode: "last_only"  # no gate -- combined_output = h_last exactly')
    prefix = {"sweep": f"SCALING_sweep30_{scale}", "full": f"SCALING_full_{scale}",
              "loop_lastOnly": f"SCALING_LoopLastOnly_{scale}"}[kind]
    tags = ["scaling", scale, kind, f"{loops}loop"]
    return common(text, s, steps, eval_interval, prefix, tags, s["micro_batch_size"], s["grad_acc"])


def baseline_config(text, s, scale):
    text = set_key(text, "ffn_hidden", s["baseline_ffn_hidden"])
    return common(text, s, s["full_steps"], s["full_eval_interval"], f"SCALING_{scale}_BASELINE",
                  ["scaling", scale, "BASELINE"], s["baseline_micro_batch_size"], s["baseline_grad_acc"])


def runs_for(scale, s):
    """Yield (relative path, base kind, builder) for every run of one scale."""
    for loops in LOOPS:
        for w in ALIGNMENT_WEIGHTS:
            yield (f"sweep_30pct/{scale}/{loops}MTP_align{w}.yaml", "loop",
                   lambda t, L=loops, w=w: loop_config(t, s, scale, L, w, s["sweep_steps"],
                                                        s["sweep_eval_interval"], "sweep"))
        yield (f"baselines/{scale}/{loops}MTP_loop_lastOnly.yaml", "loop",
               lambda t, L=loops: loop_config(t, s, scale, L, 0, s["full_steps"],
                                              s["full_eval_interval"], "loop_lastOnly"))
        if (scale, loops) in FULL_RUNS:
            w = FULL_RUNS[(scale, loops)]
            yield (f"full/{scale}/{loops}MTP_align{w}.yaml", "loop",
                   lambda t, L=loops, w=w: loop_config(t, s, scale, L, w, s["full_steps"],
                                                        s["full_eval_interval"], "full"))
    if s["make_baseline"]:
        yield (f"baselines/{scale}/BASELINE_{scale}.yaml", "baseline", lambda t: baseline_config(t, s, scale))


def main():
    for scale, s in SCALES.items():
        assert s["sweep_steps"] == round(SWEEP_FRACTION * s["full_steps"])
        assert tokens_per_step(s, s["micro_batch_size"], s["grad_acc"]) == \
            tokens_per_step(s, s["baseline_micro_batch_size"], s["baseline_grad_acc"])
        for steps, interval in [(s["full_steps"], s["full_eval_interval"]), (s["sweep_steps"], s["sweep_eval_interval"])]:
            assert steps % interval == 0 and steps % s["ckpt_interval"] == 0, (scale, steps)
        manifest, full_manifest = [], []
        for rel, kind, build in runs_for(scale, s):
            cold_base, warm_base = BASES[kind]
            for base, out in [(cold_base, HERE / rel), (warm_base, HERE / "warmstart" / rel)]:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(build(base.read_text()))
            # experiment id = stable checkpoint folder name used by the sbatch requeue logic
            exp_id = "scaling_" + rel.removesuffix(".yaml").replace("/", "_")
            (full_manifest if rel.startswith("full/") else manifest).append(
                f"{HERE / rel} {HERE / 'warmstart' / rel} {exp_id}")
            print(f"[ok] {rel}")
        (HERE / f"manifest_{scale}.txt").write_text("\n".join(manifest) + "\n")
        print(f"[ok] manifest_{scale}.txt ({len(manifest)} runs, submit with --nodes={s['nodes']}"
              f" --array=0-{len(manifest) - 1})")
        if full_manifest:
            # Append-only: full runs are added one at a time while earlier ones are already running.
            full_path = HERE / f"manifest_full_{scale}.txt"
            existing = full_path.read_text().splitlines() if full_path.exists() else []
            full_manifest = existing + [line for line in full_manifest if line not in existing]
            full_path.write_text("\n".join(full_manifest) + "\n")
            print(f"[ok] manifest_full_{scale}.txt ({len(full_manifest)} runs, submit with --nodes={s['nodes']}"
                  f" --array=0-{len(full_manifest) - 1})")


if __name__ == "__main__":
    main()
