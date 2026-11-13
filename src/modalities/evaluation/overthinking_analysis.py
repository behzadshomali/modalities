#!/usr/bin/env python
"""Latent-overthinking analysis for LoopMTP recurrent checkpoints.

Answers the reviewer question that aggregate accuracy cannot: between two
consecutive recurrence iterations, how many token predictions are *lost*
(correct -> wrong) and how many are *gained* (wrong -> correct)?

Net accuracy change between iterations is exactly ``#(W->C) - #(C->W)``, so a
flat per-iteration accuracy curve is fully consistent with large churn in both
directions. This script reports the full 2x2 transition table for every adjacent
pair of stages, plus the cumulative statistic that most directly names the
phenomenon: tokens that were correct at *some* iteration but wrong at the final
read-out ("ever correct, finally wrong").

Stages are the per-iteration hidden states r1..rK, plus ``final`` (the combined
output that actually produces the model's logits). Under
``ws_gate_ablation_mode: "last_only"`` the combined output equals rK exactly, so
the rK->final transition table should be all-zero off-diagonal -- a free
correctness check on this script.

HORIZON MODES
-------------
``--horizon next`` (default): every stage is scored against x_{t+1} at the same
position. This is the reviewer's literal request and is only unambiguous when no
iteration was trained on a shifted horizon -- i.e. the task11 controls
(``mtp_lambda: 0``, ``hidden_state_alignment_weight: 0``).

``--horizon aligned``: for models trained with ``align_first_head: false``,
iteration r_i is supervised on x_{t+i}, not x_{t+1}. This mode scores stage r_i
against its own trained target and takes transitions between stages at the *same
absolute target token* (r_i at position t vs r_{i+1} at position t-1).

  READ THE CAVEAT BEFORE QUOTING THESE NUMBERS. Aligning on the absolute target
  means r_{i+1} makes its prediction from one token LESS context than r_i. Its
  ``lost%`` therefore conflates two effects -- computation that destroyed a
  correct prediction, and context the later stage simply never saw -- and the
  second effect dominates in practice (measured: r1 24.3% -> r2 4.5% top-1 on a
  T=3 checkpoint, a drop far too large to be overthinking). Treat aligned-mode
  ``lost%`` as a loose UPPER BOUND, never as the overthinking rate.

NEITHER MODE IS CLEAN FOR MTP-TRAINED MODELS. With ``align_first_head: false``
none of r1..rK is supervised on x_{t+1} -- only the combined output is -- so
``next`` mode scores the iterations on a task they were never trained for, while
``aligned`` mode carries the context confound above. An unconfounded overthinking
measurement needs every iteration to target the same token from the same context,
which is exactly the task11 configuration (``mtp_lambda: 0``,
``hidden_state_alignment_weight: 0``, ``ws_gate_ablation_mode: last_only``). Run
those checkpoints in ``next`` mode for the headline number; use the MTP models as
a secondary, explicitly caveated panel.

The one statistic that survives both confounds for MTP models is
"ever correct at some iteration but wrong at the final read-out": it makes no
cross-iteration comparison, only asks whether information present somewhere in the
recurrence failed to reach the output.

USAGE
-----
    python src/modalities/evaluation/overthinking_analysis.py \\
        --mapping 2026-07-02__02-39-05_f1d2617843ed5124:ofswku5a \\
        --data $DATA_DIR_CC/Nemotron-CC-highQuality-sampled_data_part_23_part_00_SMALL_EVAL.pbin \\
        --num-sequences 512 --batch-size 4 \\
        --out /path/to/overthinking_T3.json

``--mapping FOLDER[:RUN_ID]`` follows the convention of
``eval_latest_full_math_offline.py``: FOLDER is resolved against
/leonardo_work/.../checkpoints then the scratch fallback, and the newest
``seen_steps_*`` subdirectory is used. ``--checkpoint`` takes an explicit path
instead.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[3]))

from modalities.checkpointing.convert_dcp_to_torch import convert_dcp_to_torch  # noqa: E402
from modalities.config.config import load_app_config_dict  # noqa: E402
from modalities.dataloader.dataset_factory import DatasetFactory  # noqa: E402
from modalities.models.gpt2.gpt2_model import GroupRecursiveGPT2MTPBlock  # noqa: E402
from modalities.models.utils import ModelTypeEnum, get_model_from_config  # noqa: E402

CHECKPOINTS_ROOT = "/leonardo_work/AIFAC_S07_154/bshomali/checkpoints"
CHECKPOINTS_ROOT_FALLBACK = "/leonardo_scratch/large/userexternal/bshomali/checkpoints"


# --------------------------------------------------------------------------- #
# checkpoint resolution (mirrors eval_latest_full_math_offline.py)
# --------------------------------------------------------------------------- #
def _step_from_subfolder(name: str) -> Optional[int]:
    m = re.search(r"seen_steps_(\d+)", name)
    return int(m.group(1)) if m else None


def resolve_checkpoint(folder_hint: str) -> tuple[Path, int]:
    """Resolve a folder hint to (latest seen_steps_* dir, step)."""
    for cand in (Path(folder_hint), Path(CHECKPOINTS_ROOT) / folder_hint,
                 Path(CHECKPOINTS_ROOT_FALLBACK) / folder_hint):
        if cand.exists():
            folder = cand
            break
    else:
        raise FileNotFoundError(f"checkpoint folder not found: {folder_hint}")

    steps = []
    for item in folder.iterdir():
        if item.is_dir() and "seen_steps" in item.name:
            s = _step_from_subfolder(item.name)
            if s is not None:
                steps.append((s, item))
    if not steps:
        raise FileNotFoundError(f"no seen_steps_* checkpoint under {folder}")
    step, path = max(steps, key=lambda x: x[0])
    return path, step


def is_dcp_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / ".metadata").exists() or any(f.suffix == ".distcp" for f in path.iterdir())


def load_model_from_checkpoint(ckpt_dir: Path, converted_output_dir: str) -> torch.nn.Module:
    """Load a trained model from a DCP checkpoint directory.

    This deliberately does not go through ``olmes_evaluator.load_modalities_model``:
    that module imports ``oe_eval`` at module scope, which is only importable with
    the vendored olmes/ directory on PYTHONPATH. This script needs none of it.
    """
    actual = ckpt_dir if is_dcp_checkpoint(ckpt_dir) else next(
        (d for d in ckpt_dir.iterdir() if d.is_dir() and is_dcp_checkpoint(d)), ckpt_dir)
    if not is_dcp_checkpoint(actual):
        raise FileNotFoundError(f"no DCP checkpoint found under {ckpt_dir}")
    print(f"converting DCP checkpoint at {actual} ...")
    os.makedirs(converted_output_dir, exist_ok=True)
    converted_config_path = convert_dcp_to_torch(
        dcp_checkpoint_dir=actual, output_dir=converted_output_dir, model_key="model_raw",
    )
    converted_config = load_app_config_dict(Path(converted_config_path))
    return get_model_from_config(converted_config, ModelTypeEnum.CHECKPOINTED_MODEL)


# --------------------------------------------------------------------------- #
# model plumbing
# --------------------------------------------------------------------------- #
# Per-recurrence bookkeeping this script does not read. Leaving
# return_each_recurrence_output on would make the model allocate K tensors of
# [B, S, vocab] -- with need_mtp_logits off those are literal `ones_like(h)*-1000`
# placeholders -- which OOMs before the first batch completes. The iteration
# hidden states are captured with a forward hook instead, at [B, S, n_embd].
_EVAL_FLAGS = {
    "return_each_recurrence_output": False,
    "return_each_recurrence_logits_entropy": False,
    "track_recurrence_embd_similarity": False,
    "need_mtp_logits": False,
    "use_last_iteration_output_as_final": True,
}


class RecurrenceCapture:
    """Captures the per-iteration hidden states of the recurrent block."""

    def __init__(self, model: torch.nn.Module):
        blocks = [m for m in model.modules() if isinstance(m, GroupRecursiveGPT2MTPBlock)]
        if len(blocks) != 1:
            raise RuntimeError(
                f"expected exactly one GroupRecursiveGPT2MTPBlock, found {len(blocks)}. "
                "This script assumes a single recurrent group feeding the LM head."
            )
        self.block = blocks[0]
        self.states: Optional[list[torch.Tensor]] = None
        self._handle = self.block.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        if "recurrence_outputs" not in out:
            raise RuntimeError(
                "block output has no 'recurrence_outputs'. This script requires "
                "use_combined_representation: true."
            )
        self.states = out["recurrence_outputs"]

    def close(self):
        self._handle.remove()


def apply_head(model: torch.nn.Module, hidden: torch.Tensor, iter_idx: int) -> torch.Tensor:
    """Replicate the model's own per-iteration read-out: lm_head_norm then lm_head."""
    tr = model.transformer
    if hasattr(tr, "lm_head_norm"):
        normed = tr.lm_head_norm[iter_idx](hidden) if getattr(model, "separate_lm_head_norm", False) \
            else tr.lm_head_norm(hidden)
    else:
        normed = hidden
    return tr.lm_head(normed) if hasattr(tr, "lm_head") else normed


def scores_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return (argmax token ids, 1-based rank of the target token)."""
    logits = logits.float()
    argmax = logits.argmax(dim=-1)
    tgt_logit = logits.gather(-1, targets.unsqueeze(-1))
    rank = (logits > tgt_logit).sum(dim=-1) + 1
    return argmax.cpu().numpy(), rank.cpu().numpy()


def stage_scores(model, hidden, targets, iter_idx, chunk):
    """argmax + target rank for one stage, chunked over the sequence to bound memory."""
    S = hidden.shape[1]
    am, rk = [], []
    for a in range(0, S, chunk):
        b = min(a + chunk, S)
        lg = apply_head(model, hidden[:, a:b], iter_idx)
        x, y = scores_from_logits(lg, targets[:, a:b])
        am.append(x)
        rk.append(y)
        del lg
    return np.concatenate(am, axis=1), np.concatenate(rk, axis=1)


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def correctness_grid(argmax: np.ndarray, targets: np.ndarray, offset: int) -> np.ndarray:
    """Correctness indexed by ABSOLUTE target position j, with -1 = not defined.

    A stage with horizon ``offset`` predicts, from position t, the target at
    j = t + offset. Re-indexing every stage onto j is what makes the transition
    tables comparable across stages in ``--horizon aligned``.
    """
    B, S = targets.shape
    grid = np.full((B, S), -1, dtype=np.int8)
    if offset < S:
        grid[:, offset:] = (argmax[:, : S - offset] == targets[:, offset:]).astype(np.int8)
    return grid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mapping", help="FOLDER[:RUN_ID] resolved against the checkpoint roots")
    src.add_argument("--checkpoint", help="explicit path to a seen_steps_* checkpoint directory")
    ap.add_argument("--data", required=True, help="packed .pbin evaluation file")
    ap.add_argument("--num-sequences", type=int, default=256, help="sequences to score (default 256)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sequence-length", type=int, default=2048)
    ap.add_argument("--sample-key", default="input_ids")
    ap.add_argument("--horizon", choices=("next", "aligned"), default="next",
                    help="'next': score every stage against x_{t+1}. "
                         "'aligned': score r_i against x_{t+i} (use for align_first_head=false MTP models)")
    ap.add_argument("--logit-chunk", type=int, default=512, help="sequence positions per lm_head call")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for CIs (0 disables)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the full result as JSON here")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mapping:
        folder = args.mapping.split(":", 1)[0]
        ckpt_dir, step = resolve_checkpoint(folder)
    else:
        ckpt_dir, step = Path(args.checkpoint), _step_from_subfolder(Path(args.checkpoint).name) or -1
    print(f"checkpoint: {ckpt_dir}  (step {step})")

    tmpdir = tempfile.mkdtemp(prefix="overthinking_")
    try:
        model = load_model_from_checkpoint(ckpt_dir, tmpdir)
        model.to(device)
        if args.dtype == "bf16":
            model.to(torch.bfloat16)
        model.eval()
        for k, v in _EVAL_FLAGS.items():
            if hasattr(model, k):
                setattr(model, k, v)

        capture = RecurrenceCapture(model)
        K = capture.block.max_recurrence
        print(f"recurrence depth K = {K}, horizon = {args.horizon}")
        if args.horizon == "aligned":
            print("  WARNING: in aligned mode stage r_{i+1} predicts from one token less")
            print("           context than r_i, so lost% is an UPPER BOUND that mixes")
            print("           overthinking with missing context. See the module docstring.")
        else:
            print("  NOTE: if this model was trained with align_first_head=false, none of")
            print("        r1..rK was supervised on x_{t+1} (only the combined output was),")
            print("        so per-iteration accuracy below is off-distribution for them.")

        dataset = DatasetFactory.get_packed_mem_map_dataset_continuous(
            raw_data_path=Path(args.data), sequence_length=args.sequence_length,
            sample_key=args.sample_key, reuse_last_target=True,
        )
        n_seq = min(args.num_sequences, len(dataset))
        print(f"dataset: {len(dataset)} sequences, scoring {n_seq}")

        if args.horizon == "aligned" and K < 2:
            raise SystemExit("--horizon aligned needs K >= 2 to form a transition")

        stage_names = [f"r{i + 1}" for i in range(K)]
        offsets = [0] * K if args.horizon == "next" else list(range(K))
        include_final_in_chain = args.horizon == "next"
        if include_final_in_chain:
            stage_names.append("final")
            offsets.append(0)
        n_stages = len(stage_names)
        pairs = [(i, i + 1) for i in range(len(stage_names) - 1)]
        if args.horizon == "aligned":
            pairs = [(i, i + 1) for i in range(K - 1)]

        per_seq_correct = np.zeros((n_seq, n_stages), dtype=np.int64)
        per_seq_valid = np.zeros((n_seq, n_stages), dtype=np.int64)
        per_seq_ranksum = np.zeros((n_seq, n_stages), dtype=np.float64)
        per_seq_pairs = np.zeros((n_seq, len(pairs), 4), dtype=np.int64)  # CC, CW, WC, WW
        per_seq_ecfw = np.zeros(n_seq, dtype=np.int64)   # ever correct, finally wrong
        per_seq_final_c = np.zeros(n_seq, dtype=np.int64)
        per_seq_tokens = np.zeros(n_seq, dtype=np.int64)
        final_rank_all = []

        done = 0
        while done < n_seq:
            bs = min(args.batch_size, n_seq - done)
            raw = np.stack([np.asarray(dataset[done + i][args.sample_key]) for i in range(bs)])
            toks = torch.from_numpy(raw).long()
            inputs = toks[:, :-1].to(device)
            targets = toks[:, 1:].to(device)

            with torch.no_grad():
                out = model(inputs)
            final_logits = out["logits"] if isinstance(out, dict) else out
            states = capture.states
            assert states is not None and len(states) == K, f"expected {K} iteration states"

            tgt_np = targets.cpu().numpy()
            grids, ranks = [], []
            for s in range(K):
                am, rk = stage_scores(model, states[s], targets, s, args.logit_chunk)
                grids.append(correctness_grid(am, tgt_np, offsets[s]))
                ranks.append(rk)
            if include_final_in_chain:
                fam, frk = [], []
                S = final_logits.shape[1]
                for a in range(0, S, args.logit_chunk):
                    b = min(a + args.logit_chunk, S)
                    x, y = scores_from_logits(final_logits[:, a:b], targets[:, a:b])
                    fam.append(x)
                    frk.append(y)
                fam = np.concatenate(fam, axis=1)
                frk = np.concatenate(frk, axis=1)
                grids.append(correctness_grid(fam, tgt_np, 0))
                ranks.append(frk)
            final_rank_all.append(ranks[-1].reshape(-1))

            capture.states = None
            del out, final_logits, states

            for i in range(bs):
                gi = done + i
                per_seq_tokens[gi] = tgt_np.shape[1]
                for s in range(n_stages):
                    v = grids[s][i] >= 0
                    per_seq_valid[gi, s] = int(v.sum())
                    per_seq_correct[gi, s] = int((grids[s][i] == 1).sum())
                    # rank is indexed by source position t; average over the same
                    # positions that are valid as absolute targets.
                    nv = int(v.sum())
                    per_seq_ranksum[gi, s] = float(ranks[s][i][:nv].sum()) if nv else 0.0
                for pi, (a, b) in enumerate(pairs):
                    m = (grids[a][i] >= 0) & (grids[b][i] >= 0)
                    ca, cb = grids[a][i][m] == 1, grids[b][i][m] == 1
                    per_seq_pairs[gi, pi, 0] = int((ca & cb).sum())
                    per_seq_pairs[gi, pi, 1] = int((ca & ~cb).sum())
                    per_seq_pairs[gi, pi, 2] = int((~ca & cb).sum())
                    per_seq_pairs[gi, pi, 3] = int((~ca & ~cb).sum())
                if include_final_in_chain:
                    iter_any = np.zeros_like(grids[0][i], dtype=bool)
                    for s in range(K):
                        iter_any |= (grids[s][i] == 1)
                    fin_ok = grids[-1][i] == 1
                    valid = grids[-1][i] >= 0
                    per_seq_ecfw[gi] = int((iter_any & ~fin_ok & valid).sum())
                    per_seq_final_c[gi] = int((fin_ok & valid).sum())

            done += bs
            print(f"  scored {done}/{n_seq} sequences", end="\r", flush=True)
        print()
        capture.close()

        # ------------------------------------------------------------------ #
        # aggregate + bootstrap over sequences (tokens within a sequence are
        # correlated, so the resampling unit has to be the sequence)
        # ------------------------------------------------------------------ #
        rng = np.random.default_rng(args.seed)
        idx_all = np.arange(n_seq)

        def aggregate(idx):
            corr, val = per_seq_correct[idx].sum(0), per_seq_valid[idx].sum(0)
            acc = np.divide(corr, val, out=np.zeros(n_stages), where=val > 0)
            rank = np.divide(per_seq_ranksum[idx].sum(0), val,
                             out=np.zeros(n_stages), where=val > 0)
            pc = per_seq_pairs[idx].sum(0).astype(np.float64)
            tot = pc.sum(axis=1)
            rates = np.divide(pc, tot[:, None], out=np.zeros_like(pc), where=tot[:, None] > 0)
            c_at_a = pc[:, 0] + pc[:, 1]
            w_at_a = pc[:, 2] + pc[:, 3]
            lost = np.divide(pc[:, 1], c_at_a, out=np.zeros(len(pairs)), where=c_at_a > 0)
            gained = np.divide(pc[:, 2], w_at_a, out=np.zeros(len(pairs)), where=w_at_a > 0)
            ecfw = (per_seq_ecfw[idx].sum() / max(per_seq_valid[idx][:, -1].sum(), 1)
                    if include_final_in_chain else 0.0)
            return acc, rank, pc, rates, lost, gained, ecfw

        acc, rank, pc, rates, lost, gained, ecfw = aggregate(idx_all)

        ci = {}
        if args.bootstrap > 0 and n_seq > 1:
            bs_acc, bs_lost, bs_gained, bs_net, bs_ecfw = [], [], [], [], []
            for _ in range(args.bootstrap):
                bi = rng.integers(0, n_seq, n_seq)
                a, _r, p, _rt, lo, ga, ec = aggregate(bi)
                bs_acc.append(a)
                bs_lost.append(lo)
                bs_gained.append(ga)
                tot = p.sum(axis=1)
                bs_net.append(np.divide(p[:, 2] - p[:, 1], tot, out=np.zeros(len(pairs)), where=tot > 0))
                bs_ecfw.append(ec)
            q = lambda v: [np.percentile(v, 2.5, axis=0).tolist(), np.percentile(v, 97.5, axis=0).tolist()]
            ci = {"accuracy": q(np.array(bs_acc)), "loss_rate": q(np.array(bs_lost)),
                  "gain_rate": q(np.array(bs_gained)), "net_rate": q(np.array(bs_net)),
                  "ever_correct_finally_wrong": q(np.array(bs_ecfw))}

        tot = pc.sum(axis=1)
        net_rate = np.divide(pc[:, 2] - pc[:, 1], tot, out=np.zeros(len(pairs)), where=tot > 0)

        # ------------------------------------------------------------------ #
        # report
        # ------------------------------------------------------------------ #
        print()
        print("=" * 88)
        print(f"OVERTHINKING ANALYSIS   K={K}  horizon={args.horizon}  "
              f"sequences={n_seq}  tokens/seq={int(per_seq_tokens[0])}")
        print("=" * 88)
        print(f"{'stage':>8}  {'top1 acc':>10}  {'mean gt rank':>13}  {'scored tokens':>14}")
        for s, name in enumerate(stage_names):
            print(f"{name:>8}  {acc[s]:>10.4f}  {rank[s]:>13.2f}  {per_seq_valid[:, s].sum():>14,}")

        print()
        print("adjacent-stage transitions (C=correct, W=wrong):")
        hdr = (f"{'pair':>14}  {'C->C':>10} {'C->W':>10} {'W->C':>10} {'W->W':>10}  "
               f"{'lost%':>7} {'gained%':>8} {'net%':>7}")
        print(hdr)
        print("-" * len(hdr))
        for pi, (a, b) in enumerate(pairs):
            nm = f"{stage_names[a]}->{stage_names[b]}"
            print(f"{nm:>14}  {int(pc[pi,0]):>10,} {int(pc[pi,1]):>10,} {int(pc[pi,2]):>10,} "
                  f"{int(pc[pi,3]):>10,}  {100*lost[pi]:>6.2f}% {100*gained[pi]:>7.2f}% "
                  f"{100*net_rate[pi]:>+6.2f}%")
        print()
        print("  lost%   = C->W / (tokens correct at the earlier stage)  -- overthinking")
        print("  gained% = W->C / (tokens wrong at the earlier stage)    -- recovery")
        print("  net%    = (W->C - C->W) / all compared tokens           -- equals the accuracy delta")

        if include_final_in_chain:
            print()
            print(f"ever correct at some iteration but WRONG at the final read-out: "
                  f"{100*ecfw:.2f}% of tokens")
            headroom = acc[-1] + ecfw
            print(f"  -> final accuracy {100*acc[-1]:.2f}%, oracle-over-iterations "
                  f"{100*headroom:.2f}%  (headroom {100*ecfw:.2f} pts)")

        result = {
            "checkpoint": str(ckpt_dir), "step": step, "K": K, "horizon": args.horizon,
            "num_sequences": n_seq, "tokens_per_sequence": int(per_seq_tokens[0]),
            "data": args.data, "stages": stage_names,
            "accuracy": acc.tolist(), "mean_gt_rank": rank.tolist(),
            # name reflects the last stage in the chain: "final" in next mode, rK in aligned mode
            "median_last_stage_gt_rank": float(np.median(np.concatenate(final_rank_all))),
            "pairs": [f"{stage_names[a]}->{stage_names[b]}" for a, b in pairs],
            "transition_counts": {"CC": pc[:, 0].tolist(), "CW": pc[:, 1].tolist(),
                                  "WC": pc[:, 2].tolist(), "WW": pc[:, 3].tolist()},
            "transition_rates": rates.tolist(),
            "loss_rate": lost.tolist(), "gain_rate": gained.tolist(),
            "net_rate": net_rate.tolist(),
            "ever_correct_finally_wrong": float(ecfw) if include_final_in_chain else None,
            "caveat": ("aligned mode: r_{i+1} sees one fewer context token than r_i, so "
                       "loss_rate is an upper bound conflated with context loss"
                       if args.horizon == "aligned" else
                       "next mode: for align_first_head=false models, r1..rK were never "
                       "supervised on x_{t+1}; only 'final' was"),
            "ci95": ci,
        }
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(result, indent=2))
            print(f"\nwrote {args.out}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
