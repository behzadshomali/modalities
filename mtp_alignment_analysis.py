#!/usr/bin/env python
"""Does iteration i of a LoopMTP model actually represent token t+i?

The model is trained with a soft latent-MTP alignment signal
(``MTPCrossEntropyLossIterHiddenStateAligned``): the pre-LM-head hidden state of
recurrence iteration r at position t is pushed toward the LM-head weight row of
token x_{t+r} (r1 -> t+1, ..., rK -> t+K), on top of the shifted per-iteration
CE losses. This script measures whether that alignment is visible at inference
time, from two complementary angles, both as an (iteration x offset) matrix so
alignment shows up as *diagonal dominance* — iteration r should be best at
offset o = r and degrade away from it:

1. **Logit-space** — feed every iteration's output through its own LM-head path
   (exactly what the model does internally when ``need_mtp_logits`` is set:
   per-iteration ``lm_head_norm`` if present, then ``lm_head``) and, for every
   offset o, compute the rank of the ground-truth token x_{t+o} in the logits:
   top-1/5/10 accuracy, MRR and the raw rank distribution.
2. **Representation-space** — cosine similarity between iteration r's *pre-norm*
   hidden state (the very tensor the alignment loss saw) and the LM-head weight
   row of x_{t+o}, plus a random-token cosine baseline. This probes the trained
   signal directly, independent of LM-head calibration.

The combined/aggregated final output is included as an extra "combined" row for
reference (it is trained on t+1 only). Offset 0 (the *current* token) and
offset K+1 (just beyond the trained range) act as control columns.

With ``align_first_head=False`` (the setting used in the paper runs, e.g.
``loop_MTP_paper/multiple_seeds/9MTP_align0.15_seed540.yaml``), r1 receives
*neither* an alignment loss nor an auxiliary CE — it is repurposed as the
attention query that decides the combination. The trained pairings are then
combined<->t+1 and r2<->t+2 ... rK<->t+K; the r1 row acts as an internal
control (no marker is drawn for it).

For the strongest evidence, run this twice — once on the aligned checkpoint and
once on a matched no-alignment ablation (``alignment_loss_ablate`` configs) with
different ``--label``s — and compare the heatmaps.

Usage
-----
    python mtp_alignment_analysis.py --checkpoint /path/to/ckpt --label aligned
    python mtp_alignment_analysis.py --recompute      # ignore cache, recompute
    python mtp_alignment_analysis.py --plot-only      # plot from cache only
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

import matplotlib

matplotlib.use("Agg")  # safe for headless / non-interactive runs
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# --------------------------------------------------------------------------- #
# Make the modalities package importable.
# --------------------------------------------------------------------------- #
WORKSPACE_ROOT = Path("/leonardo_work/AIFAC_S07_154/bshomali/")
MODALITIES_SRC = WORKSPACE_ROOT / "modalities" / "src"
if str(MODALITIES_SRC) not in sys.path:
    sys.path.insert(0, str(MODALITIES_SRC))

# --------------------------------------------------------------------------- #
# Shared paper plotting style (markus_plotting_scripts/plot_style.py): base
# rcParams, the crimson/slate palette, despine() and save_figure() so these
# figures match the rest of the paper.
# --------------------------------------------------------------------------- #
PLOT_STYLE_DIR = WORKSPACE_ROOT / "modalities" / "markus_plotting_scripts"
if str(PLOT_STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(PLOT_STYLE_DIR))
from plot_style import (  # noqa: E402
    apply_base_style,
    despine,
    get_colors,
    get_loopmtp_gradient,
    save_figure,
)

apply_base_style()
COLORS = get_colors()

# Paper-wide series style for the two-model comparisons ("w/ MTP" vs "w/o MTP"),
# mirroring markus_plotting_scripts/plot_loopMTP_vs_loop_fig2.py so the markers
# and legend keys are identical across figures: crimson solid line + filled
# circles for the MTP model, muted charcoal dotted line + filled squares for the
# baseline. Marker sizes are scaled up here because these figures are larger.
SERIES_STYLE = {
    "a": {"color": COLORS["mtp"], "marker": "o", "ls": "-",
          "mfc": COLORS["mtp"], "msz": 7.5, "alpha": 1.0},
    "b": {"color": COLORS["uniform_baseline"], "marker": "s", "ls": ":",
          "mfc": COLORS["uniform_baseline"], "msz": 8.0, "alpha": 0.9},
}


def _seq_cmap(reverse: bool = False):
    """Sequential rose colormap (paper LoopMTP gradient) for heatmaps.

    Light rose -> crimson -> deep burgundy, matching get_loopmtp_gradient().
    ``reverse=True`` flips it for lower-is-better quantities (e.g. mean rank).
    """
    stops = ["#FAF0F2", COLORS["good"], "#541B26"]
    if reverse:
        stops = stops[::-1]
    return mcolors.LinearSegmentedColormap.from_list("paper_rose", stops)


# =========================================================================== #
# Configuration
# =========================================================================== #
# ----- Checkpoint to analyze (edit here or override with --checkpoint) -----
CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-30__12-15-57_129317f30a91da23"  # L=9
# CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-28__01-27-04_7dac93dbde1d0c9e"  # 5loop 0.01hidden
CONFIG_PATH = None            # None for DCP; path to config yaml otherwise
MODEL_LABEL = "model"         # used in cache/plot filenames
MODEL_KEY = "model_raw"

# ----- Device / batching -----
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# need_mtp_logits keeps K+1 x (B, S, vocab) logits alive, so memory scales with
# K; K=9 at seq_len 2048 fits a 64 GiB GPU at batch 2 (see gate_value_pos_tag).
BATCH_SIZE = 2
MAX_WINDOWS = 256
SEQ_LEN = None                # None -> use the model's sequence_length
RANK_CHUNK = 256              # sequence positions per fp32 rank-computation chunk

# ----- Tokens -----
TOKEN_CACHE_FILE = Path(
    # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache/fwedu_sample-10BT_n5000000_seed42.npy"
    "/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache/openwebtext_n5000000_seed42.npy"
)

# ----- Metrics -----
# Must match the loss config the checkpoint was trained with. With False (the
# paper setting), r1 has no alignment/CE target (it is the attention query);
# trained pairs are combined<->+1 and r2..rK<->+2..+K.
ALIGN_FIRST_HEAD = False
TOPKS = (5, 10, 50)
MAX_RANK_SAMPLES_PER_CELL = 20_000  # raw GT ranks kept per (iteration, offset)

# ----- Result cache / output -----
CACHE_DIR = Path("./.mtp_alignment_cache")
PLOTS_DIR = Path("./plots")


# =========================================================================== #
# Cache helpers
# =========================================================================== #
def _cache_key() -> str:
    payload = "|".join(
        str(x)
        for x in (
            "mtp_alignment_v1",  # metric tag
            MODEL_LABEL,
            CHECKPOINT_PATH,
            CONFIG_PATH,
            MAX_WINDOWS,
            SEQ_LEN,
            TOKEN_CACHE_FILE.name,
        )
    )
    digest = hashlib.md5(payload.encode()).hexdigest()[:10]
    safe_label = MODEL_LABEL.replace("/", "_")
    return f"{safe_label}_{digest}"


def _npz_path() -> Path:
    return CACHE_DIR / f"{_cache_key()}.npz"


def _meta_path() -> Path:
    return CACHE_DIR / f"{_cache_key()}.json"


# =========================================================================== #
# Model analysis
# =========================================================================== #
def _gt_ranks(logits: torch.Tensor, gt_ids: torch.Tensor) -> torch.Tensor:
    """Rank (1 = best) of the ground-truth token in the logits.

    logits: (B, P, V), gt_ids: (B, P) -> (B, P) int32. fp32-chunked over the
    sequence so bf16 ties don't distort ranks and temp memory stays bounded.
    """
    ranks = torch.empty(gt_ids.shape, dtype=torch.int32, device=logits.device)
    for s in range(0, logits.shape[1], RANK_CHUNK):
        chunk = logits[:, s : s + RANK_CHUNK].float()                     # (B, C, V)
        gt = gt_ids[:, s : s + RANK_CHUNK]
        gt_logit = chunk.gather(-1, gt.unsqueeze(-1))                     # (B, C, 1)
        ranks[:, s : s + RANK_CHUNK] = (chunk > gt_logit).sum(-1).int() + 1
    return ranks


def analyze_model(token_buffer):
    """Load the model, stream tokens, collect (iteration x offset) stats, free it."""
    from modalities.evaluation.olmes_evaluator import load_modalities_model

    print(f"=== [{MODEL_LABEL}] loading {CHECKPOINT_PATH} ===")
    temp_conversion_dir = tempfile.mkdtemp(prefix="modalities_converted_")
    model, tokenizer, loaded_config = load_modalities_model(
        checkpoint_path=CHECKPOINT_PATH,
        config_path=CONFIG_PATH,
        model_key=MODEL_KEY,
        converted_output_dir=temp_conversion_dir,
    )
    model = model.to(DEVICE).eval()

    # Per-iteration hidden states AND their logits through the proper LM-head path.
    assert hasattr(model, "return_each_recurrence_output"), "not a recurrence model?"
    model.return_each_recurrence_output = True
    model.need_mtp_logits = True
    if hasattr(model, "track_recurrence_embd_similarity"):
        model.track_recurrence_embd_similarity = False
    if hasattr(model, "return_each_recurrence_logits_entropy"):
        model.return_each_recurrence_logits_entropy = False

    K = int(model.max_recurrences[-1]) if hasattr(model, "max_recurrences") else None
    seq_len = SEQ_LEN or int(model.sequence_length)
    sample_key = model.sample_key

    # The alignment loss targets come from the LM head weight (preferred) or wte.
    if hasattr(model.transformer, "lm_head"):
        align_weight = model.transformer.lm_head.weight
    else:
        align_weight = model.transformer.wte.weight
    if hasattr(align_weight, "full_tensor"):
        align_weight = align_weight.full_tensor()
    align_weight = align_weight.detach().to(DEVICE)  # (V, D)
    vocab_size = align_weight.shape[0]

    # Window the token stream.
    n_windows = len(token_buffer) // seq_len
    windows_np = token_buffer[: n_windows * seq_len].reshape(n_windows, seq_len)
    if MAX_WINDOWS is not None:
        windows_np = windows_np[:MAX_WINDOWS]
    windows = torch.from_numpy(windows_np.astype(np.int64))
    print(f"[{MODEL_LABEL}] {windows.shape[0]:,} windows of length {seq_len}")

    # Accumulators are lazily sized after the first forward (K read from output).
    rows = offsets = None          # row 0 = combined, rows 1..K = r1..rK
    P = None                       # positions used: [0, seq_len - max_offset)
    topk_hits = ranks_sum = rr_sum = None
    cos_sum = cos_sum_sq = base_cos_sum = None
    rank_samples = None
    n_pos = 0
    windows_seen = 0
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=DEVICE).manual_seed(0)

    with torch.no_grad():
        for start in tqdm(range(0, windows.shape[0], BATCH_SIZE), desc=f"{MODEL_LABEL} forward"):
            batch = windows[start : start + BATCH_SIZE].to(DEVICE)
            out = model({sample_key: batch})
            # GPT2LLM.forward wraps the whole output dict under prediction_key.
            if model.prediction_key in out and isinstance(out[model.prediction_key], dict):
                out = out[model.prediction_key]

            logits_all = out["each_recurrence_logits"]          # (K+1, B, S, V)
            hidden_all = out["each_recurrence_hidden_states"]   # list K x (B, S, D)

            if rows is None:
                k_found = len(hidden_all)
                if K is not None:
                    assert k_found == K, (k_found, K)
                K = k_found
                offsets = list(range(0, K + 2))                 # 0 (control) .. K+1 (beyond range)
                rows = K + 1                                    # combined + r1..rK
                P = seq_len - offsets[-1]
                O = len(offsets)
                topk_hits = np.zeros((rows, O, len(TOPKS)), dtype=np.int64)
                ranks_sum = np.zeros((rows, O), dtype=np.float64)
                rr_sum = np.zeros((rows, O), dtype=np.float64)
                cos_sum = np.zeros((rows, O), dtype=np.float64)
                cos_sum_sq = np.zeros((rows, O), dtype=np.float64)
                base_cos_sum = np.zeros(rows, dtype=np.float64)
                rank_samples = [[[] for _ in range(O)] for _ in range(rows)]
                print(f"[{MODEL_LABEL}] K = {K}, offsets = {offsets}, positions/window = {P}")

            B = batch.shape[0]
            # Random-token baseline embeddings, one draw per batch: (B, P, D).
            rand_ids = torch.randint(0, vocab_size, (B, P), device=DEVICE, generator=gen)
            rand_emb = align_weight[rand_ids]

            for row in range(rows):
                logits = logits_all[row][:, :P]                             # (B, P, V)
                # Row 0 is the combined output: no single "own" hidden state; the
                # cosine probe only applies to per-iteration states r1..rK.
                hidden = hidden_all[row - 1][:, :P].float() if row > 0 else None

                if hidden is not None:
                    hn = torch.nn.functional.normalize(hidden, dim=-1)
                    base = (hn * torch.nn.functional.normalize(rand_emb.float(), dim=-1)).sum(-1)
                    base_cos_sum[row] += base.double().sum().item()

                for oi, o in enumerate(offsets):
                    gt_ids = batch[:, o : o + P]                            # token at t+o

                    r = _gt_ranks(logits, gt_ids)                           # (B, P)
                    for ki, k in enumerate(TOPKS):
                        topk_hits[row, oi, ki] += (r <= k).sum().item()
                    ranks_sum[row, oi] += r.double().sum().item()
                    rr_sum[row, oi] += (1.0 / r.double()).sum().item()

                    if len(rank_samples[row][oi]) < MAX_RANK_SAMPLES_PER_CELL:
                        flat = r.cpu().numpy().ravel()
                        take = min(512, len(flat))
                        rank_samples[row][oi].extend(
                            rng.choice(flat, take, replace=False).tolist()
                        )

                    if hidden is not None:
                        tgt = torch.nn.functional.normalize(
                            align_weight[gt_ids].float(), dim=-1
                        )
                        cos = (hn * tgt).sum(-1)                            # (B, P)
                        cos_sum[row, oi] += cos.double().sum().item()
                        cos_sum_sq[row, oi] += (cos.double() ** 2).sum().item()

            n_pos += B * P
            windows_seen += B

    print(f"[{MODEL_LABEL}] aggregated {windows_seen:,} windows ({n_pos:,} positions/cell)")

    payload = {
        "offsets": np.array(offsets),
        "topks": np.array(TOPKS),
        "topk_hits": topk_hits,        # (rows, O, len(TOPKS))
        "ranks_sum": ranks_sum,        # (rows, O)
        "rr_sum": rr_sum,              # (rows, O)
        "cos_sum": cos_sum,            # (rows, O); row 0 unused
        "cos_sum_sq": cos_sum_sq,
        "base_cos_sum": base_cos_sum,  # (rows,);   row 0 unused
        "n_pos": np.array(n_pos),
    }
    for row in range(rows):
        for oi in range(len(offsets)):
            payload[f"rank_samples_r{row}_o{oi}"] = np.array(
                rank_samples[row][oi], dtype=np.int32
            )

    meta = {
        "label": MODEL_LABEL,
        "checkpoint_path": CHECKPOINT_PATH,
        "config_path": CONFIG_PATH,
        "K": K,
        "seq_len": seq_len,
        "positions_per_window": P,
        "n_windows": int(windows_seen),
        "n_positions_per_cell": int(n_pos),
        "vocab_size": int(vocab_size),
        "token_file": TOKEN_CACHE_FILE.name,
        "align_weight_source": "lm_head" if hasattr(model.transformer, "lm_head") else "wte",
        "align_first_head": ALIGN_FIRST_HEAD,
    }

    del model, tokenizer, windows, align_weight
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload, meta


def get_results(recompute=False, plot_only=False):
    """Return (payload, meta), loading from cache when possible."""
    CACHE_DIR.mkdir(exist_ok=True)
    npz_path, meta_path = _npz_path(), _meta_path()

    if npz_path.exists() and meta_path.exists() and not recompute:
        print(f"[{MODEL_LABEL}] loading cached results from {npz_path}")
        payload = dict(np.load(npz_path))
        meta = json.loads(meta_path.read_text())
        return payload, meta

    if plot_only:
        raise FileNotFoundError(
            f"--plot-only set but no cache at {npz_path}. "
            "Run once without --plot-only to populate the cache."
        )

    assert CHECKPOINT_PATH and os.path.exists(CHECKPOINT_PATH), (
        f"Set a valid checkpoint (constant CHECKPOINT_PATH or --checkpoint). Got: {CHECKPOINT_PATH!r}"
    )
    token_buffer = np.load(TOKEN_CACHE_FILE)
    print(f"Loaded {len(token_buffer):,} tokens from {TOKEN_CACHE_FILE.name}")

    payload, meta = analyze_model(token_buffer)
    np.savez_compressed(npz_path, **payload)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[{MODEL_LABEL}] cached results -> {npz_path}")
    return payload, meta


# =========================================================================== #
# Plotting  (edit freely — re-run with --plot-only for instant turnaround)
# =========================================================================== #
def _row_labels(rows):
    return ["combined"] + [f"r{r}" for r in range(1, rows)]


def _trained_pairs(rows, align_first_head):
    """(row, offset) pairs that received a training signal.

    Row 0 (combined) is the main head for t+1. With align_first_head, r1 is
    additionally trained on t+1; otherwise r1 is the untrained attention query
    and pairs start at r2<->+2.
    """
    first_r = 1 if align_first_head else 2
    return [(0, 1)] + [(r, r) for r in range(first_r, rows)]


def _heatmap(ax, mat, offsets, row_labels, title, fmt="{:.3f}", cmap=None,
             trained_pairs=(), log_color=False):
    """Iterations (y) x offsets (x) heatmap; trained (row, offset) cells outlined."""
    from matplotlib.colors import LogNorm

    if cmap is None:
        cmap = _seq_cmap()
    norm = LogNorm(vmin=max(np.nanmin(mat), 1e-9), vmax=np.nanmax(mat)) if log_color else None
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(offsets)), [f"i+{o}" for o in offsets])
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel("target token $x_{i+o}$  (position i, offset o)")
    ax.set_title(title)
    ax.grid(False)
    lo, hi = np.nanmin(mat), np.nanmax(mat)
    thresh = lo + 0.55 * (hi - lo)  # bias toward light text on the crimson mid-range
    for yi in range(mat.shape[0]):
        for xi in range(mat.shape[1]):
            v = mat[yi, xi]
            if np.isnan(v):
                continue
            if log_color:
                dark = np.log(max(v, 1e-9) / max(lo, 1e-9)) < 0.55 * np.log(max(hi, 1e-9) / max(lo, 1e-9))
            else:
                dark = v > thresh
            ax.text(xi, yi, fmt.format(v), ha="center", va="center", fontsize=6.5,
                    color="white" if dark else COLORS["ink"])
    for yi, o in trained_pairs:
        if o in offsets:
            xi = offsets.index(o)
            ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False,
                                       edgecolor=COLORS["accent"], linewidth=1.8))
    return im


def plot_results(payload, meta):
    offsets = [int(o) for o in payload["offsets"]]
    topks = [int(k) for k in payload["topks"]]
    n_pos = float(payload["n_pos"])
    rows = payload["topk_hits"].shape[0]
    K = meta["K"]
    labels = _row_labels(rows)
    align_first_head = meta.get("align_first_head", ALIGN_FIRST_HEAD)
    pairs = _trained_pairs(rows, align_first_head)
    trained_rows = {r for r, _ in pairs if r > 0}  # per-iteration rows with a target
    if not align_first_head:
        labels[1] = "r1 (query,\nuntrained)"

    topk_acc = payload["topk_hits"] / n_pos                    # (rows, O, nK)
    mrr = payload["rr_sum"] / n_pos                            # (rows, O)
    mean_rank = payload["ranks_sum"] / n_pos                   # (rows, O)
    cos_mean = payload["cos_sum"] / n_pos                      # (rows, O)
    cos_mean[0] = np.nan                                       # combined row: no single hidden state
    base_cos = payload["base_cos_sum"] / n_pos                 # (rows,)

    # First two configured k's drive the two accuracy heatmaps; the first also
    # drives the profile plot and console summary (works for any TOPKS).
    ki0, ki1 = 0, min(1, len(topks) - 1)

    fig, axes = plt.subplots(2, 3, figsize=(6.2 * 3, 3.2 + 0.6 * rows * 2))

    im = _heatmap(axes[0, 0], topk_acc[:, :, ki0], offsets, labels,
                  f"Top-{topks[ki0]} accuracy of $x_{{i+o}}$ in iteration logits",
                  trained_pairs=pairs)
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)
    im = _heatmap(axes[0, 1], topk_acc[:, :, ki1], offsets, labels,
                  f"Top-{topks[ki1]} accuracy", trained_pairs=pairs)
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)
    im = _heatmap(axes[0, 2], mrr, offsets, labels, "Mean reciprocal rank of $x_{i+o}$",
                  trained_pairs=pairs)
    fig.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04)
    im = _heatmap(axes[1, 0], mean_rank, offsets, labels,
                  "Mean rank of $x_{i+o}$ (log color, lower = better)",
                  fmt="{:.0f}", cmap=_seq_cmap(reverse=True), log_color=True, trained_pairs=pairs)
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    im = _heatmap(axes[1, 1], cos_mean, offsets, labels,
                  "cos(pre-norm hidden $h_r$, $W_{lm}[x_{i+o}]$)  [training signal]",
                  trained_pairs=[p for p in pairs if p[0] > 0])  # combined row is NaN here
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    # ----- per-iteration profile: top-k accuracy vs offset -----
    ax = axes[1, 2]
    grad = get_loopmtp_gradient(max(rows - 1, 1))  # rose gradient over iterations r1..rK
    t5 = topk_acc[:, :, ki0]
    ax.plot(offsets, t5[0], color=COLORS["ink"], linewidth=1.8, marker="s", markersize=3.5,
            label="combined", zorder=5)
    for r in range(1, rows):
        color = grad[r - 1]
        ax.plot(offsets, t5[r], color=color, linewidth=1.5, marker="o", markersize=3,
                label=labels[r], linestyle="-" if r in trained_rows else "--")
        if r in trained_rows and r in offsets:
            ax.scatter([r], [t5[r, offsets.index(r)]], s=60, facecolors="none",
                       edgecolors=COLORS["accent"], linewidths=1.6, zorder=6)
    ax.set_xticks(offsets, [f"i+{o}" for o in offsets])
    ax.set_xlabel("target offset o")
    ax.set_ylabel(f"Top-{topks[ki0]} accuracy")
    ax.set_title("Each trained iteration should peak at its own offset (rings)")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    despine(ax)

    fig.suptitle(
        f"Latent-MTP alignment: iteration r vs. target token $x_{{i+o}}$  [{meta['label']}]  "
        f"K={K}, {meta['n_windows']:,} windows, {meta['n_positions_per_cell']:,} positions/cell "
        f"(outlined cell = trained pairing)",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    stem = f"mtp_alignment_{meta['label']}"
    save_figure(fig, stem, output_dir=str(PLOTS_DIR))

    # ------------------------------------------------------------------ #
    # Figure 2: cosine profile with random baseline + GT-rank distributions
    # ------------------------------------------------------------------ #
    fig2, (ax_cos, ax_rank) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    for r in range(1, rows):
        color = grad[r - 1]
        ax_cos.plot(offsets, cos_mean[r], color=color, linewidth=1.5, marker="o",
                    markersize=3, label=labels[r],
                    linestyle="-" if r in trained_rows else "--")
        if r in trained_rows and r in offsets:
            ax_cos.scatter([r], [cos_mean[r, offsets.index(r)]], s=60,
                           facecolors="none", edgecolors=COLORS["accent"],
                           linewidths=1.6, zorder=6)
    ax_cos.axhline(base_cos[1:].mean(), color=COLORS["mut"], linestyle="--", linewidth=1.0)
    ax_cos.text(offsets[-1], base_cos[1:].mean(), " random-token baseline",
                va="bottom", ha="right", fontsize=8, color=COLORS["mut"])
    ax_cos.set_xticks(offsets, [f"i+{o}" for o in offsets])
    ax_cos.set_xlabel("target offset o")
    ax_cos.set_ylabel("mean cos($h_r$, $W_{lm}[x_{i+o}]$)")
    ax_cos.set_title("Hidden-state alignment (the trained objective) vs offset")
    ax_cos.legend(loc="upper right", fontsize=7, ncol=2)

    # GT-rank distribution of each trained iteration AT ITS OWN offset (log-y).
    box_data, box_labels = [], []
    for r in sorted(trained_rows):
        if r in offsets:
            s = payload[f"rank_samples_r{r}_o{offsets.index(r)}"]
            if len(s):
                box_data.append(s)
                box_labels.append(f"{labels[r]}\ni+{r}")
    # Combined output at +1 as reference.
    s = payload[f"rank_samples_r0_o{offsets.index(1)}"]
    if len(s):
        box_data.insert(0, s)
        box_labels.insert(0, "combined\ni+1")
    bp = ax_rank.boxplot(box_data, tick_labels=box_labels, showfliers=False,
                         whis=(5, 95), patch_artist=True,
                         boxprops={"edgecolor": "black", "linewidth": 1.1},
                         whiskerprops={"color": "black", "linewidth": 1.1},
                         capprops={"color": "black", "linewidth": 1.1},
                         medianprops={"color": "black", "linewidth": 1.8})
    for patch in bp["boxes"]:
        patch.set_facecolor(COLORS["good"])
        patch.set_alpha(0.4)
    ax_rank.set_yscale("log")
    ax_rank.set_ylabel("rank of ground-truth token (log)")
    ax_rank.set_title("Ground-truth rank distribution at each iteration "
                      "(boxes: 25–75%, whiskers: 5–95%)")
    ax_rank.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_rank.grid(False, axis="x")

    despine(ax_cos)
    despine(ax_rank)

    fig2.suptitle(f"Latent-MTP alignment — representation view  [{meta['label']}]")
    fig2.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig2, f"{stem}_repr", output_dir=str(PLOTS_DIR))

    # ----- console summary: is the diagonal actually the argmax? -----
    print(f"\n=== Diagonal-dominance summary (top-{topks[ki0]} accuracy) ===")
    for r in range(1, rows):
        best_o = offsets[int(np.argmax(t5[r]))]
        own = t5[r, offsets.index(r)] if r in offsets else float("nan")
        if r not in trained_rows:
            flag = "----"  # untrained (attention query) — no expectation
        else:
            flag = "OK " if best_o == r else "MISS"
        name = labels[r].replace("\n", " ")
        print(f"  [{flag}] {name}: best offset = +{best_o} "
              f"(top-{topks[ki0]} there = {t5[r].max():.4f}, at own offset +{r} = {own:.4f})")
    return fig


# =========================================================================== #
# Two-checkpoint comparison (e.g. MTP-trained vs. no-MTP baseline)
# =========================================================================== #
def load_cached_by_label(label):
    """Find the newest cache in CACHE_DIR whose metadata label matches."""
    candidates = []
    for meta_path in CACHE_DIR.glob("*.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        npz_path = meta_path.with_suffix(".npz")
        if meta.get("label") == label and npz_path.exists():
            candidates.append((meta_path.stat().st_mtime, npz_path, meta))
    if not candidates:
        known = sorted({json.loads(p.read_text()).get("label", "?") for p in CACHE_DIR.glob("*.json")})
        raise FileNotFoundError(
            f"No cache with label {label!r} in {CACHE_DIR} (known labels: {known}). "
            "Run the analysis for that checkpoint first: "
            f"python {Path(__file__).name} --checkpoint <ckpt> --label {label}"
        )
    _, npz_path, meta = max(candidates)
    print(f"[compare] {label}: {npz_path}")
    return dict(np.load(npz_path)), meta


def _collect_rank_series(payload_a, meta_a, payload_b, meta_b):
    """Per-iteration raw GT-rank samples of both models at the trained offsets.

    Returns ``(groups, data_a, data_b)``: the x-labels and, per group, the raw
    rank arrays of model A / model B. The trained pairings (which rows, at which
    offsets) are taken from model A (the MTP/aligned model); model B — e.g. a
    no-MTP baseline — is evaluated at the *same* (row, offset) cells, which is
    exactly the comparison: without the MTP signal its iterations should not
    rank x_{t+r} highly.
    """
    offs_a = [int(o) for o in payload_a["offsets"]]
    offs_b = [int(o) for o in payload_b["offsets"]]
    rows = min(payload_a["topk_hits"].shape[0], payload_b["topk_hits"].shape[0])
    if payload_a["topk_hits"].shape[0] != payload_b["topk_hits"].shape[0]:
        print(f"[compare] WARNING: different K ({meta_a['K']} vs {meta_b['K']}); "
              f"comparing the first {rows - 1} iterations only.")
    align_first_head = meta_a.get("align_first_head", ALIGN_FIRST_HEAD)
    pairs = _trained_pairs(rows, align_first_head)  # includes (0, 1) = combined@+1

    groups, data_a, data_b = [], [], []
    for r, o in pairs:
        if r == 0:  # skip the combined@+1 reference column
            continue
        if o not in offs_a or o not in offs_b:
            continue
        sa = payload_a[f"rank_samples_r{r}_o{offs_a.index(o)}"]
        sb = payload_b[f"rank_samples_r{r}_o{offs_b.index(o)}"]
        if len(sa) == 0 or len(sb) == 0:
            continue
        # groups.append(f"Iter {r} \n($x_{{i+{o}}}$)")
        groups.append(f"Iter {r}")
        data_a.append(sa)
        data_b.append(sb)
    return groups, data_a, data_b


# Spread modes for the rank trend plots: (band label, filename suffix).
RANK_SPREADS = {
    "logstd": ("±1 std (log-space)", ""),
    "pct": ("16th–84th pct", "_pct"),
    "linstd": ("±1 std", "_linstd"),
}


def _rank_center_spread(samples, stat="median", spread="logstd", vmax=None):
    """Central value and spread band for one cell of GT ranks.

    ``spread``:

    * ``"logstd"`` (default) — std in log10 space, drawn as ``center * / 10**s``
      (a geometric / multiplicative std). Symmetric *as drawn* on the log axis,
      never crosses rank 0, and one huge tail can't blow the band up. Reads as a
      ~68% interval only where log-ranks are roughly symmetric.
    * ``"pct"`` — empirical 15.87/84.13 percentiles, i.e. the ±1σ coverage of a
      normal but measured rather than assumed. Correct coverage whatever the
      shape, so it is the safe choice for cells that pile up against the
      vocabulary ceiling (the no-MTP model's late iterations, whose log-ranks
      are strongly left-skewed).
    * ``"linstd"`` — raw arithmetic std. Textbook, but on these heavy tails
      ``mean - std`` goes negative and the band is useless on a log axis.

    The centre follows ``stat``; under ``"logstd"`` the mean is the geometric
    mean, so centre and band live in the same space. Ranks live in
    [1, vocab_size] and the band is clipped to that support: an unclipped upper
    end would advertise ranks the metric cannot produce.
    """
    x = np.asarray(samples, dtype=np.float64)
    hi_cap = float(vmax) if vmax else float(x.max())
    if spread == "logstd":
        lg = np.log10(np.maximum(x, 1.0))
        s = float(lg.std())
        center = float(10 ** lg.mean()) if stat == "mean" else float(np.median(x))
        lo, hi = center * 10 ** (-s), center * 10 ** s
    else:
        center = float(x.mean()) if stat == "mean" else float(np.median(x))
        if spread == "pct":
            lo, hi = (float(v) for v in np.percentile(x, [15.865, 84.135]))
        else:
            s = float(x.std())
            lo, hi = center - s, center + s
    return center, max(lo, 1.0), min(hi, hi_cap)


def plot_rank_comparison(payload_a, meta_a, payload_b, meta_b, legend_labels=None):
    """Grouped GT-rank boxplots at each iteration's own offset, model A vs model B.

    Same quantity as the right panel of the ``*_repr`` figure, but with two boxes
    per group; see :func:`_collect_rank_series` for how the cells are chosen.
    """
    groups, data_a, data_b = _collect_rank_series(payload_a, meta_a, payload_b, meta_b)
    name_a, name_b = legend_labels if legend_labels else (meta_a["label"], meta_b["label"])

    # Vertical paired boxplots (rank on log-y), styled like the gate-value
    # figure: tinted boxes with black medians.
    n = len(groups)
    fig, ax = plt.subplots(figsize=(0.75 * n + 1.6, 4.2))
    xs = np.arange(n)
    # Paper palette: aligned/MTP model in crimson (solid), baseline in deep slate
    # blue with a hatch so the two are distinguishable even in greyscale / print.
    box_fill = {"a": SERIES_STYLE["a"]["color"], "b": SERIES_STYLE["b"]["color"]}
    box_alpha = {"a": 0.55, "b": 0.30}
    box_hatch = {"a": None, "b": "///"}

    for data, side, key in ((data_a, -0.19, "a"), (data_b, +0.19, "b")):
        bp = ax.boxplot(
            data, positions=xs + side, widths=0.28, showfliers=False,
            whis=(5, 95), patch_artist=True,
            boxprops={"linewidth": 1., "edgecolor": "black"},
            whiskerprops={"linewidth": 0.9, "color": "black"},
            capprops={"linewidth": 1.1, "color": "black"},
            medianprops={"linewidth": 1.8, "color": "black"},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(box_fill[key])
            patch.set_alpha(box_alpha[key])
            if box_hatch[key]:
                patch.set_hatch(box_hatch[key])

    ax.set_xticks(xs, [g.replace(" i+", "\ni+") for g in groups], fontsize=13)
    ax.set_xlim(-0.5 - 0.15, n - 0.5 + 0.15)
    ax.set_yscale("log")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 4)  # headroom so the legend clears the whiskers
    ax.set_ylabel("Rank of ground-truth token", fontsize=14)
    ax.set_xlabel("Recurrence iteration $t$ (trained on $u_{i+t}$)", fontsize=14)
    ax.set_title("Ground-truth rank at each iteration", fontsize=16, pad=-5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=box_fill["a"], edgecolor="black",
                             linewidth=1.0, alpha=box_alpha["a"]),
               plt.Rectangle((0, 0), 1, 1, facecolor=box_fill["b"], edgecolor="black",
                             linewidth=1.0, alpha=box_alpha["b"], hatch=box_hatch["b"])]
    ax.legend(handles, [name_a, name_b], loc="lower right",
              fontsize=10,
                ncol=len(handles),
                columnspacing=1.0,
                handlelength=1.6,
                frameon=True,
                framealpha=0.95,
                bbox_to_anchor=(1.0, -0.035),
                edgecolor="#cccccc",)
    
    # # set x and y label font sizes
    # ax.xaxis.label.set_size(20)
    # ax.yaxis.label.set_size(12)

    ax.tick_params(axis="both", labelsize=13)
    
    

    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.grid(False, axis="x")
    despine(ax)
    fig.tight_layout()

    stem = f"mtp_alignment_compare_{meta_a['label']}_vs_{meta_b['label']}"
    save_figure(fig, stem, output_dir=str(PLOTS_DIR))

    print("\n=== Median GT rank at each iteration's own offset ===")
    for g, sa, sb in zip(groups, data_a, data_b):
        print(f"  {g.replace(chr(10), ' '):>14}:  {name_a} = {np.median(sa):>8,.0f}   "
              f"{name_b} = {np.median(sb):>8,.0f}")
    return fig


def plot_rank_trend(payload_a, meta_a, payload_b, meta_b, stat="median",
                    legend_labels=None, spread="logstd"):
    """Line version of the GT-rank comparison: central stat vs. iteration.

    Same cells as :func:`plot_rank_comparison`, but the per-iteration statistic
    (``stat="median"`` or ``"mean"``) is connected by a line and the whiskers are
    a spread band (see :func:`_rank_center_spread` for the ``spread`` modes)
    instead of 5/95 percentiles. A thin bottom panel shows the baseline/model
    fold-gap, which stays readable even where the two bands overlap.
    """
    groups, data_a, data_b = _collect_rank_series(payload_a, meta_a, payload_b, meta_b)
    name_a, name_b = legend_labels if legend_labels else (meta_a["label"], meta_b["label"])
    n = len(groups)
    if n == 0:
        print("[compare] no comparable (iteration, offset) cells; skipping trend plot.")
        return None

    vocab = min(m.get("vocab_size") or np.inf for m in (meta_a, meta_b))
    vocab = None if not np.isfinite(vocab) else int(vocab)
    series = {}
    for key, data in (("a", data_a), ("b", data_b)):
        c, lo, hi = zip(*(_rank_center_spread(s, stat, spread, vocab) for s in data))
        series[key] = (np.array(c), np.array(lo), np.array(hi))

    # Same series style as the paper's w/ MTP vs w/o MTP figures (Fig. 2):
    # crimson solid line with filled circles for the MTP model, muted charcoal
    # dotted line with filled squares for the baseline, so the legend marks are
    # interchangeable across figures.
    style = SERIES_STYLE
    # Small horizontal dodge so the two markers/bands never sit exactly on top
    # of each other; the lines still read as one trend per model.
    dodge = {"a": -0.07, "b": +0.07}

    fig, (ax, ax_gap) = plt.subplots(
        2, 1, figsize=(0.63 * n + 2.6, 4.5), sharex=True,
        height_ratios=[3.4, 1.0], layout="constrained",
    )
    xs = np.arange(n)

    spread_name, spread_suffix = RANK_SPREADS[spread]
    stat_name = ("Median" if stat == "median"
                 else ("Geometric mean" if spread == "logstd" else "Mean"))

    for key, name in (("a", name_a), ("b", name_b)):
        c, lo, hi = series[key]
        st = style[key]
        x = xs + dodge[key]
        # Capped error bars rather than a filled band: with ranks this dispersed
        # the two spread regions cover much of the panel, and two translucent
        # fills stacked on top of each other read as one grey blob. Thin capped
        # bars keep each model's spread legible where they overlap and leave the
        # trend lines as the dominant mark. yerr is clamped because an arithmetic
        # mean can fall outside a percentile band on a heavy right tail.
        yerr = [np.maximum(c - lo, 0.0), np.maximum(hi - c, 0.0)]
        ax.errorbar(x, c, yerr=yerr, fmt="none", ecolor=st["color"],
                    elinewidth=1.3, capsize=4, capthick=1.3, alpha=0.55, zorder=2)
        ax.plot(x, c, color=st["color"], ls=st["ls"], lw=2.2, marker=st["marker"],
                markersize=st["msz"], markerfacecolor=st["mfc"],
                markeredgecolor=st["color"], markeredgewidth=1.6, alpha=st["alpha"],
                label=name, zorder=4)

    if vocab:
        # The worst possible rank. Bands are clipped to it, so show it: a bar
        # touching this line means "spread runs into the ceiling", not "ends here".
        ax.axhline(vocab, color=COLORS["mut"], lw=1.0, ls=(0, (6, 4)), alpha=0.8, zorder=0)
        ax.annotate(f"worst possible rank (|V| = {vocab:,})", xy=(n - 0.5, vocab),
                    xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                    fontsize=9, color=COLORS["mut"])
    # ax.axhline(1, color=COLORS["mut"], lw=1.0, ls=(0, (6, 4)), alpha=0.8, zorder=0)
    # ax.annotate("best possible rank (1)", xy=(n - 0.5, 1),
    #             xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
    #             fontsize=9, color=COLORS["mut"])

    ax.set_yscale("log")
    ax.set_ylabel("Rank of ground-truth token", fontsize=14)
    ax.set_title("Ground-truth rank at each iteration", fontsize=16, pad=6)
    leg = ax.legend(loc="upper left", fontsize=11, frameon=True, framealpha=0.95,
                    edgecolor="#cccccc", handlelength=2.2,
                    # title=f"{stat_name} · bars = {spread_name}"
                    )
    leg.get_title().set_fontsize(9.5)
    leg.get_title().set_color(COLORS["mut"])
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 3.5)  # headroom so the legend clears the error bars
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.grid(False, axis="x")
    ax.tick_params(axis="both", labelsize=13)

    # Bottom panel: how many times better model A is at each iteration.
    ratio = series["b"][0] / np.maximum(series["a"][0], 1e-12)
    ax_gap.bar(xs, ratio, width=0.5, color=COLORS["good"], alpha=0.45,
               edgecolor=COLORS["good"], linewidth=1.2)
    # ax_gap.axhline(1.0, color=COLORS["mut"], lw=1.0, ls="--")
    for x, v in zip(xs, ratio):
        ax_gap.annotate(f"{v:,.1f}×", (x, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=10, color=COLORS["ink"])
    ax_gap.set_yscale("log")
    ax_gap.set_ylim(min(0.8, ratio.min() * 0.8), ratio.max() * 3.0)
    ax_gap.set_ylabel("Gap ($\\times$)", fontsize=14)
    ax_gap.set_xlabel("Recurrence iteration $t$ (trained on $u_{i+t}$)", fontsize=14)
    ax_gap.set_xticks(xs, [g.replace(" i+", "\ni+") for g in groups], fontsize=13)
    ax_gap.set_xlim(-0.5, n - 0.5)
    ax_gap.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_gap.grid(False, axis="x")
    ax_gap.tick_params(axis="both", labelsize=11)
    # ax_gap.annotate(f"{name_b} / {name_a}", xy=(0.005, 0.88), xycoords="axes fraction",
                    # fontsize=9.5, color=COLORS["mut"], va="top")

    despine(ax)
    despine(ax_gap)
    # sharex + despine() would repeat the tick labels on the upper panel.
    ax.tick_params(axis="x", labelbottom=False, bottom=False)
    ax.spines["bottom"].set_visible(False)

    stem = (f"mtp_alignment_compare_{meta_a['label']}_vs_{meta_b['label']}"
            f"_trend_{stat}{spread_suffix}")
    save_figure(fig, stem, output_dir=str(PLOTS_DIR))

    print(f"\n=== {stat_name} GT rank ({spread_name}) at each iteration's own offset ===")
    for i, g in enumerate(groups):
        ca, loa, hia = (v[i] for v in series["a"])
        cb, lob, hib = (v[i] for v in series["b"])
        print(f"  {g.replace(chr(10), ' '):>14}:  {name_a} = {ca:>9,.0f} "
              f"[{loa:,.0f}, {hia:,.0f}]   {name_b} = {cb:>9,.0f} [{lob:,.0f}, {hib:,.0f}]"
              f"   gap = {ratio[i]:,.1f}x")
    return fig


# =========================================================================== #
# Entry point
# =========================================================================== #
def main():
    global CHECKPOINT_PATH, CONFIG_PATH, MODEL_LABEL, MAX_WINDOWS, BATCH_SIZE, ALIGN_FIRST_HEAD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Checkpoint dir (overrides CHECKPOINT_PATH).")
    parser.add_argument("--config", default=None, help="Config yaml (None => DCP).")
    parser.add_argument("--label", default=None, help="Short label for cache/plot filenames.")
    parser.add_argument("--max-windows", type=int, default=None, help="Cap #windows (speed). Omit to keep default.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"Windows per forward pass (default {BATCH_SIZE}; lower if CUDA OOM).")
    parser.add_argument("--align-first-head", action="store_true",
                        help="Checkpoint was trained with align_first_head=True (r1 trained on t+1). "
                             "Default: False (r1 is the untrained attention query).")
    parser.add_argument("--recompute", action="store_true", help="Ignore cache and recompute.")
    parser.add_argument("--plot-only", action="store_true", help="Only plot from cache; never load a model.")
    parser.add_argument("--compare", nargs=2, metavar=("LABEL_MTP", "LABEL_BASELINE"),
                        help="Plot the GT-rank comparison figure from two cached runs "
                             "(by --label). Both runs must have been computed already.")
    parser.add_argument("--legend-labels", nargs=2, metavar=("NAME_MTP", "NAME_BASELINE"),
                        default=None,
                        help="Display names for the two models in the comparison legend "
                             "(default: the cache labels). Only used with --compare.")
    parser.add_argument("--rank-spread", nargs="+", choices=sorted(RANK_SPREADS),
                        default=["logstd", "pct"],
                        help="Trend-plot error bars: 'logstd' = ±1 std in log space "
                             "(geometric), 'pct' = empirical 16th-84th percentiles "
                             "(exact coverage, no distributional assumption), "
                             "'linstd' = raw arithmetic std. Default: logstd pct.")
    args = parser.parse_args()

    if args.compare is not None:
        payload_a, meta_a = load_cached_by_label(args.compare[0])
        payload_b, meta_b = load_cached_by_label(args.compare[1])
        plot_rank_comparison(payload_a, meta_a, payload_b, meta_b,
                             legend_labels=args.legend_labels)
        for spread in args.rank_spread:
            for stat in ("median", "mean"):
                plot_rank_trend(payload_a, meta_a, payload_b, meta_b, stat=stat,
                                legend_labels=args.legend_labels, spread=spread)
        return

    if args.checkpoint is not None:
        CHECKPOINT_PATH = args.checkpoint
    if args.config is not None:
        CONFIG_PATH = args.config
    if args.label is not None:
        MODEL_LABEL = args.label
    if args.max_windows is not None:
        MAX_WINDOWS = args.max_windows
    if args.batch_size is not None:
        BATCH_SIZE = args.batch_size
    if args.align_first_head:
        ALIGN_FIRST_HEAD = True

    print("DEVICE =", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH or "(unset)")

    payload, meta = get_results(recompute=args.recompute, plot_only=args.plot_only)
    plot_results(payload, meta)


if __name__ == "__main__":
    main()
