#!/usr/bin/env python
"""Positional profile of the normalized gate values for a *pretrained* WS-gating model.

Companion to ``gate_value_distribution.py``. That script aggregates the normalized
gate value over *all* token positions; here we keep the position axis: for every
recurrence iteration ``r`` and every sequence position ``s`` we measure the
distribution (across windows) of the per-token normalized gate value, and plot
mean +/- std as a function of the **normalized position** ``s / (seq_len - 1)`` in
``[0, 1]``. This makes profiles comparable across models with different seq_len.

For every recurrence iteration ``r`` the WS aggregation stores
``combined_representation_block.current_gates_normalized[r]`` — a ``(B, S, D)`` tensor
of per-element weights that (elementwise, across iterations) sum to ~1. We reduce it
to a per-token scalar by averaging over the embedding dimension ``D`` (same reduction
as the distribution script), giving one value per (window, position, iteration).

What is cached (per model, under ``CACHE_DIR``)
-----------------------------------------------
* Exact per-position ``sum`` and ``sum of squares`` over windows: two ``(K, S)``
  float64 arrays, plus the window count. From these you can rebuild the exact
  mean/std at *any* position binning after the fact — so all binning/smoothing
  choices live purely in the plotting section.
* Convenience ``pos_mean`` / ``pos_std`` at full per-position resolution.
* A JSON sidecar with the run metadata (checkpoint, seq_len, #windows, K, ...).

Because the heavy measurement is cached, you can freely rewrite the plotting section
(or pass ``--plot-only``) and get an instant turnaround.

Usage
-----
    python gate_value_position.py --checkpoint /path/to/ckpt   # compute (using cache) then plot
    python gate_value_position.py --recompute                  # ignore cache, recompute
    python gate_value_position.py --plot-only                  # plot from cache only (no model load)
    python gate_value_position.py --plot-only --pos-bins 64    # replot with a different binning

* Tokens: a flat uint32 GPT-2 token stream (``TOKEN_CACHE_FILE``).
* Gate source: ``src/modalities/models/gpt2/gpt2_model.py``
  (``CombinedRepresentationGPT2Block.current_gates_normalized``).
* Quantity: normalized gate (matches the "Normalized Gate Value" training plot).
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

# --------------------------------------------------------------------------- #
# Make the modalities package importable.
# --------------------------------------------------------------------------- #
WORKSPACE_ROOT = Path("/leonardo_work/AIFAC_S07_154/bshomali/")
MODALITIES_SRC = WORKSPACE_ROOT / "modalities" / "src"
if str(MODALITIES_SRC) not in sys.path:
    sys.path.insert(0, str(MODALITIES_SRC))


# =========================================================================== #
# Configuration
# =========================================================================== #
# ----- Checkpoint to analyze (edit here or override with --checkpoint) -----
# Must be a combined-representation WS-gating model, otherwise there are no gates.
CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-28__01-27-04_7dac93dbde1d0c9e"  # 5loop 0.01hidden
CONFIG_PATH = None            # None for DCP; path to config yaml otherwise
MODEL_LABEL = "model"         # used in cache/plot filenames
MODEL_KEY = "model_raw"

# ----- Device / batching -----
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8                # windows per forward pass
# Each window contributes exactly one sample per (iteration, position), so #windows
# is the per-position sample size. 512 windows -> std of the mean ~ std/22.
MAX_WINDOWS = 512
SEQ_LEN = None               # None -> use the model's sequence_length

# ----- Tokens -----
TOKEN_CACHE_FILE = Path(
    "/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache/fwedu_sample-10BT_n5000000_seed42.npy"
)

# ----- Plot knobs (plot-time only; never affect the cache) -----
# Number of equal-width position bins for the line plot. The cache stores exact
# per-position sums, so this can be changed freely with --plot-only / --pos-bins.
# None -> plot at full per-position resolution (seq_len points; can look noisy).
N_POS_BINS = 128

# ----- Result cache / output -----
CACHE_DIR = Path("./.gate_pos_cache")
PLOTS_DIR = Path("./plots")


# =========================================================================== #
# Cache helpers
# =========================================================================== #
def _cache_key() -> str:
    """A cache stem that is stable for a given checkpoint + measurement settings."""
    payload = "|".join(
        str(x)
        for x in (
            "per_position_normalized_gate",  # metric tag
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
def _find_gating_block(model):
    """Return (layer_key, block) of the first recurrent block that owns a WS gate."""
    for key in model.transformer.h:
        block = model.transformer.h[key]
        if hasattr(block, "combined_representation_block"):
            return key, block
    raise AssertionError(
        "No recurrent block with a `combined_representation_block` found. "
        "This checkpoint does not use combined-representation gating; there are no gate values."
    )


def analyze_model(token_buffer):
    """Load the model, stream tokens, collect per-position normalized-gate stats, free it.

    Returns a dict of numpy arrays (the cache payload) plus a metadata dict.
    """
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

    # We only need the gate tensors, but the model builds its final `logits` from
    # each_recurrence_logits[0] when use_last_iteration_output_as_final=False, so we must
    # keep return_each_recurrence_output enabled. We still skip the MTP-logit bookkeeping
    # (need_mtp_logits=False) — that list is then filled with cheap dummy tensors.
    if hasattr(model, "return_each_recurrence_output"):
        model.return_each_recurrence_output = True
    if hasattr(model, "need_mtp_logits"):
        model.need_mtp_logits = False
    if hasattr(model, "track_recurrence_embd_similarity"):
        model.track_recurrence_embd_similarity = False

    rec_key, recurrent_block = _find_gating_block(model)
    crb = recurrent_block.combined_representation_block
    K = int(recurrent_block.max_recurrence)
    agg = getattr(crb, "aggregation_type", "?")
    seq_len = SEQ_LEN or int(model.sequence_length)
    print(
        f"[{MODEL_LABEL}] gating block @ layer {rec_key}, K = {K}, "
        f"aggregation_type = {agg}, seq_len = {seq_len}"
    )

    # Window the token stream for this model's sequence length.
    n_windows = len(token_buffer) // seq_len
    windows = token_buffer[: n_windows * seq_len].reshape(n_windows, seq_len)
    windows = torch.from_numpy(windows.astype(np.int64))
    if MAX_WINDOWS is not None:
        windows = windows[:MAX_WINDOWS]
    print(f"[{MODEL_LABEL}] {windows.shape[0]:,} windows of length {seq_len}")

    sample_key = model.sample_key

    # ----- per-position accumulators, one row per iteration -----
    pos_sum = np.zeros((K, seq_len), dtype=np.float64)     # sum over windows
    pos_sum_sq = np.zeros((K, seq_len), dtype=np.float64)  # sum of squares over windows
    windows_seen = 0                                       # per-position sample count

    with torch.no_grad():
        for start in tqdm(range(0, windows.shape[0], BATCH_SIZE), desc=f"{MODEL_LABEL} forward"):
            batch = windows[start : start + BATCH_SIZE].to(DEVICE)
            model({sample_key: batch})  # populates crb.current_gates_normalized

            gates = crb.current_gates_normalized  # list of K x (B, S, D)
            assert len(gates) == K, (len(gates), K)

            for r in range(K):
                g = gates[r]
                assert isinstance(g, torch.Tensor), f"gate[{r}] is not a tensor"
                # Per-token scalar = mean over embedding dim -> (B, S).
                per_tok = g.float().mean(dim=-1)
                assert per_tok.shape[1] == seq_len, (per_tok.shape, seq_len)
                pos_sum[r] += per_tok.sum(dim=0).double().cpu().numpy()
                pos_sum_sq[r] += per_tok.double().pow(2).sum(dim=0).cpu().numpy()

            windows_seen += int(gates[0].shape[0])

    pos_mean = pos_sum / windows_seen
    pos_var = np.maximum(pos_sum_sq / windows_seen - pos_mean**2, 0.0)
    pos_std = np.sqrt(pos_var)

    print(f"[{MODEL_LABEL}] aggregated {windows_seen:,} windows ({windows_seen * seq_len:,} tokens)")
    for r in range(K):
        print(
            f"    iter {r + 1}: pos-mean range=[{pos_mean[r].min():.4f}, {pos_mean[r].max():.4f}]  "
            f"first-pos={pos_mean[r][0]:.4f}  last-pos={pos_mean[r][-1]:.4f}"
        )

    payload = {
        "iterations": np.arange(1, K + 1),
        "pos_sum": pos_sum,          # (K, S) exact — enables any later rebinning
        "pos_sum_sq": pos_sum_sq,    # (K, S) exact
        "n_windows": np.int64(windows_seen),
        "pos_mean": pos_mean,        # (K, S) convenience
        "pos_std": pos_std,          # (K, S) convenience
    }
    meta = {
        "label": MODEL_LABEL,
        "checkpoint_path": CHECKPOINT_PATH,
        "config_path": CONFIG_PATH,
        "aggregation_type": str(agg),
        "quantity": "current_gates_normalized (per-token mean over D), per sequence position",
        "K": K,
        "seq_len": seq_len,
        "n_windows": int(windows_seen),
        "n_tokens": int(windows_seen * seq_len),
        "token_file": TOKEN_CACHE_FILE.name,
    }

    # Free everything.
    del model, tokenizer, recurrent_block, crb, windows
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
def _binned_stats(payload, n_bins):
    """Mean and across-input std per normalized-position bin, from the cached sums.

    The band must reflect variability across prompts/inputs only. So we first take
    mean and variance *across windows* at every single position, then average those
    within each bin (RMS for the std). Pooling all of a bin's samples instead would
    also absorb the drift of the mean across the bin's positions into the band.
    Returns (x_centers, mean, std) with shapes (n_bins,), (K, n_bins), (K, n_bins).
    """
    pos_sum = payload["pos_sum"]        # (K, S)
    pos_sum_sq = payload["pos_sum_sq"]  # (K, S)
    n_windows = int(payload["n_windows"])
    K, S = pos_sum.shape

    pos_mean = pos_sum / n_windows
    pos_var = np.maximum(pos_sum_sq / n_windows - pos_mean**2, 0.0)

    if n_bins is None or n_bins >= S:
        return np.arange(S) / max(S - 1, 1), pos_mean, np.sqrt(pos_var)

    bins = np.array_split(np.arange(S), n_bins)
    x = np.array([b.mean() for b in bins]) / max(S - 1, 1)
    mean = np.stack([pos_mean[:, b].mean(axis=1) for b in bins], axis=1)
    std = np.sqrt(np.stack([pos_var[:, b].mean(axis=1) for b in bins], axis=1))
    return x, mean, std


def plot_results(payload, meta, n_bins=N_POS_BINS):
    """Mean gate value vs. normalized position, one line per iteration, ±std bands."""
    iters = payload["iterations"]
    K = len(iters)
    x, mean, std = _binned_stats(payload, n_bins)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    cmap = plt.get_cmap("viridis")
    for r in range(K):
        color = cmap(r / max(K - 1, 1))
        ax.plot(x, mean[r], color=color, linewidth=1.6, label=f"iter {iters[r]}")
        ax.fill_between(x, mean[r] - std[r], mean[r] + std[r], color=color, alpha=0.18, linewidth=0)

    ax.set_xlabel("Normalized position in sequence")
    ax.set_ylabel("Normalized gate value")
    ax.set_xlim(0.0, 1.0)
    ax.set_title(
        f"Normalized gate value vs. position (mean ± std across inputs)\n"
        f"[{meta['label']}]  K={meta['K']}, {meta['n_windows']:,} windows × seq_len {meta['seq_len']}"
    )
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=False, ncol=min(K, 3))
    fig.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)
    stem = f"gate_value_position_{meta['label']}"
    for ext in ("pdf", "png"):
        out = PLOTS_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=150)
        print(f"Saved plot -> {out}")
    return fig


# =========================================================================== #
# Entry point
# =========================================================================== #
def main():
    global CHECKPOINT_PATH, CONFIG_PATH, MODEL_LABEL, MAX_WINDOWS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Checkpoint dir (overrides CHECKPOINT_PATH).")
    parser.add_argument("--config", default=None, help="Config yaml (None => DCP).")
    parser.add_argument("--label", default=None, help="Short label for cache/plot filenames.")
    parser.add_argument("--max-windows", type=int, default=None, help="Cap #windows (speed). Omit to keep default.")
    parser.add_argument("--pos-bins", type=int, default=None,
                        help=f"#position bins for the plot (default {N_POS_BINS}; 0 = full resolution).")
    parser.add_argument("--recompute", action="store_true", help="Ignore cache and recompute.")
    parser.add_argument("--plot-only", action="store_true", help="Only plot from cache; never load a model.")
    args = parser.parse_args()

    if args.checkpoint is not None:
        CHECKPOINT_PATH = args.checkpoint
    if args.config is not None:
        CONFIG_PATH = args.config
    if args.label is not None:
        MODEL_LABEL = args.label
    if args.max_windows is not None:
        MAX_WINDOWS = args.max_windows
    n_bins = N_POS_BINS if args.pos_bins is None else (args.pos_bins or None)

    print("DEVICE =", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH or "(unset)")

    payload, meta = get_results(recompute=args.recompute, plot_only=args.plot_only)
    plot_results(payload, meta, n_bins=n_bins)


if __name__ == "__main__":
    main()
