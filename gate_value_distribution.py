#!/usr/bin/env python
"""Per-iteration normalized-gate-value distribution for a *pretrained* WS-gating model.

The training-time plot ("Normalized Gate Value" per iteration) shows, for each
recurrence iteration ``r``, the mean gate value together with its spread across
tokens, as it evolves over training steps. Here the model is **fixed** (a single
pretrained checkpoint), so there is no training-step axis. Instead we push a large
batch of tokens through the frozen model and characterise, for each iteration, the
*distribution of the normalized gate value across tokens*.

For every recurrence iteration ``r`` the WS aggregation stores
``combined_representation_block.current_gates_normalized[r]`` — a ``(B, S, D)`` tensor
of per-element weights that (elementwise, across iterations) sum to ~1. We reduce it
to a per-token scalar by averaging over the embedding dimension ``D`` (so each token
gets one normalized weight per iteration), and aggregate those scalars over all
tokens.

What is cached (per model, under ``CACHE_DIR``)
-----------------------------------------------
* Exact ``mean`` and ``std`` across all tokens (the two numbers the training plot shows).
* An exact histogram over ``[0, 1]`` (all tokens) — lets you rebuild any density later.
* A bounded, evenly-strided subsample of the raw per-token values — convenient for
  violin/box plots without recomputing.
* A JSON sidecar with the run metadata (checkpoint, seq_len, #windows, K, ...).

Because the heavy measurement is cached, you can freely rewrite the plotting section
(or pass ``--plot-only``) and get an instant turnaround.

Usage
-----
    python gate_value_distribution.py --checkpoint /path/to/ckpt   # compute (using cache) then plot
    python gate_value_distribution.py --recompute                  # ignore cache, recompute
    python gate_value_distribution.py --plot-only                  # plot from cache only (no model load)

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
# CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-06-11__06-56-58_5d965d1f03df0149" # 5loop, LeanredLastOnly         # <-- set your checkpoint dir, or pass --checkpoint
CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-28__01-27-04_7dac93dbde1d0c9e" #5loop 0.01hidden
CONFIG_PATH = None            # None for DCP; path to config yaml otherwise
MODEL_LABEL = "model"         # used in cache/plot filenames
MODEL_KEY = "model_raw"

# ----- Device / batching -----
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8                # windows per forward pass
# The gate distribution stabilises with far fewer than the full 5M tokens; a few
# hundred windows is plenty and fast. Set to None to use the entire token stream.
MAX_WINDOWS = 512
SEQ_LEN = None               # None -> use the model's sequence_length

# ----- Tokens -----
TOKEN_CACHE_FILE = Path(
    "/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache/fwedu_sample-10BT_n5000000_seed42.npy"
)

# ----- Distribution capture knobs -----
N_HIST_BINS = 256            # histogram bins over [0, 1] (exact, over all tokens)
SAMPLE_CAP = 400_000         # max per-token values kept per iteration (for violins)

# ----- Result cache / output -----
CACHE_DIR = Path("./.gate_dist_cache")
PLOTS_DIR = Path("./plots")


# =========================================================================== #
# Cache helpers
# =========================================================================== #
def _cache_key() -> str:
    """A cache stem that is stable for a given checkpoint + measurement settings."""
    payload = "|".join(
        str(x)
        for x in (
            "per_iter_normalized_gate_distribution",  # metric tag
            MODEL_LABEL,
            CHECKPOINT_PATH,
            CONFIG_PATH,
            MAX_WINDOWS,
            SEQ_LEN,
            N_HIST_BINS,
            SAMPLE_CAP,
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
    """Load the model, stream tokens, collect per-iteration normalized-gate stats, free it.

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

    # ----- accumulators (one entry per iteration) -----
    sum_v = np.zeros(K, dtype=np.float64)       # sum of per-token gate value
    sum_sq = np.zeros(K, dtype=np.float64)      # sum of squares (for std)
    count = 0                                    # #tokens (same for every iteration)
    hist_edges = np.linspace(0.0, 1.0, N_HIST_BINS + 1)
    hist_counts = np.zeros((K, N_HIST_BINS), dtype=np.int64)
    gmin = np.full(K, np.inf)
    gmax = np.full(K, -np.inf)

    # Evenly-strided subsample so memory stays bounded regardless of #tokens.
    expected_total = int(windows.shape[0]) * seq_len
    stride = max(1, expected_total // SAMPLE_CAP)
    sample_bufs = [[] for _ in range(K)]
    phase = 0  # running offset into the flattened token stream (keeps stride even)

    with torch.no_grad():
        for start in tqdm(range(0, windows.shape[0], BATCH_SIZE), desc=f"{MODEL_LABEL} forward"):
            batch = windows[start : start + BATCH_SIZE].to(DEVICE)
            model({sample_key: batch})  # populates crb.current_gates_normalized

            gates = crb.current_gates_normalized  # list of K x (B, S, D)
            assert len(gates) == K, (len(gates), K)

            for r in range(K):
                g = gates[r]
                assert isinstance(g, torch.Tensor), f"gate[{r}] is not a tensor"
                # Per-token scalar = mean over embedding dim -> (B, S) -> flat.
                per_tok = g.float().mean(dim=-1).reshape(-1).cpu().numpy()
                sum_v[r] += per_tok.sum(dtype=np.float64)
                sum_sq[r] += np.square(per_tok, dtype=np.float64).sum()
                hc, _ = np.histogram(per_tok, bins=hist_edges)
                hist_counts[r] += hc
                gmin[r] = min(gmin[r], float(per_tok.min()))
                gmax[r] = max(gmax[r], float(per_tok.max()))
                # bounded subsample
                take = per_tok[phase % stride :: stride] if stride > 1 else per_tok
                sample_bufs[r].append(take.astype(np.float16))

            # advance count/phase using iteration 0's token count (all iters identical)
            n_tok_batch = int(gates[0].shape[0] * gates[0].shape[1])
            count += n_tok_batch
            phase += n_tok_batch

    mean = (sum_v / count)
    var = np.maximum(sum_sq / count - mean**2, 0.0)
    std = np.sqrt(var)

    # finalize subsample (cap once more in case stride under-shot)
    samples = []
    for r in range(K):
        s = np.concatenate(sample_bufs[r]) if sample_bufs[r] else np.zeros(0, np.float16)
        if s.shape[0] > SAMPLE_CAP:
            idx = np.linspace(0, s.shape[0] - 1, SAMPLE_CAP).astype(np.int64)
            s = s[idx]
        samples.append(s)
    # ragged -> stack with equal length (all ~SAMPLE_CAP, but guard anyway)
    min_len = min(s.shape[0] for s in samples)
    sample_arr = np.stack([s[:min_len] for s in samples], axis=0)  # (K, min_len)

    if np.any(gmin < -1e-4) or np.any(gmax > 1.0 + 1e-4):
        print(f"WARNING: gate values outside [0,1]: min={gmin.min():.4f} max={gmax.max():.4f}")

    print(f"[{MODEL_LABEL}] aggregated over {count:,} token positions")
    for r in range(K):
        print(f"    iter {r + 1}: mean={mean[r]:.4f}  std={std[r]:.4f}  "
              f"range=[{gmin[r]:.4f}, {gmax[r]:.4f}]")

    payload = {
        "iterations": np.arange(1, K + 1),
        "mean": mean,
        "std": std,
        "gmin": gmin,
        "gmax": gmax,
        "hist_edges": hist_edges,
        "hist_counts": hist_counts,
        "sample": sample_arr,
    }
    meta = {
        "label": MODEL_LABEL,
        "checkpoint_path": CHECKPOINT_PATH,
        "config_path": CONFIG_PATH,
        "aggregation_type": str(agg),
        "quantity": "current_gates_normalized (per-token mean over D)",
        "K": K,
        "seq_len": seq_len,
        "n_windows": int(windows.shape[0]),
        "n_tokens": int(count),
        "n_hist_bins": N_HIST_BINS,
        "sample_per_iter": int(sample_arr.shape[1]),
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
# Plotting  (edit freely — re-run with cached results for instant turnaround)
# =========================================================================== #
def plot_results(payload, meta):
    """Violin per iteration: distribution of the normalized gate value across tokens."""
    iters = payload["iterations"]
    mean = payload["mean"]
    std = payload["std"]
    sample = payload["sample"]  # (K, n)
    K = len(iters)

    data = [sample[r].astype(np.float64) for r in range(K)]
    positions = list(range(1, K + 1))

    fig, ax = plt.subplots(figsize=(1.6 * K + 2, 4.2))
    parts = ax.violinplot(
        data, positions=positions, showmeans=False, showextrema=False, widths=0.8
    )
    cmap = plt.get_cmap("viridis")
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(cmap(i / max(K - 1, 1)))
        body.set_edgecolor("black")
        body.set_alpha(0.65)

    # Overlay mean +/- std for each iteration.
    ax.errorbar(
        positions, mean, yerr=std, fmt="o", color="black",
        capsize=4, markersize=4, linewidth=1.2, label="mean ± std (across tokens)",
    )

    ax.set_xlabel("Recurrence iteration")
    ax.set_ylabel("Normalized gate value")
    ax.set_xticks(positions)
    ax.set_xticklabels([str(i) for i in iters])
    ax.set_title(
        f"Per-iteration normalized-gate distribution across tokens\n"
        f"[{meta['label']}]  K={meta['K']}, {meta['n_tokens']:,} tokens"
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)
    stem = f"gate_value_distribution_{meta['label']}"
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

    print("DEVICE =", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH or "(unset)")

    payload, meta = get_results(recompute=args.recompute, plot_only=args.plot_only)
    plot_results(payload, meta)


if __name__ == "__main__":
    main()
