#!/usr/bin/env python
"""Per-POS-tag profile of the normalized gate values for a *pretrained* WS-gating model.

Companion to ``gate_value_position.py``. Instead of keeping the *position* axis, we
keep the *token identity* axis, following the "Token Identity" analysis of the
dual-path routing paper (arXiv:2605.30202, Sec. 4.3 / Fig. 7): every token is
labelled with its universal POS tag (spaCy ``en_core_web_sm``: ADJ, ADP, ADV, AUX,
CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SPACE, SYM, VERB, X)
and we measure, for every recurrence iteration ``r`` and every tag ``t``, the
distribution of the per-token normalized gate value.

Outputs (analog of the paper's Fig. 7):
* a heatmap of the mean normalized gate value per (POS tag x iteration), tags
  sorted by the mean gate of the last iteration ("deep-leaning" at the top);
* a line plot of each tag's mean gate across iterations — the same numbers with
  the loop axis spatial, so early- vs late-leaning tag profiles are comparable;
* a grouped bar plot (tags on the x-axis, one bar per iteration) of the same
  means, with +/- std error bars across tokens;
* K side-by-side horizontal boxplot panels (Fig. 7e style), one per iteration,
  all sharing the heatmap's tag order and x-limits, so reading them left-to-right
  shows how each tag's per-token gate distribution shifts across the loops.
Raw per-token gate samples per (tag, iteration) are cached, so plot variants are
a plotting-section edit away with ``--plot-only``.

POS tagging pipeline
--------------------
The token stream is GPT-2 BPE ids. For each window we reconstruct the byte string
via the GPT-2 byte-level vocabulary, decode it incrementally to get an exact
character span per BPE token, run spaCy on the decoded text, and assign each BPE
token the POS tag of the spaCy token with the largest character overlap
(whitespace-only BPE tokens get SPACE). Tags are cached per
(token file, seq_len, n_windows) — independent of the model checkpoint.

What is cached (per model, under ``CACHE_DIR``)
-----------------------------------------------
* Exact per-(tag, iteration) ``sum``, ``sum of squares`` and ``count`` (float64 /
  int64), so mean/std per cell are exact.
* A subsample of raw per-token gate values per (tag, iteration) for boxplots.
* A JSON sidecar with the run metadata.

Usage
-----
    python gate_value_pos_tag.py --checkpoint /path/to/ckpt   # compute (using cache) then plot
    python gate_value_pos_tag.py --recompute                  # ignore cache, recompute
    python gate_value_pos_tag.py --plot-only                  # plot from cache only (no model load)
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

# set HF_HUB_OFFLINE=1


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
# CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-30__12-15-57_129317f30a91da23" #L=9
CHECKPOINT_PATH = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-28__01-27-04_7dac93dbde1d0c9e" #L=5
CONFIG_PATH = None            # None for DCP; path to config yaml otherwise
MODEL_LABEL = "model"         # used in cache/plot filenames
MODEL_KEY = "model_raw"

# ----- Device / batching -----
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Windows per forward pass. With return_each_recurrence_output the model keeps
# per-iteration logits (K x B x S x vocab), so memory scales with K; K=9 at
# seq_len 2048 OOMs a 64 GiB GPU at batch 8 but fits at 2.
BATCH_SIZE = 2
MAX_WINDOWS = 512
SEQ_LEN = None               # None -> use the model's sequence_length

# ----- Tokens -----
TOKEN_CACHE_FILE = Path(
    "/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache/fwedu_sample-10BT_n5000000_seed42.npy"
)
TOKENIZER_NAME = "gpt2"       # the vocabulary the token stream was produced with

# ----- POS tagging -----
SPACY_MODEL = "en_core_web_sm"
# Universal POS tags, fixed order (spaCy's UD tagset + SPACE); index = tag id.
POS_TAGS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SPACE", "SYM", "VERB", "X",
]
TAG_TO_ID = {t: i for i, t in enumerate(POS_TAGS)}

# ----- Boxplot subsampling -----
MAX_SAMPLES_PER_CELL = 20_000  # raw gate values kept per (tag, iteration)

# ----- Result cache / output -----
CACHE_DIR = Path("./.gate_pos_tag_cache")
PLOTS_DIR = Path("./plots")


# =========================================================================== #
# Cache helpers
# =========================================================================== #
def _cache_key() -> str:
    """A cache stem that is stable for a given checkpoint + measurement settings."""
    payload = "|".join(
        str(x)
        for x in (
            "per_pos_tag_normalized_gate",  # metric tag
            MODEL_LABEL,
            CHECKPOINT_PATH,
            CONFIG_PATH,
            MAX_WINDOWS,
            SEQ_LEN,
            TOKEN_CACHE_FILE.name,
            SPACY_MODEL,
        )
    )
    digest = hashlib.md5(payload.encode()).hexdigest()[:10]
    safe_label = MODEL_LABEL.replace("/", "_")
    return f"{safe_label}_{digest}"


def _npz_path() -> Path:
    return CACHE_DIR / f"{_cache_key()}.npz"


def _meta_path() -> Path:
    return CACHE_DIR / f"{_cache_key()}.json"


def _tags_cache_path(seq_len: int, n_windows: int) -> Path:
    payload = f"pos_tags|{TOKEN_CACHE_FILE.name}|{TOKENIZER_NAME}|{SPACY_MODEL}|{seq_len}|{n_windows}"
    digest = hashlib.md5(payload.encode()).hexdigest()[:10]
    return CACHE_DIR / f"pos_tags_{seq_len}_{n_windows}_{digest}.npy"


# =========================================================================== #
# GPT-2 byte-level decoding with exact per-token character spans
# =========================================================================== #
def _bytes_to_unicode():
    """GPT-2's fixed byte <-> printable-unicode bijection (as in the original repo)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _token_char_spans(token_strings, unicode_to_byte):
    """Decode a window's BPE tokens to (text, [(start, end) char span per token]).

    Multi-byte UTF-8 characters can straddle BPE token boundaries, so we feed each
    token's bytes through one incremental decoder and count the characters emitted.
    """
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    spans, pieces, pos = [], [], 0
    for tok in token_strings:
        chunk = decoder.decode(bytes(unicode_to_byte[ch] for ch in tok))
        pieces.append(chunk)
        spans.append((pos, pos + len(chunk)))
        pos += len(chunk)
    tail = decoder.decode(b"", True)
    if tail and spans:
        pieces.append(tail)
        s, _ = spans[-1]
        spans[-1] = (s, pos + len(tail))
    return "".join(pieces), spans


def pos_tag_windows(windows: np.ndarray) -> np.ndarray:
    """Tag every BPE token in ``windows`` (W, S) with a universal-POS tag id (W, S) uint8."""
    import spacy
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    byte_encoder = _bytes_to_unicode()
    unicode_to_byte = {c: b for b, c in byte_encoder.items()}

    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])
    nlp.max_length = 10_000_000

    n_windows, seq_len = windows.shape
    tags = np.full((n_windows, seq_len), TAG_TO_ID["X"], dtype=np.uint8)

    texts_and_spans = []
    for w in range(n_windows):
        token_strings = tokenizer.convert_ids_to_tokens([int(t) for t in windows[w]])
        texts_and_spans.append(_token_char_spans(token_strings, unicode_to_byte))

    docs = nlp.pipe((t for t, _ in texts_and_spans), batch_size=8)
    for w, doc in enumerate(tqdm(docs, total=n_windows, desc="POS tagging")):
        _, spans = texts_and_spans[w]
        # spaCy tokens as (start, end, tag_id), in order.
        sp_tokens = [(t.idx, t.idx + len(t.text), TAG_TO_ID.get(t.pos_, TAG_TO_ID["X"])) for t in doc]
        j = 0
        for i, (bs, be) in enumerate(spans):
            if be <= bs:  # empty span (byte fragment) -> inherit previous token's tag
                tags[w, i] = tags[w, i - 1] if i > 0 else TAG_TO_ID["SPACE"]
                continue
            while j < len(sp_tokens) and sp_tokens[j][1] <= bs:
                j += 1
            # Largest character overlap among spaCy tokens intersecting [bs, be).
            best_tag, best_ov = TAG_TO_ID["SPACE"], 0
            k = j
            while k < len(sp_tokens) and sp_tokens[k][0] < be:
                ss, se, tid = sp_tokens[k]
                ov = min(be, se) - max(bs, ss)
                if ov > best_ov:
                    best_tag, best_ov = tid, ov
                k += 1
            # spaCy skips inter-token whitespace entirely; a BPE token with no
            # overlapping spaCy token is pure whitespace -> SPACE (the default).
            tags[w, i] = best_tag
    return tags


def get_pos_tags(windows: np.ndarray) -> np.ndarray:
    """Cached wrapper around :func:`pos_tag_windows`."""
    path = _tags_cache_path(*windows.shape)
    if path.exists():
        print(f"[pos-tags] loading cached tags from {path}")
        return np.load(path)
    tags = pos_tag_windows(windows)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(path, tags)
    counts = np.bincount(tags.ravel(), minlength=len(POS_TAGS))
    total = counts.sum()
    print(f"[pos-tags] cached -> {path}")
    for tid in np.argsort(-counts):
        if counts[tid]:
            print(f"    {POS_TAGS[tid]:>6}: {counts[tid]:>9,} ({100 * counts[tid] / total:.1f}%)")
    return tags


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
    """Load the model, stream tokens, collect per-(tag, iteration) gate stats, free it."""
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
    windows_np = token_buffer[: n_windows * seq_len].reshape(n_windows, seq_len)
    if MAX_WINDOWS is not None:
        windows_np = windows_np[:MAX_WINDOWS]
    print(f"[{MODEL_LABEL}] {windows_np.shape[0]:,} windows of length {seq_len}")

    tags = get_pos_tags(windows_np)  # (W, S) uint8
    windows = torch.from_numpy(windows_np.astype(np.int64))

    sample_key = model.sample_key
    T = len(POS_TAGS)
    rng = np.random.default_rng(0)

    # ----- per-(iteration, tag) accumulators -----
    tag_sum = np.zeros((K, T), dtype=np.float64)
    tag_sum_sq = np.zeros((K, T), dtype=np.float64)
    tag_count = np.zeros(T, dtype=np.int64)  # tag counts are iteration-independent
    samples = [[[] for _ in range(T)] for _ in range(K)]  # raw values for boxplots
    windows_seen = 0

    with torch.no_grad():
        for start in tqdm(range(0, windows.shape[0], BATCH_SIZE), desc=f"{MODEL_LABEL} forward"):
            batch = windows[start : start + BATCH_SIZE].to(DEVICE)
            model({sample_key: batch})  # populates crb.current_gates_normalized

            gates = crb.current_gates_normalized  # list of K x (B, S, D)
            assert len(gates) == K, (len(gates), K)

            batch_tags = tags[start : start + BATCH_SIZE].ravel()  # (B*S,)
            tag_count += np.bincount(batch_tags, minlength=T)

            for r in range(K):
                # Per-token scalar = mean over embedding dim -> flattened (B*S,).
                per_tok = gates[r].float().mean(dim=-1).double().cpu().numpy().ravel()
                tag_sum[r] += np.bincount(batch_tags, weights=per_tok, minlength=T)
                tag_sum_sq[r] += np.bincount(batch_tags, weights=per_tok**2, minlength=T)
                for t in range(T):
                    if len(samples[r][t]) < MAX_SAMPLES_PER_CELL:
                        vals = per_tok[batch_tags == t]
                        if len(vals) > 256:  # keep the reservoir growth cheap
                            vals = rng.choice(vals, 256, replace=False)
                        samples[r][t].extend(vals.tolist())

            windows_seen += int(gates[0].shape[0])

    print(f"[{MODEL_LABEL}] aggregated {windows_seen:,} windows ({windows_seen * seq_len:,} tokens)")

    payload = {
        "iterations": np.arange(1, K + 1),
        "tag_sum": tag_sum,          # (K, T) exact
        "tag_sum_sq": tag_sum_sq,    # (K, T) exact
        "tag_count": tag_count,      # (T,)
        "pos_tags": np.array(POS_TAGS),
    }
    for r in range(K):
        for t in range(T):
            payload[f"samples_r{r}_t{t}"] = np.array(samples[r][t], dtype=np.float32)

    meta = {
        "label": MODEL_LABEL,
        "checkpoint_path": CHECKPOINT_PATH,
        "config_path": CONFIG_PATH,
        "aggregation_type": str(agg),
        "quantity": "current_gates_normalized (per-token mean over D), per universal POS tag",
        "K": K,
        "seq_len": seq_len,
        "n_windows": int(windows_seen),
        "n_tokens": int(windows_seen * seq_len),
        "token_file": TOKEN_CACHE_FILE.name,
        "spacy_model": SPACY_MODEL,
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
def plot_results(payload, meta):
    """Fig. 7 analog: (a) mean gate per tag x iteration heatmap, (b) last-iter boxplots."""
    iters = payload["iterations"]
    K = len(iters)
    pos_tags = [str(t) for t in payload["pos_tags"]]
    T = len(pos_tags)

    tag_count = payload["tag_count"].astype(np.float64)  # (T,)
    present = tag_count > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        tag_mean = payload["tag_sum"] / tag_count[None, :]  # (K, T)
        tag_std = np.sqrt(np.maximum(payload["tag_sum_sq"] / tag_count[None, :] - tag_mean**2, 0.0))

    # Sort tags by the mean gate of the LAST iteration: "deep-leaning" at the bottom,
    # mirroring the paper's deep-share ordering. Absent tags are dropped.
    order = [t for t in np.argsort(tag_mean[-1]) if present[t]][::-1]

    h_top, h_bar, h_bxp = 0.42 * len(order) + 1.4, 4.2, 0.34 * len(order) + 1.2
    fig = plt.figure(figsize=(13.0, h_top + h_bar + h_bxp + 2.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.15], height_ratios=[h_top, h_bar, h_bxp],
                          hspace=0.34, wspace=0.28)
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_box = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])
    gs_bxp = gs[2, :].subgridspec(1, K, wspace=0.10)
    axes_bxp = [fig.add_subplot(gs_bxp[0, r]) for r in range(K)]

    # ----- (a) heatmap: tags x iterations, mean normalized gate value -----
    hm = tag_mean[:, order].T  # (T_present, K)
    im = ax_hm.imshow(hm, aspect="auto", cmap="viridis")
    ax_hm.set_xticks(range(K), [str(i) for i in iters])
    ax_hm.set_yticks(range(len(order)), [pos_tags[t] for t in order])
    ax_hm.set_xlabel("Recurrence iteration")
    ax_hm.set_title("Mean normalized gate value")
    thresh = hm.min() + 0.5 * (hm.max() - hm.min())
    for yi in range(hm.shape[0]):
        for xi in range(K):
            ax_hm.text(
                xi, yi, f"{hm[yi, xi]:.3f}", ha="center", va="center", fontsize=7,
                color="white" if hm[yi, xi] < thresh else "black",
            )
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    # ----- (b) per-tag gate profile across loops: one line per tag -----
    # Same data as the heatmap, but with the loop axis spatial so the *shape* of
    # each tag's allocation over iterations (early- vs late-leaning) is comparable.
    cmap = plt.get_cmap("viridis")
    for rank, t in enumerate(order):  # `order` is sorted by last-iteration mean
        color = cmap(1.0 - rank / max(len(order) - 1, 1))
        ax_box.plot(iters, tag_mean[:, t], color=color, linewidth=1.4, marker="o",
                    markersize=3, label=pos_tags[t])
    ax_box.axhline(1.0 / K, color="gray", linestyle="--", linewidth=1.0)
    ax_box.text(iters[0], 1.0 / K, f" uniform 1/K = {1 / K:.2f}", va="bottom",
                ha="left", fontsize=8, color="gray")
    ax_box.set_xlabel("Recurrence iteration")
    ax_box.set_ylabel("Mean normalized gate value")
    ax_box.set_xticks(list(iters))
    ax_box.set_title("Gate profile across loops, per POS tag")
    ax_box.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                  fontsize=8, handlelength=1.4, labelspacing=0.35)
    ax_box.grid(True, linestyle=":", alpha=0.6)

    # ----- (c) grouped bars: per tag, one bar per iteration -----
    n_tags = len(order)
    group_width = 0.82
    bar_w = group_width / K
    xs = np.arange(n_tags)
    for r in range(K):
        ax_bar.bar(
            xs - group_width / 2 + (r + 0.5) * bar_w, tag_mean[r, order], width=bar_w,
            color=cmap(r / max(K - 1, 1)), label=f"iter {iters[r]}",
            yerr=tag_std[r, order],
            error_kw=dict(elinewidth=0.7, ecolor="0.35", capsize=1.2, alpha=0.8),
        )
    ax_bar.axhline(1.0 / K, color="gray", linestyle="--", linewidth=1.0)
    ax_bar.text(n_tags - 0.5, 1.0 / K, f"uniform 1/K = {1 / K:.2f}", va="bottom",
                ha="right", fontsize=8, color="gray")
    ax_bar.set_xticks(xs, [pos_tags[t] for t in order])
    ax_bar.set_xlim(-0.6, n_tags - 0.4)
    ax_bar.set_ylabel("Mean normalized gate value")
    ax_bar.set_title("Per-iteration gate value by POS tag")
    ax_bar.legend(loc="upper right", frameon=False, fontsize=8, ncol=min(K, 5))
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6)

    # ----- (d) horizontal boxplots, one panel per iteration (Fig. 7e style x K) -----
    # Every panel keeps the SAME tag order as the heatmap, so reading the K panels
    # left-to-right shows how each tag's per-token gate distribution shifts with
    # the loop index.
    all_samples = [
        [np.asarray(payload.get(f"samples_r{r}_t{t}", np.empty(0))) for t in order]
        for r in range(K)
    ]
    lo = min(np.percentile(v, 1) for row in all_samples for v in row if len(v))
    hi = max(np.percentile(v, 99) for row in all_samples for v in row if len(v))
    pad = 0.05 * (hi - lo)
    ypos = np.arange(len(order), 0, -1)  # order[0] (deepest-leaning) at the top
    for r, ax in enumerate(axes_bxp):
        data = all_samples[r]
        keep = [i for i in range(len(order)) if len(data[i])]
        bxp = ax.boxplot(
            [data[i] for i in keep], vert=False, positions=ypos[keep],
            showfliers=False, patch_artist=True, widths=0.62,
        )
        color = cmap(r / max(K - 1, 1))
        for patch in bxp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for med in bxp["medians"]:
            med.set_color("black")
        ax.axvline(1.0 / K, color="gray", linestyle="--", linewidth=0.9)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(0.3, len(order) + 0.7)
        ax.set_title(f"iter {iters[r]}", fontsize=9)
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
        ax.tick_params(axis="x", labelsize=7)
        if r == 0:
            ax.set_yticks(ypos, [f"{pos_tags[t]}  (n={int(tag_count[t]):,})" for t in order])
        else:
            ax.set_yticks(ypos, [])
    axes_bxp[K // 2].set_xlabel(
        f"Normalized gate value (per token); dashed line = uniform 1/K = {1 / K:.2f}"
    )

    for ax in (ax_hm, ax_box, ax_bar, *axes_bxp):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Normalized gate value by universal POS tag  [{meta['label']}]  "
        f"K={meta['K']}, {meta['n_windows']:,} windows × seq_len {meta['seq_len']}",
        fontsize=11,
        y=0.995,
    )
    fig.subplots_adjust(top=0.94, bottom=0.05, left=0.12, right=0.90)

    PLOTS_DIR.mkdir(exist_ok=True)
    stem = f"gate_value_pos_tag_{meta['label']}"
    for ext in ("pdf", "png"):
        out = PLOTS_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=150)
        print(f"Saved plot -> {out}")
    return fig


# =========================================================================== #
# Entry point
# =========================================================================== #
def main():
    global CHECKPOINT_PATH, CONFIG_PATH, MODEL_LABEL, MAX_WINDOWS, BATCH_SIZE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Checkpoint dir (overrides CHECKPOINT_PATH).")
    parser.add_argument("--config", default=None, help="Config yaml (None => DCP).")
    parser.add_argument("--label", default=None, help="Short label for cache/plot filenames.")
    parser.add_argument("--max-windows", type=int, default=None, help="Cap #windows (speed). Omit to keep default.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"Windows per forward pass (default {BATCH_SIZE}; lower if CUDA OOM).")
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
    if args.batch_size is not None:
        BATCH_SIZE = args.batch_size

    print("DEVICE =", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH or "(unset)")

    payload, meta = get_results(recompute=args.recompute, plot_only=args.plot_only)
    plot_results(payload, meta)


if __name__ == "__main__":
    main()
