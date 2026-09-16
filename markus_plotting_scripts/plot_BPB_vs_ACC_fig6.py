#!/usr/bin/env python3
"""Figure 6: Accuracy vs. BPB trade-off and sensitivity.

Generates:
1. plots/bpb_vs_acc_sensitivity.png — Two panels: Accuracy vs. BPB (scatter & quadratic fit) and Local slope dACC/dBPB
2. plots/BPB_vs_ACC_sensitivity_and_ACC.png — Two panels: GSM8K Accuracy vs. Loops and Sensitivity ACC vs. BPB (linear fit)
"""

import sys
from pathlib import Path

# Resolve root directory to support running from within adapted_plots or root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless-safe
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from plot_style import apply_base_style, get_colors, get_gradient, despine
apply_base_style()
colors_dict = get_colors()

# Adjust font sizes for Figure 6 to match its compact layout proportion
matplotlib.rcParams.update({
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
})

PLOTS_DIR = ROOT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = ROOT_DIR / ".wandb_cache"

RUN_MAPPING = {
    # ACC runs
    "4syest5b": "LoopMTP (k=7)",
    "sou7e1qa": "LoopMTP (k=9)",
    "snksxen7": "LoopMTP (k=11)",
    "udv2wpb0": "LoopMTP (k=13)",
    "cznfs3qy": "LoopMTP (k=15)",
    # BPB runs
    "2o1440xt": "LoopMTP (k=7)",
    "606f3mwt": "LoopMTP (k=9)",
    "zjokulqz": "LoopMTP (k=11)",
    "rpr72lj4": "LoopMTP (k=13)",
    "bopx80fl": "LoopMTP (k=15)",
}

ACC_RUNS = ["4syest5b", "sou7e1qa", "snksxen7", "udv2wpb0", "cznfs3qy"]
BPB_RUNS = ["2o1440xt", "606f3mwt", "zjokulqz", "rpr72lj4", "bopx80fl"]
LABELS = ["L=7", "L=9", "L=11", "L=13", "L=15"]

def load_data():
    all_bpb, all_acc, point_labels = [], [], []
    ACC_KEY = "eval_full/gsm8k::olmes"
    BPB_KEY = "eval_full/olmo3:base_easy:math_bpb"

    for acc_id, bpb_id, label in zip(ACC_RUNS, BPB_RUNS, LABELS):
        acc_path = CACHE_DIR / f"fig6_acc_{acc_id}.parquet"
        bpb_path = CACHE_DIR / f"fig6_bpb_{bpb_id}.parquet"

        if not acc_path.exists() or not bpb_path.exists():
            print(f"Warning: Cache for {label} (ACC or BPB) is missing.")
            continue

        acc_df = pd.read_parquet(acc_path)
        bpb_df = pd.read_parquet(bpb_path)

        if acc_df.empty or bpb_df.empty:
            continue

        # Sort and merge nearest by step
        acc_df = acc_df.rename(columns={ACC_KEY: "acc"}).sort_values("_step")
        # Accuracy is scaled to percentage
        acc_df["acc"] = acc_df["acc"] * 100.0
        
        bpb_df = bpb_df.rename(columns={BPB_KEY: "bpb"}).sort_values("_step")

        merged = pd.merge_asof(
            acc_df,
            bpb_df,
            on="_step",
            direction="nearest",
        )

        all_bpb.extend(merged["bpb"].tolist())
        all_acc.extend(merged["acc"].tolist())
        point_labels.extend([label] * len(merged))

    return np.array(all_bpb), np.array(all_acc), point_labels

def modify_label(lab):
    if "BASELINE" in lab.upper():
        return "non-looped"
    return lab.replace("L=", "k=")

def plot_sensitivity():
    """Plots accuracy vs BPB with a quadratic fit and the local derivative (slope)."""
    all_bpb, all_acc, point_labels = load_data()
    if len(all_bpb) == 0:
        print("Error: No data loaded for Figure 6.")
        return

    # Quadratic fit
    coeffs = np.polyfit(all_bpb, all_acc, 2)
    poly = np.poly1d(coeffs)
    dpoly = np.polyder(poly)
    a, b, c = coeffs

    colors = get_gradient(len(all_bpb))

    span = all_bpb.max() - all_bpb.min()
    pad = 0.05 * span if span > 0 else 0.001
    extr = 0.1 * span if span > 0 else 0.01

    xs = np.linspace(all_bpb.min(), all_bpb.max(), 200)
    xs_extra = np.linspace(all_bpb.min() - extr, all_bpb.max(), 200)

    fig, (ax_right, ax_left) = plt.subplots(1, 2, figsize=(6., 2.5))

    # Left plot: Accuracy vs BPB
    for x, y, lab, col in zip(all_bpb, all_acc, point_labels, colors):
        lab_mod = modify_label(lab)
        ax_right.scatter(x, y, color=col, s=18, zorder=5)
        ax_right.annotate(lab_mod, (x, y), textcoords="offset points", xytext=(3, 3), fontsize=6,
                          bbox=dict(boxstyle="round", fc="white", alpha=0.9, lw=0))

    ax_right.plot(xs, poly(xs), "--", color=colors_dict["fit"], linewidth=1.2, zorder=2,
                  label=f"$y = {a:.1f}x^2 {b:+.0f}x {c:+.1f}$")
    ax_right.set_xlim(all_bpb.min() - pad, all_bpb.max() + pad)
    ax_right.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    ax_right.set_xlabel("Math BPB ($\\downarrow$)", labelpad=1)
    ax_right.set_ylabel("GSM8K Accuracy (\\%, $\\uparrow$)", labelpad=1)
    ax_right.set_title("Accuracy vs. BPB")
    ax_right.legend(frameon=True, framealpha=0.8, edgecolor="#cccccc", handlelength=1.1)

    # Right plot: Slope panel (with extrapolation shaded)
    ax_left.axvspan(xs_extra.min(), all_bpb.min(), color="#000000", alpha=0.04, lw=0)
    ax_left.axvspan(all_bpb.max(), xs_extra.max(), color="#000000", alpha=0.04, lw=0)

    ax_left.plot(xs_extra, dpoly(xs_extra), "-", color=colors_dict["fit"], linewidth=1.2, zorder=2)

    for x, lab, col in zip(all_bpb, point_labels, colors):
        lab_mod = modify_label(lab)
        y_offset = -10 if "k=9" in lab_mod or "k=11" in lab_mod else 0
        x_offset = -0.005 if "k=3" in lab_mod else 0
        ax_left.scatter(x, dpoly(x), color=col, s=18, zorder=5)
        ax_left.annotate(lab_mod, (x + x_offset, dpoly(x) + y_offset), textcoords="offset points", xytext=(3, 3), fontsize=6,
                          bbox=dict(boxstyle="round", fc="white", alpha=0.9, lw=0))

    ax_left.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    ax_left.set_xlabel("Math BPB", labelpad=1)
    ax_left.set_ylabel("$d_{ACC}/d_{BPB}$", labelpad=1)
    ax_left.set_title("Local slope (shaded = extrapolated)")

    for ax in (ax_right, ax_left):
        ax.tick_params(length=2, pad=1.5)
        despine(ax)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
        ax.set_axisbelow(True)

    fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=2)
    out_path = PLOTS_DIR / "bpb_vs_acc_sensitivity.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

def plot_sensitivity_and_acc():
    """Plots two panels: GSM8K Accuracy vs. Loops (left) and Linear fit of ACC vs. BPB (right)."""
    all_bpb, all_acc, point_labels = load_data()
    if len(all_bpb) == 0:
        return

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(5, 2.15))

    # --- Right Subplot: Linear sensitivity ACC vs BPB ---
    colors = get_gradient(len(all_bpb))
    offsets = {
        # Format: (off_x, off_y, ha, va)
        "L=7":  (3, -5, "left", "top"),
        "L=9":  (3, 3, "left", "bottom"),
        "L=11": (3, -5, "left", "top"),
        "L=13": (3, 3, "left", "bottom"),
        "L=15": (3, 3, "left", "bottom"),
    }
    for x, y, lab, c in zip(all_bpb, all_acc, point_labels, colors):
        lab_mod = modify_label(lab)
        off_x, off_y, ha, va = offsets.get(lab, (3, 3, "left", "bottom"))
        
        ax_right.scatter(x, y, color=c, s=18, zorder=5)
        ax_right.annotate(lab_mod, (x, y), textcoords="offset points", xytext=(off_x, off_y), 
                          fontsize=6, ha=ha, va=va,
                          bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.9, lw=0))

    slope, intercept = np.polyfit(all_bpb, all_acc, 1)
    poly = np.poly1d([slope, intercept])
    eqn = f"$y = {slope:.1f}x {intercept:+.1f}$"
    
    xs = np.linspace(all_bpb.min(), all_bpb.max(), 200)
    ax_right.plot(xs, poly(xs), "--", color=colors_dict["fit"], linewidth=1.2, zorder=2, label=eqn)

    span = all_bpb.max() - all_bpb.min()
    pad = 0.06 * span if span > 0 else 0.001
    ax_right.set_xlim(all_bpb.min() - pad, all_bpb.max() + pad)
    ax_right.set_ylim(15.0, 20.0)
    ax_right.set_yticks([15, 16, 17, 18, 19, 20])
    ax_right.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

    ax_right.set_xlabel("Math BPB ($\\downarrow$)", labelpad=1)
    ax_right.set_ylabel("", labelpad=1)
    ax_right.tick_params(length=2, pad=1.5)
    despine(ax_right)
    ax_right.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax_right.set_axisbelow(True)
    ax_right.legend(frameon=True, framealpha=0.8, edgecolor="#cccccc", handlelength=1.6, loc="lower left")
    ax_right.set_title("Sensitivity: ACC vs. BPB", fontsize=9, pad=12)

    # --- Left Subplot: Accuracy vs. Loops ---
    loops_data   = np.array([3, 7, 9, 11, 13, 15])
    mtp_acc_data = np.array([12.813, 18.12, 18.726, 15.921, 16.603, 19.03])

    coeffs = np.polyfit(loops_data, mtp_acc_data, 2)
    poly_loops = np.poly1d(coeffs)
    loops_extrap = np.arange(3, 17)

    ax_left.scatter(loops_data, mtp_acc_data, color=colors_dict["mtp"], s=18, zorder=5, label="LoopMTP")
    for l, a in zip(loops_data, mtp_acc_data):
        ax_left.annotate(f"{a:.2f}", (l, a), textcoords="offset points", xytext=(0, -4), ha="center", va="top", fontsize=6)

    non_looped_baseline = 7.05
    ax_left.axhline(non_looped_baseline, color=colors_dict["baseline"], linestyle=":", linewidth=1.5, label="Non-looped")

    ax_left.set_xlabel("# Loops", labelpad=1)
    ax_left.set_ylabel("GSM8K Accuracy (\\%, $\\uparrow$)", labelpad=1)
    ax_left.set_xticks(loops_data)
    ax_left.tick_params(length=2, pad=1.5)
    despine(ax_left)
    ax_left.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax_left.set_axisbelow(True)
    ax_left.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.6, loc="lower right", bbox_to_anchor=(0.98, 0.18))
    ax_left.set_title("ACC vs. # Loops", fontsize=9, pad=12)
    ax_left.set_xlim(2.5, 15.8)
    ax_left.set_ylim(5.0, 20.0)
    ax_left.set_yticks([5, 10, 15, 20])

    fig.tight_layout(w_pad=0.5)
    out_path = ROOT_DIR / "adapted_plots" / "BPB_vs_ACC_sensitivity_and_ACC.png"
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path} and PDF version")

if __name__ == "__main__":
    plot_sensitivity()
    plot_sensitivity_and_acc()
