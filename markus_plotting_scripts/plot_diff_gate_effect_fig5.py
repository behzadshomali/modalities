#!/usr/bin/env python3
"""Figure 5: Effect of different gating schemes on performance and learned gate distributions.

Generates:
1. plots/gate_ablate_table_grid.png — Combined grid showing gate ablation comparison
   across benchmarks and the learned gate value distribution metrics (full-height boxplot + scatter).
"""

import sys
from pathlib import Path

# Resolve root directory to support running from within adapted_plots or root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless-safe
import matplotlib.pyplot as plt

from plot_style import apply_base_style, get_categorical_palette, get_loopmtp_gradient, despine, get_colors, save_figure
apply_base_style()
colors = get_colors()

PLOTS_DIR = ROOT_DIR / "adapted_plots"
PLOTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = ROOT_DIR / ".gate_dist_cache"

def load_cache(npz_path, label=None):
    npz_path = Path(npz_path)
    payload = dict(np.load(npz_path))
    meta_path = npz_path.with_suffix('.json')
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if label is None:
        label = meta.get('label', npz_path.stem)
    df = pd.DataFrame({
        'label': label,
        'iteration': payload['iterations'].astype(int),
        'mean_gate': payload['mean'],
        'std_gate': payload['std'],
    })
    return {'label': label, 'npz': npz_path, 'payload': payload, 'meta': meta, 'df': df}

def main():
    # 1. Load data for the ablation plots
    loops = [3, 5, 7, 9, 11]
    MAX_INDEX_TO_SHOW = 3

    # benchmark -> gate type -> [k=3, k=5, k=7, k=9, k=11]
    TABLE = {
        "Math": {
            "All (learnable)": [0.669, 0.657, 0.656, 0.653, 0.67],
            "Only last": [0.670, 0.659, 0.658, 0.658, None],
            "All (uniform)": [0.674, 0.658, 0.656, 0.663, None],
            "Only last (learnable)": [0.669, 0.660, 0.659, 0.659, 0.664],
            "Non-looped": [0.714, None, None, None, None],
        },
        "QA": {
            "All (learnable)": [0.955, 0.937, 0.937, 0.94, 0.943],
            "Only last": [0.952, 0.940, 0.942, 0.950, None],
            "All (uniform)": [0.953, 0.943, 0.937, 0.942, None],
            "Only last (learnable)": [0.952, 0.943, 0.946, 0.943, 0.946],
            "Non-looped": [1.001, None, None, None, None],
        },
        "Code": {
            "All (learnable)": [0.796, 0.788, 0.784, 0.789, 0.803],
            "Only last": [0.818, 0.796, 0.803, 0.798, None],
            "All (uniform)": [0.797, 0.793, 0.789, 0.797, None],
            "Only last (learnable)": [0.817, 0.794, 0.784, 0.795, 0.818],
            "Non-looped": [0.868, None, None, None, None],
        },
        "General Tasks": {
            "All (learnable)": [48.46, 49.89, 49.95, 49.81, 49.74],
            "Only last": [48.43, 49.86, 49.74, 49.81, None],
            "All (uniform)": [48.12, 49.44, 49.29, 49.74, None],
            "Only last (learnable)": [48.47, 49.30, 49.27, 49.30, None],
        },
    }

    GATES = [
        "All (learnable)",
        "All (uniform)",
        "Only last",
        "Only last (learnable)",
    ]
    BENCHMARKS = list(TABLE.keys())
    BPB_BENCHMARKS = {"Math", "QA", "Code", "Average (BPB)"}

    PALETTE    = get_categorical_palette(len(GATES))
    MARKERS    = ["o", "s", "^", "D"]

    # 2. Load data for distribution plots
    specs = [{'label': None, 'cache': p} for p in sorted(CACHE_DIR.glob('*.npz'))]
    if specs:
        loaded = [load_cache(s['cache'], s.get('label')) for s in specs]
        seen = {}
        for m in loaded:
            n = seen.get(m['label'], 0)
            seen[m['label']] = n + 1
            if n:
                m['label'] = f"{m['label']} ({m['npz'].stem})"
                m['df']['label'] = m['label']
    else:
        loaded = []

    # Create the gridspec/subplots with subplot2grid
    fig = plt.figure(figsize=(11.5, 4.8))
    ax_math = plt.subplot2grid((2, 3), (0, 0))
    ax_qa   = plt.subplot2grid((2, 3), (0, 1))
    ax_code = plt.subplot2grid((2, 3), (1, 0))
    ax_gt   = plt.subplot2grid((2, 3), (1, 1))
    ax_dist = plt.subplot2grid((2, 3), (0, 2), rowspan=2)

    # Define custom line properties: learnable is in color, non-learnable in grayscale and dotted
    line_props = {
        "All (learnable)":       {"color": colors["mtp"], "linestyle": "-",  "marker": "o"}, # Crimson
        "Only last (learnable)": {"color": colors["fit_nomtp"], "linestyle": "-",  "marker": "D"}, # Sage green
        "All (uniform)":         {"color": colors["uniform_baseline"], "linestyle": ":",  "marker": "s"}, # Darker slate grey
        "Only last":             {"color": colors["light_slate_grey"], "linestyle": ":",  "marker": "^"}, # Lighter slate grey
    }

    # --- Plot Ablation Benchmarks (Columns 0 and 1) ---
    ablation_axes = [ax_math, ax_qa, ax_code, ax_gt]
    for cnt, (ax, bench) in enumerate(zip(ablation_axes, BENCHMARKS)):
        for j, gate in enumerate(GATES):
            ys = np.array([np.nan if v is None else v for v in TABLE[bench][gate]], dtype=float)[:MAX_INDEX_TO_SHOW+1]
            xs = np.array(loops, dtype=float)[:MAX_INDEX_TO_SHOW+1]
            mask = ~np.isnan(ys)
            if not mask.any():
                continue
            props = line_props[gate]
            ax.plot(
                xs[mask], ys[mask],
                label=gate,
                color=props["color"],
                linestyle=props["linestyle"],
                marker=props["marker"],
                markersize=4.5,
                linewidth=1.5,
            )

        ax.set_title(bench, pad=3)
        if cnt > 1:
            ax.set_xlabel("# Loops", labelpad=2)
        ax.set_ylabel("BPB ($\\downarrow$)" if bench in BPB_BENCHMARKS else "Accuracy (\\%, $\\uparrow$)", labelpad=2)
        ax.set_xticks(loops[:MAX_INDEX_TO_SHOW+1])
        despine(ax)

    # Place the ablation legend centered above the first two columns
    handles, labels = ablation_axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.38, 1.05),
        ncol=len(handles)//2,
        columnspacing=1.0,
        handlelength=1.6,
        frameon=False,
    )

    # --- Plot Learned Gate Distributions (Column 2 - Full Height Boxplot + Scatter) ---
    if loaded:
        for m in loaded:
            payload = m['payload']
            if 'sample' in payload:
                sample = payload['sample']
                iters = payload['iterations'].astype(int)
                
                # Set random seed for reproducible jitter
                np.random.seed(42)
                
                # Draw vertical boxplots
                data_to_plot = [sample[i] for i in range(sample.shape[0])]
                
                box = ax_dist.boxplot(
                    data_to_plot,
                    positions=iters,
                    patch_artist=True,
                    showfliers=False,  # Hide outliers
                    widths=0.35,
                    boxprops=dict(facecolor='none', edgecolor='black', linewidth=1.2),
                    whiskerprops=dict(color='black', linewidth=1.2),
                    capprops=dict(color='black', linewidth=1.2),
                    medianprops=dict(color='black', linewidth=1.8),
                )
                
                # Color box components to match All learnable, with black edges
                for patch in box['boxes']:
                    patch.set_facecolor(colors["mtp"])
                    patch.set_edgecolor('black')
                    patch.set_alpha(0.4)
                    
                # Draw jittered scatter points next to each boxplot (offset to the right)
                for i, it in enumerate(iters):
                    subsample = np.random.choice(sample[i], size=150, replace=False)
                    jitter = it + 0.32 + np.random.uniform(-0.05, 0.05, size=150)
                    ax_dist.scatter(jitter, subsample, color=colors["mtp"], s=5.0, alpha=0.35, edgecolors='none')
                    
                ax_dist.set_ylabel('Normalized Gate Value', labelpad=2)
                ax_dist.set_xlabel('Recurrence Iteration', labelpad=2)
                ax_dist.set_title('Gate value distribution', pad=3)
                
                ax_dist.set_xticks(iters)
                ax_dist.set_xticklabels([f"Iter {it}" for it in iters])
                ax_dist.set_xlim(iters[0] - 0.6, iters[-1] + 0.8)
                ax_dist.set_ylim(0.1, 0.45)
                despine(ax_dist)
    else:
        ax_dist.text(0.5, 0.5, "No cache data found", transform=ax_dist.transAxes, ha='center')
        despine(ax_dist)

    fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.2, w_pad=1.2, h_pad=1.2)
    save_figure(fig, "gate_ablate_table_grid", output_dir=str(PLOTS_DIR))
    plt.close(fig)

if __name__ == "__main__":
    main()
