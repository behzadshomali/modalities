#!/usr/bin/env python3
"""Figure 2: LoopMTP vs standard Looped model performance and extrapolation.

Generates:
1. plots/loopMTP_vs_loop_bpb_acc.png — 2x2 comparison grid (Math, QA, Code BPB and General Tasks Accuracy)
2. plots/math_expert_extrapolation_linear.png — Linear extrapolation of GSM8K accuracy
3. plots/math_expert_extrapolation_quadratic.png — Quadratic extrapolation of GSM8K accuracy
4. plots/math_expert_extrapolation_with_ppl.png — 2-panel plot with accuracy and dummy perplexity
5. plots/math_expert_extrapolation_wo_ppl.png — Single panel showing accuracy extrapolation
"""

import sys
from pathlib import Path

# Resolve root directory to support running from within adapted_plots or root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
archive_dir = ROOT_DIR / "archive"
if str(archive_dir) not in sys.path:
    sys.path.insert(0, str(archive_dir))

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless-safe
import matplotlib.pyplot as plt

from plot_style import apply_base_style, get_colors, despine
apply_base_style()
colors = get_colors()

# Adjust font sizes for Figure 2 to match its compact layout proportion
matplotlib.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
})

PLOTS_DIR = ROOT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

def plot_comparison_grid():
    """Generates the transposed 4x2 combined comparison grid (2x2 performance top, divider middle, 1x2 similarity bottom)."""
    import sys
    # Resolve root path and ensure it's in sys.path to find input_vs_iteration_similarity
    ROOT_DIR = Path(__file__).resolve().parent.parent
    if str(ROOT_DIR) not in sys.path:
         sys.path.insert(0, str(ROOT_DIR))

    try:
        from input_vs_iteration_similarity import MODELS as SIM_MODELS, get_results
        # Run input_vs_iteration_similarity with cache_dir pointing to root
        import input_vs_iteration_similarity
        input_vs_iteration_similarity.CACHE_DIR = ROOT_DIR / ".similarity_cache"
        sim_results = get_results(plot_only=True)
    except Exception as e:
        print(f"Warning: Could not load similarity results: {e}")
        sim_results = None

    loops = [3, 5, 7, 9, 11]
    
    looped_bpb = {
        "math": [0.670, 0.659, 0.664, 0.677, 0.670],
        "qa":   [0.955, 0.942, 0.940, 0.948, 0.946],
        "code": [0.823, 0.810, 0.821, 0.820, 0.818],
    }
    mtplooped_bpb = {
        "math": [0.669, 0.657, 0.656, 0.653, 0.67],
        "qa":   [0.955, 0.937, 0.937, 0.94, 0.943],
        "code": [0.796, 0.788, 0.784, 0.789, 0.803]
    }
    nonlooped_bpb = {
        "math": [0.714, None, None, None, None],
        "qa":   [1.001, None, None, None, None],
        "code": [0.868, None, None, None, None],
    }

    looped_acc = {
        "accuracy": [48.73, 48.98, 49.45, 48.90, 48.88],
    }
    mtplooped_acc = {
        "accuracy": [48.46, 49.89, 49.95, 49.81, 49.74],
    }
    nonlooped_acc = {
        "accuracy": [45.95, None, None, None, None],
    }

    indices_to_show = [0, 1, 2, 3]

    # left 2x2 performance panels
    PANELS = [
        ("math",     looped_bpb, mtplooped_bpb, "Math", "BPB ($\\downarrow$)"),
        ("qa",       looped_bpb, mtplooped_bpb, "QA",   "BPB ($\\downarrow$)"),
        ("code",     looped_bpb, mtplooped_bpb, "Code", "BPB ($\\downarrow$)"),
        ("accuracy", looped_acc, mtplooped_acc, "General Tasks", "Accuracy (\\%, $\\uparrow$)"),
    ]

    # Unify colors: MTP gets custom rose/crimson, Non-MTP gets custom slate blue
    PALETTE = [colors["mtp"], colors["uniform_baseline"]]
    MARKERS = ["o", "s"]
    ALPHAS = [1.0, 0.9]

    fig = plt.figure(figsize=(4.6, 4.8))
    
    # 4 rows, 2 columns: top two rows for performance, middle narrow row for divider gap, bottom row for similarity
    # Height ratios: rows 0 and 1 have ratio 1.0, row 2 (spacing) has 0.15, row 3 has 1.0
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 0.22, 1.0])

    # Left 2x2 performance subplots
    ax_math     = fig.add_subplot(gs[0, 0])
    ax_qa       = fig.add_subplot(gs[0, 1])
    ax_code     = fig.add_subplot(gs[1, 0])
    ax_accuracy = fig.add_subplot(gs[1, 1])
    
    perf_axes = [ax_math, ax_qa, ax_code, ax_accuracy]

    # Plot performance metrics
    for cnt, (ax, (key, looped, mtplooped, title, ylabel)) in enumerate(zip(perf_axes, PANELS)):
        baselines = [("w/ MTP", mtplooped), ("w/o MTP", looped)]
        for j, (name, data) in enumerate(baselines):
            ys = np.array([np.nan if v is None else v for v in data[key]], dtype=float)[indices_to_show]
            xs = np.array(loops, dtype=float)[indices_to_show]
            mask = ~np.isnan(ys)
            if name == "w/ MTP":
                col = colors["mtp"]
                lst = "-"
                mrk = "o"
                msz = 3.5
            else:
                col = colors["uniform_baseline"]
                lst = ":"
                mrk = "s"
                msz = 4.0

            ax.plot(
                xs[mask], ys[mask],
                label=name,
                color=col,
                linestyle=lst,
                marker=mrk,
                markersize=msz,
                linewidth=1.2,
                alpha=ALPHAS[j],
            )

        ax.set_title(title, pad=2)
        # x-label "# Loops" only on the second row of the performance plots
        if cnt >= 2:
            ax.set_xlabel("# Loops", labelpad=1)
        ax.set_ylabel(ylabel, labelpad=1)
        ax.set_xticks(np.asanyarray(loops)[indices_to_show])
        
        ax.tick_params(length=2, pad=1.5)
        despine(ax)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
        ax.set_axisbelow(True)

    # Plot similarity metrics if available
    ax_sim_io = fig.add_subplot(gs[3, 0])
    ax_sim_drift = fig.add_subplot(gs[3, 1])

    if sim_results is not None:
        LABEL_DISPLAY = {"MTP": "w/ MTP", "no-MTP": "w/o MTP"}
        LINESTYLES = ["-", "-"]
        
        # Panel E: Cosine similarity (r_i input vs r_i output)
        for j, spec in enumerate(SIM_MODELS):
            grp = sim_results[sim_results['label'] == spec['label']]
            if grp.empty:
                continue
            name = LABEL_DISPLAY.get(spec['label'], spec['label'])
            color = PALETTE[j % 2]
            if name == "w/ MTP":
                col = colors["mtp"]
                lst = "-"
                mrk = "o"
                msz = 3.5
            else:
                col = colors["uniform_baseline"]
                lst = ":"
                mrk = "s"
                msz = 4.0

            ax_sim_io.plot(
                grp['iteration'], grp['mean_cosine'],
                label=name,
                color=col,
                linestyle=lst,
                marker=mrk,
                markersize=msz,
                linewidth=1.2,
                alpha=ALPHAS[j % 2],
            )
            # Annotate points
            dy = -8 if j == 0 else 4
            for x, y in zip(grp['iteration'], grp['mean_cosine']):
                ax_sim_io.annotate(
                    f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(2, dy), fontsize=7, color=color,
                    ha="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8)
                )
        
        ax_sim_io.set_title('$r_i$ Input vs. Output', pad=11)
        ax_sim_io.set_xlabel("Loop iteration", labelpad=1)
        ax_sim_io.set_ylabel("Cosine similarity", labelpad=1)
        ax_sim_io.set_xticks(sorted(sim_results['iteration'].unique()))
        ax_sim_io.set_yticks([-0.2, 0.4, 1.0])
        ax_sim_io.set_ylim(-.43, 1.15)
        ax_sim_io.set_xlim(0.7, 5.1)
        ax_sim_io.tick_params(length=2, pad=1.5)
        despine(ax_sim_io)
        ax_sim_io.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
        ax_sim_io.set_axisbelow(True)

        # Panel F: Cosine similarity (r_1 output vs r_j output)
        for j, spec in enumerate(SIM_MODELS):
            grp = sim_results[sim_results['label'] == spec['label']]
            if grp.empty:
                continue
            name = LABEL_DISPLAY.get(spec['label'], spec['label'])
            color = PALETTE[j % 2]
            if name == "w/ MTP":
                col = colors["mtp"]
                lst = "-"
                mrk = "o"
                msz = 3.5
            else:
                col = colors["uniform_baseline"]
                lst = ":"
                mrk = "s"
                msz = 4.0

            ax_sim_drift.plot(
                grp['iteration'], grp['mean_cosine_to_first'],
                label=name,
                color=col,
                linestyle=lst,
                marker=mrk,
                markersize=msz,
                linewidth=1.2,
                alpha=ALPHAS[j % 2],
            )
            # Annotate points
            dy = -8 if j == 0 else 4
            for x, y in zip(grp['iteration'], grp['mean_cosine_to_first']):
                ax_sim_drift.annotate(
                    f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(2, dy), fontsize=7, color=color,
                    ha="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8)
                )
        
        ax_sim_drift.set_title('$r_1$ vs. $r_j>1$ Output', pad=11)
        ax_sim_drift.set_xlabel("Loop iteration", labelpad=1)
        ax_sim_drift.set_ylabel("")
        ax_sim_drift.set_xticks(sorted(sim_results['iteration'].unique()))
        ax_sim_drift.set_yticks([-0.2, 0.4, 1.0])
        ax_sim_drift.set_ylim(-.47, 1.15)
        ax_sim_drift.set_xlim(0.7, 5.1)
        ax_sim_drift.tick_params(length=2, pad=1.5)
        despine(ax_sim_drift)
        ax_sim_drift.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
        ax_sim_drift.set_axisbelow(True)

    handles, labels = ax_math.get_legend_handles_labels()

    fig.tight_layout(pad=0.2, w_pad=1.0, h_pad=1.2)

    # Force drawing of the canvas to compute final bounding boxes for subplots
    fig.canvas.draw()
    
    # Calculate visual divider midpoint between Row 1 (Code/Accuracy bottom edges) and Row 3 (Similarity top edges)
    y_pos = (ax_code.get_position().y0 + ax_sim_io.get_position().y1) / 2.0
    
    # Bounding boxes for x coordinates
    x0 = min(ax_math.get_position().x0, ax_sim_io.get_position().x0) - 0.02
    x1 = max(ax_qa.get_position().x1, ax_sim_drift.get_position().x1) + 0.02
    
    # Add the horizontal divider line in figure coordinates (shifted slightly lower)
    divider = plt.Line2D([x0, x1], [y_pos - 0.04, y_pos - 0.04], color='#cccccc', linestyle='--', linewidth=0.8, transform=fig.transFigure)
    fig.add_artist(divider)

    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.53, y_pos - 0.015),
        ncol=len(handles),
        columnspacing=1.0,
        handlelength=1.6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=8,
    )
    
    # Save to both combined and old bpb_acc names for compatibility
    out_path_combined = ROOT_DIR / "plots" / "loopMTP_vs_loop_combined.png"
    fig.savefig(out_path_combined, bbox_inches="tight")
    fig.savefig(out_path_combined.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {out_path_combined}")

    out_path_legacy = ROOT_DIR / "adapted_plots" / "loopMTP_vs_loop_bpb_acc.png"
    fig.savefig(out_path_legacy, bbox_inches="tight")
    fig.savefig(out_path_legacy.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {out_path_legacy}")
    plt.close(fig)


def plot_linear_extrapolation():
    """Generates the linear extrapolation plot of GSM8K Accuracy."""
    loops_data = np.array([3, 5, 7, 9, 11])
    mtp_acc_data = np.array([12.055, None, 18.120, 17.589, None])
    non_mtp_acc_data = np.array([12.585, None, 16.452, 17.437, None])

    series = [
        ("MTP (MTPLayers=12)", mtp_acc_data, colors["mtp"], colors["fit_mtp"]),
        ("Non-MTP",            non_mtp_acc_data, colors["nomtp"], colors["fit_nomtp"]),
    ]

    loops_extrap = np.arange(3, 16)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for name, raw, pt_color, fit_color in series:
        ys = np.array([np.nan if v is None else v for v in raw], dtype=float)
        mask = ~np.isnan(ys)
        xs_valid, ys_valid = loops_data[mask], ys[mask]

        coeffs = np.polyfit(xs_valid, ys_valid, 1)
        poly = np.poly1d(coeffs)

        ax.scatter(xs_valid, ys_valid, color=pt_color, s=80, zorder=5, label=f'Actual ({name})')
        for l, a in zip(xs_valid, ys_valid):
            ax.annotate(f'{a:.2f}', (l, a), textcoords="offset points", xytext=(8, 8),
                        fontsize=8, fontweight='bold')

        ax.plot(loops_extrap, poly(loops_extrap), '--', color=fit_color, linewidth=1.5,
                label=f'{name} fit: y = {coeffs[0]:.3f}x + {coeffs[1]:.3f}')

    ax.set_xlabel("Number of Loops", fontsize=10)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=10)
    ax.set_title("MTPLayers=12: Linear Extrapolation of GSM8K Performance", fontsize=11)
    ax.set_xticks(loops_extrap)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = PLOTS_DIR / "math_expert_extrapolation_linear.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_quadratic_extrapolation():
    """Generates quadratic and linear fits for 3-point datasets (Figure 2 variants)."""
    loops_data = np.array([3, 7, 9, 11, 13, 15])
    mtp_acc_data = np.array([12.813, 18.12, 18.726, 15.921, 16.603, 19.03])
    
    mtp_acc_vals = np.array([np.nan if v is None else v for v in mtp_acc_data], dtype=float)
    mask = ~np.isnan(mtp_acc_vals)
    loops_valid, acc_valid = loops_data[mask], mtp_acc_vals[mask]

    # Quadratic fit
    q_coeffs = np.polyfit(loops_valid, acc_valid, 2)
    q_poly = np.poly1d(q_coeffs)

    # Linear fit
    l_coeffs = np.polyfit(loops_valid, acc_valid, 1)
    l_poly = np.poly1d(l_coeffs)

    loops_extrap = np.arange(3, 20)

    # Plot Quadratic
    fig, ax = plt.subplots(figsize=(3., 2.2))
    ax.scatter(loops_valid, acc_valid, color=colors["mtp"], s=18, zorder=5, label="LoopMTP")
    for l, a in zip(loops_valid, acc_valid):
        ax.annotate(f"{a:.2f}", (l+0.1, a-1), textcoords="offset points", xytext=(3, 3), fontsize=6)
    
    non_looped_baseline = 7.05
    ax.axhline(non_looped_baseline, color=colors["baseline"], linestyle=":", linewidth=1.2, label="Non-looped")

    ax.plot(loops_extrap, q_poly(loops_extrap), "--", color=colors["fit"], linewidth=1.2,
            label=f"$y = {q_coeffs[0]:.2f}x^2 + {q_coeffs[1]:.2f}x + {q_coeffs[2]:.2f}$")

    ax.set_xlabel("# Loops", labelpad=1)
    ax.set_ylabel("GSM8K Accuracy (\\%)", labelpad=1)
    ax.set_xticks(loops_extrap[::2])
    ax.tick_params(length=2, pad=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.6, loc="lower right")
    fig.tight_layout()
    out_path = PLOTS_DIR / "math_expert_extrapolation_quadratic.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_with_perplexity():
    """Generates two-panel plot: Accuracy + Perplexity (Fig 2 math expert)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.2))

    # Subplot A: Accuracy
    loops_data   = np.array([3, 7, 9, 11, 13, 15])
    mtp_acc_data = np.array([12.813, 18.12, 18.726, 15.921, 16.603, 19.03])
    coeffs = np.polyfit(loops_data, mtp_acc_data, 2)
    poly   = np.poly1d(coeffs)
    loops_extrap   = np.arange(3, 17)

    ax1.scatter(loops_data, mtp_acc_data, color=colors["mtp"], s=18, zorder=5, label="LoopMTP")
    for l, a in zip(loops_data, mtp_acc_data):
        ax1.annotate(f"{a:.2f}", (l + 0.1, a - 1), textcoords="offset points", xytext=(3, 3), fontsize=6)

    non_looped_baseline = 7.05
    ax1.axhline(non_looped_baseline, color=colors["baseline"], linestyle=":", linewidth=1.2, label="Non-looped")
    ax1.plot(loops_extrap, poly(loops_extrap), "--", color=colors["fit"], linewidth=1.2,
             label=f"$y = {coeffs[0]:.2f}x^2 + {coeffs[1]:.2f}x + {coeffs[2]:.2f}$")

    ax1.set_xlabel("# Loops", labelpad=1)
    ax1.set_ylabel("GSM8K Accuracy (\\%, $\\uparrow$)", labelpad=1)
    ax1.set_xticks(loops_data)
    ax1.tick_params(length=2, pad=1.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.6, loc="lower right")

    # Subplot B: Perplexity @ 5B tokens
    loops_ppl    = np.array([3, 7, 9, 11, 13, 15])
    ppl_data     = np.array([2.582, 2.552, 2.574, 2.627, 2.611, 2.579])

    ax2.plot(loops_ppl, ppl_data, "-o", color=colors["mtp"], markersize=3.5, linewidth=1.2, zorder=5, label="LoopMTP")
    for l, p in zip(loops_ppl, ppl_data):
        ax2.annotate(f"{p:.2f}", (l, p), textcoords="offset points", xytext=(3, 4), fontsize=6,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=6)

    ax2.set_xlabel("# Loops", labelpad=1)
    ax2.set_ylabel("Perplexity ($\\downarrow$)", labelpad=1)
    ax2.set_xticks(loops_ppl)
    ax2.tick_params(length=2, pad=1.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.6, loc="upper left")

    fig.tight_layout(w_pad=1.5)
    out_path = PLOTS_DIR / "math_expert_extrapolation_with_ppl.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_without_perplexity():
    """Generates the single-panel accuracy extrapolation (Fig 2 math expert)."""
    fig, ax1 = plt.subplots(1, 1, figsize=(2.7, 2.2))

    loops_data   = np.array([3, 7, 9, 11, 13, 15])
    mtp_acc_data = np.array([12.813, 18.12, 18.726, 15.921, 16.603, 19.03])

    coeffs = np.polyfit(loops_data, mtp_acc_data, 2)
    poly   = np.poly1d(coeffs)
    loops_extrap   = np.arange(3, 17)

    ax1.scatter(loops_data, mtp_acc_data, color=colors["mtp"], s=18, zorder=5, label="LoopMTP")
    for l, a in zip(loops_data, mtp_acc_data):
        ax1.annotate(f"{a:.2f}", (l + 0.1, a - 1), textcoords="offset points", xytext=(3, 3), fontsize=6)

    non_looped_baseline = 7.05
    ax1.axhline(non_looped_baseline, color=colors["baseline"], linestyle=":", linewidth=1.2, label="Non-looped")
    ax1.plot(loops_extrap, poly(loops_extrap), "--", color=colors["fit"], linewidth=1.2,
             label=f"$y = {coeffs[0]:.2f}x^2 + {coeffs[1]:.2f}x + {coeffs[2]:.2f}$")

    ax1.set_xlabel("# Loops", labelpad=1)
    ax1.set_ylabel("GSM8K Accuracy (\\%, $\\uparrow$)", labelpad=1)
    ax1.set_xticks(loops_data)
    ax1.tick_params(length=2, pad=1.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, linestyle=":", linewidth=0.4, alpha=0.6, color="#aaaaaa")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.6, loc="lower right")

    fig.tight_layout()
    out_path = PLOTS_DIR / "math_expert_extrapolation_wo_ppl.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    plot_comparison_grid()
    plot_linear_extrapolation()
    plot_quadratic_extrapolation()
    plot_with_perplexity()
    plot_without_perplexity()
