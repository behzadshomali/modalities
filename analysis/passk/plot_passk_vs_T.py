"""pass@k vs. loop depth T (one line per k), one subplot per benchmark.

Same data as plot_passk_curves.py (n=128 merge), drawn in the paper_assets_v3 passk.pdf style:
x-axis = # loops with the non-looped baseline as a separate leftmost point, colour/marker/linestyle = k.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6/passk_n128/passk_n128.json"
BENCHMARKS = {
    "gsm8k": "GSM8K",
    "minerva_math_500": "MATH-500",
    "codex_humaneval_3shot": "HumanEval",
    "mbpp_3shot": "MBPP",
}
MODELS = ["baseline", "T=3", "T=5", "T=7", "T=9"]
XLAB = ["Non-\nlooped", "3", "5", "7", "9"]
# (k, marker, linestyle, colour) -- first three colours are the v3 palette
KS = [(1, "o", "-", "#A93250"), (4, "s", "--", "#D08C3A"),
      (16, "^", ":", "#5A6B80"), (64, "D", "-.", "#2E8B7A")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "pdf.fonttype": 42})
LEG = dict(frameon=True, borderpad=0.25, labelspacing=0.2, handletextpad=0.5, columnspacing=1.2,
           handlelength=2.2)

with open(RESULTS) as fh:
    cells = {(r["benchmark"], r["model"]): r for r in json.load(fh)}

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(8.8, 2.8))
xs_all = list(range(len(MODELS)))
for ax, (bench, title) in zip(axes, BENCHMARKS.items()):
    for k, mk, ls, col in KS:
        pts = [(x, 100 * cells[(bench, m)]["metrics"][f"pass_at_{k}"], not cells[(bench, m)]["complete"])
               for x, m in zip(xs_all, MODELS) if (bench, m) in cells]
        base = [p for p in pts if p[0] == 0]
        looped = [p for p in pts if p[0] > 0]
        ax.plot([p[0] for p in looped], [p[1] for p in looped], color=col, marker=mk, ms=4, lw=1.4,
                ls=ls, label=f"pass@{k}")
        for x, y, partial in looped:  # hollow marker = top-up still incomplete
            if partial:
                ax.plot([x], [y], marker=mk, ms=4, color=col, markerfacecolor="white", ls="none")
        for x, y, partial in base:
            ax.plot([x], [y], color=col, marker=mk, ms=4.5, ls="none", markeredgecolor="#333333",
                    markeredgewidth=0.6, markerfacecolor="white" if partial else col)
    ax.set_xticks(xs_all); ax.set_xticklabels(XLAB); ax.set_xlim(-0.5, len(MODELS) - 0.5)
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("# Loops", fontsize=8.5)
    ax.tick_params(labelsize=7)
    top = ax.get_ylim()[1]
    ax.set_ylim(-0.05 * top, top)  # small pad below 0 so near-zero markers don't sit on the axis
axes[0].set_ylabel("pass@$k$ (%, ↑)", fontsize=8.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(KS), fontsize=7.5, bbox_to_anchor=(0.5, -0.06), **LEG)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8, pad=0.2)
fig.savefig("analysis/passk/passk_vs_T.pdf", bbox_inches="tight")
fig.savefig("analysis/passk/passk_vs_T.png", dpi=170, bbox_inches="tight")
