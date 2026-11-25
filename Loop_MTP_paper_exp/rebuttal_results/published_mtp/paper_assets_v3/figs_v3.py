"""v3 figures: scaling (non-looped baseline and Delta labels dropped, tighter legend) and pass@k
(significance stars dropped). Style copied from ../paper_assets_v2/figs_v2.py.
Avg BPB = mean of (QA, Math, Code) group means, as in Table 1.

usage: python figs_v3.py ../bpb_runs.csv <out_dir>
"""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV, OUT = sys.argv[1], sys.argv[2]
rows = {}
for r in csv.DictReader(open(CSV)):
    if not r["math"]:  # run listed in collect_bpb.py but not evaluated yet
        continue
    rows[(r["group"], r["label"])] = {"QA": float(r["other"]), "Math": float(r["math"]), "Code": float(r["code"])}
for v in rows.values():
    v["Avg"] = (v["QA"] + v["Math"] + v["Code"]) / 3

RED, SLATE, ORANGE = "#A93250", "#5A6B80", "#D08C3A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "pdf.fonttype": 42})
# compact legend box: less padding above/below the labels
LEG = dict(frameon=True, borderpad=0.25, labelspacing=0.2, handletextpad=0.5, columnspacing=1.2,
           handlelength=2.2)


def scaling_panel(ax, scale, metric):
    loop = [rows[(scale, f"T{t} lastOnly")][metric] for t in (3, 7)]
    ours = [rows[(scale, f"T{t} LoopMTP align0.05")][metric] for t in (3, 7)]
    ax.plot([3, 7], ours, color=RED, marker="o", ms=4, lw=1.6, label="LoopMTP")
    ax.plot([3, 7], loop, color=SLATE, marker="s", ms=4, lw=1.4, ls=":", label="w/o MTP, Only last")
    ax.set_xticks([3, 7]); ax.set_xlim(2.2, 7.8)
    vals = loop + ours
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.15
    ax.set_ylim(lo - pad, hi + pad)
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------- scaling, Avg (single column)
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85))
for ax, scale in zip(axes, ("600M", "1B")):
    scaling_panel(ax, scale, "Avg")
    ax.set_title(scale, fontsize=9.5); ax.set_xlabel("# Loops", fontsize=8.5, labelpad=1)
axes[0].set_ylabel("Avg BPB (↓)", fontsize=8.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 0.0), **LEG)
fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=0.8, pad=0.2)
fig.savefig(f"{OUT}/scaling_600M_1B.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/scaling_600M_1B.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- scaling, per suite
fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.6))
for i, scale in enumerate(("600M", "1B")):
    for j, suite in enumerate(["Math", "QA", "Code"]):
        ax = axes[i, j]
        scaling_panel(ax, scale, suite)
        if i == 0:
            ax.set_title(suite, fontsize=10)
        else:
            ax.set_xlabel("# Loops", fontsize=8.5, labelpad=1)
        if j == 0:
            ax.set_ylabel(f"{scale}\nBPB (↓)", fontsize=8.5)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), **LEG)
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.8, pad=0.2)
fig.savefig(f"{OUT}/scaling_600M_1B_per_suite.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/scaling_600M_1B_per_suite.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- pass@k (numbers from tables/passk.tex, seed 540)
P = {
    "GSM8K":     {"Non-looped": [1.77, 6.33, 11.09], 3: [2.10, 7.32, 12.69], 5: [2.35, 8.12, 13.88],
                  7: [2.65, 9.08, 15.38], 9: [2.69, 9.15, 15.38]},
    "MATH-500":  {"Non-looped": [2.24, 7.19, 11.73], 3: [2.74, 8.98, 14.90], 5: [2.60, 8.30, 13.59],
                  7: [2.94, 9.50, 15.60]},
    "HumanEval": {"Non-looped": [0.11, 0.43, 0.77], 3: [0.19, 0.70, 1.24], 5: [0.23, 0.75, 1.20],
                  7: [0.65, 1.61, 2.07]},
}
KS = [(0, "pass@1", "o", "-"), (1, "pass@4", "s", "--"), (2, "pass@8", "^", ":")]
COLS = [RED, ORANGE, SLATE]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2))
xs_all = [0, 1, 2, 3, 4]
xlab = ["Non-\nlooped", "3", "5", "7", "9"]
for ax, (bench, d) in zip(axes, P.items()):
    keys = ["Non-looped", 3, 5, 7, 9]
    for (k, name, mk, ls), col in zip(KS, COLS):
        xs = [x for x, key in zip(xs_all, keys) if key in d]
        ys = [d[key][k] for key in keys if key in d]
        ax.plot(xs[1:], ys[1:], color=col, marker=mk, ms=4, lw=1.4, ls=ls, label=name)
        ax.plot([0], [ys[0]], color=col, marker=mk, ms=4.5, ls="none", markeredgecolor="#333333",
                markeredgewidth=0.6)
        ax.axhline(ys[0], color=col, lw=0.7, ls=(0, (1, 2)), alpha=0.6, zorder=1)
    ax.set_xticks(xs_all); ax.set_xticklabels(xlab); ax.set_xlim(-0.5, 4.5)
    ax.axvline(0.5, color="#bbbbbb", lw=0.6)
    ax.set_title(bench, fontsize=9.5); ax.set_xlabel("# Loops", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("pass@$k$ (%, ↑)", fontsize=8.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), **LEG)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8, pad=0.2)
fig.savefig(f"{OUT}/passk.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/passk.png", dpi=170, bbox_inches="tight")
print("ok")
