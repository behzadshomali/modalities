"""pass@k vs. k for each loop depth T, one subplot per benchmark.

Reads the n=128 merge written by src/modalities/evaluation/merge_passk_samples.py.
Cells whose top-up is still incomplete are drawn with hollow markers.
"""
import json

import matplotlib.pyplot as plt

RESULTS = "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6/passk_n128/passk_n128.json"
K = [1, 2, 4, 8, 16, 32, 64]
BENCHMARKS = {
    "gsm8k": "GSM8K",
    "minerva_math_500": "MATH-500",
    "codex_humaneval_3shot": "HumanEval",
    "mbpp_3shot": "MBPP",
}
MODELS = ["baseline", "T=3", "T=5", "T=7", "T=9"]
LABELS = {"baseline": "Baseline", "T=3": "$T{=}3$", "T=5": "$T{=}5$", "T=7": "$T{=}7$", "T=9": "$T{=}9$"}

cmap = plt.get_cmap("viridis")
COLORS = dict(zip(MODELS, ["0.45"] + [cmap(x) for x in (0.1, 0.35, 0.6, 0.85)]))

with open(RESULTS) as fh:
    cells = {(r["benchmark"], r["model"]): r for r in json.load(fh)}

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
any_partial = False
for ax, (bench, title) in zip(axes, BENCHMARKS.items()):
    for model in MODELS:
        r = cells.get((bench, model))
        if r is None:
            continue
        ys = [100 * r["metrics"][f"pass_at_{k}"] for k in K]
        partial = not r["complete"]
        any_partial |= partial
        c = COLORS[model]
        ax.plot(
            K, ys, marker="o", ms=4, color=c, label=LABELS[model],
            ls="--" if model == "baseline" else "-",
            markerfacecolor="white" if partial else c,
        )
    ax.set_title(title)
    # ax.set_xscale("log", base=2)
    ax.set_xticks(K)
    ax.set_xticklabels(K)
    ax.set_xlabel("$k$")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("pass@$k$ (%)")
axes[0].legend(frameon=False, fontsize=8)
if any_partial:
    fig.text(0.5, -0.02, "Hollow markers: evaluation still incomplete (subset of problems).",
             ha="center", fontsize=8, color="0.4")
fig.tight_layout()
fig.savefig("analysis/passk/passk_curves.pdf", bbox_inches="tight")
fig.savefig("analysis/passk/passk_curves.png", dpi=200, bbox_inches="tight")
