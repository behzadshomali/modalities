"""Gap pass@k - pass@1 vs. loop depth T, one subplot per k, one line per benchmark.

Reads the n=128 merge written by src/modalities/evaluation/merge_passk_samples.py.
Cells whose top-up is still incomplete are drawn with hollow markers.
"""
import json

import matplotlib.pyplot as plt

RESULTS = "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6/passk_n128/passk_n128.json"
KS = [4, 8, 16, 64]
T = [1, 3, 5, 7, 9]  # 1 = non-looped baseline
MODELS = ["baseline", "T=3", "T=5", "T=7", "T=9"]
BENCHMARKS = {
    "gsm8k": "GSM8K",
    "minerva_math_500": "MATH-500",
    "codex_humaneval_3shot": "HumanEval",
    "mbpp_3shot": "MBPP",
}
MARKERS = ["o", "s", "^", "D"]

with open(RESULTS) as fh:
    cells = {(r["benchmark"], r["model"]): r for r in json.load(fh)}

fig, axes = plt.subplots(1, len(KS), figsize=(13, 3.3), sharey=True)
any_partial = False
for ax, k in zip(axes, KS):
    for (bench, name), m in zip(BENCHMARKS.items(), MARKERS):
        rows = [cells[(bench, model)] for model in MODELS]
        gaps = [100 * (r["metrics"][f"pass_at_{k}"] - r["metrics"]["pass_at_1"]) for r in rows]
        line, = ax.plot(T, gaps, marker=m, ms=5, label=name)
        # Re-draw incomplete cells hollow on top of the line.
        for t, g, r in zip(T, gaps, rows):
            if not r["complete"]:
                any_partial = True
                ax.plot(t, g, marker=m, ms=5, color=line.get_color(), markerfacecolor="white")
    ax.set_title(f"pass@{k} $-$ pass@1")
    # ax.set_yscale("log")
    ax.set_xticks(T)
    ax.set_xlabel("Loop depth $T$ (1 = baseline)")
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("Gap (percentage points)")
axes[0].legend(frameon=False, fontsize=8)
if any_partial:
    fig.text(0.5, -0.02, "Hollow markers: evaluation still incomplete (subset of problems).",
             ha="center", fontsize=8, color="0.4")
fig.tight_layout()
fig.savefig("analysis/passk/passk_gap.pdf", bbox_inches="tight")
fig.savefig("analysis/passk/passk_gap.png", dpi=200, bbox_inches="tight")
