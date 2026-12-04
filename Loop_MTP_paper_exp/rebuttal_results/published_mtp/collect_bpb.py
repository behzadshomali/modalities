"""Collect 16-task avg BPB (benchmarks_v4) for every resubmission run into bpb_runs.csv.

Score = mean primary_score over task-0[01][0-9]-*bpb*-metrics.json in the last step_* dir
(lower is better). math = 7 minerva tasks, code = humaneval + mbpp, other = 7 QA/LM tasks.
Re-run after new BPB jobs finish:  python collect_bpb.py
"""
import csv, glob, json, os, statistics as st
from pathlib import Path

B = os.environ.get("EVAL_BENCHMARK_ROOT", "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v4")  # override off Leonardo
# Off Leonardo the old runs are missing: set BPB_OUT (e.g. bpb_runs_all16.csv) so bpb_runs.csv is not overwritten.
OUT = Path(os.environ["BPB_OUT"]) if os.environ.get("BPB_OUT") else Path(__file__).with_name("bpb_runs.csv")

# (group, label, seed, wandb/run id)
RUNS = [
    # --- 266M T=5, gate backbone ---
    ("T5_gate", "LoopMTP align0.01", 42, "e3g7yfid"), ("T5_gate", "LoopMTP align0.01", 540, "v6xhkbsy"),
    ("T5_gate", "LoopMTP align0.01", 3812, "3mzkg1il"),
    ("T5_gate", "no-aux", 42, "5gdb1180"),
    ("T5_gate", "DS lam0.05", 42, "cgf7sel0"), ("T5_gate", "DS lam0.1", 42, "2u4dtb4d"),
    ("T5_gate", "DS lam0.2", 42, "qkmbop98"),
    ("T5_gate", "DS lam0.3", 42, "acvj3a3v"), ("T5_gate", "DS lam0.3", 540, "b899zngk"),
    ("T5_gate", "DS lam0.3", 3812, "6j1ani3n"),
    ("T5_gate", "TOP lam0.05", 42, "31phrplo"),
    ("T5_gate", "TOP lam0.1", 42, "dc4krv5b"), ("T5_gate", "TOP lam0.1", 540, "2sym8ywq"),
    ("T5_gate", "TOP lam0.1", 3812, "tdm24iqv"),
    ("T5_gate", "TOP lam0.3", 42, "4b3m4a9b"), ("T5_gate", "TOP lam1", 42, "yaa7yrvy"),
    ("T5_gate", "LoopMTP no-ponder", 42, "hxy1ngli"),
    # Stage D (LoopMTP align0.01 + DS lam0.3) -- fill in ids when its BPB lands
    # ("T5_gate", "LoopMTP+DS lam0.3", 42, "<id>"),
    # --- 266M T=5, last-only backbone ---
    ("T5_lastonly", "none", 42, "xan93gz4"), ("T5_lastonly", "LoopMTP align", 42, "1tl9ugvx"),
    ("T5_lastonly", "DS lam0.1", 42, "u0s1i88s"), ("T5_lastonly", "TOP lam0.1", 42, "oa7n8h77"),
    # --- 266M T=9, gate backbone (base budget unless noted) ---
    ("T9_gate", "LoopMTP align0.15", 42, "lbma80m7"), ("T9_gate", "LoopMTP align0.15", 540, "3uc8vgsu"),
    ("T9_gate", "LoopMTP align0.15", 3812, "hrj4yxyw"),
    ("T9_gate", "no-aux", 42, "49wh0pnh"), ("T9_gate", "no-aux", 540, "gjyzl49o"),
    ("T9_gate", "no-aux (same-seed rerun)", 540, "58y81plo"), ("T9_gate", "no-aux", 3812, "789qdekj"),
    ("T9_gate", "DS lam0.1", 42, "iyxyeqb7"),
    ("T9_gate", "TOP lam0.1", 42, "c45ppyan"), ("T9_gate", "TOP lam0.1", 540, "oh6tgsuc"),
    ("T9_gate", "LoopMTP iso-FLOP vs DS (28998 steps)", 42, "alz92z7v"),
    ("T9_gate", "LoopMTP iso-FLOP vs TOP (28716 steps)", 42, "9ei51v4h"),
    ("T9_gate", "LoopMTP no-ponder", 42, "0slpxm7i"),
    # --- 266M other depths (LoopMTP, with ponder) + ponder probe ---
    ("T3_gate", "LoopMTP align0.01", 42, "3t3h5r7e"), ("T3_gate", "LoopMTP align0.01", 540, "ofswku5a"),
    ("T3_gate", "LoopMTP align0.01", 3812, "3yieq5b9"), ("T3_gate", "LoopMTP no-ponder", 42, "9sr2ev1f"),
    ("T7_gate", "LoopMTP align0.05", 42, "iwh1tm5a"), ("T7_gate", "LoopMTP align0.05", 540, "cup1kxkr"),
    ("T7_gate", "LoopMTP align0.05", 3812, "j2hr9q4y"), ("T7_gate", "LoopMTP no-ponder", 42, "v20t623v"),
    # --- 266M dense ---
    ("dense", "plain lr1x", 42, "gqlrvhww"), ("dense", "plain lr1x", 540, "m0x4lpif"),
    ("dense", "plain lr0.5x", 42, "sw7h2nax"), ("dense", "plain lr2x", 42, "u5qndu4a"),
    ("dense", "init-control (trunk default init)", 42, "w0vuiqf5"),
    ("dense", "DS lam0.05", 42, "7h7p2wfu"), ("dense", "DS lam0.1", 42, "3adxcxu3"),
    ("dense", "DS lam0.2", 42, "w2qvpp1t"), ("dense", "DS lam0.3", 42, "elefjftw"),
    ("dense", "DS lam0.1 lr0.5x", 42, "g6dwt2vb"), ("dense", "DS lam0.1 lr2x", 42, "kz9kxngk"),
    ("dense", "TOP lam0.05", 42, "p4r1eh12"), ("dense", "TOP lam0.1", 42, "jalcy47o"),
    ("dense", "TOP lam0.3", 42, "uuhx4y7o"), ("dense", "TOP lam1", 42, "w6q65htg"),
    # --- scaling (full budget) ---
    ("600M", "T3 lastOnly", 42, "a8300f0af869870d"), ("600M", "T3 LoopMTP align0.05", 42, "73670c3572cc5e0e"),
    ("600M", "T7 lastOnly", 42, "7b2a56ae1528add5"), ("600M", "T7 LoopMTP align0.05", 42, "9bc73c001a643107"),
    ("600M", "dense baseline", 42, "6f27486db37c970b"),
    ("1B", "T3 lastOnly", 42, "6b4d8be623783ff8"), ("1B", "T3 LoopMTP align0.05", 42, "829bf83159be250a"),
    ("1B", "T7 lastOnly", 42, "7708e45a7d3839b5"), ("1B", "T7 LoopMTP align0.05", 42, "c7e5792f6eb08b47"),
    # 1B non-looped baseline = large_scale/BASELINE_952M.yaml (experiment id large_BASELINE_952M_27B),
    # same 27.38B-token budget and 524K-token batch as the 1B looped runs. Empty until its BPB evals exist.
    ("1B", "dense baseline", 42, "7ebe2577142e9639"),
]


def score(rid):
    steps = sorted(glob.glob(f"{B}/{rid}/step_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    if not steps:
        return None
    cats = {"math": [], "code": [], "other": []}
    for f in sorted(glob.glob(steps[-1] + "/task-0[01][0-9]-*bpb*-metrics.json")):
        j = json.load(open(f)); v = j.get("metrics", j)["primary_score"]
        n = os.path.basename(f)
        cats["math" if "minerva" in n else "code" if ("humaneval" in n or "mbpp" in n) else "other"].append(v)
    allv = sum(cats.values(), [])
    groups = {k: (st.mean(v) if v else None) for k, v in cats.items()}
    # avg = mean over all 16 tasks; avg3 = mean of the QA / math / code group means, the "Avg" of the
    # paper's Table 1 and scaling tables.
    avg3 = st.mean(groups.values()) if all(v is not None for v in groups.values()) else None
    return dict(step=steps[-1].rsplit("_", 1)[1], n_tasks=len(allv), avg=st.mean(allv) if allv else None,
                avg3=avg3, **groups)


rows = []
for g, lab, seed, rid in RUNS:
    s = score(rid)
    r = dict(group=g, label=lab, seed=seed, run_id=rid)
    r.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in (s or {}).items()})
    rows.append(r)
    print(f"{g:12s} {lab:40s} {seed:5d} {rid:18s} {r.get('n_tasks','-')!s:>3} {r.get('avg','MISSING')}")
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["group", "label", "seed", "run_id", "step", "n_tasks", "avg", "avg3", "math", "code", "other"])
    w.writeheader(); w.writerows(rows)
print("wrote", OUT)
