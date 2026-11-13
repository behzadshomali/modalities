"""Paired bootstrap significance tests for the task3 pass@k results.

The reply claims LoopMTP improves generated-answer correctness. The gaps are
small in absolute terms (GSM8K pass@1: 0.0177 baseline -> 0.0265 at T=7, i.e.
0.9pp), so the claim needs a confidence interval rather than a bare ordering.

Two sources of noise:

* which documents happen to be in the benchmark -- handled by resampling
  documents with replacement (the headline test);
* which continuations the sampler happened to draw -- handled by additionally
  resampling each document's 16 samples, as a robustness check.

Both are *paired*: every bootstrap replicate scores the compared model and the
baseline on the same resampled documents, so the "some problems are just hard"
variance cancels instead of being counted twice. That is the whole point of the
pairing; an unpaired test on these gaps would be far more conservative than the
data warrants.

Usage:
    python passk_bootstrap.py [--reps 10000] [--seed 0]
"""

import argparse
import glob
import json
from collections import defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

BENCH_ROOT = Path("/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6")
OUT = Path(__file__).resolve().parent / "rebuttal_results" / "task3"
STEP = "step_27864"
N_SAMPLES = 16
KS = [1, 2, 4, 8]

BENCHMARKS = [
    ("gsm8k", "passk_gsm8k__modalities_passk", 1319),
    ("minerva_math_500", "passk_minerva_math_500__modalities_passk", 500),
    ("codex_humaneval", "passk_codex_humaneval_3shot__modalities_passk", 164),
]
BASELINE = ("m0x4lpif", "Baseline (266M)")
MODELS = [
    ("ofswku5a", "LoopMTP T=3"),
    ("v6xhkbsy", "LoopMTP T=5"),
    ("cup1kxkr", "LoopMTP T=7"),
    ("3uc8vgsu", "LoopMTP T=9"),
]


@lru_cache(maxsize=None)
def _pass_at_k_table(k: int, n: int) -> np.ndarray:
    """pass@k as a function of the failure count, for failures 0..n.

    `c` can only take n + 1 values, so the estimator is a lookup rather than a
    per-document binomial. The bootstrap evaluates it ~10^5 times per comparison,
    which is where all the runtime went when this recomputed comb() per element.
    """
    return np.array(
        [1.0 - comb(f, k) / comb(n, k) if f >= k else 1.0 for f in range(n + 1)],
        dtype=float,
    )


def pass_at_k(c: np.ndarray, k: int, n: int = N_SAMPLES) -> np.ndarray:
    """Unbiased pass@k (Chen et al. 2021) for per-doc correct-sample counts `c`."""
    return _pass_at_k_table(k, n)[n - np.asarray(c, dtype=int)]


def load(tag: str, ckpt: str) -> dict[int, int]:
    """native_id -> number of correct samples out of N_SAMPLES."""
    counts: dict[int, int] = {}
    pattern = str(BENCH_ROOT / tag / ckpt / STEP / "**" / "*-predictions.jsonl")
    for f in glob.glob(pattern, recursive=True):
        for line in open(f):
            d = json.loads(line)
            # pass_at_1 is exactly c/n, so it recovers the count losslessly and
            # does not depend on re-deriving correctness from the raw strings.
            counts[d["native_id"]] = int(round(d["metrics"]["pass_at_1"] * N_SAMPLES))
    return counts


def bootstrap(c_a, c_b, k, reps, rng, resample_samples):
    """Paired bootstrap of mean pass@k difference (model a - baseline b)."""
    n_docs = len(c_a)
    obs = pass_at_k(c_a, k).mean() - pass_at_k(c_b, k).mean()
    diffs = np.empty(reps)
    for i in range(reps):
        idx = rng.integers(0, n_docs, n_docs)
        ca, cb = c_a[idx], c_b[idx]
        if resample_samples:
            # Re-draw each document's 16 outcomes from its observed pass rate.
            ca = rng.binomial(N_SAMPLES, ca / N_SAMPLES)
            cb = rng.binomial(N_SAMPLES, cb / N_SAMPLES)
        diffs[i] = pass_at_k(ca, k).mean() - pass_at_k(cb, k).mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # One-sided: how often the bootstrap says the improvement vanished.
    p = float((diffs <= 0).mean())
    return obs, lo, hi, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = []
    for bench, tag, expected in BENCHMARKS:
        base = load(tag, BASELINE[0])
        if not base:
            continue
        print(f"\n{'='*78}\n{bench}\n{'='*78}")
        for ckpt, label in MODELS:
            cand = load(tag, ckpt)
            if not cand:
                print(f"  {label}: no predictions on disk, skipped")
                continue
            shared = sorted(set(base) & set(cand))
            partial = len(shared) < expected
            flag = f"  [PARTIAL: {len(shared)}/{expected} docs]" if partial else ""
            print(f"\n  {label} vs {BASELINE[1]}   n={len(shared)} docs{flag}")
            c_b = np.array([base[i] for i in shared])
            c_a = np.array([cand[i] for i in shared])
            for k in KS:
                rng = np.random.default_rng(args.seed)
                obs, lo, hi, p = bootstrap(c_a, c_b, k, args.reps, rng, False)
                rng = np.random.default_rng(args.seed)
                _, lo2, hi2, p2 = bootstrap(c_a, c_b, k, args.reps, rng, True)
                star = "*" if p < 0.05 else " "
                print(f"    pass@{k:<2} diff={obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
                      f"p={p:.4f}{star}   (+samples: CI [{lo2:+.4f}, {hi2:+.4f}] p={p2:.4f})")
                records.append({
                    "benchmark": bench, "model": label, "baseline": BASELINE[1],
                    "k": k, "n_docs": len(shared), "partial": partial,
                    "diff": obs, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p,
                    "ci_lo_nested": lo2, "ci_hi_nested": hi2, "p_nested": p2,
                    "reps": args.reps, "seed": args.seed,
                })

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bootstrap.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"\nWrote {OUT / 'bootstrap.json'}  ({len(records)} comparisons, "
          f"{args.reps} reps, seed {args.seed})")
    print("* = improvement holds in >95% of bootstrap replicates (one-sided)")


if __name__ == "__main__":
    main()
