"""Pool the n=16 pass@k samples with the n=112 top-up and recompute pass@k at n=128.

merge_shards.py combines shards of ONE run by averaging per-document metrics. That
cannot produce pass@16..64: pass@k needs each document's correct-sample count c
over all n samples, and averaging two runs' pass@k values is not the pass@k of the
pooled samples. This script works at the sample level instead:

  * c = pass_at_1 * n for every benchmark: pass_at_1 is exactly c/n. Math
    samples carry no per-sample correctness flag at all, and oe_eval stores at
    most 100 samples per document unless max_num_model_output is raised, while
    pass_at_1 is always computed over all n. Verified on all 12,415 documents of
    the n=16 run: c is always integral and the unbiased estimator on it
    reproduces every stored pass@1/2/4/8. For code, c is cross-checked against
    the per-sample `passed` flags.

The top-up is only valid if its samples are new draws. An unseeded rerun can
replay the original samples (see _chunk_seed in olmes_evaluator.py), so this
script also measures how many of each document's original continuations reappear
verbatim in the top-up and refuses to merge a cell where that looks like replay.

Usage:
    python merge_passk_samples.py [--root BENCHMARKS_ROOT] [--allow-partial]
"""

import argparse
import glob
import json
import os
import sys
from math import comb

BENCHMARKS = ["gsm8k", "minerva_math_500", "codex_humaneval_3shot", "mbpp_3shot"]
CODE = {"codex_humaneval_3shot", "mbpp_3shot"}
RUNS = {
    "m0x4lpif": "baseline",
    "ofswku5a": "T=3",
    "v6xhkbsy": "T=5",
    "cup1kxkr": "T=7",
    "3uc8vgsu": "T=9",
}
STEP = "step_27864"
N_OLD, N_NEW = 16, 112
KS = [1, 2, 4, 8, 16, 32, 64]
# Fraction of original continuations reappearing verbatim in the top-up above
# which the cell is treated as replayed. Genuine independent draws at T=0.7 share
# only short or degenerate outputs; replay would push this towards 1.
MAX_REPLAY_FRACTION = 0.5


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    return 1.0 - comb(n - c, k) / comb(n, k)


def load_docs(root: str, n_expected: int, code: bool) -> dict:
    """native_id -> (num_correct, [continuations], label) over every predictions file under `root`.

    Keyed by native_id, not doc_id: doc_id is a position, and oe_eval renumbers
    documents whenever a task is subsampled (`limit` draws a random subset and
    re-indexes it 0..N-1), so equal doc_ids need not be the same question.
    """
    docs = {}
    for path in glob.glob(os.path.join(root, "**", "*predictions.jsonl"), recursive=True):
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                outs = d["model_output"]
                if len(outs) != n_expected:
                    raise ValueError(f"{path} doc {d['doc_id']}: {len(outs)} samples, expected {n_expected}")
                key = str(d["native_id"])
                if key in docs:
                    raise ValueError(f"{path}: document {key} appears twice under {root}")
                # c from pass_at_1 = c/n for every benchmark: it is computed over all
                # n samples even where the stored model_output is capped.
                x = d["metrics"]["pass_at_1"] * n_expected
                c = round(x)
                if abs(x - c) > 1e-6:
                    raise ValueError(f"{path} doc {d['doc_id']}: pass_at_1*n={x} not integral")
                if code and c != sum(bool(o["passed"]) for o in outs):
                    raise ValueError(f"{path} doc {d['doc_id']}: pass_at_1 disagrees with the passed flags")
                # Cross-check the reconstruction against what OLMES stored.
                for k in (1, 2, 4, 8):
                    stored = d["metrics"].get(f"pass_at_{k}")
                    if stored is not None and abs(pass_at_k(n_expected, c, k) - stored) > 1e-6:
                        raise ValueError(f"{path} doc {d['doc_id']}: pass@{k} reconstruction mismatch")
                docs[key] = (c, [o.get("continuation", "") for o in outs], d.get("label"))
    return docs


def merge_cell(root: str, bench: str, run: str, allow_partial: bool):
    old_root = os.path.join(root, f"passk_{bench}__modalities_passk", run, STEP)
    new_root = os.path.join(root, f"passk_{bench}__modalities_passk_ext112", run, STEP)
    code = bench in CODE
    old = load_docs(old_root, N_OLD, code)
    new = load_docs(new_root, N_NEW, code) if os.path.isdir(new_root) else {}

    missing = sorted(set(old) - set(new))
    extra = sorted(set(new) - set(old))
    if extra:
        raise ValueError(f"{bench}/{run}: top-up has documents the original lacks: {extra[:10]}")
    if missing and not allow_partial:
        return None, f"incomplete: {len(new)}/{len(old)} documents topped up"

    shared = replayed = 0
    per_k = {k: 0.0 for k in KS}
    for doc_id in new:
        c_old, s_old, label_old = old[doc_id]
        c_new, s_new, label_new = new[doc_id]
        if label_old != label_new:
            raise ValueError(f"{bench}/{run} document {doc_id}: labels differ between runs")
        new_set = set(s_new)
        replayed += sum(s in new_set for s in s_old)
        shared += len(s_old)
        for k in KS:
            per_k[k] += pass_at_k(N_OLD + N_NEW, c_old + c_new, k)
    replay_frac = replayed / shared if shared else 0.0
    if replay_frac > MAX_REPLAY_FRACTION:
        raise ValueError(
            f"{bench}/{run}: {replay_frac:.0%} of the original samples reappear verbatim in the "
            "top-up -- it looks like a replay of the same RNG stream, not new draws. Not merging."
        )

    n_docs = len(new)
    result = {
        "benchmark": bench,
        "run_id": run,
        "model": RUNS.get(run, run),
        "n_samples_per_doc": N_OLD + N_NEW,
        "num_documents": n_docs,
        "num_documents_expected": len(old),
        "complete": not missing,
        "replay_fraction": replay_frac,
        "metrics": {f"pass_at_{k}": per_k[k] / n_docs for k in KS} if n_docs else {},
    }
    return result, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6")
    p.add_argument(
        "--allow-partial", action="store_true",
        help="Report cells whose top-up is unfinished, over the documents done so far. "
             "Such numbers cover only part of the benchmark.",
    )
    args = p.parse_args()

    out_dir = os.path.join(args.root, "passk_n128")
    os.makedirs(out_dir, exist_ok=True)
    results, incomplete = [], 0
    for bench in BENCHMARKS:
        for run in RUNS:
            res, why = merge_cell(args.root, bench, run, args.allow_partial)
            if res is None:
                print(f"{bench:24s} {RUNS[run]:9s} {why}")
                incomplete += 1
                continue
            results.append(res)
            m = res["metrics"]
            tag = "" if res["complete"] else f"  PARTIAL {res['num_documents']}/{res['num_documents_expected']}"
            print(
                f"{bench:24s} {res['model']:9s} "
                + " ".join(f"@{k}={100 * m[f'pass_at_{k}']:6.2f}" for k in KS)
                + f"  replay={res['replay_fraction']:.1%}{tag}"
            )
    with open(os.path.join(out_dir, "passk_n128.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nWrote {os.path.join(out_dir, 'passk_n128.json')}  ({incomplete} cell(s) incomplete)")
    return 1 if incomplete and not args.allow_partial else 0


if __name__ == "__main__":
    sys.exit(main())
