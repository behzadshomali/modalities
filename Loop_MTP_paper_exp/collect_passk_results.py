"""Collect the task3 pass@k evaluations into one table.

`evaluate_passk.sbatch` writes one directory per (checkpoint, benchmark) under
`benchmarks_v6/passk_<benchmark>__modalities_passk/<run_id>/step_27864/`, and
`merge_shards.py` folds each one's shard_*/chunk_*/ tree into a single
`all_results.json`. This gathers those merged files into
`rebuttal_results/task3/`: one `<model>__<benchmark>.json` per run plus
`summary.{json,csv}`.

Status of each (model, benchmark) cell is derived, not declared:

* `complete`   -- a merged all_results.json covering every document;
* `partial`    -- a merged file covering fewer (the merge ran over a shard set
                  that a walltime kill or an OOM left incomplete);
* `unmerged`   -- shard directories hold metrics but nothing has been merged;
* `missing`    -- nothing on disk.

`merge_shards.py --require-complete` only checks that shard/chunk *directories*
exist, not that each holds a `task-*-metrics.json`, so a job killed after mkdir
passes that check and yields a silently partial merge. The document count here
is read back from the merged file's `num_instances` and compared against the
benchmark's true size, which is the check that actually catches it.

Usage:
    python collect_passk_results.py
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "rebuttal_results" / "task3"
BENCH_ROOT = Path("/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6")
STEP = "step_27864"

N_SAMPLES = 16
TEMPERATURE = 0.7
TOP_P = 0.95

# (run_id, model name, recurrences T)
MODELS = [
    ("m0x4lpif", "BASELINE_266M_seed540", 1),
    ("ofswku5a", "3MTP_align0.01_seed540", 3),
    ("v6xhkbsy", "5MTP_align0.01_seed540", 5),
    ("cup1kxkr", "7MTP_align0.05_seed540", 7),
    ("3uc8vgsu", "9MTP_align0.15_seed540", 9),
]

# (benchmark slug, eval tag, expected document count)
BENCHMARKS = [
    ("gsm8k", "passk_gsm8k__modalities_passk", 1319),
    ("minerva_math_500", "passk_minerva_math_500__modalities_passk", 500),
    ("codex_humaneval:3shot", "passk_codex_humaneval_3shot__modalities_passk", 164),
    ("mbpp:3shot", "passk_mbpp_3shot__modalities_passk", 500),
]

METRIC_KEYS = [
    "pass_at_1", "pass_at_2", "pass_at_4", "pass_at_8",
    "maj_at_1", "maj_at_2", "maj_at_4", "maj_at_8",
    "exact_match", "exact_match_flex",
]


def read_merged(root: Path) -> tuple[dict, int, int] | None:
    """(metrics, num_instances, parts) from a merged all_results.json, if present."""
    for name in ("all_results.json", "all_results.PARTIAL.json"):
        f = root / name
        if not f.is_file():
            continue
        payloads = json.loads(f.read_text())
        if not payloads:
            continue
        p = payloads[0]
        return (
            p.get("metrics") or {},
            p.get("num_instances") or 0,
            p.get("merged_from_shards") or 0,
        )
    return None


def count_unmerged(root: Path) -> int:
    """Documents covered by shard metrics that have not been merged yet."""
    return sum(
        json.loads(f.read_text()).get("num_instances") or 0
        for f in root.rglob("task-*-metrics.json")
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []

    for run_id, model, loops in MODELS:
        for bench, tag, expected in BENCHMARKS:
            root = BENCH_ROOT / tag / run_id / STEP
            rec = {
                "model": model,
                "recurrences": loops,
                "checkpoint": run_id,
                "step": int(STEP.split("_")[1]),
                "benchmark": bench,
                "eval_tag": tag,
                "results_root": str(root),
                "n_samples": N_SAMPLES,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "expected_documents": expected,
            }

            merged = read_merged(root) if root.is_dir() else None
            if merged is not None:
                metrics, n_docs, parts = merged
                rec["status"] = "complete" if n_docs == expected else "partial"
                rec["documents"] = n_docs
                rec["merged_from_parts"] = parts
                rec["metrics"] = {
                    k: metrics[k] for k in METRIC_KEYS if isinstance(metrics.get(k), (int, float))
                }
            else:
                n_docs = count_unmerged(root) if root.is_dir() else 0
                rec["status"] = "unmerged" if n_docs else "missing"
                rec["documents"] = n_docs
                rec["merged_from_parts"] = 0
                rec["metrics"] = {}

            records.append(rec)
            if rec["metrics"]:
                slug = bench.replace(":", "_")
                (OUT / f"{model}__{slug}.json").write_text(json.dumps(rec, indent=2) + "\n")

    (OUT / "summary.json").write_text(json.dumps(records, indent=2) + "\n")

    fields = [
        "model", "recurrences", "checkpoint", "benchmark", "status",
        "documents", "expected_documents",
    ] + METRIC_KEYS
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {k: r[k] for k in fields if k in r}
            for k in METRIC_KEYS:
                v = r["metrics"].get(k)
                row[k] = f"{v:.4f}" if isinstance(v, (int, float)) else ""
            w.writerow(row)

    print(f"Wrote {OUT/'summary.json'} and {OUT/'summary.csv'} ({len(records)} cells)")
    for r in records:
        if r["status"] != "complete":
            print(f"  {r['status']:>8}  {r['model']:<24} {r['benchmark']:<22} "
                  f"{r['documents']}/{r['expected_documents']} docs")


if __name__ == "__main__":
    main()
