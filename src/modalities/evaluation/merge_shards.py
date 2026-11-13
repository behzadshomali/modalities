"""Combine sharded OLMES evaluation results into one set of metrics.

`eval_latest_full_math_offline.py --num-shards N --shard-index i` splits a task's
documents across N jobs, each writing to its own `shard_iii_of_NNN/` directory.
This recombines them.

Every metric OLMES reports for these tasks (pass_at_k, maj_at_k, exact_match,
num_tokens, ...) is a mean over documents, so the combined value is the
document-count-weighted mean of the shards. A plain average would be wrong
whenever shards hold different document counts, which happens by construction:
sharding is `doc_id % N`, so a task whose document count is not a multiple of N
gives some shards one more document than others.

Usage:
    python merge_shards.py <results_root> [--require-complete]

where <results_root> is the directory containing the shard_*/ subdirectories,
e.g. benchmarks_v6/passk_gsm8k/<run_id>/step_27864/
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

# Both levels of splitting use the same naming, so one pattern covers
# shard_iii_of_NNN (documents split across jobs) and chunk_iiii_of_NNNN
# (incremental writes within a job).
PART_DIR_RE = re.compile(r"^(shard|chunk)_(\d+)_of_(\d+)$")
SHARD_DIR_RE = PART_DIR_RE  # backwards-compatible alias


def find_shard_dirs(root: Path) -> tuple[list[Path], Optional[int]]:
    """Return the shard/chunk directories directly under `root` and their declared total."""
    parts, totals = [], set()
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        m = PART_DIR_RE.match(child.name)
        if m:
            parts.append(child)
            totals.add(int(m.group(3)))
    if len(totals) > 1:
        raise ValueError(f"{root} mixes layouts {sorted(totals)}; refusing to merge")
    return parts, (totals.pop() if totals else None)


def find_result_dirs(root: Path) -> list[Path]:
    """Every directory under `root` holding task metrics, at any nesting depth.

    Results may sit directly in `root`, or one level down under shard_*/, or two
    levels down under shard_*/chunk_*/ when a job wrote incrementally.
    """
    dirs = {f.parent for f in root.rglob("task-*-metrics.json")}
    return sorted(dirs)


def missing_parts(root: Path) -> list[str]:
    """Names of shard/chunk directories that should exist but do not.

    A partial set is the normal state when a job was killed by the walltime, so
    this reports rather than raises; the caller decides whether that is fatal.
    """
    missing = []
    for parent in [root, *(d for d in root.rglob("*") if d.is_dir())]:
        present: dict[int, int] = {}
        declared = set()
        for child in parent.iterdir() if parent.is_dir() else []:
            if not child.is_dir():
                continue
            m = PART_DIR_RE.match(child.name)
            if m:
                present[int(m.group(2))] = 1
                declared.add((m.group(1), int(m.group(3))))
        if len(declared) != 1:
            continue
        kind, total = declared.pop()
        for i in sorted(set(range(total)) - set(present)):
            width = 4 if kind == "chunk" else 3
            missing.append(str((parent / f"{kind}_{i:0{width}d}_of_{total:0{width}d}").relative_to(root)))
    return missing


def load_shard_metrics(shard_dir: Path) -> dict[str, dict]:
    """Map task_name -> metrics payload for one shard."""
    out = {}
    for f in sorted(shard_dir.glob("task-*-metrics.json")):
        payload = json.loads(f.read_text())
        name = payload.get("task_config", {}).get("metadata", {}).get("alias") or payload.get(
            "task_name"
        )
        out[name] = payload
    return out


def merge_task(payloads: list[dict]) -> dict:
    """Weighted-average one task's metrics across shards."""
    weights = [p.get("num_instances") or 0 for p in payloads]
    total = sum(weights)
    if total == 0:
        raise ValueError("shards report zero documents in total")

    merged = json.loads(json.dumps(payloads[0]))  # deep copy for structure
    combined: dict[str, Any] = {}

    keys = set()
    for p in payloads:
        keys.update(k for k, v in (p.get("metrics") or {}).items() if isinstance(v, (int, float)))

    for key in sorted(keys):
        acc, seen = 0.0, 0
        for p, w in zip(payloads, weights):
            v = (p.get("metrics") or {}).get(key)
            if isinstance(v, (int, float)):
                acc += v * w
                seen += w
        if seen:
            combined[key] = acc / seen

    # extra_metrics is a nested dict of means; weight it the same way.
    extra_keys = set()
    for p in payloads:
        e = (p.get("metrics") or {}).get("extra_metrics")
        if isinstance(e, dict):
            extra_keys.update(k for k, v in e.items() if isinstance(v, (int, float)))
    if extra_keys:
        extra: dict[str, float] = {}
        for key in sorted(extra_keys):
            acc, seen = 0.0, 0
            for p, w in zip(payloads, weights):
                e = (p.get("metrics") or {}).get("extra_metrics") or {}
                v = e.get(key)
                if isinstance(v, (int, float)):
                    acc += v * w
                    seen += w
            if seen:
                extra[key] = acc / seen
        combined["extra_metrics"] = extra

    merged["metrics"] = combined
    merged["num_instances"] = total
    merged["processing_time"] = sum(p.get("processing_time") or 0 for p in payloads)
    merged["merged_from_shards"] = len(payloads)
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_root", type=Path)
    ap.add_argument(
        "--require-complete",
        action="store_true",
        help=(
            "Fail if any shard is missing. Without this a partial merge is written, "
            "which reports a number computed over only part of the benchmark."
        ),
    )
    args = ap.parse_args()

    root: Path = args.results_root
    if not root.is_dir():
        return int(bool(sys.stderr.write(f"not a directory: {root}\n")))

    result_dirs = find_result_dirs(root)
    if not result_dirs:
        print(f"No task metrics found under {root}; nothing to merge.")
        return 0

    absent = missing_parts(root)
    if absent:
        msg = f"{len(absent)} shard/chunk directories are missing: {', '.join(absent[:8])}"
        if len(absent) > 8:
            msg += f", ... (+{len(absent) - 8} more)"
        if args.require_complete:
            sys.stderr.write(f"ERROR: {msg}\n")
            return 1
        sys.stderr.write(
            f"WARNING: {msg}\n"
            f"  -> merging anyway. The result covers only the documents actually\n"
            f"     computed, so report it as a partial run, not as the benchmark.\n\n"
        )

    by_task: dict[str, list[dict]] = defaultdict(list)
    for d in result_dirs:
        for name, payload in load_shard_metrics(d).items():
            by_task[name].append(payload)

    if not by_task:
        sys.stderr.write(f"ERROR: shard directories under {root} contain no task metrics\n")
        return 1

    merged_all = []
    print(f"Merging {len(result_dirs)} result directories under {root}\n")
    for name in sorted(by_task):
        payloads = by_task[name]
        merged = merge_task(payloads)
        merged_all.append(merged)
        m = merged["metrics"]
        scores = " ".join(
            f"{k}={m[k]:.4f}" for k in sorted(m) if k.startswith(("pass_at", "maj_at", "exact_match"))
        )
        print(f"  {name}")
        print(f"    documents: {merged['num_instances']} from {len(payloads)} parts"
              + ("  [PARTIAL]" if absent else ""))
        print(f"    {scores}")

    out = root / "all_results.json"
    out.write_text(json.dumps(merged_all, indent=2, default=str))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
