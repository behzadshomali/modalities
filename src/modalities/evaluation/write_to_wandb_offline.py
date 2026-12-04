"""
Offline variant of write_to_wandb.py.

Runs evaluation and logs results to a W&B *offline* run so that no internet
access is required.  After you return to a node with connectivity, sync with:

    wandb sync --id <run_id> <offline_run_dir>

or sync all pending runs at once:

    wandb sync /leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations/wandb/

The run_id embedded in wandb.init() ensures that each synced run merges into
the correct existing W&B run.
"""

import argparse
import wandb
import os
import sys
import re
import json
import traceback
from pathlib import Path

# Every path below can be overridden by an environment variable (EVAL_*), so the same script runs
# on clusters other than Leonardo. Unset, the Leonardo defaults apply.
HF_CACHE = os.environ.get("EVAL_HF_CACHE", "/leonardo_work/AIFAC_S07_154/bshomali/HF_cache")
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from oe_eval.launch import resolve_task_suite
from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
from olmes_evaluator import evaluate_modalities_checkpoint

# --- CONFIGURATION MATCHING YOUR CLI ---
ENTITY = "behzadshomali"
# Training runs live in TRAINING_PROJECT. Eval results are logged to EVAL_PROJECT
# as separate runs to avoid `_step` collisions when syncing offline runs into
# an already-finished training run. The training run id is preserved in the
# eval run's config so a post-sync helper can rename eval runs to match.
TRAINING_PROJECT = "loop_MTP_paper"
EVAL_PROJECT = "loop_MTP_paper_evals"
PROJECT = EVAL_PROJECT  # backwards-compat alias
CHECKPOINTS_ROOT = os.environ.get("EVAL_CHECKPOINTS_ROOT", "/leonardo_work/AIFAC_S07_154/bshomali/checkpoints")
CHECKPOINTS_ROOT_FALLBACK = os.environ.get(
    "EVAL_CHECKPOINTS_ROOT_FALLBACK", "/leonardo_scratch/large/userexternal/bshomali/checkpoints"
)
BENCHMARK_ROOT = os.environ.get("EVAL_BENCHMARK_ROOT", "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v4")
MAX_LENGTH = 2048

# Directory where offline W&B run data will be stored.
# Point `wandb sync` here after regaining internet access.
WANDB_OFFLINE_DIR = os.environ.get(
    "EVAL_WANDB_OFFLINE_DIR",
    "/leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations_final/",
)

# 1. TASKS
TASKS_TO_RUN = [
    "modalities:base_easy:math_bpb",
    "modalities:base_easy:code_bpb",
    "modalities:base_easy:qa_bpb",
]

# 2. LIMIT
EVAL_LIMIT = None # 128

# 3. BATCH SIZE
BATCH_SIZE = 6

# 4. MAPPING (default fallback; can be overridden via --mapping CLI args):
_DEFAULT_FOLDER_MAPPING = {
    "2026-05-04__18-26-55_49213dfd3a4271df": "t62gpsx1",
    "2026-05-04__18-25-54_45d94ec9b2b8eb8d": "7bwfu8fx"
}


# Outcome tally so a job in which every evaluation failed exits non-zero.
# The per-checkpoint handlers below deliberately keep going -- one bad checkpoint
# should not abort a sweep -- but without this tally a job where *nothing*
# succeeded still exits 0, and SLURM records it as COMPLETED. That is exactly how
# a batch of ten evals that all died on config resolution read as green.
_EVAL_OUTCOMES = {"ok": 0, "failed": 0}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline W&B evaluation script.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default FOLDER_MAPPING hardcoded in the script:
  python write_to_wandb_offline.py

  # Override FOLDER_MAPPING via CLI:
  python write_to_wandb_offline.py \\
      --mapping 2026-05-04__18-26-55_49213dfd3a4271df:t62gpsx1 \\
      --mapping 2026-05-04__18-25-54_45d94ec9b2b8eb8d:7bwfu8fx
""",
    )
    parser.add_argument(
        "--mapping",
        action="append",
        metavar="FOLDER:RUN_ID",
        default=None,
        help=(
            "A folder_name:run_id pair to evaluate. "
            "Can be repeated to specify multiple checkpoints. "
            "If omitted, the hardcoded default mapping is used."
        ),
    )
    parser.add_argument(
        "--last-only",
        action="store_true",
        default=False,
        help=(
            "If set, evaluate only the last checkpoint (highest seen_steps) "
            "for each model instead of all checkpoints."
        ),
    )
    return parser.parse_args()


def build_folder_mapping(args):
    """Return the FOLDER_MAPPING dict from CLI args or the hardcoded default."""
    if args.mapping is None:
        return dict(_DEFAULT_FOLDER_MAPPING)
    mapping = {}
    for item in args.mapping:
        if ":" not in item:
            raise ValueError(
                f"Invalid --mapping value {item!r}. Expected format: FOLDER:RUN_ID"
            )
        # Split on the LAST colon so run IDs with colons are handled safely.
        folder, run_id = item.rsplit(":", 1)
        mapping[folder.strip()] = run_id.strip()
    return mapping

WANDB_FOLDERS = [
    # "run-20260220_204436-0ylladgq"
]


# ---------------------------------------------------------------------------
# Helpers (identical to write_to_wandb.py)
# ---------------------------------------------------------------------------

def get_run_id_from_wandb_folder(folder_name):
    return folder_name.split("-")[-1]


def get_folder_for_run_id(run_name):
    # ..._recurEmbed=True_2026-02-15__19-31-28_6995ab4a053107ec --> 2026-02-15__19-31-28_6995ab4a053107ec
    folder_name = "_".join(run_name.split("_")[-4:])
    return folder_name


def get_run_id_for_folder(folder_name):
    for key, run_id in FOLDER_MAPPING.items():
        if key in folder_name:
            return run_id
    return None


def resolve_checkpoint_folder_path(folder_hint):
    folder_path = Path(folder_hint)
    if folder_path.exists():
        return folder_path

    rooted_path = Path(CHECKPOINTS_ROOT) / folder_hint
    if rooted_path.exists():
        return rooted_path

    fallback_path = Path(CHECKPOINTS_ROOT_FALLBACK) / folder_hint
    if fallback_path.exists():
        return fallback_path

    return None


def build_eval_targets():
    """
    Build unified eval targets as tuples of:
    (run_id, checkpoint_folder_hint, source_label)
    """
    targets = []
    seen = set()

    for folder_name, run_id in FOLDER_MAPPING.items():
        if run_id and run_id not in seen:
            targets.append((run_id, folder_name, f"mapping:{folder_name}"))
            seen.add(run_id)

    for wandb_folder in WANDB_FOLDERS:
        run_id = get_run_id_from_wandb_folder(wandb_folder)
        if run_id and run_id not in seen:
            targets.append((run_id, None, f"wandb_folder:{wandb_folder}"))
            seen.add(run_id)

    return targets


def get_step_from_subfolder(subfolder_name):
    match = re.search(r"seen_steps_(\d+)", subfolder_name)
    return int(match.group(1)) if match else None


def parse_olmes_results(results_dict):
    """Parses OLMES results into a flat WandB dictionary."""
    wandb_metrics = {}

    # Handle case where input is the raw list (from JSON file) vs wrapper dict (from function)
    if isinstance(results_dict, list):
        all_metrics = results_dict
    else:
        all_metrics = results_dict.get("metrics", [])

    for item in all_metrics:
        # Get Alias
        task_name = item.get("task_config", {}).get("metadata", {}).get("alias")
        if not task_name:
            task_name = item.get("task_name", "unknown")

        # Get Score
        score = item.get("metrics", {}).get("primary_score")
        if score is not None:
            wandb_metrics[f"eval/{task_name}"] = score

    return wandb_metrics


def _resolve_suite_tasks(suite_name):
    task_suite_parent = {}
    try:
        return resolve_task_suite(suite_name, task_suite_parent)
    except Exception:
        return []


def build_summary_metrics(metrics_to_log):
    """Create per-suite summaries and an overall average across suites."""
    summary_metrics = {}
    eval_items = {
        key: value
        for key, value in metrics_to_log.items()
        if key.startswith("eval/") and isinstance(value, (int, float))
    }

    suite_values = []
    for suite_name in TASKS_TO_RUN:
        resolved_tasks = []
        if suite_name in TASK_SUITE_CONFIGS:
            resolved_tasks = _resolve_suite_tasks(suite_name)
        else:
            resolved_tasks = [suite_name]

        scores = []
        for task in resolved_tasks:
            key = f"eval/{task}"
            if key in eval_items:
                scores.append(eval_items[key])

        if scores:
            suite_score = sum(scores) / len(scores)
            summary_metrics[f"summary/{suite_name}"] = suite_score
            suite_values.append(suite_score)

    if suite_values:
        summary_metrics["summary/avg_all_suites"] = sum(suite_values) / len(suite_values)

    return summary_metrics


def get_checkpoints_for_folder(folder_path):
    if isinstance(folder_path, str):
        folder_path = Path(folder_path)
    config_path = None
    yaml_files = list(folder_path.glob("*.yaml"))
    if yaml_files:
        config_path = str(yaml_files[0])

    checkpoints = []
    for item in folder_path.iterdir():
        if item.is_dir() and "seen_steps" in item.name:
            step = get_step_from_subfolder(item.name)
            if step is not None:
                checkpoints.append((step, item))
    checkpoints.sort(key=lambda x: x[0])
    return config_path, checkpoints


# ---------------------------------------------------------------------------
# Core: offline W&B run
# ---------------------------------------------------------------------------

def evaluate_run_target(run_id, checkpoint_folder_hint=None, source_label=None, last_only=False):
    """
    Evaluate checkpoints for one run and log results to an *offline* W&B
    run stored under WANDB_OFFLINE_DIR.

    If *last_only* is True, only the checkpoint with the highest seen_steps
    is evaluated; otherwise all checkpoints are evaluated.

    The run is initialised with the same run_id as the live run so that
    `wandb sync` can merge the offline data into the correct dashboard.
    """

    # Point the W&B SDK at our offline storage directory BEFORE init so that
    # all run files land there (not the cwd).
    os.environ["WANDB_DIR"] = WANDB_OFFLINE_DIR

    try:
        # Fresh eval run in the eval-only project. We do NOT resume the training
        # run: resuming a finished run causes _step collisions that silently drop
        # scalar history rows on sync. The training run id is preserved in config
        # so a post-sync helper can rename this run to match the training name.
        run = wandb.init(
            project=EVAL_PROJECT,
            entity=ENTITY,
            mode="offline",
            reinit=True,
            config={
                "training_run_id": run_id,
                "training_project": TRAINING_PROJECT,
                "checkpoint_folder": checkpoint_folder_hint,
            },
            tags=["downstream_eval", "offline_sync"],
        )
        print(f"\n=== Processing training_run_id={run_id} ({source_label or 'unknown_source'}) ===")
        print(f"    -> OFFLINE run data stored in: {WANDB_OFFLINE_DIR}/wandb/")
        print(f"    -> Eval run id: {run.id} (project={EVAL_PROJECT})")

        if checkpoint_folder_hint:
            checkpoint_folder_path = resolve_checkpoint_folder_path(checkpoint_folder_hint)
        else:
            # Without a resumed run name we can't infer the folder; require the hint.
            print("    !!! No checkpoint_folder_hint provided and run is fresh; cannot infer folder. Skipping.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        if checkpoint_folder_path is None:
            print("    !!! Could not resolve checkpoint folder. Skipping run.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        config_path, checkpoints = get_checkpoints_for_folder(checkpoint_folder_path)
        if not checkpoints:
            print("    !!! No valid checkpoints found in this folder. Skipping.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        if last_only:
            checkpoints = [checkpoints[-1]]
            print(f"    -> --last-only: evaluating only the last checkpoint (seen_steps={checkpoints[0][0]})")

        # Define X-Axis
        wandb.define_metric("seen_steps")
        wandb.define_metric("eval/*", step_metric="seen_steps")
        wandb.define_metric("summary/*", step_metric="seen_steps")

    except Exception as e:
        print(f"    !!! CRITICAL ERROR: {e}")
        traceback.print_exc()
        _EVAL_OUTCOMES["failed"] += 1
        return

    # 3. Loop Steps
    summary_table = None
    summary_columns = None

    for step, ckpt_path in checkpoints:

        # --- CACHE CHECK ---
        expected_json = Path(BENCHMARK_ROOT) / run_id / f"step_{step}" / "all_results.json"

        eval_output = None

        if expected_json.exists():
            print(f"    >> [CACHE HIT] Found results at {expected_json}")
            try:
                with open(expected_json, "r") as f:
                    eval_output = {"metrics": json.load(f)}
            except Exception as e:
                print(f"       Error reading JSON: {e}. Will re-run eval.")

        if eval_output is None:
            print(f"    >> [COMPUTING] Running Eval on Step {step}...")
            try:
                eval_output = evaluate_modalities_checkpoint(
                    checkpoint_path=str(ckpt_path),
                    config_path=config_path,
                    tasks=TASKS_TO_RUN,
                    limit=EVAL_LIMIT,
                    batch_size=BATCH_SIZE,
                    output_dir=f"{BENCHMARK_ROOT}/{run_id}/step_{step}",
                    max_length=MAX_LENGTH,
                )
            except Exception as e:
                print(f"       ERROR executing eval on step {step}: {e}")
                traceback.print_exc()
                _EVAL_OUTCOMES["failed"] += 1
                continue

        # --- LOGGING (written to local offline store, not uploaded) ---
        metrics_to_log = parse_olmes_results(eval_output)

        if metrics_to_log:
            summary_metrics = build_summary_metrics(metrics_to_log)
            metrics_to_log.update(summary_metrics)

            if summary_table is None:
                summary_columns = ["seen_steps"] + sorted(summary_metrics.keys())
                summary_table = wandb.Table(columns=summary_columns)

            row = [step] + [summary_metrics.get(col, None) for col in summary_columns[1:]]
            summary_table.add_data(*row)

            metrics_to_log["seen_steps"] = step

            wandb.log(metrics_to_log)
            print(f"       Logged {len(metrics_to_log)} metrics (seen_steps={step}) [offline].")
            _EVAL_OUTCOMES["ok"] += 1
        else:
            print("       Warning: No valid metrics found to log.")
            _EVAL_OUTCOMES["failed"] += 1

    # Emit summary artifacts once per run
    if summary_table is not None:
        wandb.log({"summary/table": summary_table})
        if "summary/avg_all_suites" in summary_columns:
            last_avg = summary_table.data[-1][summary_columns.index("summary/avg_all_suites")]
            wandb.summary["summary/avg_all_suites_last"] = last_avg

    eval_run_id = run.id
    wandb.finish()
    print(f"    -> Offline eval run finished (eval_run_id={eval_run_id}).")
    print(f"       To upload all pending offline runs:")
    print(f"         wandb sync {WANDB_OFFLINE_DIR}/wandb/")
    print(f"       Then rename eval runs to match training run names:")
    print(f"         python -m modalities.evaluation.rename_eval_runs")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _args = parse_args()
    FOLDER_MAPPING = build_folder_mapping(_args)

    os.makedirs(BENCHMARK_ROOT, exist_ok=True)
    os.makedirs(WANDB_OFFLINE_DIR, exist_ok=True)

    targets = build_eval_targets()
    if not targets:
        print("No evaluation targets found. Populate FOLDER_MAPPING and/or WANDB_FOLDERS.")
        sys.exit(0)

    print(f"Offline W&B data will be stored in: {WANDB_OFFLINE_DIR}/wandb/")
    print(f"After regaining internet access, sync with:")
    print(f"    wandb sync {WANDB_OFFLINE_DIR}/wandb/\n")

    for run_id, checkpoint_folder_hint, source_label in targets:
        evaluate_run_target(
            run_id=run_id,
            checkpoint_folder_hint=checkpoint_folder_hint,
            source_label=source_label,
            last_only=_args.last_only,
        )

    _ok, _failed = _EVAL_OUTCOMES["ok"], _EVAL_OUTCOMES["failed"]
    print(f"\n=== Eval outcomes: {_ok} succeeded, {_failed} failed ===")
    if _ok == 0 and _failed > 0:
        print("ERROR: every evaluation failed -- exiting non-zero so this is not recorded as success.")
        sys.exit(1)
