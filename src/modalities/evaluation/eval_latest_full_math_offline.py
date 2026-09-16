"""
Offline variant of eval_latest_full_math.py.

Evaluates the LATEST checkpoint in a given directory on the FULL
modalities::math_ac benchmark and stores results in an offline W&B run.

After regaining internet access, sync with:

    wandb sync /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations/wandb/

or for a specific run:

    wandb sync --id <run_id> /leonardo_work/.../wandb/offline-run-*-<run_id>/
"""

import argparse
import wandb
import os
import sys
import re
import json
import traceback
from pathlib import Path

HF_CACHE="/leonardo_work/EUHPC_D21_101/bshomali/HF_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, "/leonardo_work/EUHPC_D21_101/bshomali/modalities/olmes")
from oe_eval.launch import resolve_task_suite
from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
from olmes_evaluator import evaluate_modalities_checkpoint, evaluate_hf_checkpoint

# --- CONFIGURATION MATCHING YOUR CLI ---
ENTITY = "behzadshomali"
# Eval runs go to a dedicated project to avoid `_step` collisions when syncing
# offline data into an already-finished training run. The training run id is
# stored in config so `rename_eval_runs.py` can rename eval runs to match.
TRAINING_PROJECT = "loop_MTP_paper"
EVAL_PROJECT = "loop_MTP_paper_evals"
PROJECT = EVAL_PROJECT  # backwards-compat alias
CHECKPOINTS_ROOT = "/leonardo_work/EUHPC_D21_101/bshomali/checkpoints"
CHECKPOINTS_ROOT_FALLBACK = "/leonardo_scratch/large/userexternal/bshomali/checkpoints"
BENCHMARK_ROOT = "/leonardo_work/EUHPC_D21_101/bshomali/benchmarks_v6"
# MAX_LENGTH = 2048
MAX_LENGTH = 1024

# Directory where offline W&B run data will be stored.
WANDB_OFFLINE_DIR = "/leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final/"

# Only math_ac, full evaluation (no limit)
TASKS_TO_RUN = ["modalities::math_ac", "modalities:base_easy:qa_rc"]
EVAL_LIMIT = None  # No limit → evaluate on full dataset
BATCH_SIZE = 8

# MAPPING (default fallback; can be overridden via --mapping CLI args):
_DEFAULT_FOLDER_MAPPING = {
    "2026-05-08__07-24-48_04fffd25d37adc24": "jtwzdxdc",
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
        description="Offline W&B full-math evaluation script (latest checkpoint only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default FOLDER_MAPPING hardcoded in the script:
  python eval_latest_full_math_offline.py

  # Override FOLDER_MAPPING via CLI:
  python eval_latest_full_math_offline.py \\
      --mapping 2026-05-04__18-26-55_49213dfd3a4271df:t62gpsx1 \\
      --mapping 2026-05-04__18-25-54_45d94ec9b2b8eb8d:7bwfu8fx

  # Evaluate local HF-format checkpoints with explicit W&B run names:
  python eval_latest_full_math_offline.py \\
      --hf-model /path/to/hf_ckpt_a:llama3_1b_math \\
      --hf-model /path/to/hf_ckpt_b:qwen2_1b_math

  # Run name omitted -> derived from the directory name:
  python eval_latest_full_math_offline.py --hf-model /path/to/hf_ckpt_a

  # Mix modalities mapping(s) and HF checkpoint(s):
  python eval_latest_full_math_offline.py \\
      --mapping 2026-05-04__18-25-54_45d94ec9b2b8eb8d:7bwfu8fx \\
      --hf-model /path/to/hf_ckpt_a:llama3_1b_math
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
        "--hf-model",
        action="append",
        metavar="HF_DIR[:RUN_NAME]",
        default=None,
        help=(
            "Path to a local HuggingFace-format checkpoint directory to evaluate, "
            "optionally followed by ':RUN_NAME' to set the W&B run name explicitly. "
            "Can be repeated to specify multiple HF checkpoints. If RUN_NAME is "
            "omitted, it is derived from the directory name."
        ),
    )
    parser.add_argument(
        "--training-project",
        default=None,
        help=(
            "Override the W&B training project name logged in the eval run's "
            f"config (default: {TRAINING_PROJECT!r})."
        ),
    )
    parser.add_argument(
        "--tasks",
        action="append",
        metavar="TASK",
        default=None,
        help=(
            "Task to evaluate. Can be repeated to specify multiple tasks. "
            f"If omitted, the default tasks are used (default: {TASKS_TO_RUN})."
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
        folder, run_id = item.rsplit(":", 1)
        mapping[folder.strip()] = run_id.strip()
    return mapping


def build_hf_targets(args):
    """Parse --hf-model values into a list of (path, run_name_or_None) tuples.

    Each value is either 'PATH' or 'PATH:RUN_NAME'. The ':RUN_NAME' suffix is
    only honored when the part after the last ':' looks like a name (contains no
    '/'), so absolute paths without a name are left untouched.
    """
    targets = []
    for item in args.hf_model or []:
        path, name = item, None
        if ":" in item:
            maybe_path, maybe_name = item.rsplit(":", 1)
            if maybe_name and "/" not in maybe_name:
                path, name = maybe_path, maybe_name.strip()
        targets.append((path.strip(), name))
    return targets


def get_step_from_subfolder(subfolder_name):
    match = re.search(r"seen_steps_(\d+)", subfolder_name)
    return int(match.group(1)) if match else None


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


def get_latest_checkpoint(folder_path):
    """Return (config_path, (step, ckpt_path)) for the latest checkpoint only."""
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

    if not checkpoints:
        return config_path, None

    latest = max(checkpoints, key=lambda x: x[0])
    return config_path, latest


def parse_olmes_results(results_dict):
    wandb_metrics = {}
    if isinstance(results_dict, list):
        all_metrics = results_dict
    else:
        all_metrics = results_dict.get("metrics", [])

    for item in all_metrics:
        task_name = item.get("task_config", {}).get("metadata", {}).get("alias")
        if not task_name:
            task_name = item.get("task_name", "unknown")
        score = item.get("metrics", {}).get("primary_score")
        if score is not None:
            wandb_metrics[f"eval_full/{task_name}"] = score
    return wandb_metrics


def evaluate_run_target(run_id, checkpoint_folder_hint, source_label=None):
    # Point the W&B SDK at our offline storage directory BEFORE init.
    os.environ["WANDB_DIR"] = WANDB_OFFLINE_DIR

    try:
        # Fresh eval run in the eval-only project (see write_to_wandb_offline.py
        # for rationale). Resuming a finished training run causes _step collisions
        # that silently drop scalar history rows on sync.
        run = wandb.init(
            project=EVAL_PROJECT,
            entity=ENTITY,
            mode="offline",
            reinit=True,
            config={
                "training_run_id": run_id,
                "training_project": TRAINING_PROJECT,
                "checkpoint_folder": checkpoint_folder_hint,
                "eval_type": "acc_full",
            },
            tags=["downstream_eval", "offline_sync", "acc_full"],
        )
        print(f"\n=== Processing training_run_id={run_id} ({source_label or 'unknown_source'}) ===")
        print(f"    -> OFFLINE run data stored in: {WANDB_OFFLINE_DIR}/wandb/")
        print(f"    -> Eval run id: {run.id} (project={EVAL_PROJECT})")

        checkpoint_folder_path = resolve_checkpoint_folder_path(checkpoint_folder_hint)
        if checkpoint_folder_path is None:
            print("    !!! Could not resolve checkpoint folder. Skipping run.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        config_path, latest = get_latest_checkpoint(checkpoint_folder_path)
        if latest is None:
            print("    !!! No valid checkpoints found. Skipping.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        step, ckpt_path = latest
        print(f"    -> Latest checkpoint: step {step} at {ckpt_path}")

        wandb.define_metric("seen_steps_full")
        wandb.define_metric("eval_full/*", step_metric="seen_steps_full")
    except Exception as e:
        print(f"    !!! CRITICAL ERROR: {e}")
        traceback.print_exc()
        _EVAL_OUTCOMES["failed"] += 1
        return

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
        print(f"    >> [COMPUTING] Running FULL math_ac eval on step {step}...")
        try:
            eval_output = evaluate_modalities_checkpoint(
                checkpoint_path=str(ckpt_path),
                config_path=config_path,
                tasks=TASKS_TO_RUN,
                limit=EVAL_LIMIT,       # None → full dataset
                batch_size=BATCH_SIZE,
                output_dir=f"{BENCHMARK_ROOT}/{run_id}/step_{step}",
                max_length=MAX_LENGTH,
            )
        except Exception as e:
            print(f"       ERROR executing eval on step {step}: {e}")
            traceback.print_exc()
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

    # --- LOGGING (written to local offline store, not uploaded) ---
    metrics_to_log = parse_olmes_results(eval_output)

    if metrics_to_log:
        metrics_to_log["seen_steps_full"] = step
        wandb.log(metrics_to_log)
        print(f"       Logged {len(metrics_to_log)} metrics (seen_steps={step}) [offline].")
        _EVAL_OUTCOMES["ok"] += 1
    else:
        print("       Warning: No valid metrics found to log.")
        _EVAL_OUTCOMES["failed"] += 1

    eval_run_id = run.id
    wandb.finish()
    print(f"    -> Offline eval run finished (eval_run_id={eval_run_id}).")
    print(f"       To upload all pending offline runs:")
    print(f"         wandb sync {WANDB_OFFLINE_DIR}/wandb/")
    print(f"       Then rename eval runs to match training run names:")
    print(f"         python -m modalities.evaluation.rename_eval_runs")


def _hf_run_name(hf_model_path):
    """Derive a stable, filesystem/W&B-safe run name from an HF checkpoint dir."""
    name = Path(hf_model_path.rstrip("/")).name or "hf_model"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def evaluate_hf_target(hf_model_path, run_name=None):
    """Evaluate a single local HF checkpoint and log to an offline W&B run.

    `run_name` sets the W&B run name explicitly; if None it is derived from the
    checkpoint directory name. No manual run_id mapping is required (unlike the
    modalities `--mapping` targets).
    """
    os.environ["WANDB_DIR"] = WANDB_OFFLINE_DIR
    run_name = _hf_run_name(run_name) if run_name else _hf_run_name(hf_model_path)

    try:
        run = wandb.init(
            project=EVAL_PROJECT,
            entity=ENTITY,
            mode="offline",
            reinit=True,
            name=run_name,
            config={
                "hf_model_path": hf_model_path,
                "training_project": TRAINING_PROJECT,
                "model_source": "hf",
                "eval_type": "acc_full",
            },
            tags=["downstream_eval", "offline_sync", "acc_full", "hf"],
        )
        print(f"\n=== Processing HF checkpoint {hf_model_path} (run name={run_name}) ===")
        print(f"    -> OFFLINE run data stored in: {WANDB_OFFLINE_DIR}/wandb/")
        print(f"    -> Eval run id: {run.id} (project={EVAL_PROJECT})")

        if not os.path.isdir(hf_model_path):
            print("    !!! HF checkpoint directory does not exist. Skipping run.")
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

        wandb.define_metric("seen_steps_full")
        wandb.define_metric("eval_full/*", step_metric="seen_steps_full")
    except Exception as e:
        print(f"    !!! CRITICAL ERROR: {e}")
        traceback.print_exc()
        _EVAL_OUTCOMES["failed"] += 1
        return

    # --- CACHE CHECK ---
    expected_json = Path(BENCHMARK_ROOT) / "hf" / run_name / "all_results.json"
    eval_output = None

    if expected_json.exists():
        print(f"    >> [CACHE HIT] Found results at {expected_json}")
        try:
            with open(expected_json, "r") as f:
                eval_output = {"metrics": json.load(f)}
        except Exception as e:
            print(f"       Error reading JSON: {e}. Will re-run eval.")

    if eval_output is None:
        print(f"    >> [COMPUTING] Running FULL math_ac eval on HF model {run_name}...")
        try:
            eval_output = evaluate_hf_checkpoint(
                model_path=hf_model_path,
                tasks=TASKS_TO_RUN,
                limit=EVAL_LIMIT,       # None → full dataset
                batch_size=BATCH_SIZE,
                output_dir=f"{BENCHMARK_ROOT}/hf/{run_name}",
                max_length=MAX_LENGTH,
            )
        except Exception as e:
            print(f"       ERROR executing eval on HF model {run_name}: {e}")
            traceback.print_exc()
            _EVAL_OUTCOMES["failed"] += 1
            wandb.finish()
            return

    # --- LOGGING (written to local offline store, not uploaded) ---
    metrics_to_log = parse_olmes_results(eval_output)

    if metrics_to_log:
        # HF checkpoints have no training-step notion; log a single point at 0
        # so the eval_full/* charts still render against seen_steps_full.
        metrics_to_log["seen_steps_full"] = 0
        wandb.log(metrics_to_log)
        print(f"       Logged {len(metrics_to_log)} metrics [offline].")
        _EVAL_OUTCOMES["ok"] += 1
    else:
        print("       Warning: No valid metrics found to log.")
        _EVAL_OUTCOMES["failed"] += 1

    eval_run_id = run.id
    wandb.finish()
    print(f"    -> Offline eval run finished (eval_run_id={eval_run_id}).")
    print(f"       To upload all pending offline runs:")
    print(f"         wandb sync {WANDB_OFFLINE_DIR}/wandb/")


if __name__ == "__main__":
    _args = parse_args()
    if _args.training_project is not None:
        TRAINING_PROJECT = _args.training_project
    if _args.tasks is not None:
        TASKS_TO_RUN = _args.tasks

    HF_MODELS = build_hf_targets(_args)

    # Only fall back to the hardcoded default modalities mapping when neither
    # --mapping nor --hf-model is given. Passing --hf-model alone should not
    # silently trigger the default modalities evals.
    if _args.mapping is None and HF_MODELS:
        FOLDER_MAPPING = {}
    else:
        FOLDER_MAPPING = build_folder_mapping(_args)

    os.makedirs(BENCHMARK_ROOT, exist_ok=True)
    os.makedirs(WANDB_OFFLINE_DIR, exist_ok=True)

    if not FOLDER_MAPPING and not HF_MODELS:
        print("No evaluation targets found. Populate FOLDER_MAPPING or pass --mapping / --hf-model args.")
        sys.exit(0)

    print(f"Offline W&B data will be stored in: {WANDB_OFFLINE_DIR}/wandb/")
    print(f"After regaining internet access, sync with:")
    print(f"    wandb sync {WANDB_OFFLINE_DIR}/wandb/\n")

    for folder_name, run_id in FOLDER_MAPPING.items():
        evaluate_run_target(
            run_id=run_id,
            checkpoint_folder_hint=folder_name,
            source_label=f"mapping:{folder_name}",
        )

    for hf_model_path, hf_run_name in HF_MODELS:
        evaluate_hf_target(hf_model_path, run_name=hf_run_name)

    _ok, _failed = _EVAL_OUTCOMES["ok"], _EVAL_OUTCOMES["failed"]
    print(f"\n=== Eval outcomes: {_ok} succeeded, {_failed} failed ===")
    if _ok == 0 and _failed > 0:
        print("ERROR: every evaluation failed -- exiting non-zero so this is not recorded as success.")
        sys.exit(1)
