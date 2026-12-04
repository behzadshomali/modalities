"""
Offline variant of eval_latest_full_math.py.

Evaluates the LATEST checkpoint in a given directory on the FULL
modalities::math_ac benchmark and stores results in an offline W&B run.

After regaining internet access, sync with:

    wandb sync /leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations/wandb/

or for a specific run:

    wandb sync --id <run_id> /leonardo_work/.../wandb/offline-run-*-<run_id>/
"""

import argparse
import torch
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

sys.path.insert(0, os.environ.get("EVAL_OLMES_SRC", "/leonardo_work/AIFAC_S07_154/bshomali/modalities/olmes"))
from oe_eval.launch import resolve_task_suite
from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
from olmes_evaluator import evaluate_modalities_checkpoint, evaluate_hf_checkpoint

# Registers the rebuttal task variants (modalities::passk_* / modalities::greedy_*)
# into OLMES's TASK_CONFIGS / TASK_SUITE_CONFIGS as an import side effect. Must
# happen before any task name is resolved.
from modalities.evaluation import passk_tasks  # noqa: F401

# --- CONFIGURATION MATCHING YOUR CLI ---
ENTITY = "behzadshomali"
# Eval runs go to a dedicated project to avoid `_step` collisions when syncing
# offline data into an already-finished training run. The training run id is
# stored in config so `rename_eval_runs.py` can rename eval runs to match.
TRAINING_PROJECT = "loop_MTP_paper"
EVAL_PROJECT = "loop_MTP_paper_evals"
PROJECT = EVAL_PROJECT  # backwards-compat alias
CHECKPOINTS_ROOT = os.environ.get("EVAL_CHECKPOINTS_ROOT", "/leonardo_work/AIFAC_S07_154/bshomali/checkpoints")
CHECKPOINTS_ROOT_FALLBACK = os.environ.get(
    "EVAL_CHECKPOINTS_ROOT_FALLBACK", "/leonardo_scratch/large/userexternal/bshomali/checkpoints"
)
# Kept separate from the BPB results root: both write <run_id>/step_<N>/all_results.json.
BENCHMARK_ROOT = os.environ.get(
    "EVAL_ACC_BENCHMARK_ROOT", "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v6"
)
# WARNING: 1024 is below the models' trained sequence_length of 2048, and
# contexts are truncated to max_length - max_gen_toks. At max_gen_toks=512 that
# leaves a 512-token prompt, which cuts roughly half the examples out of an
# 8-shot GSM8K context. Every number produced without --max-length 2048 -- which
# includes the existing acc_full / bpb runs -- carries that truncation.
#
# Left at 1024 deliberately so previously published numbers stay reproducible.
# Pass --max-length 2048 for new work; evaluate_passk.sbatch does.
# MAX_LENGTH = 2048
MAX_LENGTH = 1024

# Directory where offline W&B run data will be stored.
WANDB_OFFLINE_DIR = os.environ.get(
    "EVAL_WANDB_OFFLINE_DIR",
    "/leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations_final/",
)

# Only math_ac, full evaluation (no limit)
TASKS_TO_RUN = ["modalities::math_ac", "modalities:base_easy:qa_rc"]
EVAL_LIMIT = None  # No limit → evaluate on full dataset
BATCH_SIZE = 8

# Names this evaluation campaign. It keys the on-disk result cache and tags the
# W&B run. Without it, a pass@k run would cache-hit on the math_ac results
# already sitting at <BENCHMARK_ROOT>/<run_id>/step_<n>/all_results.json, since
# the cache path carries no record of which tasks produced it.
EVAL_TAG = "acc_full"

# Document sharding. NUM_SHARDS > 1 splits a task across that many jobs; each
# writes its own results directory, to be combined by merge_shards.py.
NUM_SHARDS = 1
SHARD_INDEX = 0

# Documents per incremental result write. Without this a job that hits the
# walltime loses everything it computed; with it, each completed chunk is on disk
# and a resubmission resumes rather than restarting. 64 keeps the per-chunk
# overhead negligible while bounding the loss from a kill to under an hour of work
# even on the slowest checkpoint.
CHUNK_SIZE = 64

# Sampling seed. None keeps the historical behaviour (torch is never seeded, so
# sampling starts from PyTorch's fixed default CUDA seed). Set it for any run whose
# samples will be pooled with an earlier run's -- see _chunk_seed in olmes_evaluator.
SAMPLING_SEED = None

# Compute dtype for evaluation. Defaults to float32 -- NOT because it is the
# better choice on its own merits, but to stay consistent with every result
# already produced for the paper. The DCP->torch converter emits fp32 and nothing
# in the eval path cast it back, so all prior evaluations ran fp32, even though
# these models train under `mixed_precision_settings: param_dtype: BF_16`.
#
# Switching to bfloat16 would match training precision and run 2-3x faster, but
# it would make new numbers incomparable with the published ones. Change this
# only as part of re-running *every* number, never for a subset.
DTYPE = "float32"

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _result_dir(*parts: str) -> Path:
    """Result directory for the current EVAL_TAG.

    The default tag keeps the historical untagged layout so previously computed
    math_ac caches still resolve; any other tag gets its own subtree.
    """
    root = Path(BENCHMARK_ROOT)
    if EVAL_TAG != "acc_full":
        root = root / EVAL_TAG
    path = root.joinpath(*parts)
    if NUM_SHARDS > 1:
        # Each shard holds results for a disjoint document subset, so they need
        # separate directories -- otherwise the last shard to finish overwrites
        # the others and the merge silently reads one shard's numbers as the whole.
        path = path / f"shard_{SHARD_INDEX:03d}_of_{NUM_SHARDS:03d}"
    return path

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
    parser.add_argument(
        "--eval-tag",
        default=None,
        help=(
            "Names this evaluation campaign; keys the on-disk result cache and "
            f"tags the W&B run (default: {EVAL_TAG!r}). Use a distinct tag when "
            "running a different task set against checkpoints already evaluated, "
            "otherwise the cached results of the earlier run are returned."
        ),
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help=(
            f"Model context window used for evaluation (default: {MAX_LENGTH}). "
            "Contexts are truncated to max_length - max_gen_toks, so few-shot "
            "prompts silently lose examples when this is set below the model's "
            "trained sequence length."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Generation/scoring batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=(
            f"Write results every N documents instead of only at the end "
            f"(default: {CHUNK_SIZE}; 0 disables). A job killed by the walltime then "
            "leaves usable results for the documents it finished, and a resubmission "
            "skips completed chunks. Combine chunks with merge_shards.py."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Base sampling seed; each chunk is seeded from it, the task and the "
            "chunk's documents. Required when this run's samples will be pooled with "
            "an earlier run's (default: unseeded)."
        ),
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help=(
            "Split a task's documents across this many jobs. Sharding is by "
            "document, so every sample of a document stays in one shard and "
            "pass@k remains well-defined. Combine the shards afterwards with "
            "merge_shards.py."
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Which shard this job computes, in [0, num_shards).",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(_DTYPES),
        default=None,
        help=(
            f"Compute dtype for the model (default: {DTYPE}). bfloat16 matches the "
            "training precision and is 2-3x faster than float32; float32 reproduces "
            "the behaviour of evaluations run before this flag existed."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N instances per task. Use for smoke tests.",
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
        metrics = item.get("metrics", {}) or {}

        score = metrics.get("primary_score")
        if score is not None:
            wandb_metrics[f"eval_full/{task_name}"] = score

        # primary_score is only pass_at_1, so logging it alone would throw away the
        # entire pass@k curve -- the point of the sampled runs. Emit every k, plus
        # majority-vote accuracy on the math tasks. The run's existing
        # define_metric("eval_full/*") glob already binds these to seen_steps_full,
        # so they auto-chart without any extra panel setup.
        for name, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            if name.startswith("pass_at_") or name.startswith("maj_at_"):
                wandb_metrics[f"eval_full/{task_name}/{name}"] = value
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
                "eval_type": EVAL_TAG,
            },
            tags=["downstream_eval", "offline_sync", EVAL_TAG],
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
    result_dir = _result_dir(run_id, f"step_{step}")
    expected_json = result_dir / "all_results.json"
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
                output_dir=str(result_dir),
                max_length=MAX_LENGTH,
                dtype=_DTYPES[DTYPE],
                num_shards=NUM_SHARDS,
                shard_index=SHARD_INDEX,
                chunk_size=CHUNK_SIZE,
                sampling_seed=SAMPLING_SEED,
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
                "eval_type": EVAL_TAG,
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
    result_dir = _result_dir("hf", run_name)
    expected_json = result_dir / "all_results.json"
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
                output_dir=str(result_dir),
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
    if _args.eval_tag is not None:
        EVAL_TAG = _args.eval_tag
    if _args.max_length is not None:
        MAX_LENGTH = _args.max_length
    if _args.batch_size is not None:
        BATCH_SIZE = _args.batch_size
    if _args.limit is not None:
        EVAL_LIMIT = _args.limit
    if _args.dtype is not None:
        DTYPE = _args.dtype
    NUM_SHARDS = _args.num_shards
    SHARD_INDEX = _args.shard_index
    if _args.chunk_size is not None:
        CHUNK_SIZE = _args.chunk_size
    SAMPLING_SEED = _args.seed
    if not (0 <= SHARD_INDEX < NUM_SHARDS):
        sys.exit(f"--shard-index {SHARD_INDEX} outside [0, {NUM_SHARDS})")

    print(f"Eval tag:    {EVAL_TAG}")
    print(f"Tasks:       {TASKS_TO_RUN}")
    print(f"max_length:  {MAX_LENGTH}   batch_size: {BATCH_SIZE}   limit: {EVAL_LIMIT}   dtype: {DTYPE}")
    print(f"shard:       {SHARD_INDEX} of {NUM_SHARDS}   chunk_size: {CHUNK_SIZE}   seed: {SAMPLING_SEED}")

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
