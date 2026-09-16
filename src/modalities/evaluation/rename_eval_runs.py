"""
Post-sync helper: rename eval runs in EVAL_PROJECT to match the names of the
training runs they evaluated.

Run from any machine with internet access AFTER `wandb sync` has uploaded the
offline eval runs:

    python -m modalities.evaluation.rename_eval_runs

Each eval run carries `config.training_run_id` and `config.training_project`
(written by write_to_wandb_offline.py). This script:

  1. Lists every run in EVAL_PROJECT.
  2. Reads training_run_id / training_project from its config.
  3. Fetches the training run's display name via the W&B API.
  4. Sets the eval run's display name to match (idempotent; skips if already
     correct, skips if the eval run was renamed manually, skips on missing config).

Use --dry-run to preview without writing.
"""

import argparse
import sys

import wandb

ENTITY = "behzadshomali"
EVAL_PROJECT = "loop_MTP_paper_evals"
DEFAULT_TRAINING_PROJECT = "loop_MTP_paper"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="Print planned renames without applying them.")
    p.add_argument("--entity", default=ENTITY)
    p.add_argument("--eval-project", default=EVAL_PROJECT)
    p.add_argument(
        "--only-run-id",
        default=None,
        help="If given, only rename this specific eval-run id (the wandb id of the eval run itself).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    api = wandb.Api()

    eval_path = f"{args.entity}/{args.eval_project}"
    print(f"Scanning eval runs in {eval_path} ...")
    eval_runs = list(api.runs(eval_path))
    print(f"Found {len(eval_runs)} eval run(s).")

    renamed = skipped = errors = 0
    training_name_cache: dict[tuple[str, str], str] = {}

    for eval_run in eval_runs:
        if args.only_run_id and eval_run.id != args.only_run_id:
            continue

        cfg = eval_run.config or {}
        training_run_id = cfg.get("training_run_id")
        training_project = cfg.get("training_project", DEFAULT_TRAINING_PROJECT)

        if not training_run_id:
            print(f"  [skip] {eval_run.id}: no training_run_id in config")
            skipped += 1
            continue

        cache_key = (training_project, training_run_id)
        if cache_key not in training_name_cache:
            try:
                training_run = api.run(f"{args.entity}/{training_project}/{training_run_id}")
                training_name_cache[cache_key] = training_run.name
            except Exception as e:
                print(f"  [error] {eval_run.id}: could not fetch training run {training_run_id}: {e}")
                errors += 1
                continue

        target_name = training_name_cache[cache_key]
        if eval_run.name == target_name:
            print(f"  [ok]   {eval_run.id}: already named '{target_name}'")
            skipped += 1
            continue

        print(f"  [rename] {eval_run.id}: '{eval_run.name}' -> '{target_name}'")
        if not args.dry_run:
            eval_run.name = target_name
            eval_run.update()
        renamed += 1

    print(f"\nDone. renamed={renamed} skipped={skipped} errors={errors}"
          + (" (dry run)" if args.dry_run else ""))
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
