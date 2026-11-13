#!/usr/bin/env python3
"""Copy YAML config files from scratch checkpoints to work checkpoints.

For every experiment directory under WORK_ROOT, if no *.yaml file exists there
but a matching directory under SCRATCH_ROOT contains YAML(s), copy them over
(preserving timestamps). Idempotent: re-running is a no-op once YAMLs are in
place.

Usage:
    python fix_missing_yaml_files.py            # actually copy
    python fix_missing_yaml_files.py --dry-run  # preview only
"""
import argparse
import shutil
from pathlib import Path

SCRATCH_ROOT = Path("/leonardo_scratch/large/userexternal/bshomali/checkpoints")
WORK_ROOT = Path("/leonardo_work/AIFAC_S07_154/bshomali/checkpoints")


def main(dry_run: bool) -> None:
    copied = 0
    skipped_have = 0
    skipped_no_scratch = 0
    skipped_no_yaml = 0

    for work_dir in sorted(p for p in WORK_ROOT.iterdir() if p.is_dir()):
        eid = work_dir.name
        scratch_dir = SCRATCH_ROOT / eid
        print(f"Processing {scratch_dir} ...")

        if not scratch_dir.is_dir():
            print(f"  [skip] no scratch dir for {eid}")
            skipped_no_scratch += 1
            continue

        if any(work_dir.glob("*.yaml")):
            skipped_have += 1
            continue

        yamls = list(scratch_dir.glob("*.yaml")) + list(scratch_dir.glob("*.yaml.resolved"))
        if not yamls:
            print(f"  [skip] no YAML in scratch for {eid}")
            skipped_no_yaml += 1
            continue

        print(f"  [copy] {eid}  <-  {len(yamls)} file(s)")
        for f in yamls:
            print(f"          {f.name}")
            if not dry_run:
                shutil.copy2(f, work_dir / f.name)
        copied += 1

    print()
    print("Summary:")
    print(f"  copied YAMLs into:        {copied} dirs")
    print(f"  already had a YAML:       {skipped_have}")
    print(f"  no matching scratch dir:  {skipped_no_scratch}")
    print(f"  scratch had no YAML:      {skipped_no_yaml}")
    if dry_run:
        print("  (DRY RUN — nothing was written)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview without copying.")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
