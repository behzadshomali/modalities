#!/bin/bash
# Submit the task-10 rebuttal runs (loop-specific normalization ablation), one job per k
# so each gets a walltime that matches its measured cost. A tight --time backfills much
# sooner than a padded one, and `normal` QOS sits behind thousands of pending jobs, so
# this is the single biggest lever on time-to-result.
#
#   ./submit_task10.sh            # both runs (k=5 and k=9)
#   ./submit_task10.sh 9          # only k=9
#   DRY_RUN=1 ./submit_task10.sh  # print the sbatch commands without submitting
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_FILE="$HERE/train_mtp_loop_paper_task10.sbatch"
CONFIG_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/rebuttal/task10

# Same walltimes as the task-9 runs at the same k. Sharing one LayerNorm across
# iterations instead of indexing an nn.ModuleList changes no FLOPs and removes only
# ~8k parameters, so throughput matches the reference runs (5MTP measured 3.96h,
# 9MTP 5.77-6.81h on 30 nodes) plus the usual ~25-30% slow-node margin.
declare -A WALL=( [5]=7:00:00  [9]=10:00:00 )

KS=("$@")
if [ ${#KS[@]} -eq 0 ]; then KS=(5 9); fi

for K in "${KS[@]}"; do
  if [ -z "${WALL[$K]:-}" ]; then echo "unknown k: $K (expected 5 or 9)" >&2; exit 1; fi
  CFG="$CONFIG_DIR/${K}MTP_sharedLoopNorm.yaml"
  if [ ! -f "$CFG" ]; then echo "missing config: $CFG" >&2; exit 1; fi
  CMD=(sbatch --time="${WALL[$K]}" --job-name="t10_${K}MTP" --export=ALL,K="$K" "$SBATCH_FILE")
  if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; else "${CMD[@]}"; fi
done
