#!/bin/bash
# Submit the task-5 rebuttal runs, one array per k so each gets a walltime that matches its
# measured cost. A tight --time backfills much sooner than a padded one, and `normal` QOS is
# sitting behind thousands of pending jobs, so this is the single biggest lever you have.
#
#   ./submit_task5.sh                 # all 12 runs
#   ./submit_task5.sh 3 9             # only k=3 and k=9
#   VARIANTS=0 ./submit_task5.sh      # only hardMTP, all k
#   VARIANTS=1,2 ./submit_task5.sh 9  # the two alignment variants at k=9
#
# Array index -> variant: 0=hardMTP, 1=alignNextToken, 2=alignPermutedHorizon
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_FILE="$HERE/train_mtp_loop_paper_task5.sbatch"
VARIANTS="${VARIANTS:-0-2}"

# Walltime per k, from the completed 30-node runs of the matching reference configs
# (3MTP 2.97h; 5MTP 3.96h; 7MTP 4.63/5.24/5.27h; 9MTP 5.77/6.36/6.81h) plus ~25-30%
# for slow nodes. All three variants share a walltime: measured on 1 node at K=9,
# alignNextToken and alignPermutedHorizon run at the reference's throughput
# (9.1 and 9.0 vs 9.0 samples/s) and hardMTP is only 3.3% slower (8.7), since the
# extra per-iteration LM-head projection is small next to 12 layers x 9 recurrences.
#
# Trading safety for queue position: 9MTP has finished in 6.81h at worst, so 7:15
# would usually be enough and would schedule sooner — at the risk of losing a run
# to the walltime. 8:30 is the safe choice.
declare -A WALL=( [3]=5:00:00  [5]=7:00:00  [7]=8:00:00  [9]=10:00:00 )

KS=("$@")
if [ ${#KS[@]} -eq 0 ]; then KS=(3 5 7 9); fi

for K in "${KS[@]}"; do
  if [ -z "${WALL[$K]:-}" ]; then echo "unknown k: $K (expected 3, 5, 7 or 9)" >&2; exit 1; fi
  sbatch --time="${WALL[$K]}" --job-name="t5_${K}MTP" \
         --export=ALL,K="$K" --array="$VARIANTS" "$SBATCH_FILE"
done
