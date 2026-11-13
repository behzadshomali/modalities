#!/bin/bash
# Submit the BPB eval (evaluate_bpb.sbatch, last checkpoint only) for finished published-MTP runs.
#
#   src/modalities/sbatch/submit_pubmtp_bpb.sh <queue-run-dir>/<config-name>.log [...]
#
# The checkpoint folder and the offline W&B run id are read from the training log, so the
# "FOLDER:RUN_ID" mapping never has to be typed by hand. A run is skipped unless its log shows
# the final checkpoint (seen_steps == target_steps - 4 or later) was saved.
set -euo pipefail
WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities
LOG_DIR=/leonardo_scratch/large/userexternal/bshomali/pubmtp/logs/bpb
mkdir -p "$LOG_DIR"

for LOG in "$@"; do
  NAME=$(basename "$LOG" .log)
  CKPT=$(grep -oE "'checkpoint_folder_path': '[^']+'" "$LOG" | tail -1 | cut -d"'" -f4 || true)
  RUN_ID=$(grep -oE "offline-run-[0-9_]+-[a-z0-9]+" "$LOG" | head -1 | sed 's/.*-//' || true)
  if [ -z "$CKPT" ] || [ -z "$RUN_ID" ]; then
    echo "skip $NAME: no checkpoint or W&B id in log"; continue
  fi
  SEEN=$(sed -E 's/.*seen_steps_([0-9]+).*/\1/' <<<"$CKPT")
  TARGET=$(sed -E 's/.*target_steps_([0-9]+).*/\1/' <<<"$CKPT")
  if [ $((SEEN + 8)) -lt "$TARGET" ]; then
    echo "skip $NAME: last checkpoint is step $SEEN of $TARGET"; continue
  fi
  FOLDER=$(basename "$(dirname "$CKPT")")
  JOB=$(sbatch --parsable --array=0-0 --job-name="bpb_${NAME}" \
    --output="$LOG_DIR/%x-%A.out" --error="$LOG_DIR/%x-%A.err" \
    --export=ALL,MAPPING_OVERRIDE="${FOLDER}:${RUN_ID}" \
    "$WORKING_DIR/src/modalities/sbatch/evaluate_bpb.sbatch")
  echo "$NAME ${FOLDER}:${RUN_ID} -> job $JOB"
  echo "$(date +%F_%T) $NAME ${FOLDER}:${RUN_ID} job=$JOB" >> "$LOG_DIR/submitted.txt"
done
