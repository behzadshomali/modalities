#!/bin/bash
#SBATCH --job-name=all16
#SBATCH --output=logs/all16/%x-%A_%a.out
#SBATCH --error=logs/all16/%x-%A_%a.err
#SBATCH --open-mode=append
#SBATCH --gpus-per-node=4
#SBATCH --nodes=32  # 1B: 32 nodes; 600M: submit with --nodes=16
#SBATCH --time=72:00:00
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0
# Portable copy of train_mtp_loop_paper_scaling.sbatch for the all-16-layer reruns
# (config_files/training/loop_MTP_paper/scaling_all16/). Nothing cluster-specific is hard-coded:
#   - account / partition / qos: pass on the sbatch command line (-A, -p, -q)
#   - paths, Python env, NCCL network settings: in the file named by ALL16_SITE_ENV
#     (template: config_files/training/loop_MTP_paper/scaling_all16/site_env.template.sh)
#   - submit from the repository root, after `mkdir -p logs/all16` (the log paths above are relative)
# Example:
#   sbatch -A <acct> -p <partition> --nodes=32 --array=0-5 \
#     --export=ALL,ALL16_SITE_ENV=<abs path>/site_env.sh,SCALING_MANIFEST=config_files/training/loop_MTP_paper/scaling_all16/manifest_1B.txt \
#     src/modalities/sbatch/train_all16_scaling_portable.sbatch
#
# One array task per line of a manifest written by scaling_all16/gen_all16_configs.py.
#
# --- requeue support -------------------------------------------------------
# The runs need far more than one walltime segment, so every job segment ends by
# requeueing itself and the next segment warmstarts from the last checkpoint.
#   --requeue         : allow this job to go back into the queue instead of dying
#   --signal=B:USR1@600: send SIGUSR1 to *this batch shell* 10 min before the
#                       walltime, so we can force an out-of-schedule checkpoint
#   --open-mode=append: keep the logs of all segments in one file
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

if [ -z "$ALL16_SITE_ENV" ] || [ ! -f "$ALL16_SITE_ENV" ]; then
  echo "ERROR: ALL16_SITE_ENV='$ALL16_SITE_ENV' is not a file."
  exit 1
fi
# Must set WORKING_DIR, activate the Python env and export DATA_DIR_CC, DATA_DIR_MATH,
# CHECKPOINT_SAVING_PATH, WANDB_MODE_M, WANDB_PATH_M (+ any NCCL settings the cluster needs).
source "$ALL16_SITE_ENV"
for v in WORKING_DIR DATA_DIR_CC DATA_DIR_MATH CHECKPOINT_SAVING_PATH WANDB_MODE_M WANDB_PATH_M; do
  if [ -z "${!v}" ]; then echo "ERROR: $v is not set by $ALL16_SITE_ENV."; exit 1; fi
done

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1
export DEVICES_PER_NODE=4
export NUM_NODES="$SLURM_JOB_NUM_NODES"
export OMP_NUM_THREADS="8"

set -x
cd "$WORKING_DIR"

# Each manifest line: <cold-start config> <warmstart config> <experiment id>
if [ -z "$SCALING_MANIFEST" ] || [ ! -f "$SCALING_MANIFEST" ]; then
  echo "ERROR: SCALING_MANIFEST='$SCALING_MANIFEST' is not a file."
  exit 1
fi
read -r CONFIG_FILE WARMSTART_CONFIG_FILE EXPERIMENT_ID < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SCALING_MANIFEST")
if [ -z "$EXPERIMENT_ID" ]; then
  echo "ERROR: no line $((SLURM_ARRAY_TASK_ID + 1)) in $SCALING_MANIFEST."
  exit 1
fi

# A *stable* experiment id is what makes requeueing work: every segment of this run writes
# into the same experiment folder, so `last_checkpoint_info.json` always sits at a path we
# can predict, and the W&B run keeps one name. Changing it starts a brand new run.
EXPERIMENT_DIR="$CHECKPOINT_SAVING_PATH/$EXPERIMENT_ID"
LAST_CHECKPOINT_INFO="$EXPERIMENT_DIR/last_checkpoint_info.json"
mkdir -p "$EXPERIMENT_DIR"

# Keep all segments in a single W&B run. wandb.init() does not pass id/resume explicitly,
# so these env vars take effect without touching the code.
# NOTE: WANDB_MODE_M is OFFLINE here -- `wandb sync` the segment directories in chronological
# order, otherwise the resumed history lands out of order.
export WANDB_RUN_ID=$(printf '%s' "$EXPERIMENT_ID" | md5sum | cut -c1-16)
export WANDB_RESUME=allow

# Consumed by modalities.gym: presence of this file forces a checkpoint at the next step
# boundary, after which the trainer deletes it again.
export MODALITIES_CHECKPOINT_NOW_FILE="$EXPERIMENT_DIR/.checkpoint_now"
rm -f "$MODALITIES_CHECKPOINT_NOW_FILE"

# --- pre-timeout handler ---------------------------------------------------
# Ask the trainer for a checkpoint, wait for it to land, then requeue. Without this we would
# fall back to the last checkpoint on the regular interval grid and throw away up to
# `checkpointing_interval_in_steps` steps of compute on every segment boundary.
on_pre_timeout() {
  # If training already returned, the run hit its token target (or died) -- never requeue then,
  # or we would keep resubmitting a finished run forever.
  if ! kill -0 "$SRUN_PID" 2>/dev/null; then
    echo "[requeue] SIGUSR1 at $(date), but training already exited. Not requeueing."
    return
  fi

  echo "[requeue] SIGUSR1 at $(date) -- requesting an out-of-schedule checkpoint."
  touch "$MODALITIES_CHECKPOINT_NOW_FILE"

  # The trainer removes the sentinel once the checkpoint has been written. Give it ~9 min,
  # leaving ~1 min of slack before SLURM's hard kill.
  for _ in $(seq 1 108); do
    [ -f "$MODALITIES_CHECKPOINT_NOW_FILE" ] || break
    sleep 5
  done

  if [ -f "$MODALITIES_CHECKPOINT_NOW_FILE" ]; then
    echo "[requeue] WARNING: no checkpoint confirmation within ~9 min."
    echo "[requeue] Requeueing anyway -- the next segment resumes from the last completed checkpoint."
    rm -f "$MODALITIES_CHECKPOINT_NOW_FILE"
  else
    echo "[requeue] Checkpoint written at $(date). Requeueing."
  fi

  # The trainer only removes the sentinel after dcp.save() returned and rank 0 wrote the info
  # file, so this must exist now. If it does not, the next segment would silently cold-start
  # from step 0 -- say so loudly rather than burning another walltime segment on a repeat run.
  if [ -f "$LAST_CHECKPOINT_INFO" ]; then
    echo "[requeue] $LAST_CHECKPOINT_INFO -> $(cat "$LAST_CHECKPOINT_INFO")"
  else
    echo "[requeue] ERROR: $LAST_CHECKPOINT_INFO is missing -- the next segment WILL cold-start."
  fi

  REQUEUED_BY_TRAP=1
  scontrol requeue "$SLURM_JOB_ID"
}
REQUEUED_BY_TRAP=0
trap on_pre_timeout USR1

# --- pick cold start vs warmstart -----------------------------------------
if [ -f "$LAST_CHECKPOINT_INFO" ]; then
  echo "Resuming '$EXPERIMENT_ID' from $LAST_CHECKPOINT_INFO (restart #${SLURM_RESTART_COUNT:-0})"
  MODALITIES_ARGS=(
    warmstart
    --config_file_path "$WARMSTART_CONFIG_FILE"
    --last_checkpoint_info_file_path "$LAST_CHECKPOINT_INFO"
    --experiment_id "$EXPERIMENT_ID"
  )
else
  echo "Cold-starting '$EXPERIMENT_ID' from $CONFIG_FILE"
  MODALITIES_ARGS=(
    run
    --config_file_path "$CONFIG_FILE"
    --experiment_id "$EXPERIMENT_ID"
  )
fi

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((6000 + SLURM_ARRAY_TASK_ID))

echo "START TIME: $(date)"
begin_time=$(date +%s)

# srun must run in the background: bash defers trap handlers until the current foreground
# command returns, which would mean the USR1 trap only fires after the job is already dead.
srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
  torchrun \
  --nnodes=$SLURM_JOB_NUM_NODES \
  --nproc_per_node=$DEVICES_PER_NODE \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_id=$SLURM_ARRAY_JOB_ID\_$SLURM_ARRAY_TASK_ID \
  --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
  $(which modalities) "${MODALITIES_ARGS[@]}" &

SRUN_PID=$!
wait "$SRUN_PID"
EXIT_CODE=$?
# `wait` returns >128 when it was interrupted by our USR1 trap rather than by srun exiting.
while [ "$EXIT_CODE" -gt 128 ] && kill -0 "$SRUN_PID" 2>/dev/null; do
  wait "$SRUN_PID"
  EXIT_CODE=$?
done

echo "END TIME: $(date)"
echo "=== FINISHED (exit code $EXIT_CODE) ==="
end_time=$(date +%s)

# --- crash recovery --------------------------------------------------------
# A multi-node / multi-day run reliably eats the occasional NCCL collective timeout or node
# failure. Without this the array task just dies and the run is over, so we requeue on a
# non-zero exit too -- but only when the crash cost us nothing we cannot redo, i.e. only when
# the last checkpoint is *newer* than the one the previous crash-requeue already resumed from.
# That makes every automatic restart provably forward-progressing and turns a crash loop that
# cannot get past a given checkpoint (bad config, poisoned batch, ...) into a single retry.
PROGRESS_GUARD_FILE="$EXPERIMENT_DIR/.last_crash_requeue_step"
if [ "$EXIT_CODE" -ne 0 ] && [ "$REQUEUED_BY_TRAP" -eq 0 ]; then
  if [ -f "$LAST_CHECKPOINT_INFO" ]; then
    CKPT_STEP=$(sed -n 's/.*seen_steps_\([0-9]*\).*/\1/p' "$LAST_CHECKPOINT_INFO")
    LAST_RETRY_STEP=$(cat "$PROGRESS_GUARD_FILE" 2>/dev/null || echo -1)
    if [ -n "$CKPT_STEP" ] && [ "$CKPT_STEP" -gt "$LAST_RETRY_STEP" ]; then
      echo "[crash-requeue] Exit $EXIT_CODE, but checkpoint advanced to step $CKPT_STEP" \
           "(previous crash-requeue was at step $LAST_RETRY_STEP). Requeueing."
      echo "$CKPT_STEP" > "$PROGRESS_GUARD_FILE"
      scontrol requeue "$SLURM_JOB_ID"
    else
      echo "[crash-requeue] Exit $EXIT_CODE and no progress past step $LAST_RETRY_STEP." \
           "Refusing to requeue -- this needs a human."
    fi
  else
    echo "[crash-requeue] Exit $EXIT_CODE with no checkpoint to resume from." \
         "Refusing to requeue -- this needs a human."
  fi
fi

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")
echo "Elapsed time: $elapsed_hours hours"

exit $EXIT_CODE
