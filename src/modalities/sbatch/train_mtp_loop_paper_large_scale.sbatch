#!/bin/bash
#SBATCH --job-name=loopmtp_large
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/logs/loop_MTP_paper_large_scale/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/logs/loop_MTP_paper_large_scale/%x-%A_%a.err
#SBATCH --open-mode=append
#SBATCH --gpus-per-node=4
#SBATCH --nodes=32  # dp_degree 128; StepLaw batch needs 128*mbs*gas = 256 samples/step
#SBATCH --partition=boost_usr_prod
#SBATCH --time=6:59:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --array=0-4
# --- requeue support -------------------------------------------------------
# The 55.27B-token runs need far more than the 24h a 30-node job can request
# (boost_qos_lprod's 4 days caps out at 8 nodes), so every job segment ends by
# requeueing itself and the next segment warmstarts from the last checkpoint.
#   --requeue         : allow this job to go back into the queue instead of dying
#   --signal=B:USR1@600: send SIGUSR1 to *this batch shell* 10 min before the
#                       walltime, so we can force an out-of-schedule checkpoint
#   --open-mode=append: keep the logs of all segments in one file
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

export CXX=g++
export CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50
export UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_RETRY_CNT=10

export DEVICES_PER_NODE=4
export NUM_NODES="$SLURM_JOB_NUM_NODES"
export OMP_NUM_THREADS="8"

set -x

WORKING_DIR=/leonardo_work/EUHPC_D21_101/bshomali/modalities/
cd $WORKING_DIR

source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/EUHPC_D21_101/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

CONFIG_ROOT=/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale

# Cold-start configs and their warmstart counterparts, index-aligned with SLURM_ARRAY_TASK_ID.
CONFIG_FILES=(
  "$CONFIG_ROOT/5MTP.yaml"
  "$CONFIG_ROOT/5MTP_wohidden.yaml"
  "$CONFIG_ROOT/7MTP.yaml"
  "$CONFIG_ROOT/7MTP_wohidden.yaml"
  "$CONFIG_ROOT/BASELINE_952M.yaml"
)
WARMSTART_CONFIG_FILES=(
  "$CONFIG_ROOT/warmstart/5MTP.yaml"
  "$CONFIG_ROOT/warmstart/5MTP_wohidden.yaml"
  "$CONFIG_ROOT/warmstart/7MTP.yaml"
  "$CONFIG_ROOT/warmstart/7MTP_wohidden.yaml"
  "$CONFIG_ROOT/warmstart/BASELINE_952M.yaml"
)

CONFIG_FILE=${CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}
WARMSTART_CONFIG_FILE=${WARMSTART_CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}

# A *stable* experiment id is what makes requeueing work: every segment of this run writes
# into the same experiment folder, so `last_checkpoint_info.json` always sits at a path we
# can predict, and the W&B run keeps one name. Changing it starts a brand new run.
EXPERIMENT_ID="large_$(basename "$CONFIG_FILE" .yaml)_27B"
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
# A 30-node / multi-day run reliably eats the occasional NCCL collective timeout or node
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
