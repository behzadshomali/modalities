#!/bin/bash
#SBATCH --job-name=pubmtp_warm
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/pubmtp/logs/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/pubmtp/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --gpus-per-node=4
#SBATCH --nodes=64
#SBATCH --partition=boost_usr_prod
#SBATCH --time=12:00:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
# Resume ONE published-MTP queue run from its last checkpoint (the queue runner cannot resume).
#
#   sbatch --export=ALL,WARM_CONFIG=<stage_s/warmstart/X.yaml>,EXPERIMENT_ID=<eid>,WANDB_RUN_ID=<8-char id> \
#          src/modalities/sbatch/warmstart_pubmtp_single.sbatch
#
# - EXPERIMENT_ID is the original run's experiment folder, so new checkpoints and
#   last_checkpoint_info.json stay in the same place.
# - WANDB_RUN_ID is the original offline run id: the BPB mapping (submit_pubmtp_bpb.sh reads it from
#   the log) stays the same. Sync the two offline dirs in timestamp order.
# - The training log goes to pubmtp/runs/<jobid>/<config-name>.log, the queue-runner layout, so
#   claude_eval_watcher/submit_queue_bpb.sbatch with TRAIN_JOB=<jobid> submits BPB afterwards.
# - Same pre-timeout checkpoint + progress-guarded crash requeue as train_mtp_loop_paper_large_scale.sbatch.
: "${WARM_CONFIG:?set WARM_CONFIG}" "${EXPERIMENT_ID:?set EXPERIMENT_ID}" "${WANDB_RUN_ID:?set WANDB_RUN_ID}"

export CXX=g++ CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50 UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0 NCCL_IB_RETRY_CNT=10
export DEVICES_PER_NODE=4 OMP_NUM_THREADS=8
export WANDB_RESUME=allow

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities
cd $WORKING_DIR
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

NAME=$(basename "$WARM_CONFIG" .yaml)
RUNDIR=/leonardo_scratch/large/userexternal/bshomali/pubmtp/runs/$SLURM_JOB_ID
mkdir -p "$RUNDIR"
LOG="$RUNDIR/$NAME.log"
EXPERIMENT_DIR="$CHECKPOINT_SAVING_PATH/$EXPERIMENT_ID"
LAST_CHECKPOINT_INFO="$EXPERIMENT_DIR/last_checkpoint_info.json"
[ -f "$LAST_CHECKPOINT_INFO" ] || { echo "ERROR: $LAST_CHECKPOINT_INFO missing"; exit 1; }
echo "Resuming $NAME ($EXPERIMENT_ID, W&B $WANDB_RUN_ID) from $(cat "$LAST_CHECKPOINT_INFO") (restart #${SLURM_RESTART_COUNT:-0})"

export MODALITIES_CHECKPOINT_NOW_FILE="$EXPERIMENT_DIR/.checkpoint_now"
rm -f "$MODALITIES_CHECKPOINT_NOW_FILE"

on_pre_timeout() {
  if ! kill -0 "$SRUN_PID" 2>/dev/null; then
    echo "[requeue] SIGUSR1 at $(date), but training already exited. Not requeueing."; return
  fi
  echo "[requeue] SIGUSR1 at $(date) -- requesting an out-of-schedule checkpoint."
  touch "$MODALITIES_CHECKPOINT_NOW_FILE"
  for _ in $(seq 1 108); do [ -f "$MODALITIES_CHECKPOINT_NOW_FILE" ] || break; sleep 5; done
  if [ -f "$MODALITIES_CHECKPOINT_NOW_FILE" ]; then
    echo "[requeue] WARNING: no checkpoint confirmation within ~9 min; requeueing anyway."
    rm -f "$MODALITIES_CHECKPOINT_NOW_FILE"
  fi
  echo "[requeue] $(cat "$LAST_CHECKPOINT_INFO")"
  REQUEUED_BY_TRAP=1
  scontrol requeue "$SLURM_JOB_ID"
}
REQUEUED_BY_TRAP=0
trap on_pre_timeout USR1

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((7000 + RANDOM % 1000))
echo "START TIME: $(date)  log: $LOG"
begin_time=$(date +%s)

# Background srun so the USR1 trap can fire while training runs.
srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
  torchrun \
  --nnodes=$SLURM_JOB_NUM_NODES --nproc_per_node=$DEVICES_PER_NODE \
  --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_id=${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0} \
  --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
  $(which modalities) warmstart \
    --config_file_path "$WARM_CONFIG" \
    --last_checkpoint_info_file_path "$LAST_CHECKPOINT_INFO" \
    --experiment_id "$EXPERIMENT_ID" \
  >> "$LOG" 2>&1 &
SRUN_PID=$!
wait "$SRUN_PID"; EXIT_CODE=$?
while [ "$EXIT_CODE" -gt 128 ] && kill -0 "$SRUN_PID" 2>/dev/null; do wait "$SRUN_PID"; EXIT_CODE=$?; done
end_time=$(date +%s)
echo "END TIME: $(date)  === FINISHED (exit code $EXIT_CODE) ==="
echo "RESULT $NAME exit=$EXIT_CODE hours=$(awk "BEGIN{printf \"%.2f\", ($end_time-$begin_time)/3600}") restart=${SLURM_RESTART_COUNT:-0}" >> "$RUNDIR/RESULTS.txt"

# Crash requeue only if the checkpoint advanced past the one the last crash-requeue resumed from.
PROGRESS_GUARD_FILE="$EXPERIMENT_DIR/.last_crash_requeue_step"
if [ "$EXIT_CODE" -ne 0 ] && [ "$REQUEUED_BY_TRAP" -eq 0 ]; then
  CKPT_STEP=$(sed -n 's/.*seen_steps_\([0-9]*\).*/\1/p' "$LAST_CHECKPOINT_INFO")
  LAST_RETRY_STEP=$(cat "$PROGRESS_GUARD_FILE" 2>/dev/null || echo -1)
  if [ -n "$CKPT_STEP" ] && [ "$CKPT_STEP" -gt "$LAST_RETRY_STEP" ]; then
    echo "[crash-requeue] exit $EXIT_CODE, checkpoint at step $CKPT_STEP (> $LAST_RETRY_STEP). Requeueing."
    echo "$CKPT_STEP" > "$PROGRESS_GUARD_FILE"
    scontrol requeue "$SLURM_JOB_ID"
  else
    echo "[crash-requeue] exit $EXIT_CODE, no progress past step $LAST_RETRY_STEP. Needs a human."
  fi
fi
exit $EXIT_CODE
