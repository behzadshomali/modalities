#!/bin/bash
# Warmstart for rebuttal task10 9MTP_sharedLoopNorm.
#
# The cold run (job 58000976, lane 2) died at step 19,050 on 2026-09-18 02:17 to a NCCL
# ALLTOALL_BASE watchdog timeout -- an infrastructure stall, not a config fault; its k=3/5/7
# siblings all completed. It left a verified DCP checkpoint at step 18,576.
#
# NODE COUNT MUST STAY AT 30. enforce_tokens_per_step_consistency compares
# (target_tokens - seen_tokens) / (target_steps - seen_steps) against mbs*seq_len*gas*dp;
# seen_* come from the old segment's dp, so a different node count raises at startup.
#
# --experiment_id reuses the original experiment folder, so checkpoints and
# last_checkpoint_info.json continue in place and the eval mapping folder is unchanged.
# WANDB_RUN_ID/WANDB_RESUME make this segment append to the original W&B run rather than
# opening a second run with the same display name (wandb.init passes name= but not id=).
#SBATCH --job-name=warmstart_9MTP_sharedLoopNorm
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=65
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0

export CXX=g++ CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50 UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0 NCCL_IB_RETRY_CNT=10
export DEVICES_PER_NODE=4 OMP_NUM_THREADS=8

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

EXPERIMENT_ID=2026-09-17__21-44-34_7efe337efb45b1b8
CKPT_DIR=/leonardo_scratch/large/userexternal/bshomali/checkpoints/$EXPERIMENT_ID
CONFIG=$WORKING_DIR/config_files/training/loop_MTP_paper/rebuttal/task10/warmstart/9MTP_sharedLoopNorm.yaml
LAST_INFO=$CKPT_DIR/last_checkpoint_info.json

# Append to the original W&B run (offline id jyfp2v23) instead of starting a second one.
export WANDB_RUN_ID=jyfp2v23
export WANDB_RESUME=allow

for f in "$CONFIG" "$LAST_INFO"; do
  [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }
done
echo "resuming from: $(python3 -c "import json;print(json.load(open('$LAST_INFO'))['checkpoint_folder_path'])")"

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6100

echo "START TIME: $(date)"
begin_time=$(date +%s)

# bprod will not accept a job below 65 nodes (MinTRES node=65), but the tokens-per-step
# consistency check pins the RUN to the original 30. Use the first 30 of the allocation.
RUN_NODES=30
NODELIST=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n $RUN_NODES | paste -sd,)
echo "allocation: $SLURM_JOB_NUM_NODES nodes; warmstart uses $RUN_NODES"

srun --nodes=$RUN_NODES --nodelist="$NODELIST" \
  --ntasks=$RUN_NODES --ntasks-per-node=1 \
  --gpus-per-node=4 --cpus-per-task=32 --exact \
  torchrun \
  --nnodes=$RUN_NODES \
  --nproc_per_node=$DEVICES_PER_NODE \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
  $(which modalities) warmstart \
    --config_file_path "$CONFIG" \
    --last_checkpoint_info_file_path "$LAST_INFO" \
    --experiment_id "$EXPERIMENT_ID"
RC=$?

echo "END TIME: $(date)"
echo "=== FINISHED rc=$RC ==="
elapsed=$(( $(date +%s) - begin_time ))
awk "BEGIN {printf \"Elapsed time: %.2f hours\n\", $elapsed/3600}"
exit $RC
