#!/bin/bash
# LoopMTP rebuttal, task 9 — LNS-scaling ablation.
#
# The main runs scale the normalized residual branch input by 1/L inside the looped
# MTP block (use_LNS: true + use_loop_lns: true). These runs set use_LNS: false, which
# makes every block's scale factor 1.0 — the plain unscaled residual stream — with
# everything else (data, seed 42, 27,868 steps, LR schedule, optimizer, gating,
# alignment weight, model shape) copied verbatim from the reference config.
#
# Submit one k at a time so each gets its own walltime (shorter jobs backfill sooner):
#   sbatch --time=7:00:00  --job-name=t9_5MTP --export=ALL,K=5 train_mtp_loop_paper_task9.sbatch
#   sbatch --time=10:00:00 --job-name=t9_9MTP --export=ALL,K=9 train_mtp_loop_paper_task9.sbatch
# Or use submit_task9.sh, which does exactly that.
#SBATCH --job-name=task9_rebuttal
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=30
#SBATCH --partition=boost_usr_prod
#SBATCH --time=10:00:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0

# NOTE: --nodes must stay at 30. num_target_tokens (6_848_839_680) is exactly
# 27,868 steps x 2048 x 120 GPUs; any other node count makes tokens-per-step
# non-integral and enforce_tokens_per_step_consistency raises at startup.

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

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR

source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

: "${K:?set K to 5 or 9 (e.g. --export=ALL,K=9)}"

TASK9_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/rebuttal/task9
export CONFIG_FILE="$TASK9_DIR/${K}MTP_noLNS.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
  echo "ERROR: no such config: $CONFIG_FILE" >&2
  exit 1
fi

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((6100 + K))

echo "START TIME: $(date)"
begin_time=$(date +%s)

srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
  torchrun \
  --nnodes=$SLURM_JOB_NUM_NODES \
  --nproc_per_node=$DEVICES_PER_NODE \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
  $(which modalities) run --config_file_path $CONFIG_FILE

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")

echo "Elapsed time: $elapsed_hours hours"
