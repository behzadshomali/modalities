#!/bin/bash
# LoopMTP rebuttal, task 7 — FLOPs-matched non-looped baseline (36 blocks, 565M params)
# for the T=3 looped model (12 blocks x 3 recurrences, 260M params).
#
# Submit:
#   sbatch src/modalities/sbatch/train_mtp_loop_paper_task7.sbatch
#
# Override the config if needed:
#   sbatch --export=ALL,CONFIG_NAME=BASELINE_FLOPsMatched_36L_565M.yaml train_mtp_loop_paper_task7.sbatch
#
# NOTE: --nodes must stay at 30. The config's num_target_tokens (6_848_839_680) is exactly
# 27,868 steps x 2048 x 120 GPUs; any other node count makes tokens-per-step non-integral and
# the enforce_tokens_per_step_consistency check raises at startup.
#SBATCH --job-name=task7_flops_matched
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=30
#SBATCH --partition=boost_usr_prod
#SBATCH --time=8:00:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0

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

TASK7_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/rebuttal/task7
CONFIG_NAME="${CONFIG_NAME:-BASELINE_FLOPsMatched_36L_565M.yaml}"
export CONFIG_FILE="$TASK7_DIR/$CONFIG_NAME"

if [ ! -f "$CONFIG_FILE" ]; then
  echo "ERROR: no such config: $CONFIG_FILE" >&2
  exit 1
fi

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6100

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
