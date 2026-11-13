#!/bin/bash
# LoopMTP rebuttal, task 5 — three alignment-target controls against the main runs.
#
# Submit one k at a time so each gets its own walltime (shorter jobs backfill sooner):
#   sbatch --time=4:00:00 --job-name=t5_3MTP --export=ALL,K=3 --array=0-2 train_mtp_loop_paper_task5.sbatch
#   sbatch --time=5:15:00 --job-name=t5_5MTP --export=ALL,K=5 --array=0-2 train_mtp_loop_paper_task5.sbatch
#   sbatch --time=6:50:00 --job-name=t5_7MTP --export=ALL,K=7 --array=0-2 train_mtp_loop_paper_task5.sbatch
#   sbatch --time=8:30:00 --job-name=t5_9MTP --export=ALL,K=9 --array=0-2 train_mtp_loop_paper_task5.sbatch
# Or use submit_task5.sh, which does exactly that.
#
# Array index -> variant:  0 = hardMTP, 1 = alignNextToken, 2 = alignPermutedHorizon
# Use --array to run a subset, e.g. --array=0 for hardMTP only.
#SBATCH --job-name=task5_rebuttal
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%A_%a.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=30
#SBATCH --partition=boost_usr_prod
#SBATCH --time=8:30:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --array=0-2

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

: "${K:?set K to one of 3, 5, 7, 9 (e.g. --export=ALL,K=9)}"

TASK5_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/rebuttal/task5
VARIANTS=(hardMTP alignNextToken alignPermutedHorizon)
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
export CONFIG_FILE="$TASK5_DIR/${K}MTP_${VARIANT}.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
  echo "ERROR: no such config: $CONFIG_FILE" >&2
  exit 1
fi

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((6000 + SLURM_ARRAY_TASK_ID))

echo "START TIME: $(date)"
begin_time=$(date +%s)

srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
  torchrun \
  --nnodes=$SLURM_JOB_NUM_NODES \
  --nproc_per_node=$DEVICES_PER_NODE \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_id=$SLURM_ARRAY_JOB_ID\_$SLURM_ARRAY_TASK_ID \
  --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
  $(which modalities) run --config_file_path $CONFIG_FILE

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")

echo "Elapsed time: $elapsed_hours hours"
