#!/bin/bash
#SBATCH --job-name=loopbaseline_eval_acc
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --gpus-per-node=2
#SBATCH --nodes=1
#SBATCH --partition=boost_usr_prod
#SBATCH --time=6:59:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --array=0-4

export CXX=g++
export CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50
export UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_RETRY_CNT=10

export DEVICES_PER_NODE=1
export NUM_NODES="$SLURM_JOB_NUM_NODES"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR

source $(conda info --base)/etc/profile.d/conda.sh
source /leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/activate
source ~/export_env_variables.sh

echo "START TIME: $(date)"
begin_time=$(date +%s)

# ---------------------------------------------------------------------------
# CKPT_ARRAY: one entry per array task, "PATH[:LOOPS[:RUN_NAME]]".
# LOOPS and RUN_NAME are inferred from the directory name (out3 -> 3) if
# omitted. Update --array=0-(N-1) above when adding/removing entries.
# ---------------------------------------------------------------------------
CKPT_ROOT=/leonardo_scratch/large/userexternal/bshomali/loopbaseline_checkpoints
CKPT_ARRAY=(
    "${CKPT_ROOT}/out3"
    "${CKPT_ROOT}/out5"
    "${CKPT_ROOT}/out7"
    "${CKPT_ROOT}/out9"
    "${CKPT_ROOT}/out11"
)

CKPT="${CKPT_ARRAY[$SLURM_ARRAY_TASK_ID]}"
echo "Array task ${SLURM_ARRAY_TASK_ID}: evaluating '${CKPT}'"

CUDA_VISIBLE_DEVICES=0,1 python \
    /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_loopbaseline_math_offline.py \
    --ckpt "${CKPT}"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")
echo "Elapsed time: $elapsed_hours hours"
