#!/bin/bash
#SBATCH --job-name=loopformer_eval_acc_missing
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --gpus-per-node=3
#SBATCH --nodes=1
#SBATCH --partition=boost_usr_prod
#SBATCH --time=23:59:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --array=0-0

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
# out9 / out11 are still training (no ckpt.pt yet) -> add them once ready.
# ---------------------------------------------------------------------------
CKPT_ROOT=/leonardo_scratch/large/userexternal/bshomali/basebaseline_checkpoints
CKPT_ARRAY=(
    "${CKPT_ROOT}/out_L7_LR0.0038_WD0.1_LRPCTSTART0.001_seed540"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.1_LRPCTSTART0.001_seed3812"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.1_LRPCTSTART0.001_seed540"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.2_LRPCTSTART0.001_seed3812"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.2_LRPCTSTART0.001_seed540"
    # "${CKPT_ROOT}/out_L7_LR0.0038_WD0.1_LRPCTSTART0.001_seed3812"
    # "${CKPT_ROOT}/out_L9_LR0.0019_WD0.1_LRPCTSTART0.08_seed3812"
    # "${CKPT_ROOT}/out_L9_LR0.0019_WD0.1_LRPCTSTART0.08_seed540"

    # "${CKPT_ROOT}/out_L3_LR0.00195_WD0.15_LRPCTSTART0.0015"
    # "${CKPT_ROOT}/out_L3_LR0.0006_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0006_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0019_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0019_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0006_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0006_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0019_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0019_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0038_WD0.2_LRPCTSTART0.001"

    # "${CKPT_ROOT}/out_L5_LR0.0038_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0038_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0038_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0006_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0006_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0006_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0006_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0006_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0006_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0006_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0006_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0006_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0019_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0019_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0006_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0006_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0006_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0019_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0019_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0019_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0019_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0038_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0019_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0019_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0038_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0038_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0038_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0038_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0038_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0038_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0038_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0004_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0004_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0004_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0004_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0004_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0004_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0004_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0004_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0004_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0004_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L7_LR0.0004_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L9_LR0.0004_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L3_LR0.0004_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L5_LR0.0004_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L7_LR0.0004_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L9_LR0.0004_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L3_LR0.0013_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L5_LR0.0013_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0006_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0006_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0019_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0006_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0006_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0038_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0019_WD0.2_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0019_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0019_WD0.1_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0038_WD0.1_LRPCTSTART0.001"
    # "${CKPT_ROOT}/out_L11_LR0.0038_WD0.2_LRPCTSTART0.08"
    # "${CKPT_ROOT}/out_L11_LR0.0038_WD0.2_LRPCTSTART0.001"
)

CKPT="${CKPT_ARRAY[$SLURM_ARRAY_TASK_ID]}"
echo "Array task ${SLURM_ARRAY_TASK_ID}: evaluating '${CKPT}'"

CUDA_VISIBLE_DEVICES=0,1 python \
    /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_loopformer_math_offline.py \
    --ckpt "${CKPT}"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")
echo "Elapsed time: $elapsed_hours hours"
