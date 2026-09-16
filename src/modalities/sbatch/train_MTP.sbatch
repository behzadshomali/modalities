#!/bin/bash
#SBATCH --job-name=loop_266M_9MTP_high_WD
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/scale_1B/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/scale_1B/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=3
#SBATCH --partition=boost_usr_prod
#SBATCH --time=23:59:59
#SBATCH --exclusive
#SBATCH --account=euhpc_e05_119
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0       
#SBATCH --array=0-1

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
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
 
set -x

WORKING_DIR=/leonardo_work/EUHPC_D21_101/bshomali/modalities/
cd $WORKING_DIR


source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/EUHPC_D21_101/bshomali/conda-envs/modaltities  
source ~/export_env_variables.sh


CONFIG_FILES=(
  "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/9MTP_12_WS_woShifted_HiddenStateAligned_wo_MTP_universalGate_woSigmoid_scalerBias_HigherAlign_SUPERHIGH_WD.yaml"
  "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/9MTP_12_WS_woShifted_HiddenStateAligned_wo_MTP_universalGate_woSigmoid_scalerBias_HigherAlign_HIGH_WD.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/9MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/alignment_loss_ablate/9MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/3MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/5MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/7MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/alignment_loss_ablate/3MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/alignment_loss_ablate/5MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
  # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/nemtron_24_effective_layers_proj/various_k/math/partial_MTP/partial_MTP_gating/attention/different_blocksizes/1B_configs/alignment_loss_ablate/7MTP_12_WS_woShifted_HiddenStateAligned_woAlign_universalGate_woSigmoid_scalerBias_HigherAlign.yaml"
)

export CONFIG_FILE=${CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}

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
 