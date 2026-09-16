#!/bin/bash
#SBATCH --job-name=warmstart_largescale
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%A_%a.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=30
#SBATCH --partition=boost_usr_prod
#SBATCH --time=23:59:00
#SBATCH --exclusive
#SBATCH --account=euhpc_e05_119
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0       
#SBATCH --array=0-3

export CXX=g++
export CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50
export UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_RETRY_CNT=10
export PYTHONPYCACHEPREFIX=/leonardo_scratch/large/userexternal/bshomali/torch_cache/pycache_${SLURM_JOB_ID}

export DEVICES_PER_NODE=4
export NUM_NODES="$SLURM_JOB_NUM_NODES"
# export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="8"
 
set -x

WORKING_DIR=/leonardo_work/EUHPC_D21_101/bshomali/modalities/
cd $WORKING_DIR


source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/EUHPC_D21_101/bshomali/conda-envs/modaltities  
source ~/export_env_variables.sh

# torch.compile (used by the Muon optimizer) writes inductor/triton caches under
# $TMPDIR, which defaults to /tmp on the compute nodes and is not writable there
# (FileNotFoundError on os.makedirs). Point the caches at the shared scratch FS
# and create them up front so all ranks/nodes can use them.
export TORCHINDUCTOR_CACHE_DIR="/leonardo_scratch/large/userexternal/bshomali/torch_cache/inductor_${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/leonardo_scratch/large/userexternal/bshomali/torch_cache/triton_${SLURM_JOB_ID}"
export TMPDIR="/leonardo_scratch/large/userexternal/bshomali/torch_cache/tmp_${SLURM_JOB_ID}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"


CONFIG_FILES=(
    "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/3MTP.yaml"
    "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/5MTP.yaml"
    "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/7MTP.yaml"
    # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/9MTP.yaml"
    # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/11MTP.yaml"
    # "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/BASELINE_952M.yaml"
)

LAST_CHECKPOINT_INFO_FILE_PATHS=(
  "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-06-17__07-55-56_e4adb3bcfa6bdcf3/last_checkpoint_info.json"
  "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-06-17__08-52-02_3c21017529ba5582/last_checkpoint_info.json"
  "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-06-17__08-53-32_074c8c86c1bab74f/last_checkpoint_info.json"
  # "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-19__13-28-02_8a0ff600ace5048b/last_checkpoint_info.json"
  # "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-06-13__19-29-25_8a0ff600ace5048b/last_checkpoint_info.json"
)

export CONFIG_FILE=${CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}
export LAST_CHECKPOINT_INFO_FILE_PATH=${LAST_CHECKPOINT_INFO_FILE_PATHS[$SLURM_ARRAY_TASK_ID]}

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
  $(which modalities) warmstart --last_checkpoint_info_file_path $LAST_CHECKPOINT_INFO_FILE_PATH \
  --config_file_path $CONFIG_FILE

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")

echo "Elapsed time: $elapsed_hours hours"
 

# torchrun --rdzv-endpoint localhost:29520 --nnodes 1 --nproc_per_node 1 $(which modalities) warmstart --last_checkpoint_info_file_path "/leonardo_scratch/large/userexternal/bshomali/checkpoints/2026-05-19__13-28-32_bba654d8d6f92ed7/last_checkpoint_info.json" --config_file_path "/leonardo_work/EUHPC_D21_101/bshomali/modalities/config_files/training/loop_MTP_paper/large_scale/warmstart/3MTP.yaml"