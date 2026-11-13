#!/bin/bash
#SBATCH --job-name=multiple_seeds
#SBATCH --output= %x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%A_%a.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=30
#SBATCH --partition=boost_usr_prod
#SBATCH --time=6:59:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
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

export DEVICES_PER_NODE=4
export NUM_NODES="$SLURM_JOB_NUM_NODES"
# export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="8"
 
set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR


source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities  
source ~/export_env_variables.sh


CONFIG_FILES=(
  "/leonardo_work/AIFAC_S07_154/bshomali/modalities/5MTP_align0.01_seed3812.yaml"
  "/leonardo_work/AIFAC_S07_154/bshomali/modalities/5MTP_align0.01_seed540.yaml"
  "/leonardo_work/AIFAC_S07_154/bshomali/modalities/3MTP_align0.01_seed3812.yaml"
  "/leonardo_work/AIFAC_S07_154/bshomali/modalities/3MTP_align0.01_seed540.yaml"

  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/alignment_sweep/9MTP_align0.15.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/alignment_sweep/9MTP_align0.yaml"

  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/3MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/5MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/7MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/9MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/11MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/main_runs/BASELINE_266M.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/MTP_alignment_ablation/3MTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/MTP_alignment_ablation/5MTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/MTP_alignment_ablation/7MTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/MTP_alignment_ablation/9MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/MTP_alignment_ablation/11MTP.yaml"  

  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/iso_flops/5loop_isoflop.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/iso_flops/3loop_isoflop.yaml"




  ## Low WD
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/iso_flops/3loop_isoflop.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/iso_flops/5loop_isoflop.yaml"
  
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/3MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/5MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/7MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/9MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/11MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/main_runs/BASELINE_266M.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/MTP_alignment_ablation/3MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/MTP_alignment_ablation/5MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/MTP_alignment_ablation/7MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/MTP_alignment_ablation/9MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_wd/MTP_alignment_ablation/11MTP.yaml"

  # ## PonderLoss Ablation
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/ponder_loss_ablation/5MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/ponder_loss_ablation/3MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/ponder_loss_ablation/7MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/ponder_loss_ablation/9MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/ponder_loss_ablation/11MTP.yaml"

  ## Gate effect ablation
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_uniform.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_uniform.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_uniform.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_uniform.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_uniform.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only_learned.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only_learned.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only_learned.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only_learned.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only_learned.yaml"

  ## Ablate everything
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only_woMTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only_woMTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only_woMTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only_woMTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only_woMTP.yaml"


  ## Low alignment
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_alignment/3MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_alignment/5MTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/low_alignment/7MTP.yaml"

  ## Tuned align
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only_learned.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only_woMTP.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_last_only.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/3MTP_uniform.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only_learned.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only_woMTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_last_only.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/5MTP_uniform.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only_learned.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only_woMTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_last_only.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/7MTP_uniform.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only_learned.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only_woMTP.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_last_only.yaml"
  # # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/9MTP_uniform.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only_learned.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only_woMTP.yaml"
  # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_last_only.yaml"
  # # "/leonardo_work/AIFAC_S07_154/bshomali/modalities/config_files/training/loop_MTP_paper/gate_effect_ablatation/11MTP_uniform.yaml"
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
 