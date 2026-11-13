#!/bin/bash
#SBATCH --job-name=eval_expert_task6_align0
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --gpus-per-node=1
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


# ====================== CHANGE TIME LIMIT and ALSO REMOVE --tasks and drop bpb from task names ==========================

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




MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((6000 + SLURM_ARRAY_TASK_ID))
 

echo "START TIME: $(date)"
begin_time=$(date +%s) 

# ---------------------------------------------------------------------------
# FOLDER_MAPPING_ARRAY: add one "FOLDER:RUN_ID" entry per line.
# The SLURM array index selects which entry this task processes.
# Remember to update --array=0-(N-1) above when adding/removing entries.
# ---------------------------------------------------------------------------
FOLDER_MAPPING_ARRAY=(
    # --- rebuttal task6, math-only (expert) run, 266M, 6.87B tokens ---
    # Trains on 10 Nemotron-CC-Math parts and no CC web text; logs to W&B project
    # nemotron_MATH_PartialMTP_Gating, which is what --training-project below already says.
    "2026-09-17__11-13-50_c5adadd89bab9abe:l4yraoz0" # task6 9MTP_align0 (L=9, no alignment)

    # --- previous expert campaign, kept for reference ---
    # "2026-05-28__05-49-33_67c83576d264bbe0:w3ijdsz4" # L=11 non-tuned
    # "2026-05-30__16-59-02_8313665c2a63f9be:er2hs9jl" # L=13 non-tuned
    # "2026-05-29__00-46-22_fc14f589951152bd:62d6mgsf" # L=15 non-tuned
    
    # ""2026-06-18__22-56-02_d23bbd820da6a6e7:i792pfe9""

    ## align tuned
    # "2026-06-06__13-48-25_e353353651ec18da:c7mpn7h3"
    # "2026-06-06__14-00-43_b9a1710184be7088:rrph9pgt"
    # "2026-06-06__14-43-41_67c83576d264bbe0:tsivkwz7"
    # "2026-06-06__14-43-38_db13715cd29b81fc:7lak0qxf"
    # "2026-06-06__14-46-06_8313665c2a63f9be:abvzo7t6"
    # "2026-06-06__14-56-30_285607a5a8326c44:lh9s1ztk"
    # "2026-06-06__15-12-28_fc14f589951152bd:h91pepyp"
    # "2026-06-06__21-07-35_3fbcb0466e6ff21a:z6o8wfo9"
    # "2026-05-18__19-30-55_a3dd5c3104964bc0:5spcoocd"
    # "2026-05-17__00-56-09_b33c43666f8a141e:mkhq90co"
    # "2026-05-17__00-56-09_2cba829b4434b395:5vpno172"
    # "2026-05-17__00-56-09_2bcf548fd5166de0:rs4nr4bt"
    # "2026-05-17__00-56-09_d0bf58e080b82e49:50xfxj87"
    # "2026-05-19__13-28-02_af22a555a70561b0:xrkz46qd" # L=11
    # "2026-05-19__13-33-49_ebcc5a9533950a88:a62kbwrp" # L=11 wo/ MTP
    # "2026-05-18__19-30-55_a3dd5c3104964bc0:5spcoocd" # L=7 wo/ MTP

    # "2026-05-21__03-19-00_16d18bfe45b1b1db:9s7vn2pj"

    # "2026-05-22__16-04-08_e353353651ec18da:sb5q86xo" #L=3 wo/ MTP
    # "2026-05-22__16-24-55_d23bbd820da6a6e7:337fbz9f" #L=5 wo/ MTP
    # "2026-05-22__16-24-55_b9a1710184be7088:1fb4sfyp" #L=7 wo/ MTP
    # "2026-05-22__16-25-56_db13715cd29b81fc:iz2pc807" #L=9 wo/ MTP

    # "2026-05-24__13-00-39_b9a1710184be7088:5t1lr0la" # L=7 wo/ MTP low WD
    # "2026-05-24__13-00-39_e353353651ec18da:c6gskejh" # L=3 wo/ MTP low WD
    # "2026-05-24__13-00-39_d23bbd820da6a6e7:hpfc70n0" # L=5 wo/ MTP low WD
    # "2026-05-24__13-00-39_db13715cd29b81fc:7t2f3199" # L=9 wo/ MTP low WD

)

# A single mapping can be injected at submit time with
#   sbatch --array=0-0 --export=ALL,MAPPING_OVERRIDE="folder:run_id" ...
# which bypasses FOLDER_MAPPING_ARRAY entirely. Unset, behaviour is unchanged.
MAPPING="${MAPPING_OVERRIDE:-${FOLDER_MAPPING_ARRAY[$SLURM_ARRAY_TASK_ID]}}"
echo "Array task ${SLURM_ARRAY_TASK_ID}: processing mapping '${MAPPING}'"

CUDA_VISIBLE_DEVICES=1 python /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_latest_full_math_offline.py \
    --mapping "${MAPPING}" \
    --training-project "nemotron_MATH_PartialMTP_Gating" \
    --eval-tag "expert_math" \
    --tasks "modalities:base_easy:math_bpb" \
    --tasks "modalities::math_ac" \
    --tasks "modalities:base_easy:code_bpb" \
    --tasks "modalities:base_easy:qa_bpb"
    # --training-project "Loop_MTP_paper_expert"


echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")

echo "Elapsed time: $elapsed_hours hours"
 