#!/bin/bash
# Smoke test for the pass@k evaluation path. Runs the full pipeline -- DCP load,
# batched sampling, code execution, pass@k aggregation, offline W&B logging --
# on 2 instances per task, so a failure surfaces in minutes instead of after a
# multi-hour production run.
#
# Uses boost_qos_dbg (30 min cap, priority 80, max 2 jobs per user), which is far
# less contended than `normal`.
#
#SBATCH --job-name=passk_smoke
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --account=aifac_s07_154
#SBATCH --mem=0

export CXX=g++
export CC=gcc
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR

source $(conda info --base)/etc/profile.d/conda.sh
source /leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/activate
source ~/export_env_variables.sh

echo "START TIME: $(date)"
begin_time=$(date +%s)

# The seed540 baseline: a real checkpoint from the campaign, so the measured
# throughput extrapolates directly to the production runs.
SMOKE_MAPPING="${SMOKE_MAPPING:-2026-07-23__01-35-09_5ede711f63427265:m0x4lpif}"

# One sampled code task and one sampled math task covers everything that is new:
# repeats expansion, top-p sampling, batched decoding, local code execution,
# CodePassAtK and PassAtK aggregation.
#
# --limit 8 rather than 2: with 16 repeats that is 128 generations per task,
# enough for the per-task "processing_time" OLMES reports to extrapolate to the
# full sets (GSM8K 1319 docs, HumanEval 164). Sizing the production jobs off a
# measured rate matters because the evaluator is single-GPU and GSM8K is
# projected near the 24h partition limit.
SMOKE_LIMIT="${SMOKE_LIMIT:-8}"
SMOKE_BATCH="${SMOKE_BATCH:-64}"
SMOKE_DTYPE="${SMOKE_DTYPE:-bfloat16}"
SMOKE_TAG="${SMOKE_TAG:-passk_smoke}"

# SMOKE_TASKS: space-separated task names. Overridable so a single benchmark can
# be timed in isolation, e.g. to compare dtypes on identical work.
SMOKE_TASKS="${SMOKE_TASKS:-gsm8k::modalities:passk codex_humaneval:3shot::modalities:passk codex_humaneval:3shot::modalities:greedy}"

TASK_ARGS=()
for t in $SMOKE_TASKS; do TASK_ARGS+=(--tasks "$t"); done

CUDA_VISIBLE_DEVICES=0 python \
    /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_latest_full_math_offline.py \
    --mapping "${SMOKE_MAPPING}" \
    "${TASK_ARGS[@]}" \
    --eval-tag "${SMOKE_TAG}" \
    --max-length 2048 \
    --batch-size "${SMOKE_BATCH}" \
    --dtype "${SMOKE_DTYPE}" \
    --limit "${SMOKE_LIMIT}"
EVAL_EXIT=$?

echo "END TIME: $(date)"
end_time=$(date +%s)
echo "Elapsed: $(awk "BEGIN {printf \"%.2f\", ($end_time - $begin_time)/60}") min"

# Propagate the evaluator's exit code so SLURM does not record COMPLETED for a
# job in which every evaluation failed (see evaluate_acc.sbatch for the incident
# that motivated this).
exit $EVAL_EXIT
