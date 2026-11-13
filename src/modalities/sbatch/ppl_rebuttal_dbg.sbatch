#!/bin/bash
# Front-load the cheap rebuttal perplexity evaluations through boost_qos_dbg.
#
# dbg has priority 80 (vs 40 for normal) and schedules in seconds, but caps at
# 30 min / 8 nodes / 2 jobs per user. That fits the low-recurrence models, whose
# cost is dominated by the K+1 lm_head projections per batch; the 9-loop models
# need ~50 min and stay with ppl_rebuttal.sbatch on the normal queue.
#
# One GPU per checkpoint, so every checkpoint gets the full 30 minutes. Claims
# make this safe to run alongside a queued/running ppl_rebuttal.sbatch: whichever
# worker gets there first wins, and a claim whose job has left the queue is taken
# over automatically.
#
# The slug list defaults to the 3-recurrence runs; override it for another round:
#   sbatch --export=ALL,PPL_SLUGS="5MTP_noLNS 5MTP_hardMTP" src/modalities/sbatch/ppl_rebuttal_dbg.sbatch
#
# A worker killed at the 30-minute cap leaves no result, only a stale claim that
# the next job takes over, so an over-ambitious round costs nothing but the slot.
#
# Submit:
#   sbatch src/modalities/sbatch/ppl_rebuttal_dbg.sbatch
#SBATCH --job-name=ppl_rb_dbg
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --account=aifac_s07_154
#SBATCH --mem=0

set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp
# -u so the shard logs stream instead of appearing in buffered chunks at exit.
PYTHON="/leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/python -u"

export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# The 3-recurrence runs, one per GPU. task12/3MTP_expert_seed540 also scores the
# held-out Nemotron math shard, so it carries 3 datasets rather than 2.
DEFAULT_SLUGS="3MTP_alignNextToken 3MTP_alignPermutedHorizon 3MTP_hardMTP \
3MTP_noLNS 3MTP_sharedLoopNorm 3MTP_noAlign_lastOnly 3MTP_expert_seed540 \
mathonly__7MTP_noAlign_lastOnly"
read -r -a SLUGS <<< "${PPL_SLUGS:-$DEFAULT_SLUGS}"
NUM_SHARDS=${#SLUGS[@]}
if [ "$NUM_SHARDS" -gt 8 ]; then
  echo "ERROR: at most 8 slugs (2 nodes x 4 GPUs), got $NUM_SHARDS" >&2
  exit 1
fi

echo "START TIME: $(date)"

srun --ntasks=2 --ntasks-per-node=1 bash -c '
  cd '"$WORKING_DIR"'
  for local_gpu in 0 1 2 3; do
    shard=$(( SLURM_NODEID * 4 + local_gpu ))
    [ "$shard" -ge '"$NUM_SHARDS"' ] && continue
    CUDA_VISIBLE_DEVICES=$local_gpu '"$PYTHON"' perplexity_rebuttal.py \
        --task all --only '"${SLUGS[*]}"' \
        --shard "$shard" --num-shards '"$NUM_SHARDS"' \
        > "dbg_shard${shard}_${SLURM_JOB_ID}.stdout" 2>&1 &
  done
  wait
'

echo "END TIME: $(date)"
