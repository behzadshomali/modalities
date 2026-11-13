#!/bin/bash
# Perplexity evaluation for every completed LoopMTP rebuttal checkpoint.
#
# One node, 4 GPUs, 4 shards of the checkpoint list running concurrently.
# Each shard writes its own per-checkpoint .log/.json under
# Loop_MTP_paper_exp/rebuttal_results/<task>/, so there is no cross-process race.
# Re-running skips checkpoints that already have a result file (use --force to redo),
# which also makes this safe to resubmit as the still-training runs finish.
#
# Submit:
#   sbatch src/modalities/sbatch/ppl_rebuttal.sbatch
#   sbatch --export=ALL,PPL_TASK=task5 src/modalities/sbatch/ppl_rebuttal.sbatch
#SBATCH --job-name=ppl_rebuttal
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --account=aifac_s07_154
#SBATCH --mem=0

set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp
cd "$WORKING_DIR"

# -u so the shard logs stream instead of appearing in buffered chunks at exit.
PYTHON="/leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/python -u"
PPL_TASK="${PPL_TASK:-all}"
NUM_SHARDS=4

# The token buffers are all cached on disk; nothing here needs the network, and
# the login nodes' proxy is not reachable from compute nodes.
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

echo "START TIME: $(date)"
begin_time=$(date +%s)

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES=$shard "$PYTHON" perplexity_rebuttal.py \
      --task "$PPL_TASK" --shard "$shard" --num-shards "$NUM_SHARDS" \
      > "shard${shard}.stdout" 2>&1 &
  pids+=($!)
done

rc=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "shard $i FAILED"
    rc=1
  else
    echo "shard $i ok"
  fi
done

echo "END TIME: $(date)"
end_time=$(date +%s)
echo "Elapsed: $(awk "BEGIN {printf \"%.2f\", ($end_time-$begin_time)/3600}") hours"
exit $rc
