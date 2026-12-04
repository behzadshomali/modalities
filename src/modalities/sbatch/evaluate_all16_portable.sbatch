#!/bin/bash
#SBATCH --job-name=eval_all16
#SBATCH --output=logs/all16/eval/%x-%j.out
#SBATCH --error=logs/all16/eval/%x-%j.err
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
# Portable evaluation of ONE run's last checkpoint, for the all-16-layer reruns. Produces the three
# metric groups of Table 1 in the paper:
#   EVAL_KIND=bpb  16-task BPB (QA / Math / Code)   -- write_to_wandb_offline.py   (as evaluate_bpb.sbatch)
#   EVAL_KIND=acc  accuracy, 7 general tasks        -- eval_latest_full_math_offline.py --tasks modalities:base_easy:qa_rc
#   EVAL_KIND=ppl  perplexity, FineWeb-Edu + OWT    -- Loop_MTP_paper_exp/perplexity.py (cached 5M-token buffers)
#
# Nothing cluster-specific is hard-coded:
#   - account / partition / qos: on the sbatch command line (-A, -p, -q)
#   - paths and the OLMES venv: in the file named by ALL16_SITE_ENV
#     (template: config_files/training/loop_MTP_paper/scaling_all16/site_env.template.sh)
#   - submit from the repository root, after `mkdir -p logs/all16/eval`
# Example:
#   sbatch -A <acct> -p <partition> --job-name=acc_all16_full_1B_7MTP_align0.05 \
#     --export=ALL,ALL16_SITE_ENV=<abs path>/site_env.sh,EVAL_KIND=acc,MAPPING="all16_full_1B_7MTP_align0.05:0270d69d77ef56fd" \
#     src/modalities/sbatch/evaluate_all16_portable.sbatch
# MAPPING is "<checkpoint folder under EVAL_CHECKPOINTS_ROOT>:<W&B run id of the training run>".

if [ -z "$ALL16_SITE_ENV" ] || [ ! -f "$ALL16_SITE_ENV" ]; then
  echo "ERROR: ALL16_SITE_ENV='$ALL16_SITE_ENV' is not a file."; exit 1
fi
case "$EVAL_KIND" in bpb|acc|ppl) ;; *) echo "ERROR: EVAL_KIND='$EVAL_KIND' (expected bpb, acc or ppl)."; exit 1;; esac
if [ -z "$MAPPING" ] || [[ "$MAPPING" != *:* ]]; then
  echo "ERROR: MAPPING='$MAPPING' (expected <folder>:<run_id>)."; exit 1
fi
source "$ALL16_SITE_ENV"
for v in WORKING_DIR OLMES_VENV EVAL_OLMES_SRC EVAL_HF_CACHE EVAL_CHECKPOINTS_ROOT EVAL_BENCHMARK_ROOT \
         EVAL_ACC_BENCHMARK_ROOT EVAL_WANDB_OFFLINE_DIR PPL_TOKEN_CACHE_DIR PPL_LOG_DIR; do
  if [ -z "${!v}" ]; then echo "ERROR: $v is not set by $ALL16_SITE_ENV."; exit 1; fi
done
export EVAL_OLMES_SRC EVAL_HF_CACHE EVAL_CHECKPOINTS_ROOT EVAL_BENCHMARK_ROOT EVAL_ACC_BENCHMARK_ROOT \
       EVAL_WANDB_OFFLINE_DIR PPL_TOKEN_CACHE_DIR PPL_LOG_DIR
# The scaling checkpoints have no second root; point the fallback at the same place.
export EVAL_CHECKPOINTS_ROOT_FALLBACK="${EVAL_CHECKPOINTS_ROOT_FALLBACK:-$EVAL_CHECKPOINTS_ROOT}"
export HF_HOME="$EVAL_HF_CACHE" HF_DATASETS_CACHE="$EVAL_HF_CACHE" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DEVICES_PER_NODE=1
export NUM_NODES=1

set -x
cd "$WORKING_DIR"
# The OLMES venv must also have this repo installed (`pip install -e .`), with the same torch
# version as the training environment.
source "$OLMES_VENV/bin/activate"

FOLDER="${MAPPING%%:*}"
echo "START TIME: $(date)  kind=$EVAL_KIND  mapping=$MAPPING"
begin_time=$(date +%s)

case "$EVAL_KIND" in
  bpb)
    python "$WORKING_DIR/src/modalities/evaluation/write_to_wandb_offline.py" --mapping "$MAPPING" --last-only
    ;;
  acc)
    # Default max_length (1024) on purpose: it is what the published accuracy numbers used.
    python "$WORKING_DIR/src/modalities/evaluation/eval_latest_full_math_offline.py" \
      --mapping "$MAPPING" --tasks "modalities:base_easy:qa_rc"
    ;;
  ppl)
    # Refuse to run without the cached token buffers: rebuilding them would stream a different
    # 5M-token sample and make the numbers incomparable with the paper.
    for f in fwedu_sample-10BT_n5000000_seed42.npy openwebtext_n5000000_seed42.npy; do
      if [ ! -f "$PPL_TOKEN_CACHE_DIR/$f" ]; then echo "ERROR: $PPL_TOKEN_CACHE_DIR/$f missing (copy it from Leonardo)."; exit 1; fi
    done
    CKPT=$(ls -d "$EVAL_CHECKPOINTS_ROOT/$FOLDER"/*seen_steps_* 2>/dev/null \
           | sed -E 's/.*seen_steps_([0-9]+).*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
    if [ -z "$CKPT" ]; then echo "ERROR: no seen_steps_* checkpoint under $EVAL_CHECKPOINTS_ROOT/$FOLDER."; exit 1; fi
    echo "perplexity on last checkpoint: $CKPT"
    python "$WORKING_DIR/Loop_MTP_paper_exp/perplexity.py" --checkpoints "$CKPT"
    ;;
esac
EVAL_EXIT=$?

end_time=$(date +%s)
echo "END TIME: $(date)"
echo "=== FINISHED (exit code $EVAL_EXIT) ==="
echo "Elapsed time: $(awk "BEGIN {printf \"%.2f\", ($end_time - $begin_time)/3600}") hours"
exit $EVAL_EXIT
