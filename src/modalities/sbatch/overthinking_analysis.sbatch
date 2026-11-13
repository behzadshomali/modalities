#!/bin/bash
# Latent-overthinking analysis: per-iteration correct<->wrong transition tables.
#
# Answers the reviewer's request for counts of (wrong at t, correct at t+1) and
# (correct at t, wrong at t+1) across recurrence iterations. One array index per
# (checkpoint, horizon) pair.
#
#   sbatch src/modalities/sbatch/overthinking_analysis.sbatch          # all entries
#   sbatch --array=0-1 src/modalities/sbatch/overthinking_analysis.sbatch
#
# HORIZON, and why some checkpoints get two entries:
#   The main runs use align_first_head=false, so iteration r_i is supervised on
#   x_{t+i} and NEITHER mode is a clean overthinking measure for them:
#     "next"    scores r1..rK on x_{t+1}, which none of them was trained for.
#     "aligned" scores each on its own target but compares at the same absolute
#               token, so the later stage has one FEWER context token -- its
#               lost% is an upper bound that mixes in the missing context.
#   Both are run for the MTP checkpoints as a caveated secondary panel. The
#   headline number must come from the task11 controls (no MTP objective, so every
#   iteration targets x_{t+1} from the same context) in "next" mode, where the
#   measurement is unconfounded. For the MTP models quote
#   "ever correct at some iteration, wrong at the final read-out", which makes no
#   cross-iteration comparison and so survives both confounds.
#
#SBATCH --job-name=overthinking
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=2:00:00
#SBATCH --account=aifac_s07_154
# Quarter-node request so four array tasks pack onto one Booster node instead of
# each blocking all 4 GPUs (same rationale as evaluate_passk.sbatch).
#SBATCH --mem=120G
#SBATCH --array=0-7

export CXX=g++ CC=gcc
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities
cd "$WORKING_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

OUT_ROOT=${OUT_ROOT:-/leonardo_work/AIFAC_S07_154/bshomali/modalities/analysis/overthinking}
EVAL_DATA=${EVAL_DATA:-$DATA_DIR_CC/Nemotron-CC-highQuality-sampled_data_part_23_part_00_SMALL_EVAL.pbin}
NUM_SEQ=${NUM_SEQ:-512}
BATCH=${BATCH:-4}
mkdir -p "$OUT_ROOT"

# "<name>|<checkpoint folder>|<horizon>"
# The seed540 arm, same checkpoints the pass@k evaluation uses.
JOBS=(
  "T3_main|2026-07-02__02-39-05_f1d2617843ed5124|aligned"
  "T3_main|2026-07-02__02-39-05_f1d2617843ed5124|next"
  "T5_main|2026-07-02__02-23-06_214654766c13a8e9|aligned"
  "T5_main|2026-07-02__02-23-06_214654766c13a8e9|next"
  "T7_main|2026-07-03__15-56-33_0f021f0f5a1a9dcd|aligned"
  "T7_main|2026-07-03__15-56-33_0f021f0f5a1a9dcd|next"
  "T9_main|2026-07-03__16-00-00_14da840436bab578|aligned"
  "T9_main|2026-07-03__16-00-00_14da840436bab578|next"
  # --- task11 controls (no MTP objective, no aggregation) ---
  # Every iteration targets x_{t+1} from the same context, so "next" is the
  # unconfounded measurement and the only horizon these need. T=9 is the
  # headline arm: it is the row the R1 reply table asks for.
  "T3_task11|2026-09-18__11-31-08_3d57c2da664417a5|next"
  "T7_task11|2026-09-18__02-21-13_e861e4f393dc9fd7|next"
  "T9_task11|2026-09-18__11-31-08_aabf6e58662ab739|next"
  "T7_task11_mathonly|2026-09-18__03-04-15_4acbc59b2d34abd9|next"
  "T9_task11_mathonly|2026-09-18__11-31-08_044f6286465f594c|next"
  # T3_task11_mathonly has no completed checkpoint yet -- it is the one cell of
  # the T=3/7/9 x {CC+math, math-only} grid that never finished training.

  # --- the T=9 LoopMTP main model the controls are compared against ---
  # 9MTP_align0.15: 12 blocks x 9 recurrences, align_first_head=false,
  # use_combined_representation=true, shared WS gate, CC+math mix. Both horizons,
  # because for an MTP model neither is clean on its own (see HORIZON above);
  # only the "final" row -- the gated combination -- is directly comparable with
  # the task11 controls, and that row is scored on x_{t+1} either way.
  "T9_main_align0.15|2026-05-30__12-15-57_129317f30a91da23|next"
  "T9_main_align0.15|2026-05-30__12-15-57_129317f30a91da23|aligned"
)

if [ "$SLURM_ARRAY_TASK_ID" -ge "${#JOBS[@]}" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID exceeds the ${#JOBS[@]} defined jobs." >&2
  echo "       --array must be 0-$(( ${#JOBS[@]} - 1 ))." >&2
  exit 2
fi

IFS='|' read -r NAME FOLDER HORIZON <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
echo "Array task $SLURM_ARRAY_TASK_ID: name=$NAME folder=$FOLDER horizon=$HORIZON"
echo "START TIME: $(date)"
begin_time=$(date +%s)

CUDA_VISIBLE_DEVICES=0 python "$WORKING_DIR/src/modalities/evaluation/overthinking_analysis.py" \
    --mapping "$FOLDER" \
    --data "$EVAL_DATA" \
    --num-sequences "$NUM_SEQ" \
    --batch-size "$BATCH" \
    --horizon "$HORIZON" \
    --out "$OUT_ROOT/${NAME}_${HORIZON}.json"
RC=$?

echo "END TIME: $(date)"
echo "Elapsed: $(awk "BEGIN {printf \"%.2f\", ($(date +%s) - $begin_time)/60}") min"
exit $RC
