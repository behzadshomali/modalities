#!/bin/bash
# pass@k / exact-match evaluation for the LoopMTP rebuttal.
#
# Answers the reviewer comment that math and code are reported only as BPB, an
# indirect proxy, by producing direct task metrics: exact-match for math and
# pass@1 for code, plus a pass@k curve for k in {1,2,4,8}.
#
# ONE ARRAY TASK = ONE (checkpoint, benchmark) PAIR. The evaluator is
# single-GPU and has no KV cache, so a generation costs G*P + G^2/2
# token-forwards; running all four benchmarks serially for one checkpoint
# projects past the 24h partition cap. Splitting per benchmark keeps every job
# well inside the limit and lets them run concurrently.
#
# The sampled benchmarks are sharded by document, but only as far as each one
# needs. Sharding buys nothing except staying under the walltime, and every extra
# job repays ~8 minutes reloading and converting the DCP checkpoint. Measured on
# GSM8K: 1.58 s/generation on the baseline, 13.76 s on T=9 -- an 8.7x multiplier,
# because all 12 layers repeat T times per forward. So the baseline runs
# unsharded while T=9 GSM8K splits five ways; a uniform 4-way split would have
# been 85 jobs against 53 for the same compute.
#
# T=9 is deferred, not abandoned. To run it later, uncomment the 16 entries
# below, append them to JOBS, and widen --array to 0-48. Nothing else changes:
# results are per-checkpoint and independent, so T=9 can be added at any time
# without rerunning or re-merging the other four.
#
#   "4|gsm8k::modalities:passk|0|5"                             # T9 gsm8k shard 1/5 ~16.1h
#   "4|gsm8k::modalities:passk|1|5"                             # T9 gsm8k shard 2/5 ~16.1h
#   "4|gsm8k::modalities:passk|2|5"                             # T9 gsm8k shard 3/5 ~16.1h
#   "4|gsm8k::modalities:passk|3|5"                             # T9 gsm8k shard 4/5 ~16.1h
#   "4|gsm8k::modalities:passk|4|5"                             # T9 gsm8k shard 5/5 ~16.1h
#   "4|minerva_math_500::modalities:passk|0|3"                  # T9 minerva_math_500 shard 1/3 ~19.3h
#   "4|minerva_math_500::modalities:passk|1|3"                  # T9 minerva_math_500 shard 2/3 ~19.3h
#   "4|minerva_math_500::modalities:passk|2|3"                  # T9 minerva_math_500 shard 3/3 ~19.3h
#   "4|codex_humaneval:3shot::modalities:passk|0|3"             # T9 codex_humaneval:3shot shard 1/3 ~15.4h
#   "4|codex_humaneval:3shot::modalities:passk|1|3"             # T9 codex_humaneval:3shot shard 2/3 ~15.4h
#   "4|codex_humaneval:3shot::modalities:passk|2|3"             # T9 codex_humaneval:3shot shard 3/3 ~15.4h
#   "4|mbpp:3shot::modalities:passk|0|4"                        # T9 mbpp:3shot shard 1/4 ~19.3h
#   "4|mbpp:3shot::modalities:passk|1|4"                        # T9 mbpp:3shot shard 2/4 ~19.3h
#   "4|mbpp:3shot::modalities:passk|2|4"                        # T9 mbpp:3shot shard 3/4 ~19.3h
#   "4|mbpp:3shot::modalities:passk|3|4"                        # T9 mbpp:3shot shard 4/4 ~19.3h
#
# The greedy pass is also deferred. T=9 is the most expensive
# checkpoint at 8.7x the baseline; the greedy pass is redundant with the
# sampled runs, which already report pass_at_1 from the same samples. Both are
# restored by adding their JOBS entries back and widening --array.
#
# mbpp:3shot was disabled (2026-09-17). All 10 mbpp array tasks of job 57979066
# died in oe_eval/metrics/metric.py:762 with KeyError: 'model_resps'.
#
# Root cause (found 2026-09-19; the earlier reading of this as an mbpp-specific
# metric/response-shape bug was wrong). The base config mbpp:3shot::olmo3:n32
# sets "compute_gold_bpb": true and codex_humaneval:3shot::olmo3:n32 does not.
# That flag makes every request `generate_until_and_loglikelihood` rather than
# `generate_until` -- verified by building both tasks: mbpp 32/32 combined,
# codex_humaneval 32/32 plain. Our own OLMES wrapper implements that request type
# as a stub, olmes_evaluator.py:
#
#     def generate_until_and_loglikelihood_verbose(self, instances, requests):
#         return self.loglikelihood_verbose(requests)
#
# which scores gold continuations and never generates. The result rows therefore
# carry no "model_resps" and the code metric raises. It is our stub, not OLMES,
# and it is why the failed jobs exited after 4.5 minutes having run only a
# loglikelihood pass -- not "after generation had finished".
#
# FIXED (2026-10-19): _register_sampled/_register_greedy in passk_tasks.py now
# drop "compute_gold_bpb" via _drop_gold_bpb, so the derived mbpp task emits
# plain generate_until exactly like codex_humaneval. The paper already gets code
# BPB from modalities:base_easy:code_bpb, so the pass@k run has no use for gold
# BPB. mbpp entries are live again in the JOBS list below; the code gaps
# (mbpp for all five checkpoints, T=9 HumanEval shard 1/4, T=9 MATH-500 shards)
# are submitted separately via
#   JOBS_LIST=src/modalities/sbatch/passk_code_gapfill.jobs
# rather than by widening this file's --array, so the completed layout here is
# not disturbed.
#
# JOBS is an explicit list, one entry per array index:
#   "<checkpoint_idx>|<task or GREEDY>|<shard_index>|<num_shards>"
# Being explicit rather than derived from modular arithmetic means the layout can
# be read off directly, and re-sharding one benchmark does not shift every other
# index.
#
#SBATCH --job-name=passk_loopmtp
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=23:59:00
#SBATCH --account=aifac_s07_154
# A quarter of a Booster node (494GB RAM, 32 cores, 4 GPUs), matching the single
# GPU and 8 cores requested. --mem=0 would claim the node's entire memory, which
# stops SLURM co-scheduling anything alongside and leaves the other 3 GPUs idle
# for the whole job. With a proportional request four array tasks pack onto one
# node and all 4 GPUs stay busy.
#SBATCH --mem=120G
#SBATCH --array=0-22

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

# ---------------------------------------------------------------------------
# The seed540 arm. All five share one seed deliberately: mixing seeds across
# the T sweep would confound the recurrence-depth effect with seed noise.
#
# These were rescued from $CHECKPOINT_SAVING_PATH (scratch) to
# /leonardo_work/.../checkpoints on 2026-09-16 after a scratch purge emptied
# 382 checkpoint directories. The evaluator resolves the work path first.
# W&B ids recovered from the commented block in evaluate_bpb.sbatch.
# ---------------------------------------------------------------------------
CHECKPOINTS=(
    "2026-07-23__01-35-09_5ede711f63427265:m0x4lpif"   # BASELINE_266M_seed540
    "2026-07-02__02-39-05_f1d2617843ed5124:ofswku5a"   # 3MTP_align0.01_seed540
    "2026-07-02__02-23-06_214654766c13a8e9:v6xhkbsy"   # 5MTP_align0.01_seed540
    "2026-07-03__15-56-33_0f021f0f5a1a9dcd:cup1kxkr"   # 7MTP_align0.05_seed540
    "2026-07-03__16-00-00_14da840436bab578:3uc8vgsu"   # 9MTP_align0.15_seed540 (deferred: no JOBS entries)
)

# ---------------------------------------------------------------------------
# One entry per array index. Shard counts are sized so no job exceeds ~20h,
# leaving margin under the 23:59 limit.
# ---------------------------------------------------------------------------
JOBS=(
    "0|gsm8k::modalities:passk|0|1"                           # base gsm8k shard 1/1 ~9.3h
    "0|minerva_math_500::modalities:passk|0|1"                # base minerva_math_500 shard 1/1 ~6.7h
    "0|codex_humaneval:3shot::modalities:passk|0|1"           # base codex_humaneval:3shot shard 1/1 ~5.3h
#    "0|mbpp:3shot::modalities:passk|0|1"                      # base mbpp:3shot shard 1/1 ~8.9h
    "1|gsm8k::modalities:passk|0|2"                           # T3 gsm8k shard 1/2 ~13.9h
    "1|gsm8k::modalities:passk|1|2"                           # T3 gsm8k shard 2/2 ~13.9h
    "1|minerva_math_500::modalities:passk|0|1"                # T3 minerva_math_500 shard 1/1 ~20.0h
    "1|codex_humaneval:3shot::modalities:passk|0|1"           # T3 codex_humaneval:3shot shard 1/1 ~15.9h
#    "1|mbpp:3shot::modalities:passk|0|2"                      # T3 mbpp:3shot shard 1/2 ~13.3h
#    "1|mbpp:3shot::modalities:passk|1|2"                      # T3 mbpp:3shot shard 2/2 ~13.3h
    "2|gsm8k::modalities:passk|0|3"                           # T5 gsm8k shard 1/3 ~15.4h
    "2|gsm8k::modalities:passk|1|3"                           # T5 gsm8k shard 2/3 ~15.4h
    "2|gsm8k::modalities:passk|2|3"                           # T5 gsm8k shard 3/3 ~15.4h
    "2|minerva_math_500::modalities:passk|0|2"                # T5 minerva_math_500 shard 1/2 ~16.7h
    "2|minerva_math_500::modalities:passk|1|2"                # T5 minerva_math_500 shard 2/2 ~16.7h
    "2|codex_humaneval:3shot::modalities:passk|0|2"           # T5 codex_humaneval:3shot shard 1/2 ~13.2h
    "2|codex_humaneval:3shot::modalities:passk|1|2"           # T5 codex_humaneval:3shot shard 2/2 ~13.2h
#    "2|mbpp:3shot::modalities:passk|0|3"                      # T5 mbpp:3shot shard 1/3 ~14.8h
#    "2|mbpp:3shot::modalities:passk|1|3"                      # T5 mbpp:3shot shard 2/3 ~14.8h
#    "2|mbpp:3shot::modalities:passk|2|3"                      # T5 mbpp:3shot shard 3/3 ~14.8h
    "3|gsm8k::modalities:passk|0|4"                           # T7 gsm8k shard 1/4 ~16.2h
    "3|gsm8k::modalities:passk|1|4"                           # T7 gsm8k shard 2/4 ~16.2h
    "3|gsm8k::modalities:passk|2|4"                           # T7 gsm8k shard 3/4 ~16.2h
    "3|gsm8k::modalities:passk|3|4"                           # T7 gsm8k shard 4/4 ~16.2h
    "3|minerva_math_500::modalities:passk|0|3"                # T7 minerva_math_500 shard 1/3 ~15.6h
    "3|minerva_math_500::modalities:passk|1|3"                # T7 minerva_math_500 shard 2/3 ~15.6h
    "3|minerva_math_500::modalities:passk|2|3"                # T7 minerva_math_500 shard 3/3 ~15.6h
    "3|codex_humaneval:3shot::modalities:passk|0|2"           # T7 codex_humaneval:3shot shard 1/2 ~18.5h
    "3|codex_humaneval:3shot::modalities:passk|1|2"           # T7 codex_humaneval:3shot shard 2/2 ~18.5h
#    "3|mbpp:3shot::modalities:passk|0|4"                      # T7 mbpp:3shot shard 1/4 ~15.6h
#    "3|mbpp:3shot::modalities:passk|1|4"                      # T7 mbpp:3shot shard 2/4 ~15.6h
#    "3|mbpp:3shot::modalities:passk|2|4"                      # T7 mbpp:3shot shard 3/4 ~15.6h
#    "3|mbpp:3shot::modalities:passk|3|4"                      # T7 mbpp:3shot shard 4/4 ~15.6h
)

# A replacement job list can be injected at submit time with
#   JOBS_LIST=/path/to/list.txt sbatch --array=0-N evaluate_passk.sbatch
# one "CKPT_IDX|SLOT|SHARD_IDX|NUM_SHARDS" per line, blank lines and # comments ignored.
# Used to re-shard a (checkpoint, benchmark) pair that overran the walltime, without
# disturbing the table above. Unset, behaviour is unchanged.
if [ -n "${JOBS_LIST:-}" ]; then
    mapfile -t JOBS < <(grep -vE '^\s*(#|$)' "$JOBS_LIST")
    echo "JOBS_LIST override: ${#JOBS[@]} entries from $JOBS_LIST"
fi

if [ "$SLURM_ARRAY_TASK_ID" -ge "${#JOBS[@]}" ]; then
    echo "ERROR: array index $SLURM_ARRAY_TASK_ID exceeds the ${#JOBS[@]} defined jobs."
    echo "       --array must be 0-$(( ${#JOBS[@]} - 1 ))."
    exit 2
fi

# Optional 5th field: documents per chunk (default: the evaluator's 64). The n=112
# top-up needs far smaller chunks -- 64 documents x 112 samples is longer than the
# walltime on the deeper checkpoints, and only completed chunks survive a kill.
IFS='|' read -r CKPT_IDX SLOT SHARD_IDX NUM_SHARDS CHUNK <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
MAPPING="${CHECKPOINTS[$CKPT_IDX]}"

if [ -z "$MAPPING" ] || [ -z "$SLOT" ]; then
    echo "ERROR: job entry '${JOBS[$SLURM_ARRAY_TASK_ID]}' did not resolve (ckpt=$CKPT_IDX slot=$SLOT)."
    exit 2
fi

if [ "$NUM_SHARDS" -gt 1 ]; then
    SHARD_ARGS=(--num-shards "$NUM_SHARDS" --shard-index "$SHARD_IDX")
else
    SHARD_ARGS=()
fi

if [ "$SLOT" = "GREEDY" ]; then
    TASK_ARGS=(
        --tasks "gsm8k::modalities:greedy"
        --tasks "minerva_math_500::modalities:greedy"
        --tasks "codex_humaneval:3shot::modalities:greedy"
        --tasks "mbpp:3shot::modalities:greedy"
    )
    EVAL_TAG="passk_greedy"
else
    TASK_ARGS=(--tasks "$SLOT")
    # The result cache is keyed by eval tag; without a per-benchmark tag the
    # four sampled jobs for one checkpoint would collide on each other's
    # cached all_results.json.
    EVAL_TAG="passk_$(echo "$SLOT" | tr ':' '_' | tr -d ' ')"
fi
# EVAL_TAG_SUFFIX keeps smoke tests out of the real result directories.
EVAL_TAG="${EVAL_TAG}${EVAL_TAG_SUFFIX:-}"

# The ext112 top-up is pooled with the original n=16 samples, so it must draw from
# a different RNG stream; unseeded it could replay them (see _chunk_seed in
# olmes_evaluator.py). Refuse rather than silently produce duplicate samples.
SEED_ARGS=()
if [ -n "${PASSK_SEED:-}" ]; then
    SEED_ARGS=(--seed "$PASSK_SEED")
elif [[ "$SLOT" == *passk_ext* ]]; then
    echo "ERROR: $SLOT pools with earlier samples and needs PASSK_SEED set."
    exit 2
fi
CHUNK_ARGS=()
if [ -n "${CHUNK:-}" ]; then
    CHUNK_ARGS=(--chunk-size "$CHUNK")
fi
# EXTRA_EVAL_ARGS: e.g. "--limit 4" for a smoke test.
read -r -a EXTRA_ARGS <<< "${EXTRA_EVAL_ARGS:-}"

echo "Array task ${SLURM_ARRAY_TASK_ID}: checkpoint='${MAPPING}' slot='${SLOT}' shard=${SHARD_IDX}/${NUM_SHARDS} tag='${EVAL_TAG}'"

# ---------------------------------------------------------------------------
# Batch size. 64 everywhere except T=9 (checkpoint index 4), which OOMs:
# _generate_batch in olmes_evaluator.py keeps no KV cache, so each decoding
# step re-runs the whole prefix and materialises logits of shape
# [rows_alive, seq_len, vocab]. The allocation GROWS as generation proceeds,
# and T=9's nine recurrences of retained activations leave only ~10-17 GiB of
# the 64 GiB card free by the time the sequence is long enough to need a
# 15+ GiB logits tensor -- four T=9 shards of 58226318 died in lm_head inside
# _get_logits exactly there (MATH-500 1/3, 3/5, 4/5 and HumanEval 1/4), after
# 10-15 h each. 32 halves rows_alive and so halves the logits tensor; it is
# the reliable fix. expandable_segments:True additionally removes the 17-31 GiB
# of "reserved but unallocated" fragmentation the logs showed; cheap and
# harmless, but not sufficient alone -- hence the smaller batch too.
# ---------------------------------------------------------------------------
if [ "$CKPT_IDX" -eq 4 ]; then
    BATCH_SIZE=32
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
else
    BATCH_SIZE=64
fi
# Per-submission override, e.g. for MBPP shards that OOM'd at 64 (T=5/T=7).
if [ -n "${BATCH_SIZE_OVERRIDE:-}" ]; then
    BATCH_SIZE="${BATCH_SIZE_OVERRIDE}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
echo "batch-size: ${BATCH_SIZE} (ckpt_idx=${CKPT_IDX})"

# max-length 2048 matches the models' trained sequence_length. The previous
# default of 1024 truncated contexts to max_length - max_gen_toks, which silently
# cut 8-shot GSM8K prompts in half.
CUDA_VISIBLE_DEVICES=0 python \
    /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_latest_full_math_offline.py \
    --mapping "${MAPPING}" \
    "${TASK_ARGS[@]}" \
    --eval-tag "${EVAL_TAG}" \
    --max-length 2048 \
    --batch-size "${BATCH_SIZE}" \
    "${SHARD_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    "${CHUNK_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
EVAL_EXIT=$?

echo "END TIME: $(date)"
end_time=$(date +%s)
echo "Elapsed: $(awk "BEGIN {printf \"%.2f\", ($end_time - $begin_time)/3600}") hours"

# Sharded results live in <results>/shard_iii_of_NNN/ and must be combined before
# they mean anything:
#   python src/modalities/evaluation/merge_shards.py \
#       <BENCHMARK_ROOT>/<eval_tag>/<run_id>/step_<n>/ --require-complete
# --require-complete refuses to merge a partial set, which would otherwise report
# a score computed over only some of the benchmark's documents.

# Propagate the evaluator's exit code so SLURM does not record COMPLETED for a
# job in which every evaluation failed (see evaluate_acc.sbatch).
exit $EVAL_EXIT
