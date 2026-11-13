#!/bin/bash
# Runs the queued downstream evaluations inside ONE bprod allocation.
#
# WHY: the eval jobs are 1-node and bprod will not accept a job under 65 nodes
# (MinTRES node=65), so they cannot be submitted to bprod individually. On `normal`
# they sat 23h without starting -- AGE is ~2% of priority and the partition queue grows
# faster than they age. This takes one bprod allocation (priority 60) and fans the
# evaluations out across its nodes, one per node, exactly like the training lane driver.
#
# Each evaluation is a single-process, single-node `python` call -- no torchrun, no
# distributed setup -- so a lane is just `srun --nodes=1 ... python <evaluator>`.
#
#   EVAL_LIST=/path/to/list.txt sbatch evaluate_bprod_fanout.sbatch
#
# List format, one per line:  acc|FOLDER:RUN_ID|label
#                             bpb|FOLDER:RUN_ID|label
#                             expert|FOLDER:RUN_ID|label
#SBATCH --job-name=eval_bprod_fanout
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=65
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0

export CXX=g++ CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50 UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0 NCCL_IB_RETRY_CNT=10
export DEVICES_PER_NODE=1 OMP_NUM_THREADS=8

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR
source $(conda info --base)/etc/profile.d/conda.sh
source /leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/activate
source ~/export_env_variables.sh
PY=$(which python)
EVDIR=$WORKING_DIR/src/modalities/evaluation

RUNDIR=/leonardo_scratch/large/userexternal/bshomali/eval_bprod/$SLURM_JOB_ID
mkdir -p "$RUNDIR"
QUEUE="$RUNDIR/queue.txt"
cp "${EVAL_LIST:?EVAL_LIST must be set}" "$QUEUE"
LOCK="$RUNDIR/queue.lock"; touch "$LOCK"
RESULTS="$RUNDIR/RESULTS.txt"; : > "$RESULTS"

JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'EndTime=\K[^ ]+')" +%s)
remaining() { echo $(( JOB_END - $(date +%s) )); }

# Pop one entry atomically.
#
# The `mv` must NOT be chained to the grep with &&. When the entry being removed is the
# last line, `grep -vxF` writes nothing and exits 1, so a chained mv never runs, the
# entry stays in the queue, and every lane re-pops it forever. Run the removal
# unconditionally and tolerate the empty-output exit status.
pop() {
  flock "$LOCK" bash -c '
    q="$1"
    line=$(grep -m1 -vE "^\s*(#|$)" "$q" 2>/dev/null)
    if [ -n "$line" ]; then
      grep -vxF "$line" "$q" > "$q.tmp" 2>/dev/null || true
      mv "$q.tmp" "$q"
    fi
    echo "$line"
  ' _ "$QUEUE"
}

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "allocation: ${#NODES[@]} nodes; $(grep -cvE '^\s*(#|$)' "$QUEUE") evaluations queued"
echo "START TIME: $(date)"

lane() {
  local id=$1 node="${NODES[$1]}"
  while :; do
    local entry; entry=$(pop)
    [ -z "$entry" ] && { echo "[lane $id] queue empty; done"; return 0; }
    local kind mapping label
    IFS='|' read -r kind mapping label <<< "$entry"
    # Leave at least 30 min of slack; an eval killed mid-chunk still leaves usable chunks.
    if [ "$(remaining)" -lt 1800 ]; then
      echo "[lane $id] no time left for $label ($kind); returning it to the queue"
      flock "$LOCK" bash -c "echo '$entry' >> '$QUEUE'"
      return 0
    fi
    local t0=$(date +%s) rc=0
    echo "[lane $id] START $kind $label on $node"
    case "$kind" in
      acc)
        srun --nodes=1 --nodelist="$node" --ntasks=1 --gpus-per-node=2 --cpus-per-task=32 --exact \
          "$PY" "$EVDIR/eval_latest_full_math_offline.py" --mapping "$mapping" \
          > "$RUNDIR/acc_${label//\//_}.log" 2>&1 || rc=$?
        ;;
      bpb)
        srun --nodes=1 --nodelist="$node" --ntasks=1 --gpus-per-node=1 --cpus-per-task=32 --exact \
          "$PY" "$EVDIR/write_to_wandb_offline.py" --mapping "$mapping" --last-only \
          > "$RUNDIR/bpb_${label//\//_}.log" 2>&1 || rc=$?
        ;;
      expert)
        srun --nodes=1 --nodelist="$node" --ntasks=1 --gpus-per-node=1 --cpus-per-task=32 --exact \
          "$PY" "$EVDIR/eval_latest_full_math_offline.py" --mapping "$mapping" \
          --training-project "nemotron_MATH_PartialMTP_Gating" --eval-tag "expert_math" \
          --tasks "modalities:base_easy:math_bpb" --tasks "modalities::math_ac" \
          --tasks "modalities:base_easy:code_bpb" --tasks "modalities:base_easy:qa_bpb" \
          > "$RUNDIR/expert_${label//\//_}.log" 2>&1 || rc=$?
        ;;
      *) echo "[lane $id] UNKNOWN kind '$kind' for $label; skipping"; continue ;;
    esac
    local mins=$(( ($(date +%s)-t0)/60 ))
    flock "$LOCK" bash -c "echo 'RESULT $kind $label lane=$id exit=$rc minutes=$mins' >> '$RESULTS'"
    echo "[lane $id] DONE $kind $label exit=$rc after $mins min"
  done
}

for (( l=0; l<${#NODES[@]}; l++ )); do lane "$l" & done
wait
echo "END TIME: $(date)"
echo "=== ALL LANES FINISHED ==="
sort "$RESULTS"
echo "--- failures ---"; grep -v "exit=0" "$RESULTS" || echo "(none)"
echo "--- unclaimed ---"; grep -cvE '^\s*(#|$)' "$QUEUE" || true
