#!/bin/bash
# Task-11 rebuttal, high-throughput variant.
#
# T in {3,7,9} with NO MTP objective (hidden_state_alignment_weight=0, mtp_lambda=0)
# and NO gate (ws_gate_ablation_mode="last_only" => combined_output = h_last exactly),
# run on both data mixes: task11/ = CC+math mix, task11/mathonly/ = Nemotron-CC-Math only.
#
# WHY: `normal` QOS sits at priority 40 behind thousands of pending jobs. `boost_qos_bprod`
# is priority 60 and far less contended, but it will only accept jobs of >= 65 nodes
# (MinTRES node=65, max 256, max walltime 24h). So instead of 12 separate 30-node jobs
# queueing individually, this takes ONE big allocation and fans out internally: the nodes
# are split into lanes of 30, and each lane pulls the next config off a shared work queue
# as it frees up. One queue wait instead of twelve.
#
#   sbatch --nodes=120 train_mtp_loop_paper_task11_bprod.sbatch         # 4 lanes
#   sbatch --nodes=90  train_mtp_loop_paper_task11_bprod.sbatch         # 3 lanes (default)
#   NODES_PER_RUN=30 CONFIG_LIST=/path/to/list.txt sbatch --nodes=120 ...
#
# Lanes are independent srun steps: one crashing does not take the others down.
#SBATCH --job-name=task11_bprod
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=90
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
export DEVICES_PER_NODE=4 OMP_NUM_THREADS=8

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

TASK11_DIR=$WORKING_DIR/config_files/training/loop_MTP_paper/rebuttal/task11
NODES_PER_RUN=${NODES_PER_RUN:-30}
# Hours added to each estimate before deciding a run still fits before the wall.
# Covers rendezvous + torch.compile; lower it only for smoke tests.
STARTUP_PAD_HOURS=${STARTUP_PAD_HOURS:-0.4}
RUNDIR=/leonardo_scratch/large/userexternal/bshomali/task11_bprod/$SLURM_JOB_ID
mkdir -p "$RUNDIR"

# Work queue, longest-first so the tail of the job is short jobs, not a lone 9MTP.
# Third column is the hour estimate used for the "will it finish before the wall?" check.
QUEUE="$RUNDIR/queue.txt"
if [ -n "${CONFIG_LIST:-}" ]; then
  cp "$CONFIG_LIST" "$QUEUE"
else
  cat > "$QUEUE" <<EOF
$TASK11_DIR/9MTP_noAlign_lastOnly.yaml 8.5
$TASK11_DIR/mathonly/9MTP_noAlign_lastOnly.yaml 8.5
$TASK11_DIR/7MTP_noAlign_lastOnly.yaml 6.7
$TASK11_DIR/mathonly/7MTP_noAlign_lastOnly.yaml 6.7
$TASK11_DIR/3MTP_noAlign_lastOnly.yaml 3.75
$TASK11_DIR/mathonly/3MTP_noAlign_lastOnly.yaml 3.75
EOF
fi
LOCK="$RUNDIR/queue.lock"; touch "$LOCK"
RESULTS="$RUNDIR/RESULTS.txt"; : > "$RESULTS"

# Seconds of walltime left in the allocation.
JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'EndTime=\K[^ ]+')" +%s)
remaining() { echo $(( JOB_END - $(date +%s) )); }

# Pop one config atomically. Skips entries that cannot finish before the wall,
# so a lane never burns 30 nodes on a run that is guaranteed to be killed.
pop_config() {
  flock "$LOCK" bash -c '
    q="$1"; rem="$2"; pad="$3"; keep=""; picked=""
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      if [ -z "$picked" ]; then
        est=$(echo "$line" | awk "{print \$2}")
        need=$(awk -v e="$est" -v p="$pad" "BEGIN{printf \"%d\", (e + p) * 3600}")
        if [ "$need" -le "$rem" ]; then picked="$line"; continue; fi
      fi
      keep="$keep$line\n"
    done < "$q"
    printf "%b" "$keep" > "$q"
    echo "$picked"
  ' _ "$QUEUE" "$(remaining)" "$STARTUP_PAD_HOURS"
}

mapfile -t ALL_NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NUM_LANES=$(( ${#ALL_NODES[@]} / NODES_PER_RUN ))
echo "allocation: ${#ALL_NODES[@]} nodes -> $NUM_LANES lanes of $NODES_PER_RUN"
if [ "$NUM_LANES" -lt 1 ]; then echo "ERROR: fewer nodes than NODES_PER_RUN" >&2; exit 1; fi

lane() {
  local lane_id=$1
  local start=$(( lane_id * NODES_PER_RUN ))
  local nodes; nodes=$(IFS=,; echo "${ALL_NODES[*]:start:NODES_PER_RUN}")
  local master="${ALL_NODES[$start]}"

  while :; do
    local entry; entry=$(pop_config)
    [ -z "$entry" ] && { echo "[lane $lane_id] queue empty or no time left ($(remaining)s); done"; return 0; }
    local cfg; cfg=$(echo "$entry" | awk '{print $1}')
    # Qualify the name with the config's parent directory. task11/ and task11/mathonly/ hold the
    # SAME six filenames, so a bare basename made both runs of a given L write to one log file --
    # two concurrent writers truncating and interleaving into it. That destroyed the evidence for
    # the 2026-09-18 CUDA-illegal-access failures (job 58010997) and made RESULTS.txt ambiguous.
    local name; name="$(basename "$(dirname "$cfg")")_$(basename "$cfg" .yaml)"
    local port=$(( 7000 + lane_id * 10 + RANDOM % 10 ))

    echo "[lane $lane_id] START $name on $master (+$((NODES_PER_RUN-1)) nodes), $(remaining)s of walltime left"
    local t0=$(date +%s)
    srun --nodes="$NODES_PER_RUN" --nodelist="$nodes" \
         --ntasks="$NODES_PER_RUN" --ntasks-per-node=1 \
         --gpus-per-node=4 --cpus-per-task=32 --exact \
         torchrun \
           --nnodes="$NODES_PER_RUN" --nproc_per_node=$DEVICES_PER_NODE \
           --rdzv_backend=c10d --rdzv_endpoint="$master:$port" \
           --rdzv_id="${SLURM_JOB_ID}_${lane_id}_${port}" \
           --rdzv_conf=join_timeout=1800,last_call_timeout=60 \
           $(which modalities) run --config_file_path "$cfg" \
      > "$RUNDIR/${name}.log" 2>&1
    local rc=$?
    local t1=$(date +%s)
    flock "$LOCK" bash -c "echo 'RESULT $name lane=$lane_id exit=$rc hours='\$(awk \"BEGIN{printf \\\"%.2f\\\", $((t1-t0))/3600}\") >> '$RESULTS'"
    echo "[lane $lane_id] DONE $name exit=$rc after $(( (t1-t0)/60 )) min"
  done
}

echo "START TIME: $(date)"
for (( l=0; l<NUM_LANES; l++ )); do lane "$l" & done
wait
echo "END TIME: $(date)"
echo "=== ALL LANES FINISHED ==="
cat "$RESULTS"
echo "--- unclaimed configs (resubmit these) ---"
cat "$QUEUE"
