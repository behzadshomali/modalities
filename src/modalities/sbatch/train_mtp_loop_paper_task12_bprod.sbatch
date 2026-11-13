#!/bin/bash
# Task-12: seed reruns of the two *expert* (Nemotron-CC-Math only) LoopMTP models.
#
#   L=3, sampler seed 540   -> rebuttal/task12/3MTP_expert_seed540.yaml
#   L=5, sampler seed 3812  -> rebuttal/task12/5MTP_expert_seed3812.yaml
#
# Both are byte-identical to the tuned expert configs in the repo root except for the
# resumable_distributed_sampler seed and a SEED<N>_ prefix on the W&B experiment_id
# (same convention as config_files/training/loop_MTP_paper/multiple_seeds/).
#
# Same fan-out trick as task11: boost_qos_bprod is priority 60 (vs 40 for normal) but has
# MinTRES node=65, so a 30-node run cannot use it directly. Take one >=65-node allocation
# and split it into 30-node lanes that pull from a shared work queue.
#
#   sbatch --nodes=65 train_mtp_loop_paper_task12_bprod.sbatch     # 2 lanes (default)
#   NODES_PER_RUN=30 CONFIG_LIST=/path/to/list.txt sbatch --nodes=65 ...
#
# Lanes are independent srun steps: one crashing does not take the other down.
#SBATCH --job-name=task12_expert_seeds
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/%x-%j.err
#SBATCH --gpus-per-node=4
#SBATCH --nodes=65
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=10:00:00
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

TASK12_DIR=$WORKING_DIR/config_files/training/loop_MTP_paper/rebuttal/task12
NODES_PER_RUN=${NODES_PER_RUN:-30}
# Hours added to each estimate before deciding a run still fits before the wall.
# Covers rendezvous + torch.compile; lower it only for smoke tests.
STARTUP_PAD_HOURS=${STARTUP_PAD_HOURS:-0.4}
RUNDIR=/leonardo_scratch/large/userexternal/bshomali/task12_bprod/$SLURM_JOB_ID
mkdir -p "$RUNDIR"

# Work queue, longest-first. Third column is the hour estimate used for the
# "will it finish before the wall?" check (measured 30-node walltimes: 3MTP ~3.0h, 5MTP ~4.0h).
QUEUE="$RUNDIR/queue.txt"
if [ -n "${CONFIG_LIST:-}" ]; then
  cp "$CONFIG_LIST" "$QUEUE"
else
  cat > "$QUEUE" <<EOF
$TASK12_DIR/5MTP_expert_seed3812.yaml 4.5
$TASK12_DIR/3MTP_expert_seed540.yaml 3.5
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
    # Qualify with the parent directory, as in task11: sibling config dirs reuse the same
    # basenames, and two lanes writing one log file interleave and destroy the evidence.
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
