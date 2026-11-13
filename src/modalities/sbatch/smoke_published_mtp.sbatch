#!/bin/bash
# Smoke test for the published-MTP baselines (DeepSeek-MTP / TOP).
#
# Trains one config from config_files/training/loop_MTP_paper/published_mtp/smoke/ for 40 steps
# (checkpoint and in-training eval every 20). It then reloads the last checkpoint through the
# downstream-eval loader (DCP -> torch -> model from config) and runs a forward pass.
#
#   sbatch --export=ALL,CONFIG=<path/to/smoke/xyz.yaml> src/modalities/sbatch/smoke_published_mtp.sbatch
#
#SBATCH --job-name=smoke_pubmtp
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/pubmtp/smoke/logs/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/pubmtp/smoke/logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --account=aifac_s07_154

set -euo pipefail
# RELOAD_ONLY=1 skips training and runs the reload check on every smoke checkpoint already on disk.
RELOAD_ONLY=${RELOAD_ONLY:-0}
[ "$RELOAD_ONLY" = 1 ] || : "${CONFIG:?set CONFIG to a smoke config path}"
export CXX=g++ CC=gcc TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${SLURM_JOB_ID}  # node-local: avoids the shared-cache race seen before

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities
cd "$WORKING_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /leonardo_work/AIFAC_S07_154/bshomali/conda-envs/modaltities
source ~/export_env_variables.sh

SMOKE_ROOT=/leonardo_scratch/large/userexternal/bshomali/pubmtp/smoke
export WANDB_MODE_M=DISABLED
export HF_HUB_OFFLINE=1  # compute nodes have no internet; the GPT-2 tokenizer is in the HF_HOME cache
mkdir -p "$SMOKE_ROOT/logs"
# The reload goes through the downstream-eval loader, which imports oe_eval: use the OLMES venv
# exactly as evaluate_bpb.sbatch does.
OLMES_PY=/leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/python

if [ "$RELOAD_ONLY" = 1 ]; then
  mapfile -t INFOS < <(find "$SMOKE_ROOT/ckpt" -name last_checkpoint_info.json | sort)
else
  NAME=$(basename "$CONFIG" .yaml)
  export CHECKPOINT_SAVING_PATH=$SMOKE_ROOT/ckpt/${NAME}_${SLURM_JOB_ID}
  mkdir -p "$CHECKPOINT_SAVING_PATH"
  echo "START $(date) $NAME on $(hostname)"
  torchrun --standalone --nnodes=1 --nproc_per_node=4 "$(which modalities)" run --config_file_path "$CONFIG"
  mapfile -t INFOS < <(find "$CHECKPOINT_SAVING_PATH" -name last_checkpoint_info.json)
fi

for INFO in "${INFOS[@]}"; do
CKPT=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['checkpoint_folder_path'])" "$INFO")
RUN=$(basename "$(dirname "$(dirname "$INFO")")")
echo "last checkpoint ($RUN): $CKPT"

"$OLMES_PY" - "$CKPT" "$SMOKE_ROOT/converted/${RUN}_${SLURM_JOB_ID}" <<'EOF'
import sys, torch
from modalities.evaluation.olmes_evaluator import load_modalities_model
ckpt, out_dir = sys.argv[1], sys.argv[2]
model, _, cfg = load_modalities_model(checkpoint_path=ckpt, converted_output_dir=out_dir)
model = model.cuda().eval()
aux = [n for n, _ in model.named_parameters() if n.startswith(("aux_mtp", "aux_top"))]
print(f"reloaded: {sum(p.numel() for p in model.parameters()):,} params, {len(aux)} aux tensors")
aux_type = getattr(model, "aux_mtp_type", None)  # the rebuilt model carries its own setting
assert bool(aux) == bool(aux_type), f"aux_mtp_type={aux_type!r} but {len(aux)} aux tensors after reload"
x = torch.randint(0, 50000, (1, 256), device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model({"input_ids": x})["logits"]
assert torch.isfinite(out["logits"]).all()
keys = [k for k in ("aux_mtp_logits", "aux_top_logits") if k in out]
print("forward ok, aux outputs:", {k: tuple(out[k].shape) for k in keys})
assert bool(keys) == bool(aux_type)
EOF
echo "SMOKE OK $RUN $(date)"
done
