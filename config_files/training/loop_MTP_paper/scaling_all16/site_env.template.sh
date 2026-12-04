# Site environment for src/modalities/sbatch/train_all16_scaling_portable.sbatch.
# Copy to site_env.sh (outside git, or keep it untracked), fill in every <...>, and pass its
# absolute path as ALL16_SITE_ENV when submitting. The launcher sources this file on every node
# before training and refuses to start if one of the required variables is empty.

# Repository checkout on this cluster (same commit as the configs).
export WORKING_DIR=<abs path to modalities checkout>

# Python environment with modalities installed (`pip install -e .` in WORKING_DIR).
# Use whichever activation this cluster needs, for example:
#   module load <cuda / nccl / python modules>
#   source <abs path to venv>/bin/activate
<activate the environment here>

# Packed training/eval data. Must contain the 7 Nemotron-CC-highQuality-sampled_data_part_*.pbin
# files (DATA_DIR_CC) and the 2 Nemotron-CC-Math-v1_train_4plus_*.pbin files (DATA_DIR_MATH)
# listed in HANDOFF.md, byte-identical to the Leonardo copies.
export DATA_DIR_CC=<abs path>
export DATA_DIR_MATH=<abs path>

# One sub-folder per experiment id is created here. Each run keeps its 3 most recent checkpoints
# (model + optimizer state, roughly 10 GB each at 1B), so plan for ~300 GB for all 9 runs.
export CHECKPOINT_SAVING_PATH=<abs path>

# W&B. Compute nodes without internet: OFFLINE, then `wandb sync` from a login node.
# The value must be upper case (it is parsed into the WandbMode enum).
export WANDB_MODE_M=OFFLINE
export WANDB_PATH_M=<abs path for offline wandb runs>

# Hugging Face: keep everything offline on compute nodes.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# --- Evaluation: BPB, accuracy, perplexity (src/modalities/sbatch/evaluate_all16_portable.sbatch) ---
# venv built from the OLMES clone copied from Leonardo (it defines the modalities:base_easy:*
# task suites), with this repo also installed into it (`pip install -e $WORKING_DIR`).
export OLMES_VENV=<abs path to olmes/.venv>
# The accuracy script puts this OLMES source tree first on sys.path. On Leonardo it was the
# in-tree clone <repo>/olmes; copy it to the same place.
export EVAL_OLMES_SRC=$WORKING_DIR/olmes
# Copy of Leonardo's HF_cache (the benchmark datasets); evaluation runs fully offline.
export EVAL_HF_CACHE=<abs path>
# Where the evaluator looks for <experiment id>/<checkpoint>; normally the training checkpoints.
export EVAL_CHECKPOINTS_ROOT=$CHECKPOINT_SAVING_PATH
# Per-run eval outputs (<run_id>/step_<N>/all_results.json); also act as the result cache.
# BPB and accuracy MUST use different roots: both write all_results.json under the same run id.
export EVAL_BENCHMARK_ROOT=<abs path>/benchmarks_bpb
export EVAL_ACC_BENCHMARK_ROOT=<abs path>/benchmarks_acc
# Perplexity: the two cached 5M-token buffers copied from Leonardo, and where the logs go.
export PPL_TOKEN_CACHE_DIR=<abs path containing fwedu_sample-10BT_n5000000_seed42.npy and openwebtext_n5000000_seed42.npy>
export PPL_LOG_DIR=<abs path>/ppl_logs
# Offline W&B runs of the evaluations (project loop_MTP_paper_evals).
export EVAL_WANDB_OFFLINE_DIR=<abs path>

# Interconnect. Leonardo used the settings below; set what this cluster's docs recommend
# (interface name, IB timeouts). Wrong values show up as NCCL init hangs at the first collective.
# export NCCL_SOCKET_IFNAME=ib0
# export GLOO_SOCKET_IFNAME=ib0
# export NCCL_IB_TIMEOUT=50
# export NCCL_IB_RETRY_CNT=10
# export UCX_RC_TIMEOUT=4s
