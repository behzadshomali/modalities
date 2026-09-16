#!/bin/bash
# LOG_DIR="$(dirname "$0")"

conda activate /leonardo_work/EUHPC_D21_101/bshomali/conda-envs/modaltities  

# LOG_DIR="/leonardo_scratch/large/userexternal/bshomali/loopformer_baseline_fixGA/logs"
LOG_DIR="/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/mtp_loop_paper/"

# grep -h "wandb sync" "$LOG_DIR"/3mtp_each_loop_sweep-47851032_*.out \
#   | sed 's/\x1b\[[0-9;]*m//g' \
#   | sed 's/^wandb: //' \
#   | sort -u \
#   | while read -r cmd; do
#     #   echo "Running: $cmd"
#       $cmd
#   done


# (for d in /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/wandb/offline-run-*; do
# (for d in /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final/wandb/offline-run-*; do
(for d in /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260*; do
    echo "Syncing $d"
    wandb sync "$d"
done) #&

# sleep 5;

# (for d in /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final/wandb/offline-run-*; do
#     echo "Syncing $d"
#     wandb sync "$d"
# done) 

# wait