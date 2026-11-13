#!/bin/bash
#SBATCH --job-name=loopmtp_watchdog
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/logs/loop_MTP_paper_large_scale/watchdog-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/logs/loop_MTP_paper_large_scale/watchdog-%j.out
#SBATCH --partition=lrd_all_serial
#SBATCH --account=aifac_s07_154
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=03:55:00
#
# Periodically nudges the loop_MTP_paper large-scale runs back to life.
# crontab is not permitted for this account, so this runs as a tiny serial SLURM job
# that re-submits itself before its 4h walltime. One CPU, no GPU.
#
#   start:  sbatch src/modalities/sbatch/loopmtp_watchdog.sbatch
#   stop :  scancel -n loopmtp_watchdog     (do this before it resubmits, or it comes back)
#
# The pass itself is in loopmtp_watchdog.sh and is safe to run by hand at any time.

WATCHDOG=/leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/sbatch/loopmtp_watchdog.sh
SELF=/leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/sbatch/loopmtp_watchdog.sbatch
INTERVAL=900          # 15 min between passes
PASSES=15             # 15 x 15 min = 3h45m, leaving 10 min of slack before walltime

echo "=== watchdog $SLURM_JOB_ID started $(date) ==="

for n in $(seq 1 $PASSES); do
  echo "--- pass $n/$PASSES"
  bash "$WATCHDOG"
  [ "$n" -lt "$PASSES" ] && sleep "$INTERVAL"
done

# Hand over to a fresh instance. Do this last so a failure here is visible in the log
# rather than silently ending the chain.
echo "=== resubmitting watchdog $(date) ==="
sbatch "$SELF"
echo "=== watchdog $SLURM_JOB_ID done $(date) ==="
