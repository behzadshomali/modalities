#!/bin/bash
# One watchdog pass over the loop_MTP_paper large-scale runs.
#
# It covers the two ways these runs die that the training sbatch itself cannot handle:
#
#   1. SLURM puts the job in `launch_failed_requeued_held` after a failed step launch.
#      The training script never runs in that case -- SLURM holds the job before it
#      starts -- so only something outside the job can clear it. This cost 2 days of
#      silence on 5MTP and 5MTP_wohidden on 2026-08-29.
#   2. The in-job crash-requeue guard refuses a third attempt ("needs a human") after a
#      crash that made no progress. Correct behaviour, but it leaves the run dead.
#
# Safe to run repeatedly and by hand: every action is guarded, so a genuinely broken run
# is touched at most once per checkpoint advance.

set -uo pipefail

REPO=/leonardo_work/AIFAC_S07_154/bshomali/modalities
SBATCH="$REPO/src/modalities/sbatch/train_mtp_loop_paper_large_scale.sbatch"
CKPT=/leonardo_scratch/large/userexternal/bshomali/checkpoints
LOGDIR=/leonardo_scratch/large/userexternal/bshomali/logs/loop_MTP_paper_large_scale
JOBNAME=loopmtp_large

# index -> experiment id, matching EXPERIMENT_ID in the training sbatch
EIDS=(large_5MTP_27B large_5MTP_wohidden_27B large_7MTP_27B large_7MTP_wohidden_27B large_BASELINE_952M_27B)

log() { echo "$(date '+%F %T') $*"; }

# Set DRY_RUN=1 to print what would happen without touching the queue or any guard file.
DRY_RUN=${DRY_RUN:-0}
run() {  # run <description> -- <command...>
  if [ "$DRY_RUN" = "1" ]; then echo "  [dry-run] would: $*"; return 0; fi
  "$@"
}

# --- 1. release anything SLURM has put on hold -------------------------------------
while read -r jid reason; do
  [ -z "${jid:-}" ] && continue
  case "$reason" in
    *launch_failed_requeued_held*|*JobHeldUser*|*JobHeldAdmin*)
      if run scontrol release "$jid" 2>/dev/null; then
        log "RELEASED held job $jid ($reason)"
      else
        log "ERROR: could not release $jid ($reason)"
      fi
      ;;
  esac
done < <(squeue -u "$USER" -n "$JOBNAME" -h -r -o "%i %r")

# --- 2. resubmit runs that are stalled with nothing watching them ------------------
# -r expands array jobs to one element per line, so "%i" is always <jobid>_<index>.
active=" $(squeue -u "$USER" -n "$JOBNAME" -h -r -o "%i" | sed 's/.*_//' | tr '\n' ' ') "

for i in "${!EIDS[@]}"; do
  eid=${EIDS[$i]}

  # already queued or running
  case "$active" in *" $i "*) continue ;; esac

  # Finished? Use the "Training done" marker, NOT the checkpoint step: the last
  # checkpoint lands on the 500-step grid (the finished baseline stopped at 52000 of
  # 52220), so a step comparison would resubmit a completed run onto 32 nodes.
  if grep -lq "Training done" "$LOGDIR"/"$JOBNAME"-*_"$i".out 2>/dev/null; then
    continue
  fi

  info="$CKPT/$eid/last_checkpoint_info.json"
  if [ ! -f "$info" ]; then
    log "index $i ($eid) has no checkpoint yet and is not queued -- leaving it alone"
    continue
  fi
  step=$(sed -n 's/.*seen_steps_\([0-9]*\).*/\1/p' "$info")
  step=${step:-0}

  # The watchdog's own progress guard, mirroring the one in the training sbatch:
  # intervene only if the checkpoint advanced since our last resubmit. Without this we
  # would clear the in-job guard forever and resubmit a broken run endlessly.
  guard="$CKPT/$eid/.watchdog_last_resubmit_step"
  last=$(cat "$guard" 2>/dev/null || echo -1)
  if [ "$step" -le "$last" ]; then
    log "index $i ($eid) stalled at step $step with no progress since the last resubmit ($last) -- NOT resubmitting, needs a human"
    continue
  fi

  if [ "$DRY_RUN" = "1" ]; then
    echo "  [dry-run] would: record watchdog guard $step, clear the in-job guard, sbatch --array=$i"
    continue
  fi
  echo "$step" > "$guard"
  rm -f "$CKPT/$eid/.last_crash_requeue_step"   # give the in-job guard a fresh budget
  if (cd "$REPO" && sbatch --array="$i" "$SBATCH"); then
    log "RESUBMITTED index $i ($eid) from step $step"
  else
    log "ERROR: sbatch failed for index $i ($eid)"
  fi
done
