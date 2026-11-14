#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project
SCHED_PID="${1:-42402}"
LOG="m1_v2_runs/resume_watch.log"
echo "[$(date '+%F %T')] watchdog start; waiting for scheduler PID $SCHED_PID" >> "$LOG"
while kill -0 "$SCHED_PID" 2>/dev/null; do
  sleep 30
done
echo "[$(date '+%F %T')] scheduler $SCHED_PID exited; checking missing units" >> "$LOG"
missing=0
for a in off raw direct graph; do
  for s in 0 1 2; do
    for f in 0 1 2 3 4; do
      if [ ! -f "m1_v2_runs/m1/${a}_s${s}_f${f}/oof_predictions.parquet" ]; then
        missing=$((missing+1))
        echo "MISSING $a $s $f" >> "$LOG"
      fi
    done
  done
done
echo "[$(date '+%F %T')] missing=$missing" >> "$LOG"
if [ "$missing" -gt 0 ]; then
  echo "[$(date '+%F %T')] starting idempotent resume run_m1_formal.sh" >> "$LOG"
  exec bash m1_v2/run_m1_formal.sh >> "$LOG" 2>&1
fi
echo "[$(date '+%F %T')] all 60 units present; watchdog exit" >> "$LOG"
