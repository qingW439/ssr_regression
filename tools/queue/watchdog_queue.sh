#!/bin/bash
# Restart-on-death watchdog: only acts when the queue process is gone.
cd /root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1
LOG=/root/autodl-tmp/rankup_project/matched/logs_250_1000/queue.log
for i in $(seq 1 3000); do
  n1=$(find /root/autodl-tmp/rankup_project/matched/formal/lb250 /root/autodl-tmp/rankup_project/matched/formal/lb1000 -name result.json 2>/dev/null | wc -l)
  n2=$(ls /root/autodl-tmp/rankup_project/m1_clean_final/formal/lb1000/init-uvr_clean/target-gauss/students/hpl_s*_f*/result.json 2>/dev/null | wc -l)
  n=$((n1+n2))
  if [ "$n" -ge 135 ]; then
    echo "[WATCHDOG] all done n=$n $(date +%T)" >> "$LOG"
    exit 0
  fi
  if ! pgrep -f 'bash tools/queue/run_compare_250_1000.sh' >/dev/null 2>&1; then
    echo "[WATCHDOG] queue dead n=$n, restarting $(date +%T)" >> "$LOG"
    bash tools/queue/run_compare_250_1000.sh >> "$LOG" 2>&1
  fi
  sleep 60
done
