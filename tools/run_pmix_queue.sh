#!/bin/bash
set -u
R=/root/autodl-tmp/rankup_project/ssr_regression
LOG=/root/autodl-tmp/rankup_project/m1_hdt_runs/pmix.log
{
echo "=== $(date) start"
bash $R/tools/run_pmix.sh front 0 1
echo "FRONT s0f1 done $(date)"
for unit in "0 1" "1 2" "2 3"; do set -- $unit
  [ -f "/root/autodl-tmp/rankup_project/m1_hdt_runs/pmix_s$1_f$2/readout.pth" ] && { echo "SKIP pmix $1 $2"; continue; }
  bash $R/tools/run_pmix.sh interleaved "$1" "$2"
  echo "PMIX s$1 f$2 done $(date)"
done
echo "=== $(date) ALL DONE"
} >> "$LOG" 2>&1
