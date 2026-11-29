#!/bin/bash
set -u
R=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
LOG=$A/m1_hdt_runs/pmixstep.log
{
echo "=== $(date) start"
out=$A/m1_hdt_runs/frontf_s0_f1
if [ ! -f "$out/readout.pth" ]; then
  echo "--- $(date) framework-front s0f1"
  "$PY" "$R/src/hdtm/train_pmix.py" --seed 0 --fold 1 --schedule front --out-dir "$out" > "$out.log" 2>&1 || echo "FRONTF FAIL"
fi
for unit in "0 1" "1 2" "2 3"; do set -- $unit
  out=$A/m1_hdt_runs/pmixstep_s$1_f$2
  [ -f "$out/readout.pth" ] && { echo "SKIP $unit"; continue; }
  echo "--- $(date) P-Mix-Step s$1 f$2"
  mkdir -p "$out"
  "$PY" "$R/src/hdtm/train_pmix.py" --seed "$1" --fold "$2" --schedule interleaved --out-dir "$out" \
    > "$out.log" 2>&1 || { echo "PMIXSTEP FAIL $unit"; continue; }
  echo "DONE s$1 f$2 $(date)"
done
echo "=== $(date) ALL DONE"
} >> "$LOG" 2>&1
