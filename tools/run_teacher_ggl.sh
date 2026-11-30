#!/bin/bash
set -u
R=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
OUT=$A/m1_hdt_gate/teachers_targets; mkdir -p "$OUT"
LOG=$A/m1_hdt_runs/teacher_ggl.log
{
for unit in "0 1" "1 2" "2 3"; do set -- $unit; s=$1; f=$2
  for j in 0 1 2 3; do
    o=$OUT/ggl_s${s}_f${f}_j${j}.npz
    [ -f "$o" ] && continue
    echo "--- $(date) ggl s$s f$f j$j"
    "$PY" "$R/src/hdtm/train_teacher_hist.py" --seed "$s" --fold "$f" --j "$j" --target ggl --out "$o" \
      > "${o%.npz}.log" 2>&1 || echo "FAIL ggl $s $f $j"
  done
done
echo "=== $(date) GGL DONE"
} >> "$LOG" 2>&1
