#!/bin/bash
# RankUp-3D-adapt at 500 labels on the dev3 units (same adaptation as 250/1000 runs).
set -u
GLOBAL_ASSETS=${SSR_ASSETS:-/root/autodl-tmp/rankup_project}
mkdir -p "$GLOBAL_ASSETS/locks"
exec 8>"$GLOBAL_ASSETS/locks/gpu0.lock"
flock 8
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
OUT=$A/m1_ablation/rankup_b500
mkdir -p "$OUT" "$A/m1_ablation/locks"
LOG=$A/m1_ablation/rankup_b500.log
exec 9>"$A/m1_ablation/locks/rankup_b500.lock"
if ! flock -n 9; then echo "rankup b500 already running"; exit 3; fi
FAILED=0
{
  for unit in "0 1" "1 2" "2 3"; do
    set -- $unit; s=$1; f=$2
    d=$OUT/rankup3d_s${s}_f${f}
    if "$PY" "$REPO/tools/lb250_status.py" run --budget 500 --protocol v1 --seed "$s" --fold "$f" --arm rankup3d --run-dir "$d" --quiet; then
      echo "SKIP s$s f$f"; continue
    fi
    rm -rf "$d"
    "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 500 --protocol v1 --seed "$s" --fold "$f" --out "$d" \
      > "$d.log" 2>&1 || { echo "FAIL s$s f$f"; FAILED=$((FAILED+1)); continue; }
    echo "DONE s$s f$f"
  done
  echo "=== RANKUP B500 DONE failed=$FAILED"
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
