#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
TRAIN=Semi-Supervised-Regression-rankup-m1/scripts/vad_research/train_rankup_official.py

run_one() {
  phase=$1; seed=$2; fold=$3; j=$4
  out=m1_v2_runs/xfit/${phase}_s${seed}_f${fold}/j${j}
  if [ -f "$out/base.pth" ] && [ -f "m1_v2_assets/xfit/${phase}_s${seed}_f${fold}_j${j}.npz" ]; then
    echo "SKIP $phase $seed $fold $j"; return 0
  fi
  mkdir -p "$(dirname "$out")"
  log="${out}.log"
  echo "START $phase $seed $fold $j $(date +%H:%M:%S)"
  $PY "$TRAIN" --fold $fold --data-seed $seed --arm b2 \
    --manifest m1_v2_assets/splits/${phase}_s${seed}_f${fold}/manifest_j${j}.json \
    --out-dir "$out" --steps 3200 --batch-size 16 --lr 1e-5 --weight-decay 5e-4 \
    --layer-decay 0.75 --device cuda > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "FAIL train $phase $seed $fold $j rc=$rc"; return $rc; fi
  $PY m1_v2/xfit_predict.py --phase $phase --seed $seed --fold $fold --j $j \
    --base "$out/base.pth" --out "m1_v2_assets/xfit/${phase}_s${seed}_f${fold}_j${j}.npz" \
    >> "$log" 2>&1
  rc=$?
  echo "DONE $phase $seed $fold $j rc=$rc $(date +%H:%M:%S)"
  return $rc
}
export -f run_one
export PY TRAIN

# Phase A seed0 folds 0,1 (all 4 j); Phase B seed0 folds 0,1 (all 4 j)
emit_units() {
  for f in 0 1; do
    for j in 0 1 2 3; do echo "A 0 $f $j"; done
  done
  for f in 0 1; do
    for j in 0 1 2 3; do echo "B 0 $f $j"; done
  done
}
emit_units | xargs -n 4 -P 4 bash -c 'run_one "$@"' _
