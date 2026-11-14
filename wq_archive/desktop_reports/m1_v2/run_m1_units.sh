#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python

run_one() {
  arm=$1; seed=$2; fold=$3
  out=m1_v2_runs/m1/${arm}_s${seed}_f${fold}
  if [ -f "$out/oof_predictions.parquet" ]; then echo "SKIP $arm $seed $fold"; return 0; fi
  if [ -f "$out/base.pth" ]; then rm -rf "$out"; fi
  log="m1_v2_runs/m1/${arm}_s${seed}_f${fold}.log"
  mkdir -p "$(dirname "$out")"
  echo "START $arm $seed $fold $(date +%H:%M:%S)"
  $PY m1_v2/train_m1.py --arm "$arm" --seed "$seed" --fold "$fold" \
    --targets "m1_v2_assets/targets/B_s${seed}_f${fold}.npz" \
    --out-dir "$out" --steps 3200 --batch-size 16 --lr 1e-5 --weight-decay 5e-4 \
    --layer-decay 0.75 --lambda-u 0.25 --readout-steps 96 --device cuda > "$log" 2>&1
  rc=$?
  echo "DONE $arm $seed $fold rc=$rc $(date +%H:%M:%S)"
  return $rc
}
export -f run_one
export PY

emit_units() {
  for f in 0 1; do
    for arm in off raw direct graph perm; do echo "$arm 0 $f"; done
  done
}
emit_units | xargs -n 3 -P 3 bash -c 'run_one "$@"' _
