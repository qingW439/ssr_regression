#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python

run_one() {
  arm=$1; seed=$2; fold=$3
  out=m1_v2_runs/m1/${arm}_s${seed}_f${fold}
  if [ -f "$out/oof_predictions.parquet" ]; then echo "SKIP $arm $seed $fold"; return 0; fi
  if [ -d "$out" ]; then rm -rf "$out"; fi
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
  for s in 0 1 2; do
    for f in 0 1 2 3 4; do
      for arm in off raw direct graph; do echo "$arm $s $f"; done
    done
  done
}
emit_units | xargs -n 3 -P 4 bash -c 'run_one "$@"' _
