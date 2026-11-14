#!/bin/bash
set -u
cd /hy-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
export OMP_NUM_THREADS=8
PY=/hy-tmp/rankup_project/envs/rankup/bin/python
for F in 1 2 3 4; do
  OUT=outputs/rankup_m1/dda_seed0_fold${F}
  [ -s "$OUT/sup_predictions.parquet" ] && continue
  rm -rf $OUT
  $PY -u scripts/vad_research/train_drill_vad.py --fold $F --data-seed 0 \
    --manifest /hy-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --out-dir $OUT --steps 1600 --batch-size 64 --ulb-batch-size 32 >> outputs/rankup_m1/dda_rest.log 2>&1
  echo "fold$F done $(date +%H:%M)" >> outputs/rankup_m1/dda_rest.log
done
echo ALL_DONE >> outputs/rankup_m1/dda_done.log
