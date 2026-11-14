#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-diag2
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
for F in 1 2 3 4; do
  OUT=outputs/diag2/ncct_seed0_fold${F}
  [ -s "$OUT/oof_predictions.parquet" ] && continue
  $PY -u scripts/vad_research/train_ncct_fold.py --fold $F --data-seed 0 \
    --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --pretrain-path /root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse \
    --out-dir $OUT --steps 1600 --sup-steps 96 --device cuda >> outputs/diag2/ncct_seed0_rest.log 2>&1
  echo "FOLD $F DONE $(date +%H:%M)" >> outputs/diag2/ncct_seed0_rest.log
done
echo ALL_DONE >> outputs/diag2/ncct_seed0_rest.log
