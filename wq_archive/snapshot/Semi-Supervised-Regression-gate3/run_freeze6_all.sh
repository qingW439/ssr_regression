#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gate3
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
for F in 1 2 3 4; do
  OUT=outputs/gate3/freeze6_seed0_fold${F}
  [ -s "$OUT/oof_predictions.parquet" ] && continue
  $PY -u scripts/vad_research/train_freeze_fold.py --fold $F --data-seed 0 \
    --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --pretrain-path /root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse \
    --out-dir $OUT --freeze-until 6 --freeze-embeddings --device cuda >> outputs/gate3/freeze6_all.log 2>&1
  echo "FOLD $F DONE $(date +%H:%M)" >> outputs/gate3/freeze6_all.log
done
echo ALL_DONE >> outputs/gate3/freeze6_all.log
