#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gate3
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
for N in 6 9; do
  OUT=outputs/gate3/freeze${N}_seed0_fold0
  [ -s "$OUT/oof_predictions.parquet" ] && continue
  $PY -u scripts/vad_research/train_freeze_fold.py --fold 0 --data-seed 0 \
    --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --pretrain-path /root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse \
    --out-dir $OUT --freeze-until $N --freeze-embeddings --device cuda >> outputs/gate3/freeze.log 2>&1
  echo "FREEZE $N DONE $(date +%H:%M)" >> outputs/gate3/freeze.log
done
echo ALL_DONE >> outputs/gate3/freeze.log
