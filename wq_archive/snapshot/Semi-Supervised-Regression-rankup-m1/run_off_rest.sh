#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
for ARM in b2 b3; do
  case $ARM in b2) PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse;; b3) PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse;; esac
  for F in 1 2 3 4; do
    OUT=outputs/rankup_m1/off_${ARM}_seed0_fold${F}
    [ -s "$OUT/sup96/oof_predictions.parquet" ] && continue
    $PY -u scripts/vad_research/train_rankup_official.py --fold $F --data-seed 0 --arm $ARM \
      --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
      --out-dir $OUT --steps 3200 --batch-size 16 --lr 1e-5 --device cuda >> outputs/rankup_m1/official_rest.log 2>&1
    $PY -u /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/train_oof_fold.py \
      --fold $F --data-seed 0 --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
      --data-root /root/autodl-tmp/rankup_project/data/emobank_processed --pretrain-path $PRE \
      --out-dir $OUT/sup96 --device cuda --init-ckpt $OUT/base.pth \
      --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 >> outputs/rankup_m1/official_rest.log 2>&1
    rm -f $OUT/base.pth
    echo "$ARM fold$F DONE $(date +%H:%M)" >> outputs/rankup_m1/official_rest.log
  done
done
echo ALL_DONE >> outputs/rankup_m1/official_rest_done.log
