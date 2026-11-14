#!/bin/bash
# CDCH FIX1: matched ctrl then res, seed0/fold0, B2 recipe + 96-step readout.
set -euo pipefail
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
OUT=outputs/rankup_m1/cdch_fix1
MAN=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
mkdir -p "$OUT/logs" "$OUT/ctrl" "$OUT/res"
for arm in ctrl res; do
  "$PY" -u scripts/vad_research/train_cdch_fix1.py \
    --arm "$arm" --fold 0 --data-seed 0 \
    --manifest "$MAN" --data-root "$DATA" --pretrain-path "$PRE" \
    --out-dir "$OUT/$arm" \
    --steps 1600 --readout-steps 96 \
    --batch-size 64 --readout-batch-size 16 \
    --lr 1e-4 --readout-lr 5e-6 --weight-decay 0.01 --dropout 0.1 \
    --seed 0 > "$OUT/logs/$arm.log" 2>&1
  echo "$arm done $(date -Is)" >> "$OUT/logs/progress.log"
done
date -Is > "$OUT/RUN_DONE"
echo "ALL DONE $(date -Is)"
