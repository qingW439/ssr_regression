#!/bin/bash
# Stage-5 candidate 1 (PLQ): pseudo-label quantity control on the strong base.
# Pre-registered grid m in {500, 1500, 4000}; everything else identical to E2 (JACF).
# Screening on seed0 x 5 folds first; only if a point beats E1 does it go to 3 seeds.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }

for S in $SEEDS; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    ROOT=outputs/strong_b1600/seed${S}_fold${F}
    REGEN=$ROOT/base_regen
    if [ ! -f "$REGEN/base.pth" ]; then
      echo "REGEN base seed$S fold$F $(date +%H:%M:%S)" >> outputs/auto_search/logs/stage5_regen.log
      $PY scripts/vad_research/audit_sup_recipe_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir "$REGEN" --steps 1600 --lr 1e-4 \
        --batch-size 64 --device cuda --save-ckpt \
        >> outputs/auto_search/logs/stage5_regen.log 2>&1
    fi
    if [ ! -f "$REGEN/base.pth" ]; then echo "REGEN FAILED $REGEN"; continue; fi
    for M in 500 1500 4000; do
      OUT=$ROOT/plq_m${M}
      if [ -s "$OUT/oof_predictions.parquet" ]; then echo "SKIP $OUT"; continue; fi
      echo "=== PLQ m=$M seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/stage5_plq.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$REGEN/base.pth" --jacf-steps 96 --alpha-fixed 0.75 --lambda-u 1.0 \
        --diff-weight 0.0 --ulb-limit $M \
        >> outputs/auto_search/logs/stage5_plq.log 2>&1
    done
    echo "  fold done seed$S fold$F $(date +%H:%M:%S)" >> outputs/auto_search/logs/stage5_plq.log
  done
done
echo "PLQ SCREEN DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/stage5_plq.log
