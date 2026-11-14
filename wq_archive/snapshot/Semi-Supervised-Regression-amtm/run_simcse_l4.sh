#!/bin/bash
# L4 formal validation for component-1 candidate 2 (SimCSE): seeds 1 and 2, 5 folds each.
# Identical recipe / splits / budget as the seed0 screening; seed0 is already done.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }
for S in 1 2; do
  MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json
  for F in 0 1 2 3 4; do
    ROOT=outputs/simcse_e0/seed${S}_fold${F}
    if [ ! -s "$ROOT/sup_predictions.parquet" ]; then
      echo "=== SimCSE-L4 seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/simcse_l4.log
      $PY scripts/vad_research/audit_sup_recipe_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir "$ROOT" --steps 1600 --lr 1e-4 \
        --batch-size 64 --device cuda --save-ckpt >> outputs/auto_search/logs/simcse_l4.log 2>&1
    fi
    [ -f "$ROOT/base.pth" ] || continue
    OUT=$ROOT/sup96
    if [ ! -s "$OUT/oof_predictions.parquet" ]; then
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$ROOT/base.pth" --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 \
        >> outputs/auto_search/logs/simcse_l4.log 2>&1
    fi
  done
done
echo "SIMCSE L4 DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/simcse_l4.log
