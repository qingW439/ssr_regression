#!/bin/bash
# Component-1 candidate 1 evaluation: E1 on the DAPT-adapted encoder vs E1 on the original.
# Screening on seed0 x 5 folds; identical recipe, splits, steps and evaluation as E1.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE_DAPT=/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }
for S in $SEEDS; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    ROOT=outputs/dapt_e0/seed${S}_fold${F}
    if [ ! -s "$ROOT/sup_predictions.parquet" ]; then
      echo "=== DAPT-E0 seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/dapt_eval.log
      $PY scripts/vad_research/audit_sup_recipe_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE_DAPT --out-dir "$ROOT" --steps 1600 --lr 1e-4 \
        --batch-size 64 --device cuda --save-ckpt \
        >> outputs/auto_search/logs/dapt_eval.log 2>&1
    fi
    if [ ! -f "$ROOT/base.pth" ]; then echo "NO BASE $ROOT" >> outputs/auto_search/logs/dapt_eval.log; continue; fi
    OUT=$ROOT/sup96
    if [ ! -s "$OUT/oof_predictions.parquet" ]; then
      echo "=== DAPT-E1 seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/dapt_eval.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE_DAPT --out-dir $OUT --device cuda \
        --init-ckpt "$ROOT/base.pth" --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 \
        >> outputs/auto_search/logs/dapt_eval.log 2>&1
    fi
  done
done
echo "DAPT EVAL DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/dapt_eval.log
