#!/bin/bash
# E0-frozen: the task book's M0 definition (frozen RoBERTa, head only) at the SAME training
# budget as E0* (1600 steps, lr 1e-4, bs 64).  Strict 5-fold OOF, 3 seeds.
# Purpose: decide whether the "frozen beats unfrozen" claim of the original M0 still holds at
# the corrected budget, and whether E0* should be the frozen variant.
set -euo pipefail
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base
MAIN=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc
STEPS=${STEPS:-1600}
LR=${LR:-1e-4}
BS=${BS:-64}
TAG=${TAG:-b${STEPS}_frozen}
cd $R || exit 1
mkdir -p outputs/auto_search/logs "outputs/oof_sup_${TAG}"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }
for S in 0 1 2; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    OUT="outputs/oof_sup_${TAG}/seed${S}_fold${F}"
    if [ -s "$OUT/sup_predictions.parquet" ]; then echo "SKIP $OUT"; continue; fi
    echo "=== frozen seed$S fold$F $(date +%H:%M:%S) ==="
    $PY scripts/vad_research/audit_sup_recipe_fold.py --fold $F --manifest $MAN --data-seed $S \
      --data-root $DATA --pretrain-path $PRE --out-dir "$OUT" --steps $STEPS --lr $LR \
      --batch-size $BS --device cuda --freeze-encoder \
      >> outputs/auto_search/logs/oof_frozen.log 2>&1
    tail -1 outputs/auto_search/logs/oof_frozen.log
  done
done
echo "FROZEN DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/oof_frozen.log
