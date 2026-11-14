#!/bin/bash
# Component-1 candidate 2 pipeline: SimCSE adaptation -> seed0 screening (E0/E1 in the new space).
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }

if [ ! -d "$PRE" ]; then
  echo "=== SimCSE training $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/simcse_pipeline.log
  $PY scripts/vad_research/run_simcse.py --epochs 1 >> outputs/auto_search/logs/simcse_pipeline.log 2>&1
fi
[ -d "$PRE" ] || { echo "SIMCSE TRAINING FAILED"; exit 1; }

MAN=$MAIN/outputs/p0/fold_manifest.json
for F in 0 1 2 3 4; do
  ROOT=outputs/simcse_e0/seed0_fold${F}
  if [ ! -s "$ROOT/sup_predictions.parquet" ]; then
    echo "=== SimCSE-E0 fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/simcse_pipeline.log
    $PY scripts/vad_research/audit_sup_recipe_fold.py --fold $F --manifest $MAN --data-seed 0 \
      --data-root $DATA --pretrain-path $PRE --out-dir "$ROOT" --steps 1600 --lr 1e-4 \
      --batch-size 64 --device cuda --save-ckpt >> outputs/auto_search/logs/simcse_pipeline.log 2>&1
  fi
  [ -f "$ROOT/base.pth" ] || continue
  OUT=$ROOT/sup96
  if [ ! -s "$OUT/oof_predictions.parquet" ]; then
    echo "=== SimCSE-E1 fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/simcse_pipeline.log
    $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed 0 \
      --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
      --init-ckpt "$ROOT/base.pth" --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 \
      >> outputs/auto_search/logs/simcse_pipeline.log 2>&1
  fi
done
echo "SIMCSE PIPELINE DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/simcse_pipeline.log
