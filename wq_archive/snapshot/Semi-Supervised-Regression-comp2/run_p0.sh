#!/bin/bash
# Component-2 reference P0: PLAIN pseudo-supervision (target = teacher MC mean, rel=1).
# Must be the comparator for any component-2 mechanism (JACF is NO-GO and may not be reused).
# seed0 x 5 folds on the component-1 encoder (UVR-SimCSE), same base checkpoints as E1.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }
for S in $SEEDS; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    ROOT=outputs/simcse_e0/seed${S}_fold${F}
    BASE=$ROOT/base_regen/base.pth
    [ -f "$BASE" ] || BASE=$ROOT/base.pth
    if [ ! -f "$BASE" ]; then echo "MISSING BASE seed$S fold$F" >> outputs/auto_search/logs/p0.log; continue; fi
    OUT=$ROOT/p0_teacher
    if [ -s "$OUT/oof_predictions.parquet" ]; then echo "SKIP $OUT" >> outputs/auto_search/logs/p0.log; continue; fi
    echo "=== P0 seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/p0.log
    $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
      --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
      --init-ckpt "$BASE" --jacf-steps 96 --lambda-u 1.0 --pseudo-mode teacher \
      --diff-weight 0.0 >> outputs/auto_search/logs/p0.log 2>&1
  done
done
echo "P0 DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/p0.log
