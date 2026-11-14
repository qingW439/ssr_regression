#!/bin/bash
# Component-2 candidate 1 (FGRC) and its chain to the P0 reference.
#   P0      : plain pseudo-supervision (teacher MC mean, rel=1)          -> run_p0.sh
#   P0+FGRC : P0 + feature-geometry relational consistency                -> this script
#   P0+shuf : same but the unlabeled rows are shuffled for the FGRC term -> negative control
# All start from the SAME base checkpoint on the component-1 encoder (UVR-SimCSE).
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
W=${W:-0.05}
cd $R || exit 1
mkdir -p outputs/auto_search/logs
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ABORT: no CUDA"; exit 1; }

# wait for P0 so the GPU never runs two full trainings
while pgrep -f run_p0.sh > /dev/null; do sleep 20; done

for S in $SEEDS; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    ROOT=outputs/simcse_e0/seed${S}_fold${F}
    BASE=$ROOT/base_regen/base.pth
    [ -f "$BASE" ] || BASE=$ROOT/base.pth
    [ -f "$BASE" ] || { echo "MISSING BASE $ROOT" >> outputs/auto_search/logs/fgrc.log; continue; }
    OUT=$ROOT/p0_fgrc_w${W}
    if [ ! -s "$OUT/oof_predictions.parquet" ]; then
      echo "=== P0+FGRC seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/fgrc.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$BASE" --jacf-steps 96 --lambda-u 1.0 --pseudo-mode teacher \
        --diff-weight 0.0 --fgrc-weight $W >> outputs/auto_search/logs/fgrc.log 2>&1
    fi
  done
done
echo "FGRC DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/fgrc.log
