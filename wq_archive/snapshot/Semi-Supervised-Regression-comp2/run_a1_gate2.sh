#!/bin/bash
# Gate 2 for A1: noise-aware difference weighting, dimension-conditional (V,D weighted; A uniform).
# Arms (all from the same base checkpoint, 96 steps, teacher point target kept so P0 is the base):
#   p0_uniform      : P0 + unweighted difference term (reference for the weighting itself)
#   p0_a1           : P0 + difference term weighted by 1/(Uhat_i + Uhat_j) on V,D
#   p0_a1_shuf      : same, predicted uncertainties shuffled (negative control)
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
DW=${DW:-0.05}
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
    [ -f "$BASE" ] || { echo "MISSING BASE $ROOT" >> outputs/auto_search/logs/a1_gate2.log; continue; }
    for ARM in p0_uniform p0_a1 p0_a1_shuf; do
      OUT=$ROOT/$ARM
      if [ -s "$OUT/oof_predictions.parquet" ]; then echo "SKIP $OUT" >> outputs/auto_search/logs/a1_gate2.log; continue; fi
      EXTRA=""
      case "$ARM" in
        p0_a1)      EXTRA="--a1-weight 1.0 --a1-dims V,D" ;;
        p0_a1_shuf) EXTRA="--a1-weight 1.0 --a1-dims V,D --a1-shuffle" ;;
      esac
      echo "=== $ARM seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/a1_gate2.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$BASE" --jacf-steps 96 --lambda-u 1.0 --pseudo-mode teacher \
        --diff-weight $DW --diff-ref ridge --diff-mode pairs $EXTRA \
        >> outputs/auto_search/logs/a1_gate2.log 2>&1
    done
  done
done
echo "A1 GATE2 DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/a1_gate2.log
