#!/bin/bash
# Component-2 candidate 2: REPRESENTATION-LEVEL consistency (not an output pseudo-target).
#
# Rationale from the measurements: on the UVR-SimCSE representation every output-level
# point pseudo-target is net-negative (P0 - E1: dCCC -0.029), and better-than-P0 is trivial.
# So the unlabeled signal is injected where it does not pull the output distribution:
#   the same text seen through two different dropout masks must produce the SAME VAD
#   prediction (consistency in the adapted space), while the 400 labels remain the only
#   source of target values. This constrains the student's function, not its targets.
#
# Arms (all from the same base checkpoint, 96 steps, lambda_u = 1 supervised L1 only):
#   R1   : base + consistency(weight c)                        -> c2_repcon_w<c>
#   R1sh : same but the second view is replaced by a shuffled batch (negative control)
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=${MAIN:-/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc}
SEEDS=${SEEDS:-0}
CW=${CW:-0.1}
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
    [ -f "$BASE" ] || { echo "MISSING BASE $ROOT" >> outputs/auto_search/logs/c2_repcon.log; continue; }
    for ARM in "c2_repcon_w${CW}" "c2_repcon_shuf_w${CW}"; do
      OUT=$ROOT/$ARM
      if [ -s "$OUT/oof_predictions.parquet" ]; then echo "SKIP $OUT" >> outputs/auto_search/logs/c2_repcon.log; continue; fi
      EXTRA=""
      case "$ARM" in *shuf*) EXTRA="--cons-shuffle";; esac
      echo "=== $ARM seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/c2_repcon.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$BASE" --jacf-steps 96 --lambda-u 1.0 --pseudo-mode teacher \
        --diff-weight 0.0 --fgrc-weight 0.0 \
        --cons-weight $CW $EXTRA >> outputs/auto_search/logs/c2_repcon.log 2>&1
    done
  done
done
echo "C2 REPCON DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/c2_repcon.log
