#!/bin/bash
# Phase B: ACLDP WITHOUT JACF.
#
# Arms (all start from the SAME base checkpoint, 96 extra steps, lambda_u = 0 so the JACF
# point-wise pseudo-target contributes no gradient):
#   A = E1 (already computed: outputs/strong_b1600/seed*_fold*/sup96)
#   B = base + ACLDP(ridge reference), no JACF            -> acldp_no_jacf
#   C = same as B but the reference is shuffled in-batch  -> acldp_no_jacf_shuf
#
# Code check (documented): the difference term uses only pred_s (student on the masked
# unlabeled view) and p0 (reference predictions); it never touches the JACF target/teacher.
# With --lambda-u 0 the JACF term is exactly zero, so B is ACLDP standing alone.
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

# wait until PLQ has produced the regenerated base checkpoints
while pgrep -f run_stage5_plq.sh > /dev/null; do sleep 20; done

for S in $SEEDS; do
  if [ "$S" = "0" ]; then MAN=$MAIN/outputs/p0/fold_manifest.json
  else MAN=$MAIN/outputs/p0_s${S}/fold_manifest.json; fi
  for F in 0 1 2 3 4; do
    ROOT=outputs/strong_b1600/seed${S}_fold${F}
    BASE=$ROOT/base_regen/base.pth
    if [ ! -f "$BASE" ]; then echo "MISSING BASE $BASE" >> outputs/auto_search/logs/phase_b.log; continue; fi
    for ARM in acldp_no_jacf acldp_no_jacf_shuf; do
      OUT=$ROOT/$ARM
      if [ -s "$OUT/oof_predictions.parquet" ]; then echo "SKIP $OUT" >> outputs/auto_search/logs/phase_b.log; continue; fi
      EXTRA=""
      [ "$ARM" = "acldp_no_jacf_shuf" ] && EXTRA="--diff-shuffle"
      echo "=== $ARM seed$S fold$F $(date +%H:%M:%S) ===" >> outputs/auto_search/logs/phase_b.log
      $PY scripts/vad_research/train_oof_fold.py --fold $F --manifest $MAN --data-seed $S \
        --data-root $DATA --pretrain-path $PRE --out-dir $OUT --device cuda \
        --init-ckpt "$BASE" --jacf-steps 96 --alpha-fixed 0.75 --lambda-u 0.0 \
        --diff-weight 0.05 --diff-ref ridge --diff-mode pairs $EXTRA \
        >> outputs/auto_search/logs/phase_b.log 2>&1
    done
  done
done
echo "PHASE B DONE $(date +%H:%M:%S)" >> outputs/auto_search/logs/phase_b.log
