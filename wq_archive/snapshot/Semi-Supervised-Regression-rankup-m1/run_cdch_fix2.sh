#!/bin/bash
# CDCH FIX2: matched ctrl then gain, seed0/fold0, B2 recipe + 96-step readout.
# The Supervisor owns /root/autodl-tmp/rankup_project/supervisor_gpu.lock
# (flock -n reports LOCK_HELD), so, as in FIX1, the authorised Worker runs the
# protected GPU commands directly and refuses to start if another compute
# process is already on the card.
set -euo pipefail
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
OUT=outputs/rankup_m1/cdch_fix2
MAN=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse

BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
if [ -n "$BUSY" ]; then
  echo "REFUSING: GPU already has compute process(es): $BUSY" >&2
  exit 3
fi

mkdir -p "$OUT/logs" "$OUT/ctrl" "$OUT/gain"
for arm in ctrl gain; do
  "$PY" -u scripts/vad_research/train_cdch_fix2.py \
    --arm "$arm" --fold 0 --data-seed 0 \
    --manifest "$MAN" --data-root "$DATA" --pretrain-path "$PRE" \
    --out-dir "$OUT/$arm" \
    --steps 1600 --readout-steps 96 \
    --batch-size 64 --readout-batch-size 16 \
    --lr 1e-4 --readout-lr 5e-6 --weight-decay 0.01 --dropout 0.1 \
    --seed 0 > "$OUT/logs/$arm.log" 2>&1
  echo "$arm done $(date -Is)" >> "$OUT/logs/progress.log"
done
( cd "$OUT" && sha256sum ctrl/base.pth ctrl/sup96/final.pth gain/base.pth gain/sup96/final.pth ) \
  > "$OUT/checkpoint_hashes.txt"
date -Is > "$OUT/RUN_DONE"
echo "ALL DONE $(date -Is)"
