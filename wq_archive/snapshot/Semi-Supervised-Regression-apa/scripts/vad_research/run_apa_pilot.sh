#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
OUT=outputs/apa/seed0_fold0
MAN=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRET=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
PAR=outputs/apa/gate0/paraphrases.jsonl
RANDPAR=outputs/apa/gate0/random_paraphrases.jsonl
mkdir -p "$OUT" outputs/apa/logs

for arm in ctrl apa rand; do
  if [ ! -f "$OUT/$arm/base.pth" ]; then
    if [ "$arm" = "ctrl" ]; then
      $PY -u scripts/vad_research/train_apa_base.py --arm ctrl --out-dir "$OUT/ctrl" --device cuda
    else
      if [ "$arm" = "rand" ]; then P="$RANDPAR"; else P="$PAR"; fi
      $PY -u scripts/vad_research/train_apa_base.py --arm "$arm" --out-dir "$OUT/$arm" \
        --paraphrases "$P" --device cuda 2>&1 | tee "outputs/apa/logs/train_${arm}.log"
    fi
  fi
done

for arm in ctrl apa rand; do
  if [ ! -f "$OUT/$arm/sup96/oof_predictions.parquet" ]; then
    $PY -u scripts/vad_research/readout_apa.py \
      --fold 0 --data-seed 0 --manifest "$MAN" --data-root "$DATA" --pretrain-path "$PRET" \
      --out-dir "$OUT/$arm/sup96" --init-ckpt "$OUT/$arm/base.pth" \
      --device cuda 2>&1 | tee "outputs/apa/logs/readout_${arm}.log"
  fi
done

$PY -u scripts/vad_research/apa_summarize.py --base "$OUT" --out "$OUT/apa_summary.json" 2>&1 | tee outputs/apa/logs/apa_summary.log
