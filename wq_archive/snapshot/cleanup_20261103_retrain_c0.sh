#!/bin/bash
set -x
ROOT=/root/autodl-tmp/rankup_project
L=$ROOT/Semi-Supervised-Regression-lcrankup
PY=$ROOT/envs/rankup/bin/python
P1=$ROOT/Semi-Supervised-Regression/saved_models/vad_research/p1_roberta_lb500_s0
cd "$L" || exit 1
mkdir -p logs
"$PY" scripts/vad_research/train_rankup3d.py --budget 500 --seed 0 --steps 160 \
  --p1-dir "$P1" --out saved_models/vad_research/lcrankup_c0_s0_recover --device cuda \
  --arc-loss-ratio 0.05 --pl-calib none
echo "rc=$?"
echo "== recover metrics =="
cat saved_models/vad_research/lcrankup_c0_s0_recover/dev_metrics_best.json 2>/dev/null | head -40
echo "== original metrics =="
cat saved_models/vad_research/lcrankup_c0_s0/dev_metrics_best.json | head -40
