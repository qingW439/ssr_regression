#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
LC=$ROOT/Semi-Supervised-Regression-lcrankup
AC=$ROOT/Semi-Supervised-Regression-acvr
P1=$ROOT/Semi-Supervised-Regression/saved_models/vad_research/p1_roberta_lb500_s0
ENV=$ROOT/envs/rankup/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$LC"
rm -rf saved_models/vad_research/b3_noarc_rda
echo "===== B3 noarc+rda"
"$ENV" scripts/vad_research/train_rankup3d.py --budget 500 --seed 0 --steps 160 \
  --p1-dir "$P1" --out saved_models/vad_research/b3_noarc_rda --device cuda \
  --arc-loss-ratio 0.05 --no-arc --pl-calib rda --filter gcf \
  --eval-knn-alpha 0.4 --eval-scale 1.2 --no-save-ckpt > logs/b3_noarc_rda.log 2>&1
echo "b3 rc=$?"; grep -E "BEST|Traceback" logs/b3_noarc_rda.log | tail -2
sleep 5

cd "$AC"
for steps in 5 20; do
  rm -rf "saved_models/vad_research/jacf_smoke${steps}_s0"
  echo "===== JACF smoke $steps"
  "$ENV" scripts/vad_research/train_acvr.py --budget 500 --seed 0 --steps "$steps" \
    --p1-dir "$P1" --out "saved_models/vad_research/jacf_smoke${steps}_s0" --device cuda \
    --eval-knn-alpha 0.4 --eval-scale 1.2 --no-save-ckpt > "logs/jacf_smoke${steps}_s0.log" 2>&1
  echo "rc=$?"; grep -E "step=|BEST|Traceback|Error" "logs/jacf_smoke${steps}_s0.log" | tail -4
  sleep 5
done
echo DONE
