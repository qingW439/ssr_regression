#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
LC=$ROOT/Semi-Supervised-Regression-lcrankup
AC=$ROOT/Semi-Supervised-Regression-acvr
P1ROOT=$ROOT/Semi-Supervised-Regression/saved_models/vad_research
ENV=$ROOT/envs/rankup/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$LC"
for s in 1 2; do
  rm -rf "saved_models/vad_research/b1_noarc_local_s$s"
  echo "===== B1 s$s"
  "$ENV" scripts/vad_research/train_rankup3d.py --budget 500 --seed "$s" --steps 160 \
    --p1-dir "$P1ROOT/p1_roberta_lb500_s$s" --out "saved_models/vad_research/b1_noarc_local_s$s" \
    --device cuda --arc-loss-ratio 0.05 --no-arc --pl-calib local --knn-k 20 \
    --knn-alpha 0.4 --knn-tau 0.1 --knn-c0 0.3 --filter gcf \
    --eval-knn-alpha 0.4 --eval-scale 1.2 --no-save-ckpt > "logs/b1_s$s.log" 2>&1
  echo "rc=$?"; grep BEST "logs/b1_s$s.log" | tail -1
  sleep 4
done
for s in 1 2; do
  rm -rf "saved_models/vad_research/b3_noarc_rda_s$s"
  echo "===== B3 s$s"
  "$ENV" scripts/vad_research/train_rankup3d.py --budget 500 --seed "$s" --steps 160 \
    --p1-dir "$P1ROOT/p1_roberta_lb500_s$s" --out "saved_models/vad_research/b3_noarc_rda_s$s" \
    --device cuda --arc-loss-ratio 0.05 --no-arc --pl-calib rda --filter gcf \
    --eval-knn-alpha 0.4 --eval-scale 1.2 --no-save-ckpt > "logs/b3_s$s.log" 2>&1
  echo "rc=$?"; grep BEST "logs/b3_s$s.log" | tail -1
  sleep 4
done

cd "$AC"
for s in 1 2; do
  rm -rf "saved_models/vad_research/jacf_a1_vrrc_s$s"
  echo "===== A1 JACF s$s"
  "$ENV" scripts/vad_research/train_acvr.py --budget 500 --seed "$s" --steps 160 \
    --p1-dir "$P1ROOT/p1_roberta_lb500_s$s" --out "saved_models/vad_research/jacf_a1_vrrc_s$s" \
    --device cuda --eval-knn-alpha 0.4 --eval-scale 1.2 --no-save-ckpt > "logs/jacf_a1_s$s.log" 2>&1
  echo "rc=$?"; grep BEST "logs/jacf_a1_s$s.log" | tail -1
  sleep 4
done
echo DONE
