#!/bin/bash
set -u
cd /hy-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
PY=/hy-tmp/rankup_project/envs/rankup/bin/python
for F in 1 2 3 4; do
  $PY -u scripts/vad_research/train_crt.py --fold $F --steps 400 --ulb 2000 >> outputs/rankup_m1/crt.log 2>&1
  echo "fold$F done $(date +%H:%M)" >> outputs/rankup_m1/crt.log
done
echo ALL_DONE >> outputs/rankup_m1/crt_done.log
