#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
for d in outputs/apa/seed0_fold0/*/sup96; do
  if [ -d "$d" ] && [ -z "$(ls -A "$d")" ]; then rmdir "$d"; fi
done
git add scripts/vad_research/readout_apa.py
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "fix apa readout move features to device"
git log --oneline -2
