#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
git status --short | head
git add scripts/vad_research/train_oof_fold.py
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "chore apa use current OOF readout script with init-ckpt and data-seed"
git log --oneline -3
grep -n "init-ckpt\|data-seed" scripts/vad_research/train_oof_fold.py | head
