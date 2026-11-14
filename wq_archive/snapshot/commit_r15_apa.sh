#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
git add docs/M1_APA_PREREG_20261106.md scripts/vad_research/apa_gate0.py scripts/vad_research/train_apa_base.py scripts/vad_research/apa_summarize.py scripts/vad_research/append_history_apa.py
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "prereg(apa): affect-preserving augmentation + gate0/pilot scripts"
git log --oneline -2
