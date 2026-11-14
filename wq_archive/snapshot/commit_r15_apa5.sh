#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
git add scripts/vad_research/readout_apa.py scripts/vad_research/run_apa_pilot.sh
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "feat apa minimal 96-step readout without jacf dependency"
git log --oneline -2
