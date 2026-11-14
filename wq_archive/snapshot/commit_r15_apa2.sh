#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
rmdir outputs/apa/gate0 2>/dev/null || true
git add scripts/vad_research/apa_gate0.py scripts/vad_research/run_apa_pilot.sh
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "fix apa numpy diversity dtype and add pilot runner"
git log --oneline -2
