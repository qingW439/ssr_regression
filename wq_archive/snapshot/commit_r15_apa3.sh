#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
git add scripts/vad_research/run_apa_pilot.sh
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "fix apa pilot runner rand paraphrase path"
