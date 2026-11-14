#!/bin/bash
set -e
ROOT=/root/autodl-tmp/rankup_project
cd "$ROOT/Semi-Supervised-Regression-relcal"
git add docs/JACF_RELIABILITY_REPAIR.md scripts/vad_research/reliability_calibration.py \
        tests_vad/test_reliability_calibration.py
git -c user.email=vad@local -c user.name=vad commit -m "audit(jacf-relcal): calibrated reliability NO-GO; Q3 anti-correlated" 2>&1 | tail -3
git tag -a jacf-relcal-nogo-20261030 -m "JACF reliability repair NO-GO" 2>/dev/null || echo "tag exists"
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/jacf-relcal --tags 2>&1 | tail -8
echo "rc=$?"
