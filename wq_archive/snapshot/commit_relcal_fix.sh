#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-relcal
git add docs/JACF_RELIABILITY_REPAIR.md
git -c user.email=vad@local -c user.name=vad commit -m "docs: correct Q3-vs-Q2 direction and Q0 N/A interpretation" 2>&1 | tail -2
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/jacf-relcal 2>&1 | tail -5
echo "rc=$?"
