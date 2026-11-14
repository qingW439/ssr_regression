#!/bin/bash
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-vadswap
git remote set-url origin git@github.com:qingW439/Semi-Supervised-Regression.git
echo "== remote =="
git remote -v
echo "== push =="
GIT_TERMINAL_PROMPT=0 timeout 150 git push origin \
  vad-module-swap m1/lc-rankup-vad m1/cpr-rankup-vad --tags 2>&1 | tail -25
echo "rc=$?"
