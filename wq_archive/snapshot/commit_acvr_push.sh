#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
set -e
cd "$ROOT/Semi-Supervised-Regression-acvr"
git add -A
git -c user.email=vad@local -c user.name=vad commit -m "feat(acvr): JACF joint anchor-consistency fusion; 3-seed GO; drop ARC/RDA" 2>&1 | tail -2
git tag -a jacf-go-20261029 -m "JACF 3-seed GO (A1 0.168069)" 2>/dev/null || echo "tag exists"

cd "$ROOT/Semi-Supervised-Regression-lcrankup"
bash "$ROOT/snapshot_results.sh" "$ROOT/Semi-Supervised-Regression-lcrankup" >/dev/null
git add -A
git -c user.email=vad@local -c user.name=vad commit -m "record: stage1 ARC/RDA subtraction (B0-B3) + B1/B3 seeds" 2>&1 | tail -2
git tag -a stage1-subtraction-20261029 -m "ARC/RDA subtraction + B1/B3 3-seed" 2>/dev/null || echo "tag exists"

cd "$ROOT/Semi-Supervised-Regression-acvr"
echo "== push =="
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/acvr-vad m1/lc-rankup-vad --tags 2>&1 | tail -15
echo "rc=$?"
