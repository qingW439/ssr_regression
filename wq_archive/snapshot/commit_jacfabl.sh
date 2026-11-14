#!/bin/bash
set -e
ROOT=/root/autodl-tmp/rankup_project
cd "$ROOT/Semi-Supervised-Regression-jacfabl"
bash "$ROOT/snapshot_results.sh" "$ROOT/Semi-Supervised-Regression-jacfabl" >/dev/null
echo "== status =="
git status --short | head -20
git add docs scripts/vad_research/jacf_modes.py scripts/vad_research/train_acvr.py \
        scripts/vad_research/probe_reliability.py tests_vad/test_jacf_modes.py \
        repro_records run_jacf_ablation.sh run_jacf_ablation_seeds.sh \
        jacf_abl_summary.sh abl_raw_summary.sh
git -c user.email=vad@local -c user.name=vad commit -m "audit(jacf): A0-A4 attribution; joint fusion NO-GO; anchor-only best MAE" 2>&1 | tail -3
git tag -a jacf-ablation-20261030 -m "JACF M1 attribution: joint fusion NO-GO" 2>/dev/null || echo "tag exists"
echo "== push =="
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/jacf-ablation --tags 2>&1 | tail -8
echo "rc=$?"
