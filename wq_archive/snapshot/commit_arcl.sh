#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-acvr
echo "== ignore check =="
git check-ignore outputs/reference_320_model_only.pth && echo "outputs ignored" || echo "outputs NOT ignored"
echo "== status =="
git status --short | head -20
git add docs scripts/vad_research/probe_anchor_relative.py scripts/vad_research/train_acvr.py \
        tests_vad/test_probe_anchor_relative.py repro_records \
        make_model_only.py check_eval_mode.py run_probe2.sh run_arcl_probe.sh run_jacf_fix.sh
git -c user.email=vad@local -c user.name=vad commit -m "audit(arcl): NO-GO admission; eval-mode feature fix; JACF rerun identical" 2>&1 | tail -3
git tag -a arcl-nogo-20261030 -m "ARCL P1 NO-GO" 2>/dev/null || echo "tag exists"
echo "== push =="
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/acvr-vad --tags 2>&1 | tail -8
echo "rc=$?"
