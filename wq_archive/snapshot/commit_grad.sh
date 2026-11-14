#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-grad
git add docs/JACF_GRADIENT_RELIABILITY_ADMISSION.md scripts/vad_research/gradient_audit.py \
        tests_vad/test_gradient_audit.py
git -c user.email=vad@local -c user.name=vad commit -m "audit(jacf-grad): gradient conflict unstable; PCGrad gain negligible; NO-GO" 2>&1 | tail -3
git tag -a jacf-grad-nogo-20261030 -m "JACF gradient reliability NO-GO" 2>/dev/null || echo "tag exists"
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/jacf-grad --tags 2>&1 | tail -8
echo "rc=$?"
