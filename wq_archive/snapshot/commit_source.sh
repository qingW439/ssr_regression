#!/bin/bash
set -e
ROOT=/root/autodl-tmp/rankup_project
cd "$ROOT/Semi-Supervised-Regression-source"
bash "$ROOT/snapshot_results.sh" "$ROOT/Semi-Supervised-Regression-source" >/dev/null
git add docs/JACF_SOURCE_ATTRIBUTION.md scripts/vad_research/source_attribution.py \
        scripts/vad_research/alpha_variants.py scripts/vad_research/jacf_modes.py \
        scripts/vad_research/train_acvr.py tests_vad/test_jacf_modes.py \
        repro_records run_alpha_train.sh run_alpha_seeds.sh alpha_s0_summary.sh alpha_summary.sh
git -c user.email=vad@local -c user.name=vad commit -m "audit(jacf-source): alpha underweights anchor; fixed 0.75 improves; reliability removed" 2>&1 | tail -3
git tag -a jacf-source-20261030 -m "JACF source attribution + fixed alpha" 2>/dev/null || echo "tag exists"
GIT_TERMINAL_PROMPT=0 timeout 120 git push origin m1/jacf-source --tags 2>&1 | tail -8
echo "rc=$?"
