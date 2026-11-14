#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
cd "$ROOT/Semi-Supervised-Regression-cpr"
echo "== ignore check =="
git check-ignore -v saved_models/vad_research/c1_orig_s0/dev_metrics_best.json || echo "not ignored"
git check-ignore -v saved_models/vad_research/m1_cpr_s0/model_best.pth || echo "not ignored"
echo "== tracked result files =="
git ls-files | grep -E 'dev_metrics_best|EXPERIMENT_LOG' | head -10
echo "== tags =="
git tag | tail -10
echo "== remotes =="
git remote -v
