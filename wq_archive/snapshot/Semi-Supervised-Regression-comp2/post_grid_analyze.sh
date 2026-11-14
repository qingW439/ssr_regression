#!/bin/bash
# Chained post-processing: runs automatically when the five-arm grid exits, so the GPU is
# never idle waiting for a human.  Everything here is CPU-only.
set -u
C2=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
cd $C2 || exit 1
LOG=outputs/auto_search/logs/post_grid.log

echo "=== waiting for the five-arm grid $(date +%H:%M:%S) ===" >> $LOG
while pgrep -f run_strong_base_m1.sh > /dev/null; do sleep 30; done
echo "grid finished $(date +%H:%M:%S)" >> $LOG

echo "--- complete folds ---" >> $LOG
grep -c 'done outputs/strong_b1600' outputs/auto_search/logs/strong_base.log >> $LOG 2>&1

echo "--- comparability ---" >> $LOG
$PY scripts/vad_research/verify_comparability.py >> $LOG 2>&1

echo "--- five-arm analysis ---" >> $LOG
$PY scripts/vad_research/five_arm_analyze.py >> $LOG 2>&1

echo "--- E0 base aggregate (cross-check against the frozen recipe) ---" >> $LOG
$PY scripts/vad_research/agg_sup_tag.py --tag 1600_lr1e4_bs64 >> $LOG 2>&1

echo "POST GRID DONE $(date +%H:%M:%S)" >> $LOG
