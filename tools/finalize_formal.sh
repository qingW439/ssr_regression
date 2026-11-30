#!/bin/bash
# Final aggregation for M1_FORMAL_FINALIZATION (run after all queues finish).
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
cd "$REPO"
R=$A/m1_report
echo "== summarize 250";  "$PY" tools/summarize_formal.py --budget 250 --units all
echo "== summarize 1000"; "$PY" tools/summarize_formal.py --budget 1000 --units all
echo "== summarize 500";  "$PY" tools/summarize_b500.py
echo "== hdtd";           "$PY" tools/summarize_hdtd.py
echo "== single/multi";   "$PY" tools/summarize_single_teacher.py
echo "== audit 250";      "$PY" tools/audit_lb250.py --units all --out experiments/LB250_AUDIT.json || true
cp $R/FORMAL_LB250_*.csv $R/FORMAL_LB250_SUMMARY.json experiments/ 2>/dev/null || true
cp $R/FORMAL_LB1000_*.csv $R/FORMAL_LB1000_SUMMARY.json experiments/ 2>/dev/null || true
cp $R/FORMAL_B500_*.csv $R/FORMAL_B500_SUMMARY.json experiments/ 2>/dev/null || true
cp $R/FORMAL_HDTD_*.csv $R/FORMAL_HDTD_SUMMARY.json experiments/ 2>/dev/null || true
cp $R/SINGLE_TEACHER_ABLATION.* experiments/ 2>/dev/null || true
cp $R/MECH_* experiments/ 2>/dev/null || true
echo "== done"
