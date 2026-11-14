#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json
s=json.load(open("outputs/apa/seed0_fold0/apa_summary.json"))
print("rand_minus_ctrl",json.dumps(s["deltas"]["raw"]["rand_minus_ctrl"],indent=2))
g=json.load(open("outputs/apa/gate0/gate0.json"))
print("gate0 hashes",json.dumps(g["hashes"],indent=2))
print("gate0 git",g["git_commit"])
PY
sha256sum outputs/apa/gate0/gate0.json outputs/apa/seed0_fold0/apa_summary.json outputs/apa/seed0_fold0/ctrl/sup96/oof_predictions.parquet outputs/apa/seed0_fold0/apa/sup96/oof_predictions.parquet outputs/apa/seed0_fold0/rand/sup96/oof_predictions.parquet
git rev-parse HEAD
