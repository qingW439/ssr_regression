#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json
s=json.load(open("outputs/apa/seed0_fold0/apa_summary.json"))
print("gate1_pass",s["gate1_pass"])
print("checks",json.dumps(s["checks"],indent=2))
for arm in ("ctrl","apa","rand"):
    print(arm,"raw per-dim")
    for d in ("V","A","D"):
        print(" ",d,json.dumps(s["arms"][arm]["raw"]["per_dim"][d]))
print("deltas raw apa-ctrl",json.dumps(s["deltas"]["raw"]["apa_minus_ctrl"],indent=2))
PY
ls -l outputs/apa/seed0_fold0/*/base.pth
ls -l outputs/apa/seed0_fold0/*/sup96/oof_predictions.parquet
sha256sum outputs/apa/seed0_fold0/ctrl/base.pth outputs/apa/seed0_fold0/apa/base.pth outputs/apa/seed0_fold0/rand/base.pth
