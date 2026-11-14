#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json, os
p="/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl"
lines=open(p,encoding="utf-8").read().splitlines()
print("lines",len(lines))
for line in lines[-3:]:
    r=json.loads(line)
    print(r["run_id"], r["status"], "exit", r["exit_code"], "artifacts", len(r.get("artifacts",[])))
    missing=[a for a in r.get("artifacts",[]) if not os.path.exists(a)]
    print("  missing",missing)
    print("  metrics_keys",list(r.get("metrics",{}).keys()))
print("all_valid", all(json.loads(x) for x in lines))
PY
sha256sum docs/M1_APA_RESULT_20261106.md outputs/apa/seed0_fold0/apa_summary.json outputs/apa/gate0/gate0.json
fuser /root/autodl-tmp/rankup_project/supervisor_gpu.lock 2>/dev/null || true
