#!/bin/bash
set -e
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json, os
p="/root/autodl-tmp/rankup_project/worker_result_RESEARCH_0015.json"
d=json.load(open(p))
bad=[q for q in d["remote_artifacts"] if not (os.path.isfile(q) and os.path.getsize(q)>0)]
print("n",len(d["remote_artifacts"]),"bad",bad)
print("status",d["status"],"gate1",d["evidence"]["pilot"]["gate1_pass"])
PY
