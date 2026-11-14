import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "INSUFFICIENT_EVIDENCE"
d["m1_status"] = "INSUFFICIENT_EVIDENCE"
d["baseline_run"]["phase"] = "PHASE6_DISAGREEMENT_AUDIT"
d["phase6"] = {
    "decision": "INSUFFICIENT_EVIDENCE",
    "reason": "P1_v2 seed0/fold0 double-head checkpoint and pair logs missing",
    "training_started": False,
    "table": "M1_PHASE6_DISAGREEMENT_TABLE.csv",
}
d["c1_decision"] = {"status": "NO_GO", "next": "restore P1_v2 checkpoint or pair log; no training"}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
