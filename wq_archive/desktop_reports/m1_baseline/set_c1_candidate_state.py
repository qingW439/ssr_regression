import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "C1_METHOD_SELECTION"
d["m1_status"] = "C1_METHOD_SELECTION"
d["baseline_run"]["phase"] = "ARC_V2_BASELINE_COMPLETE"
d["c1_decision"] = {
    "status": "CANDIDATE_SELECTED_URCR_PENDING_PILOT",
    "diagnosis": "v1 implementation bug; v2 labeled ARC beneficial; v2 unlabeled ARC negative transfer",
    "candidate": "URCR (ConR-style feature-space unlabeled rank contrastive)",
    "pilot": "NOT_STARTED",
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
