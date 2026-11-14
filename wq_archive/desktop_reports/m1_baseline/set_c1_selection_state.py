import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "C1_METHOD_SELECTION"
d["m1_status"] = "C1_METHOD_SELECTION"
d["baseline_run"]["phase"] = "PHASE4_DIAGNOSIS_COMPLETE"
d["c1_decision"] = {
    "status": "PENDING_SELECTION",
    "diagnosis": "unlabeled ARC negative transfer; labeled ARC insufficient evidence",
    "blocker": "ARC rank accuracy below chance; implementation/score orientation audit required",
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
