import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "M1_NOT_BUILT"
d["m1_status"] = "M1_NOT_BUILT"
d["baseline_run"]["phase"] = "M1_PHASE7_A_SELECTION"
d["phase7"] = {
    "decision": "M1_NOT_BUILT",
    "reason": "all three A candidates MITIGATION_ONLY; no A integration; B not started",
    "A": {"UVC": 0.193435, "UCR": 0.190961, "RDA": 0.191855},
    "P1": 0.189408, "P2_iso": 0.197288,
    "B": "NOT_STARTED", "formal": "NOT_STARTED",
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
