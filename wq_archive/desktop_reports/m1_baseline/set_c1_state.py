import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "C1_NO_GO"
d["m1_status"] = "C1_NO_GO"
d["baseline_run"]["phase"] = "C1_NO_GO"
d["c1_decision"] = {"status": "C1_NO_GO", "date": "2026-11-12",
                    "reason": "rank-only+ULB pilot worse than calibrated baselines"}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
