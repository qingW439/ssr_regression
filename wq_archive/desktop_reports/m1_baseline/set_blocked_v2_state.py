import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "BLOCKED_RESOURCE"
d["m1_status"] = "BLOCKED_RESOURCE"
d["baseline_run"]["phase"] = "ARC_V2_RERUN"
d["resource_block"] = {
    "reason": "new host became unreachable after v2 P1/P2; v2 R/R_full incomplete",
    "date": "2026-11-13",
    "blocked": ["v2 R 15 units", "v2 R_full 15 units", "URCR pilot"],
}
d["c1_decision"] = {"status": "CANDIDATE_PRE_REGISTERED_URCR",
                    "diagnosis": "v1 labeled ARC bug; v2 labeled ARC beneficial; v2 unlabeled ARC negative",
                    "gate": "v2 R/R_full validation and URCR pilot"}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
