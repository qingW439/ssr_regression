import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "C1_METHOD_SELECTION"
d["m1_status"] = "C1_METHOD_SELECTION"
d["baseline_run"]["phase"] = "OUTPUT_RANK_PILOT"
d["c1_decision"] = {
    "status": "OUTPUT_RANK_M0_MITIGATION_ONLY",
    "candidate": "P1U_m0 output-rank margin 0",
    "result": "0.190616 vs P1 0.189408; beats P2 0.199865 only",
    "next": "stop this configuration; no margin/weight search; URCR remains unrun",
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
