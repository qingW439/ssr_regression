import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "M1_NOT_BUILT"
d["m1_status"] = "M1_NOT_BUILT"
d["baseline_run"]["phase"] = "M1_PHASE8_ANCHORED_INTERPOLATION"
d["phase8"] = {
    "decision": "PILOT_NO_GAIN",
    "P1": 0.189408, "P2_iso": 0.197288,
    "LU": 0.198524, "LL": 0.192418,
    "LU_minus_P1": 0.009116, "LU_minus_P2_iso": 0.001236,
    "pair_hashes": {"LU": "8d48d23efc9f5e55344e10efb90cbf4558a100012eab7843b219b38d69549c9b",
                     "LL": "6ec2e42d56d75bf443d6875736926baa7a1818eb3ce89350970be39ce9dece35"},
    "confirmation": "NOT_STARTED",
    "B": "NOT_STARTED",
    "formal": "NOT_STARTED",
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
