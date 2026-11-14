import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["phase8"]["stage_check"] = {
    "base_vs_readout": "L-U already worse at base; readout amplifies; no readout mismatch",
    "base_mae": {"P1": 0.196972, "LU": 0.201119, "LL": 0.197170, "P2_iso": 0.208796},
    "readout_delta_vs_P1": {"LU": 0.009116, "LL": 0.003010},
    "short_step_mix_gradient_record": "MISSING",
    "repair": "NONE",
    "decision": "CLOSED",
}
d["status"] = "M1_NOT_BUILT"
d["m1_status"] = "M1_NOT_BUILT"
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
