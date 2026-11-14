import json
from pathlib import Path

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "BLOCKED_RESOURCE"
d["m1_status"] = "BLOCKED_RESOURCE"
d["baseline_run"]["phase"] = "PHASE3_AUDIT"
d["resource_block"] = {
    "reason": "GPU disappeared: /dev/nvidia* absent, nvidia-smi no device",
    "date": "2026-11-12",
    "blocked": ["corrected 45-fold readout calibration", "P0/P1/P2 causal pilot", "C1 pilot"],
}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
