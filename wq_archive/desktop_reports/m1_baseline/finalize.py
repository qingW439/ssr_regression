import json
from pathlib import Path

base = Path("work/m1_baseline")
man = json.loads((base / "M1_BASELINE_RUN_MANIFEST.json").read_text(encoding="utf-8"))
st = json.loads((base / "m1_baseline_run_status.json").read_text(encoding="utf-8"))["tasks"]
for t in man["tasks"]:
    s = st.get(t["task_id"], {}).get("status")
    if s:
        t["status"] = s
man["counts"]["completed"] = sum(1 for t in man["tasks"] if t["status"] == "COMPLETED")
man["counts"]["reuse_verified"] = sum(1 for t in man["tasks"] if t["status"] == "REUSE_VERIFIED")
man["counts"]["failed"] = sum(1 for t in man["tasks"] if t["status"] not in ("COMPLETED", "REUSE_VERIFIED"))
(base / "M1_BASELINE_RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
print(man["counts"])

p = Path("work/supervisor_v4_state.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["status"] = "BASELINE_COMPLETED"
d["m1_status"] = "BASELINE_COMPLETED"
d["baseline_run"]["phase"] = "PHASE2"
d["baseline_run"]["completed"] = "2026-11-11T22:53:01+08:00"
d["baseline_run"]["completed_units"] = 45
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print("state", d["status"])
