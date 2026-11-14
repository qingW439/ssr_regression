import json
from pathlib import Path

p = Path("M1_ARC_METRIC_RECHECK.json")
d = json.loads(p.read_text())
v2 = json.loads(Path("M1_ARC_ROOT_CAUSE_V2_RESULTS.json").read_text())
d["v2"] = {
    "status": "CORRECTED_PAIR_LOGITS",
    "P0": v2["summary"]["P0"],
    "P1": v2["summary"]["P1"],
    "P2": v2["summary"]["P2"],
    "paired": v2["paired"],
    "v2_R_full": "BLOCKED_RESOURCE; not complete",
}
d["v1"] = {"status": "INVALIDATED_BY_PAIR_LOGIT_BUG", "rank_acc": d.get("v1_rank_acc")}
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print("updated")

