import json
from pathlib import Path

p = Path("work/m1_baseline/M1_PHASE7_RUN_MANIFEST.json")
d = json.loads(p.read_text())
d["status"] = "M1_NOT_BUILT"
d["precheck_finding"] = {
    "val_text_in_original_ulb": 3,
    "isolated_pool": "data/emobank_processed/lb500_s0/train_ulb_iso.parquet",
    "isolated_rows": 7558,
    "val_overlap_after": 0,
    "P2_iso_added": True,
}
d["A_completed"] = {
    "A1_UVC": {"macro_mae": 0.193435, "delta_vs_P1": 0.004027, "decision": "MITIGATION_ONLY"},
    "A2_UCR": {"macro_mae": 0.190961, "delta_vs_P1": 0.001553, "decision": "MITIGATION_ONLY"},
    "A3_RDA": {"macro_mae": 0.191855, "delta_vs_P1": 0.002447, "decision": "MITIGATION_ONLY"},
}
d["B"] = "NOT_STARTED"
d["formal_oof"] = "NOT_STARTED"
d["training_units_used"] = 4
d["gpu_hours_used_estimate"] = 0.4
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
print(d["status"])
