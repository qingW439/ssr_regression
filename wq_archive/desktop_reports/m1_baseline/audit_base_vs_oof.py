import json
import numpy as np

d = json.load(open("work/m1_baseline/m1_calibration_control.json"))
for ck in ("official", "repro"):
    vals = [r["recomputed_vs_official_mae"] for r in d["folds"]
            if r.get("ckpt") == ck and r.get("status") == "OK"]
    print(ck, len(vals), round(min(vals), 5), round(max(vals), 5), round(float(np.mean(vals)), 5))
    for r in d["folds"]:
        if r.get("ckpt") == ck and r.get("status") == "OK":
            print(ck, r["method"], r["seed"], r["fold"],
                  round(r["recomputed_vs_official_mae"], 4),
                  round(r["raw"]["mae"], 4), round(r["iso"]["mae"], 4))
