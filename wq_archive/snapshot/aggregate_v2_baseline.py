import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs"
DIMS = ["V", "A", "D"]
rows = []
for method, prefix in (("S_v1", "off_b2"), ("R_v1", "off_b3"), ("R_full_v1", "off_b3rda"),
                       ("R_v2", "off_b3v2"), ("R_full_v2", "off_b3rdav2")):
    base = R / ("rankup_m1" if "v1" in method or method == "S_v1" else "rankup_m1_v2")
    per_seed = []
    for seed in (0, 1, 2):
        Ys, Ps = [], []
        for fold in range(5):
            p = base / f"{prefix}_seed{seed}_fold{fold}/sup96/oof_predictions.parquet"
            if not p.exists():
                continue
            d = pd.read_parquet(p)
            Ys.append(d[["y_V", "y_A", "y_D"]].to_numpy())
            Ps.append(d[["raw_V", "raw_A", "raw_D"]].to_numpy())
        if len(Ys) != 5:
            continue
        Y = np.concatenate(Ys); P = np.concatenate(Ps)
        mae = float(np.abs(P - Y).mean() * 4)
        per = {}
        for i, dim in enumerate(DIMS):
            y, x = Y[:, i], P[:, i]
            r = float(np.corrcoef(x, y)[0, 1]); c = float(2 * ((x - x.mean()) * (y - y.mean())).mean() /
                                                          (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12))
            r2 = float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            per[dim] = {"mae": float(np.abs(x - y).mean() * 4), "pearson": r, "ccc": c, "r2": r2,
                        "sd_ratio": float(x.std() / (y.std() + 1e-12))}
        per_seed.append({"seed": seed, "mae": mae, "per": per})
        rows.append({"method": method, "seed": seed, "mae": mae,
                     **{f"{d}_{k}": per[d][k] for d in DIMS for k in ("mae", "pearson", "ccc", "r2", "sd_ratio")}})
    if per_seed:
        rows.append({"method": method, "seed": "mean",
                     "mae": float(np.mean([p["mae"] for p in per_seed])),
                     **{f"{d}_{k}": float(np.mean([p["per"][d][k] for p in per_seed]))
                        for d in DIMS for k in ("mae", "pearson", "ccc", "r2", "sd_ratio")}})
fields = ["method", "seed", "mae"] + [f"{d}_{k}" for d in DIMS for k in ("mae", "pearson", "ccc", "r2", "sd_ratio")]
with open("M1_BASELINE_V2_3SEED.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print(pd.DataFrame(rows).to_string(index=False))
