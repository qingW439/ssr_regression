#!/usr/bin/env python3
"""Aggregate fixed interpolation alphas against the frozen UVR-SimCSE OOF baseline."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2"
I = ROOT / "Semi-Supervised-Regression-interp/outputs/interp"
DIMS = ("V", "A", "D")
BOOT = 10000


def met(P, Y):
    out = {}
    for i, d in enumerate(DIMS):
        p, y = P[:, i], Y[:, i]
        r = float(np.corrcoef(p, y)[0, 1])
        out[d] = {"mae": float(np.abs(p - y).mean() * 4), "pearson": r,
                  "ccc": float(2 * r * p.std() * y.std() /
                               (p.var() + y.var() + (p.mean() - y.mean()) ** 2)),
                  "r2": float(1 - ((p - y) ** 2).mean() / y.var())}
    out["macro"] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ("mae", "pearson", "ccc", "r2")}
    return out


def main():
    tag = sys.argv[1]
    Ps, Ys, Bs = [], [], []
    for f in range(5):
        a = pd.read_parquet(I / f"{tag}_seed0_fold{f}/sup96/oof_predictions.parquet")
        b = pd.read_parquet(C / f"outputs/simcse_e0/seed0_fold{f}/sup96/oof_predictions.parquet")
        assert a["id"].tolist() == b["id"].tolist()
        Ps.append(a[["raw_V", "raw_A", "raw_D"]].to_numpy())
        Bs.append(b[["raw_V", "raw_A", "raw_D"]].to_numpy())
        Ys.append(b[["y_V", "y_A", "y_D"]].to_numpy())
    P, B, Y = np.vstack(Ps), np.vstack(Bs), np.vstack(Ys)
    d = np.abs(P - Y).mean(1) * 4 - np.abs(B - Y).mean(1) * 4
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    out = {"tag": tag, "n": int(len(d)), "candidate": met(P, Y), "base": met(B, Y),
           "delta_mae": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)),
                                                   float(np.percentile(bs, 97.5))],
           "delta_ccc": float(met(P, Y)["macro"]["ccc"] - met(B, Y)["macro"]["ccc"]),
           "delta_r2": float(met(P, Y)["macro"]["r2"] - met(B, Y)["macro"]["r2"]),
           "per_dim": {x: met(P, Y)[x] for x in DIMS}}
    (I / f"{tag}_seed0_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
