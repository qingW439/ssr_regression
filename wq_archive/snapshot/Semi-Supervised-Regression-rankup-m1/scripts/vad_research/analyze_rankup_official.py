#!/usr/bin/env python3
"""Aggregate official-recipe RankUp arms for seed0 five folds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2"
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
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


def load(arm, f):
    p = R / f"off_{arm}_seed0_fold{f}/sup96/oof_predictions.parquet"
    d = pd.read_parquet(p)
    return d[["raw_V", "raw_A", "raw_D"]].to_numpy(), d[["y_V", "y_A", "y_D"]].to_numpy(), d["id"].tolist()


def main():
    arms = sys.argv[1:] or ["b0", "b1", "b2", "b3"]
    out = {}
    for arm in arms:
        Ps, Ys = [], []
        for f in range(5):
            P, Y, _ = load(arm, f); Ps.append(P); Ys.append(Y)
        out[arm] = met(np.vstack(Ps), np.vstack(Ys))
        print(arm, {k: round(v, 5) for k, v in out[arm]["macro"].items()}, flush=True)
    if "b2" in out:
        P2, Y2 = [], []
        for f in range(5):
            P, Y, _ = load("b2", f); P2.append(P); Y2.append(Y)
        P2, Y2 = np.vstack(P2), np.vstack(Y2)
        for arm in arms:
            if arm == "b2": continue
            P, Y, _ = [], [], []
            for f in range(5):
                a, b, _ = load(arm, f); P.append(a); Y.append(b)
            P, Y = np.vstack(P), np.vstack(Y)
            d = np.abs(P - Y).mean(1) * 4 - np.abs(P2 - Y2).mean(1) * 4
            rng = np.random.default_rng(0); bs = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
            out[f"{arm}_minus_b2"] = {"d_mae": float(d.mean()),
                                       "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            print(f"{arm}-b2 dMAE {d.mean():+.5f} [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}]", flush=True)
    (R / "official_seed0_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", R / "official_seed0_summary.json")


if __name__ == "__main__":
    main()
