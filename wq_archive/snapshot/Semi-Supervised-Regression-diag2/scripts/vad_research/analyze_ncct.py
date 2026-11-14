#!/usr/bin/env python3
"""Aggregate NCCT OOF folds against the frozen UVR-SimCSE baseline."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2"
D = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-diag2/outputs/diag2")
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
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ns, bs = [], []
    for f in range(5):
        p = D / f"ncct_seed{seed}_fold{f}/oof_predictions.parquet"
        if not p.exists():
            print(f"missing {p}"); return
        n = pd.read_parquet(p)
        b = pd.read_parquet(C / f"outputs/simcse_e0/seed{seed}_fold{f}/sup96/oof_predictions.parquet")
        assert n["id"].tolist() == b["id"].tolist()
        ns.append(n); bs.append(b)
    n = pd.concat(ns, ignore_index=True); b = pd.concat(bs, ignore_index=True)
    Y = n[["y_V", "y_A", "y_D"]].to_numpy()
    Pn = n[["raw_V", "raw_A", "raw_D"]].to_numpy()
    Pb = b[["raw_V", "raw_A", "raw_D"]].to_numpy()
    d = np.abs(Pn - Y).mean(1) * 4 - np.abs(Pb - Y).mean(1) * 4
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    out = {"seed": seed, "n": int(len(d)),
           "ncct": met(Pn, Y), "base": met(Pb, Y),
           "delta_mae": float(d.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                                   float(np.percentile(boot, 97.5))],
           "delta_ccc": float(met(Pn, Y)["macro"]["ccc"] - met(Pb, Y)["macro"]["ccc"]),
           "delta_r2": float(met(Pn, Y)["macro"]["r2"] - met(Pb, Y)["macro"]["r2"])}
    for name, arm in (("ncct", Pn), ("base", Pb)):
        out[f"{name}_per_dim"] = {x: met(arm, Y)[x] for x in DIMS}
    (D / f"ncct_seed{seed}_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
