#!/usr/bin/env python3
"""Aggregate one supervised-recipe tag (5 folds x 3 seeds) into OOF macro metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")
SCALE = 4.0


def metrics(p, y):
    mp, my = p.mean(), y.mean()
    vp, vy = p.var(), y.var()
    cov = ((p - mp) * (y - my)).mean()
    return dict(mae=float(np.abs(p - y).mean() * SCALE),
                pearson=float(cov / np.sqrt(vp * vy)),
                sd_ratio=float(np.sqrt(vp / vy)),
                ccc=float(2 * cov / (vp + vy + (mp - my) ** 2)),
                r2=float(1 - ((p - y) ** 2).mean() / vy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    per = {}
    for s in (0, 1, 2):
        parts = [pd.read_parquet(a.root / f"outputs/oof_sup_{a.tag}" / f"seed{s}_fold{f}"
                                 / "sup_predictions.parquet") for f in range(5)
                 if (a.root / f"outputs/oof_sup_{a.tag}" / f"seed{s}_fold{f}"
                     / "sup_predictions.parquet").exists()]
        if len(parts) != 5:
            print(f"seed{s}: only {len(parts)}/5 folds"); continue
        df = pd.concat(parts, ignore_index=True)
        po, yo = df[["p_V", "p_A", "p_D"]].to_numpy(), df[["y_V", "y_A", "y_D"]].to_numpy()
        per[f"seed{s}"] = {k: float(np.mean([metrics(po[:, i], yo[:, i])[k] for i in range(3)]))
                           for k in ("mae", "pearson", "sd_ratio", "ccc", "r2")}
        print(f"seed{s}: MAE={per[f'seed{s}']['mae']:.5f} r={per[f'seed{s}']['pearson']:.4f} "
              f"CCC={per[f'seed{s}']['ccc']:.4f} R2={per[f'seed{s}']['r2']:.4f}")
    if len(per) == 3:
        mean = {k: float(np.mean([per[f"seed{s}"][k] for s in (0, 1, 2)])) for k in
                ("mae", "pearson", "sd_ratio", "ccc", "r2")}
        sd = {k: float(np.std([per[f"seed{s}"][k] for s in (0, 1, 2)])) for k in ("mae", "ccc", "r2")}
        print(f"\n[{a.tag}] MEAN MAE={mean['mae']:.5f}±{sd['mae']:.5f} r={mean['pearson']:.4f} "
              f"sd={mean['sd_ratio']:.4f} CCC={mean['ccc']:.4f}±{sd['ccc']:.4f} "
              f"R2={mean['r2']:.4f}±{sd['r2']:.4f}")
        out = {"tag": a.tag, "per_seed": per, "mean": mean, "sd": sd}
        p = a.out or (a.root / "outputs/audit_e0" / f"agg_{a.tag}.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print("WROTE", p)


if __name__ == "__main__":
    main()
