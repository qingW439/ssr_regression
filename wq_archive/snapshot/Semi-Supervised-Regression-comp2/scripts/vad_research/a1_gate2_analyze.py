import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("outputs/simcse_e0")
S = 4.0
DIMS = ("raw_V", "raw_A", "raw_D")
YCOLS = ("y_V", "y_A", "y_D")


def met(p, y):
    mp, my = p.mean(0), y.mean(0)
    vp, vy = p.var(0), y.var(0)
    cov = ((p - mp) * (y - my)).mean(0)
    return dict(mae=float(np.abs(p - y).mean() * S),
                r=float(np.mean(cov / np.sqrt(vp * vy))),
                ccc=float(np.mean(2 * cov / (vp + vy + (mp - my) ** 2))),
                r2=float(np.mean(1 - ((p - y) ** 2).mean(0) / vy)),
                sd=float(np.mean(np.sqrt(vp / vy))))


def load(sub, seed=0):
    P, Y = [], []
    for f in range(5):
        d = R / f"seed{seed}_fold{f}" / sub / "oof_predictions.parquet"
        if not d.exists():
            return None, None
        t = pd.read_parquet(d)
        P.append(t[list(DIMS)].to_numpy(float))
        Y.append(t[list(YCOLS)].to_numpy(float))
    return np.vstack(P), np.vstack(Y)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    arms = {"E1": "sup96", "P0": "p0_teacher", "P0+Uniform": "p0_uniform",
            "P0+A1": "p0_a1", "P0+A1shuf": "p0_a1_shuf"}
    A = {}
    for k, sub in arms.items():
        P, Y = load(sub, seed)
        A[k] = (P, Y)
        if P is None:
            print(f"{k:11s} missing")
            continue
        m = met(P, Y)
        print(f"{k:11s} n={len(P)} MAE={m['mae']:.5f} r={m['r']:.4f} "
              f"CCC={m['ccc']:.4f} R2={m['r2']:.4f} sd={m['sd']:.4f}")

    print()
    pairs = [("P0+A1", "P0+Uniform"), ("P0+A1", "P0"), ("P0+A1", "E1"), ("P0+A1shuf", "P0+A1")]
    out = {}
    for a, b in pairs:
        if A[a][0] is None or A[b][0] is None:
            continue
        Pa, Ya = A[a]
        Pb, Yb = A[b]
        d = np.abs(Pa - Ya).mean(1) * S - np.abs(Pb - Yb).mean(1) * S
        idx = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        ma, mb = met(Pa, Ya), met(Pb, Yb)
        out[f"{a}-{b}"] = dict(d_mae=float(d.mean()), ci95=[float(lo), float(hi)],
                               d_ccc=ma["ccc"] - mb["ccc"], d_r2=ma["r2"] - mb["r2"],
                               d_r=ma["r"] - mb["r"], d_sd=ma["sd"] - mb["sd"])
        print(f"{a}-{b}: dMAE={d.mean():+.5f} [{lo:+.5f},{hi:+.5f}] "
              f"dCCC={ma['ccc']-mb['ccc']:+.4f} dR2={ma['r2']-mb['r2']:+.4f} "
              f"dSD={ma['sd']-mb['sd']:+.4f}")
    Path("outputs/audit_e0/a1_gate2.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
