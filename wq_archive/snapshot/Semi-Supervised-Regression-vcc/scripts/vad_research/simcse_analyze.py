#!/usr/bin/env python3
"""Component-1 (E-DAPT) screening: is E1 on the adapted encoder better than E1 on the original?

The base arm (`sup_predictions.parquet`) and the branch arms (`oof_predictions.parquet`) are
written in the same holdout row order (both iterate the fold's `lb_hold`), so alignment is done
by POSITION with an explicit assertion that the label columns agree.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.vad_research.five_arm_analyze import boot_ci, lde, macro, metrics  # noqa: E402

DIMS = ("V", "A", "D")
SCALE = 4.0


def read_arm(root, rel, s, f, kind, sub=""):
    d = root / rel / f"seed{s}_fold{f}"
    p = (d / "sup_predictions.parquet") if kind == "base" else (d / sub / "oof_predictions.parquet")
    if not p.exists():
        return None
    t = pd.read_parquet(p)
    cols = ["p_V", "p_A", "p_D"] if kind == "base" else ["raw_V", "raw_A", "raw_D"]
    return t, t[["y_V", "y_A", "y_D"]].to_numpy(float), t[cols].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/simcse_screen.json"))
    a = ap.parse_args()
    s = a.seed
    specs = {"E1_orig": ("outputs/strong_b1600", "branch", "sup96"),
             "E0_dapt": ("outputs/simcse_e0", "base", ""),
             "E1_dapt": ("outputs/simcse_e0", "branch", "sup96")}
    frames = {}
    for name, (rel, kind, sub) in specs.items():
        P, Y = [], []
        for f in range(5):
            r = read_arm(a.root, rel, s, f, kind, sub)
            if r is None:
                continue
            _, y, p = r
            P.append(p); Y.append(y)
        if not P:
            print(f"{name}: no data"); continue
        frames[name] = (np.vstack(P), np.vstack(Y))
        m = macro(np.vstack(P), np.vstack(Y))
        pdm = {DIMS[i]: metrics(np.vstack(P)[:, i], np.vstack(Y)[:, i]) for i in range(3)}
        frames[name] = frames[name] + (pdm,)
        print(f"seed{s} {name:9s} n={len(np.vstack(P))} MAE={m['mae']:.5f} r={m['pearson']:.4f} "
              f"CCC={m['ccc']:.4f} R2={m['r2']:.4f} sd={m['sd_ratio']:.4f}")
        print("   per-dim:", {d: {k: round(pdm[d][k], 4) for k in ("mae", "ccc", "r2")} for d in DIMS})

    res = {"seed": s, "contrasts": {}, "arms": {}}
    for name, (P, Y, pdm) in frames.items():
        m = macro(P, Y)
        res["arms"][name] = dict(oof=m, per_dim=pdm, n=int(len(P)))
    for hi, lo in (("E1_dapt", "E1_orig"), ("E0_dapt", "E1_orig"), ("E1_dapt", "E0_dapt")):
        if hi not in frames or lo not in frames:
            continue
        Ph, Yh, _ = frames[hi]
        Pl, Yl, _ = frames[lo]
        assert len(Ph) == len(Pl) and np.allclose(Yh, Yl, atol=1e-6), f"misaligned {hi}/{lo}"
        d = np.abs(Ph - Yh).mean(1) * SCALE - np.abs(Pl - Yl).mean(1) * SCALE
        lo95, hi95 = boot_ci(d)
        mh, ml = macro(Ph, Yh), macro(Pl, Yl)
        res["contrasts"][f"{hi}_minus_{lo}"] = dict(
            d_mae=float(d.mean()), ci95=[lo95, hi95], d_ccc=mh["ccc"] - ml["ccc"],
            d_r2=mh["r2"] - ml["r2"], d_pearson=mh["pearson"] - ml["pearson"],
            d_sd=mh["sd_ratio"] - ml["sd_ratio"])
        print(f"{hi} - {lo}: dMAE={d.mean():+.5f} [{lo95:+.5f},{hi95:+.5f}] "
              f"dCCC={mh['ccc']-ml['ccc']:+.4f} dR2={mh['r2']-ml['r2']:+.4f} "
              f"dPearson={mh['pearson']-ml['pearson']:+.4f} dSD={mh['sd_ratio']-ml['sd_ratio']:+.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
