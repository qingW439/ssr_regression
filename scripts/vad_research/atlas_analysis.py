#!/usr/bin/env python3
"""Baseline failure atlas for seed0 B0/B2 five-fold OOF predictions."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/hy-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2/outputs"
DATA = ROOT / "data/emobank_processed"
DIMS = ("V", "A", "D")


def load(arm):
    frames = []
    for f in range(5):
        if arm == "B0":
            p = C / f"strong_b1600/seed0_fold{f}/sup96/oof_predictions.parquet"
        else:
            p = C / f"simcse_e0/seed0_fold{f}/sup96/oof_predictions.parquet"
        d = pd.read_parquet(p)
        d["fold"] = f
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    d = d.merge(lb[["id", "text"]], on="id", how="left")
    return d


def metrics(y, p):
    r = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 0 and np.std(y) > 0 else float("nan")
    ccc = float(2 * r * p.std() * y.std() / (p.var() + y.var() + (p.mean() - y.mean()) ** 2))
    return {"mae": float(np.abs(p - y).mean() * 4), "pearson": r, "ccc": ccc,
            "r2": float(1 - ((p - y) ** 2).mean() / y.var()),
            "bias": float((p - y).mean() * 4), "sd_ratio": float(p.std() / y.std())}


def main():
    d = {a: load(a) for a in ("B0", "B2")}
    # align by id
    m = d["B0"].merge(d["B2"], on=["id", "fold", "text"], suffixes=("_b0", "_b2"))
    assert len(m) == 500, len(m)
    rep = {"n": 500, "folds": 5, "per_arm": {}, "per_dim_bins": {}, "length": {},
           "keywords": {}, "uvr_delta": {}}
    for arm in ("B0", "B2"):
        rep["per_arm"][arm] = {}
        for dim in DIMS:
            rep["per_arm"][arm][dim] = metrics(m[f"y_{dim}_b0"].to_numpy(), m[f"raw_{dim}_{arm.lower()}"].to_numpy())
        rep["per_arm"][arm]["macro"] = {k: float(np.mean([rep["per_arm"][arm][x][k] for x in DIMS]))
                                        for k in ("mae", "pearson", "ccc", "r2", "bias", "sd_ratio")}
    # quantile bins of true label per dim
    for dim in DIMS:
        y = m[f"y_{dim}_b0"].to_numpy()
        yb = np.asarray(pd.qcut(y, 5, labels=False, duplicates="drop"))
        rep["per_dim_bins"][dim] = {}
        for b in range(int(np.nanmax(yb)) + 1):
            sel = yb == b
            if not sel.any(): continue
            row = {"n": int(sel.sum()), "y_mean": float(y[sel].mean())}
            for arm in ("B0", "B2"):
                row[arm] = metrics(y[sel], m.loc[sel, f"raw_{dim}_{arm.lower()}"].to_numpy())
            rep["per_dim_bins"][dim][str(b)] = row
    # length
    m["nchar"] = m["text"].str.len()
    for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 10**9)):
        sel = (m["nchar"] >= lo) & (m["nchar"] < hi)
        if sel.sum() == 0: continue
        rep["length"][f"{lo}-{hi}"] = {"n": int(sel.sum())}
        for arm in ("B0", "B2"):
            rep["length"][f"{lo}-{hi}"][arm] = {
                dim: metrics(m.loc[sel, f"y_{dim}_b0"].to_numpy(), m.loc[sel, f"raw_{dim}_{arm.lower()}"].to_numpy())
                for dim in DIMS}
    # keyword heuristics
    pats = {"negation": r"\b(not|no|never|n't|cannot|can't|don't|doesn't|didn't|isn't|wasn't|aren't)\b",
            "contrast": r"\b(but|however|although|though|yet|still)\b",
            "intensifier": r"\b(very|really|extremely|so|too|quite|highly)\b"}
    for name, pat in pats.items():
        sel = m["text"].str.contains(pat, case=False, regex=True).fillna(False)
        rep["keywords"][name] = {"n": int(sel.sum())}
        if sel.sum() >= 5:
            for arm in ("B0", "B2"):
                rep["keywords"][name][arm] = {
                    dim: metrics(m.loc[sel, f"y_{dim}_b0"].to_numpy(), m.loc[sel, f"raw_{dim}_{arm.lower()}"].to_numpy())
                    for dim in DIMS}
    # UVR - raw per-sample delta
    delta = {}
    for dim in DIMS:
        delta[dim] = np.abs(m[f"raw_{dim}_b2"] - m[f"y_{dim}_b0"]) * 4 - np.abs(m[f"raw_{dim}_b0"] - m[f"y_{dim}_b0"]) * 4
    dm = np.mean([delta[x] for x in DIMS], axis=0)
    m["uvr_delta"] = dm
    rep["uvr_delta"] = {"mean": float(dm.mean()), "median": float(np.median(dm)),
                        "improved_n": int((dm < 0).sum()), "worsened_n": int((dm > 0).sum())}
    # bootstrap CI of mean delta
    rng = np.random.default_rng(0)
    bs = dm[rng.integers(0, len(dm), (10000, len(dm)))].mean(1)
    rep["uvr_delta"]["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # examples
    cols = ["id", "text", "fold", "y_V_b0", "raw_V_b0", "raw_V_b2", "y_A_b0", "raw_A_b0", "raw_A_b2", "y_D_b0", "raw_D_b0", "raw_D_b2", "uvr_delta"]
    m[cols].sort_values("uvr_delta").head(10).to_csv(ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1/atlas_top_improved.csv", index=False)
    m[cols].sort_values("uvr_delta", ascending=False).head(10).to_csv(ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1/atlas_top_worsened.csv", index=False)
    (ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1/atlas.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
