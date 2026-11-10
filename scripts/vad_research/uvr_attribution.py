#!/usr/bin/env python3
"""Three-seed B0/B2 OOF attribution with sample-level dependence control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/hy-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2/outputs"
DATA = ROOT / "data/emobank_processed"
DIMS = ("V", "A", "D")


def load(arm, seed):
    frames = []
    for f in range(5):
        if arm == "B0":
            p = C / f"oof_sup_1600_lr1e4_bs64/seed{seed}_fold{f}/sup_predictions.parquet"
        else:
            p = C / f"simcse_e0/seed{seed}_fold{f}/sup_predictions.parquet"
        d = pd.read_parquet(p); d["fold"] = f; d["seed"] = seed
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    return d.merge(lb[["id", "text"]], on="id", how="left")


def met(y, p):
    r = np.corrcoef(p, y)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan
    return {"mae": float(np.abs(p - y).mean() * 4), "pearson": float(r),
            "ccc": float(2 * r * p.std() * y.std() / (p.var() + y.var() + (p.mean() - y.mean()) ** 2)),
            "r2": float(1 - ((p - y) ** 2).mean() / y.var()),
            "bias": float((p - y).mean() * 4), "sd": float(p.std() / y.std())}


def main():
    rep = {"per_seed": {}, "sample": {}, "groups": {}}
    # per-seed metrics
    for arm in ("B0", "B2"):
        rep["per_seed"][arm] = {}
        for s in (0, 1, 2):
            d = load(arm, s)
            rep["per_seed"][arm][str(s)] = {dim: met(d[f"y_{dim}"].to_numpy(), d[f"p_{dim}"].to_numpy()) for dim in DIMS}
            rep["per_seed"][arm][str(s)]["macro"] = {
                k: float(np.mean([rep["per_seed"][arm][str(s)][x][k] for x in DIMS]))
                for k in ("mae", "pearson", "ccc", "r2", "bias", "sd")}
    # average predictions over seeds per sample, then paired sample-level delta
    b0 = {s: load("B0", s).set_index("id") for s in (0, 1, 2)}
    b2 = {s: load("B2", s).set_index("id") for s in (0, 1, 2)}
    ids = sorted(set(b0[0].index) & set(b2[0].index))
    text = b0[0]["text"].to_dict()
    rows = []
    for i in ids:
        y = np.mean([b0[s].loc[i, [f"y_{x}" for x in DIMS]].to_numpy() for s in (0, 1, 2)], axis=0)
        p0 = np.mean([b0[s].loc[i, [f"p_{x}" for x in DIMS]].to_numpy() for s in (0, 1, 2)], axis=0)
        p2 = np.mean([b2[s].loc[i, [f"p_{x}" for x in DIMS]].to_numpy() for s in (0, 1, 2)], axis=0)
        rows.append({"id": i, "text": text[i], "y_V": y[0], "y_A": y[1], "y_D": y[2],
                     "b0_V": p0[0], "b0_A": p0[1], "b0_D": p0[2],
                     "b2_V": p2[0], "b2_A": p2[1], "b2_D": p2[2]})
    m = pd.DataFrame(rows)
    m["d_V"] = np.abs(m.b2_V - m.y_V) * 4 - np.abs(m.b0_V - m.y_V) * 4
    m["d_A"] = np.abs(m.b2_A - m.y_A) * 4 - np.abs(m.b0_A - m.y_A) * 4
    m["d_D"] = np.abs(m.b2_D - m.y_D) * 4 - np.abs(m.b0_D - m.y_D) * 4
    m["d_macro"] = m[["d_V", "d_A", "d_D"]].mean(1)
    m.to_csv(C.parent / "rankup_m1/uvr_sample_attribution.csv", index=False)
    rep["sample"] = {d: {"mean": float(m[f"d_{d}"].mean()),
                         "median": float(m[f"d_{d}"].median()),
                         "improved": int((m[f"d_{d}"] < 0).sum()),
                         "worsened": int((m[f"d_{d}"] > 0).sum())} for d in DIMS}
    rep["sample"]["macro"] = {"mean": float(m["d_macro"].mean()),
                              "improved": int((m["d_macro"] < 0).sum()),
                              "worsened": int((m["d_macro"] > 0).sum())}
    rng = np.random.default_rng(0)
    for d in ("d_V", "d_A", "d_D", "d_macro"):
        x = m[d].to_numpy(); bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        rep["sample"].setdefault("ci", {})[d] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # groups
    for dim in DIMS:
        y = m[f"y_{dim}"].to_numpy(); q = np.asarray(pd.qcut(y, 5, labels=False, duplicates="drop"))
        rep["groups"][dim] = {}
        for b in range(int(np.nanmax(q)) + 1):
            sel = q == b
            rep["groups"][dim][str(b)] = {
                "n": int(sel.sum()),
                "d_mean": float(m.loc[sel, f"d_{dim}"].mean()),
                "d_ci": [float(np.percentile(m.loc[sel, f"d_{dim}"].to_numpy()[rng.integers(0, sel.sum(), (2000, sel.sum()))].mean(1), 2.5)),
                         float(np.percentile(m.loc[sel, f"d_{dim}"].to_numpy()[rng.integers(0, sel.sum(), (2000, sel.sum()))].mean(1), 97.5))],
            }
    (C.parent / "rankup_m1/uvr_attribution.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
