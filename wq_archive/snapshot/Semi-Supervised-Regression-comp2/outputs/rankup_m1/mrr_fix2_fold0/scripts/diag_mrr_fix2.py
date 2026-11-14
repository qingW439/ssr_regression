#!/usr/bin/env python3
"""Post-hoc mechanism diagnostics for RESEARCH_0022_FIX2.

Reads the frozen FIX2 predictions only.  The fold0 labels are used solely for
descriptive diagnostics *after* all candidate decisions were frozen; nothing
here selects an arm, hyperparameter or threshold.  The oracle affine is not a
usable model: it is an upper bound on what a per-dimension linear rescaling
could achieve on these 100 rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).with_name("FIX2_predictions.parquet")
DIMS = ["V", "A", "D"]
ARMS = ["C0", "C1", "C2P", "C2R", "C3R"]


def metrics(y, p):
    mae = np.abs(p - y).mean() * 4
    pear = np.corrcoef(p, y)[0, 1]
    return {"mae": float(mae), "pearson": float(pear)}


def macro(y, p):
    per = {d: metrics(y[:, j], p[:, j]) for j, d in enumerate(DIMS)}
    return {"mae": float(np.mean([per[d]["mae"] for d in DIMS])),
            "pearson": float(np.mean([per[d]["pearson"] for d in DIMS])),
            "per_dim": per}


def oracle_affine(y, p):
    """Least-squares y ~ a*p + b per dimension, then clip to [0,1]."""
    out = np.empty_like(p, dtype=np.float64)
    coef = {}
    for j, d in enumerate(DIMS):
        X = np.stack([p[:, j], np.ones(len(p))], 1)
        a, b = np.linalg.lstsq(X, y[:, j], rcond=None)[0]
        out[:, j] = np.clip(a * p[:, j] + b, 0.0, 1.0)
        coef[d] = {"a": float(a), "b": float(b)}
    return out, coef


def main():
    df = pd.read_parquet(P)
    y = df[[f"y_{d}" for d in DIMS]].to_numpy(float)
    preds = {a: df[[f"{a}_{d}" for d in DIMS]].to_numpy(float) for a in ARMS}

    res = {"task_id": "RESEARCH_0022_FIX2", "diagnostic_only": True,
           "n": int(len(df)), "note": "post-hoc; labels used only for descriptive "
           "diagnostics, never for arm/hyperparameter selection",
           "arms": {}, "oracle_affine": {}, "correction_corr": {}}

    for a in ARMS:
        res["arms"][a] = macro(y, preds[a])
        op, coef = oracle_affine(y, preds[a])
        res["oracle_affine"][a] = {"macro": macro(y, op), "coefficients": coef}

    corr = {}
    for a in ("C1", "C2P", "C2R", "C3R"):
        ca = preds[a] - preds["C0"]
        for b in ("C2P", "C2R", "C3R"):
            if a == b:
                continue
            cb = preds[b] - preds["C0"]
            corr[f"{a}_vs_{b}"] = [float(np.corrcoef(ca[:, j], cb[:, j])[0, 1])
                                   for j in range(3)]
    res["correction_corr"] = corr

    # per-sample macro |error| differences (1-5 scale); descriptive only
    def sample_ae(p):
        return np.abs(p - y).mean(1) * 4

    diffs = {f"{a}_minus_C0": (sample_ae(preds[a]) - sample_ae(preds["C0"])).tolist()
             for a in ARMS if a != "C0"}
    res["per_sample_delta_mae"] = {
        k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "improved": int((np.array(v) < 0).sum()),
            "worsened": int((np.array(v) > 0).sum())}
        for k, v in diffs.items()}

    out = Path(__file__).with_name("RESEARCH_0022_fix2_diag.json")
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({a: res["arms"][a]["mae"] for a in ARMS}, indent=2))
    print(json.dumps({a: res["oracle_affine"][a]["macro"]["mae"] for a in ARMS}, indent=2))
    print("C0 oracle", res["oracle_affine"]["C0"]["macro"]["mae"])
    print("wrote", out)


if __name__ == "__main__":
    main()
