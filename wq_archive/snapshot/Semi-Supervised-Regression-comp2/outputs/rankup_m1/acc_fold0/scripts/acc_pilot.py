#!/usr/bin/env python3
"""ACC pilot: Atypicality-Conditional Calibration on B2 fold0.

Candidate (pre-registered form): per-dimension OLS
    y_d = a_d + b_d*p_d + c_d*z + e_d*(p_d*z)
fit on the 400 cross-fitted B2 OOF predictions from folds 1-4, where z is the
z-scored mean cosine distance to the 50 nearest *unlabeled* texts (frozen UVR).
Applied to the 100 fold0 B2 predictions, clipped to [0,1].

Control: the same fold0 B2 predictions, no calibration.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "acc"
DIMS = ["V", "A", "D"]
RNG = np.random.default_rng(20261111)


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mae = np.abs(p - y).mean() * 4
    pear = np.corrcoef(p, y)[0, 1]
    # CCC
    cov = ((p - p.mean()) * (y - y.mean())).mean()
    ccc = 2 * cov / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sd_ratio = p.std(ddof=0) / (y.std(ddof=0) + 1e-12)
    bias = (p - y).mean() * 4
    return dict(mae=float(mae), pearson=float(pear), ccc=float(ccc),
                r2=float(r2), sd_ratio=float(sd_ratio), bias=float(bias))


def fit_predict(train, hold, zcol="dens_z"):
    out = {}
    coefs = {}
    for d in DIMS:
        y = train[f"y_{d}"].values
        p = train[f"p_{d}"].values
        z = train[zcol].values
        X = np.column_stack([np.ones(len(p)), p, z, p * z])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        ph = hold[f"p_{d}"].values
        zh = hold[zcol].values
        Xh = np.column_stack([np.ones(len(ph)), ph, zh, ph * zh])
        out[d] = np.clip(Xh @ beta, 0.0, 1.0)
        coefs[d] = [float(x) for x in beta]
    return out, coefs


def eval_arm(hold, preds):
    per = {d: metrics(hold[f"y_{d}"].values, preds[d]) for d in DIMS}
    return {
        "macro": {k: float(np.mean([per[d][k] for d in DIMS]))
                  for k in ["mae", "pearson", "ccc", "r2", "sd_ratio", "bias"]},
        "per_dim": per,
    }


def paired_boot(hold, pa, pb, n=10000):
    y = hold[[f"y_{d}" for d in DIMS]].values
    ea = np.abs(pa - y).mean(1) * 4
    eb = np.abs(pb - y).mean(1) * 4
    diff = ea - eb  # candidate - control
    idx = RNG.integers(0, len(diff), size=(n, len(diff)))
    boots = diff[idx].mean(1)
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
        "p_boot_two_sided": float(2 * min((boots >= 0).mean(), (boots <= 0).mean())),
        "improved": int((diff < 0).sum()), "worsened": int((diff > 0).sum()),
        "sign_p": float(2 * min(
            sum(math.comb(len(diff), k) for k in range(0, (diff < 0).sum() + 1)),
            sum(math.comb(len(diff), k) for k in range(0, (diff > 0).sum() + 1))) / 2 ** len(diff)),
    }


def main():
    dfs = []
    for f in range(5):
        d = pd.read_parquet(ROOT / f"b2_sup_fold{f}.parquet")
        d["id"] = d["id"].astype(str)
        d["fold"] = f
        dfs.append(d)
    pred = pd.concat(dfs, ignore_index=True)
    dens = pd.read_csv(ROOT / "density.csv")
    dens["id"] = dens["id"].astype(str)
    pred = pred.merge(dens[["id", "density", "dens_z"]], on="id", how="left", validate="one_to_one")
    assert pred["density"].notna().all()
    train = pred[pred["fold"] != 0].reset_index(drop=True)
    hold = pred[pred["fold"] == 0].reset_index(drop=True)

    cand, coefs = fit_predict(train, hold)
    ctrl = {d: hold[f"p_{d}"].values for d in DIMS}
    ctrl_eval = eval_arm(hold, ctrl)
    cand_eval = eval_arm(hold, cand)

    # Unlabeled-information ablation: permute density across the 500 texts,
    # refit and reapply. One fixed permutation for the headline, plus 100 for a null.
    perm_maes = []
    for _ in range(100):
        perm = pred.copy()
        perm["dens_z"] = RNG.permutation(perm["dens_z"].values)
        tr = perm[perm["fold"] != 0].reset_index(drop=True)
        ho = perm[perm["fold"] == 0].reset_index(drop=True)
        pc, _ = fit_predict(tr, ho)
        perm_maes.append(eval_arm(ho, pc)["macro"]["mae"])
    perm_maes = np.array(perm_maes)

    res = {
        "candidate": "ACC (Atypicality-Conditional Calibration)",
        "control": ctrl_eval, "candidate_eval": cand_eval,
        "delta_macro_mae": cand_eval["macro"]["mae"] - ctrl_eval["macro"]["mae"],
        "delta_macro_pearson": cand_eval["macro"]["pearson"] - ctrl_eval["macro"]["pearson"],
        "delta_macro_ccc": cand_eval["macro"]["ccc"] - ctrl_eval["macro"]["ccc"],
        "delta_macro_r2": cand_eval["macro"]["r2"] - ctrl_eval["macro"]["r2"],
        "min_per_dim_r2": float(min(cand_eval["per_dim"][d]["r2"] for d in DIMS)),
        "coefs": coefs,
        "paired_boot": paired_boot(hold, np.column_stack([cand[d] for d in DIMS]),
                                   np.column_stack([ctrl[d] for d in DIMS])),
        "permuted_density_mae": {
            "mean": float(perm_maes.mean()), "std": float(perm_maes.std()),
            "q025": float(np.quantile(perm_maes, .025)),
            "q975": float(np.quantile(perm_maes, .975)),
            "candidate_percentile": float((perm_maes > cand_eval["macro"]["mae"]).mean()),
        },
        "n": {"train": len(train), "holdout": len(hold)},
        "density_stats": {
            "train_mean": float(train["density"].mean()),
            "holdout_mean": float(hold["density"].mean()),
        },
    }
    with open(ROOT / "ACC_pilot_metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    out = hold[["id", "y_V", "y_A", "y_D"]].copy()
    for d in DIMS:
        out[f"ctrl_{d}"] = ctrl[d]
        out[f"acc_{d}"] = cand[d]
    out.to_parquet(ROOT / "ACC_pilot_predictions.parquet", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
