#!/usr/bin/env python3
"""ACC FIX1: within-fold standardized p-only calibration.

DIAG (ACC_ROOT_CAUSE_20261111.md, R1/R2) found that the ACC calibrator transfers
an affine map fitted on folds 1-4 OOF predictions to fold0, where the p-scale and
p-offset differ.  The pre-registered minimal repair F1 is:

    p*_d = (p_d - mean_fold(p_d)) / sd_fold(p_d)     # per source fold, p only
    y_d  = a_d + b_d * p*_d                          # fit on the 400 OOF rows
    fold0 uses fold0's own p mean/sd (predictions only, no labels)

Only the calibrator input changes.  The density term is dropped because DIAG R3
showed it is null/harmful; no model is trained and no hyperparameter is swept.
The control is the same B2 fold0 predictions (identity), i.e. the same script,
same seed, same frozen B2 model.
"""
import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ["V", "A", "D"]
RNG_SEED = 20261111
BOOT_N = 10000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mae = np.abs(p - y).mean() * 4
    pear = np.corrcoef(p, y)[0, 1]
    cov = ((p - p.mean()) * (y - y.mean())).mean()
    ccc = 2 * cov / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sd_ratio = p.std(ddof=0) / (y.std(ddof=0) + 1e-12)
    bias = (p - y).mean() * 4
    return dict(mae=float(mae), pearson=float(pear), ccc=float(ccc),
                r2=float(r2), sd_ratio=float(sd_ratio), bias=float(bias))


def eval_arm(hold, preds):
    per = {d: metrics(hold[f"y_{d}"].values, preds[d]) for d in DIMS}
    return {
        "macro": {k: float(np.mean([per[d][k] for d in DIMS]))
                  for k in ["mae", "pearson", "ccc", "r2", "sd_ratio", "bias"]},
        "per_dim": per,
    }


def ols(x, y):
    X = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    beta, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    return beta


def fit_raw_p(train, hold):
    preds, beta = {}, {}
    for d in DIMS:
        b = ols(train[f"p_{d}"].values, train[f"y_{d}"].values)
        preds[d] = np.clip(b[0] + b[1] * hold[f"p_{d}"].values, 0.0, 1.0)
        beta[d] = [float(x) for x in b]
    return preds, beta


def fit_std_p(train, hold):
    """F1: standardize p within each source fold, then fit y = a + b p*."""
    preds, beta, std = {}, {}, {}
    for d in DIMS:
        ztr = np.empty(len(train), float)
        fold_stats = {}
        for f in sorted(train["fold"].unique()):
            m = (train["fold"] == f).values
            mu = float(train.loc[m, f"p_{d}"].mean())
            sd = float(train.loc[m, f"p_{d}"].std(ddof=0))
            ztr[m] = (train.loc[m, f"p_{d}"].values - mu) / sd
            fold_stats[int(f)] = {"mean": mu, "sd": sd}
        b = ols(ztr, train[f"y_{d}"].values)
        mu0 = float(hold[f"p_{d}"].mean())
        sd0 = float(hold[f"p_{d}"].std(ddof=0))
        zh = (hold[f"p_{d}"].values - mu0) / sd0
        preds[d] = np.clip(b[0] + b[1] * zh, 0.0, 1.0)
        beta[d] = [float(x) for x in b]
        std[d] = {"train_folds": fold_stats, "fold0": {"mean": mu0, "sd": sd0}}
    return preds, beta, std


def fit_full_acc(train, hold):
    """Reproduce the original ACC calibrator (sanity check against its metrics)."""
    preds, beta = {}, {}
    for d in DIMS:
        tr = train
        X = np.column_stack([np.ones(len(tr)), tr[f"p_{d}"].values,
                             tr["dens_z"].values,
                             tr[f"p_{d}"].values * tr["dens_z"].values])
        b, *_ = np.linalg.lstsq(X, tr[f"y_{d}"].values, rcond=None)
        Xh = np.column_stack([np.ones(len(hold)), hold[f"p_{d}"].values,
                              hold["dens_z"].values,
                              hold[f"p_{d}"].values * hold["dens_z"].values])
        preds[d] = np.clip(Xh @ b, 0.0, 1.0)
        beta[d] = [float(x) for x in b]
    return preds, beta


def fit_std_p_plus_density(train, hold):
    """Attribution only: keep F1's standardized p and add back ACC's density terms."""
    preds, beta, std = {}, {}, {}
    for d in DIMS:
        ztr = np.empty(len(train), float)
        for f in sorted(train["fold"].unique()):
            m = (train["fold"] == f).values
            mu = float(train.loc[m, f"p_{d}"].mean())
            sd = float(train.loc[m, f"p_{d}"].std(ddof=0))
            ztr[m] = (train.loc[m, f"p_{d}"].values - mu) / sd
        z = train["dens_z"].values
        X = np.column_stack([np.ones(len(train)), ztr, z, ztr * z])
        b, *_ = np.linalg.lstsq(X, train[f"y_{d}"].values, rcond=None)
        mu0 = float(hold[f"p_{d}"].mean())
        sd0 = float(hold[f"p_{d}"].std(ddof=0))
        zh = (hold[f"p_{d}"].values - mu0) / sd0
        zhz = hold["dens_z"].values
        Xh = np.column_stack([np.ones(len(hold)), zh, zhz, zh * zhz])
        preds[d] = np.clip(Xh @ b, 0.0, 1.0)
        beta[d] = [float(x) for x in b]
        std[d] = {"fold0": {"mean": mu0, "sd": sd0}}
    return preds, beta, std


def paired_boot(hold, pa, pb, n=BOOT_N, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    y = hold[[f"y_{d}" for d in DIMS]].values
    ea = np.abs(pa - y).mean(1) * 4
    eb = np.abs(pb - y).mean(1) * 4
    diff = ea - eb  # candidate - control
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    boots = diff[idx].mean(1)
    improved = int((diff < 0).sum())
    worsened = int((diff > 0).sum())
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
        "p_boot_two_sided": float(2 * min((boots >= 0).mean(), (boots <= 0).mean())),
        "improved": improved,
        "worsened": worsened,
        "sign_p": float(2 * min(
            sum(math.comb(len(diff), k) for k in range(0, improved + 1)),
            sum(math.comb(len(diff), k) for k in range(0, worsened + 1))) / 2 ** len(diff)),
    }


def per_dim_boot(hold, pa, pb, n=BOOT_N, seed=RNG_SEED):
    rng = np.random.default_rng(seed + 1)
    out = {}
    for d in DIMS:
        y = hold[f"y_{d}"].values
        diff = np.abs(pa[:, DIMS.index(d)] - y) - np.abs(pb[:, DIMS.index(d)] - y)
        idx = rng.integers(0, len(diff), size=(n, len(diff)))
        boots = diff[idx].mean(1) * 4
        out[d] = {"delta_mae": float(diff.mean() * 4),
                  "ci95": [float(np.quantile(boots, .025)),
                           float(np.quantile(boots, .975))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="directory containing b2_sup_fold{0..4}.parquet and density.csv")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--task-id", default="RESEARCH_0021_FIX1")
    args = ap.parse_args()

    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---- load and validate the frozen B2 predictions ----------------------
    dfs = []
    for f in range(5):
        d = pd.read_parquet(data / f"b2_sup_fold{f}.parquet")
        d["id"] = d["id"].astype(str)
        d["fold"] = f
        dfs.append(d)
    pred = pd.concat(dfs, ignore_index=True)
    dens = pd.read_csv(data / "density.csv")
    dens["id"] = dens["id"].astype(str)
    pred = pred.merge(dens[["id", "density", "dens_z"]], on="id",
                      how="left", validate="one_to_one")
    if pred["density"].isna().any():
        raise SystemExit("density merge produced NaNs")
    if pred["id"].duplicated().any():
        raise SystemExit("duplicate ids across folds")
    folds_n = pred.groupby("fold").size().to_dict()
    if folds_n != {0: 100, 1: 100, 2: 100, 3: 100, 4: 100}:
        raise SystemExit(f"unexpected fold sizes: {folds_n}")
    for d in DIMS:
        for c in (f"y_{d}", f"p_{d}"):
            if pred[c].isna().any():
                raise SystemExit(f"NaN in {c}")

    train = pred[pred["fold"] != 0].reset_index(drop=True)
    hold = pred[pred["fold"] == 0].reset_index(drop=True)
    ctrl = {d: hold[f"p_{d}"].values.copy() for d in DIMS}

    # ---- F1 candidate ------------------------------------------------------
    cand, coefs, std = fit_std_p(train, hold)

    # ---- diagnostics (attribution only; not used for selection) -----------
    raw, raw_coefs = fit_raw_p(train, hold)
    acc_repro, acc_coefs = fit_full_acc(train, hold)
    std_dens, std_dens_coefs, _ = fit_std_p_plus_density(train, hold)

    ctrl_eval = eval_arm(hold, ctrl)
    cand_eval = eval_arm(hold, cand)
    variant_evals = {
        "raw_p_only": eval_arm(hold, raw),
        "std_p_only_F1": cand_eval,
        "std_p_plus_density": eval_arm(hold, std_dens),
        "acc_repro_full": eval_arm(hold, acc_repro),
    }

    pa = np.column_stack([cand[d] for d in DIMS])
    pb = np.column_stack([ctrl[d] for d in DIMS])

    delta_mae = cand_eval["macro"]["mae"] - ctrl_eval["macro"]["mae"]
    delta_pearson = cand_eval["macro"]["pearson"] - ctrl_eval["macro"]["pearson"]
    min_r2 = float(min(cand_eval["per_dim"][d]["r2"] for d in DIMS))

    delta_mae_pass = bool(delta_mae <= -0.0020)
    delta_pearson_pass = bool(delta_pearson >= 0.0050)
    min_r2_pass = bool(min_r2 >= -0.10)
    fixed = bool(delta_mae_pass or (delta_pearson_pass and min_r2_pass))

    per_dim_delta = {
        d: {"control": ctrl_eval["per_dim"][d]["mae"],
            "candidate": cand_eval["per_dim"][d]["mae"],
            "delta": cand_eval["per_dim"][d]["mae"] - ctrl_eval["per_dim"][d]["mae"]}
        for d in DIMS
    }

    script_path = Path(__file__).resolve()
    res = {
        "task_id": args.task_id,
        "candidate": "ACC FIX1 (within-fold standardized p-only calibration)",
        "status": "FIXED" if fixed else "FAILED",
        "control_mae": ctrl_eval["macro"]["mae"],
        "candidate_mae": cand_eval["macro"]["mae"],
        "delta_mae": delta_mae,
        "delta_pearson": delta_pearson,
        "min_per_dim_r2": min_r2,
        "checks": {
            "delta_mae_leq_-0.0020": delta_mae_pass,
            "delta_pearson_geq_+0.0050": delta_pearson_pass,
            "min_per_dim_r2_geq_-0.10": min_r2_pass,
            "fixed_rule": "delta_mae<=-0.0020 OR (delta_pearson>=+0.0050 AND min_per_dim_r2>=-0.10)",
        },
        "control": ctrl_eval,
        "candidate_eval": cand_eval,
        "delta_macro_ccc": cand_eval["macro"]["ccc"] - ctrl_eval["macro"]["ccc"],
        "delta_macro_r2": cand_eval["macro"]["r2"] - ctrl_eval["macro"]["r2"],
        "per_dim_delta_mae": per_dim_delta,
        "paired_boot": paired_boot(hold, pa, pb),
        "per_dim_boot": per_dim_boot(hold, pa, pb),
        "coefficients": coefs,
        "standardization": std,
        "variants": {
            k: {"macro_mae": v["macro"]["mae"],
                "per_dim_mae": {d: v["per_dim"][d]["mae"] for d in DIMS}}
            for k, v in variant_evals.items()
        },
        "variant_coefficients": {"raw_p_only": raw_coefs,
                                 "acc_repro_full": acc_coefs,
                                 "std_p_plus_density": std_dens_coefs},
        "n": {"train": int(len(train)), "holdout": int(len(hold))},
        "provenance": {
            "task_id": args.task_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "script": str(script_path),
            "script_sha256": sha256(script_path),
            "inputs": {
                **{f"b2_sup_fold{f}": sha256(data / f"b2_sup_fold{f}.parquet")
                   for f in range(5)},
                "density": sha256(data / "density.csv"),
            },
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "gpu_used": False,
            "training": "none (frozen B2 predictions; inference-time calibration only)",
        },
    }

    with open(out / "ACC_fix1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    save = hold[["id", "fold"] + [f"y_{d}" for d in DIMS]].copy()
    for d in DIMS:
        save[f"ctrl_{d}"] = ctrl[d]
        save[f"cand_{d}"] = cand[d]
    save.to_parquet(out / "ACC_fix1_predictions.parquet", index=False)

    cfg = {
        "task_id": args.task_id,
        "candidate": "ACC FIX1 (within-fold standardized p-only calibration)",
        "level": "seed0_fold0_pilot",
        "hypothesis": "The ACC failure is driven by transferring a fold1-4-fitted affine p map to fold0 whose p scale/offset differ; standardizing p within each fold removes that mismatch.",
        "single_factor": "calibrator input: raw p (+ density terms) -> within-fold z-scored p, p-only affine",
        "not_changed": ["B2 encoder/head weights", "fold split", "seed", "no training", "no hyperparameter sweep", "no DEV/TEST read"],
        "control": "same frozen B2 fold0 predictions (identity); no calibration",
        "fit_data": "400 B2 OOF predictions from folds 1-4 (fold0 labels never used for fitting)",
        "fold0_standardization": "fold0 p mean/sd only (no labels)",
        "clip": [0.0, 1.0],
        "thresholds": {"delta_mae_leq": -0.002, "delta_pearson_geq": 0.005,
                       "min_per_dim_r2_geq": -0.1},
        "hashes": res["provenance"]["inputs"],
        "script_sha256": res["provenance"]["script_sha256"],
        "config_hash": "sha256:" + hashlib.sha256(
            json.dumps({"task": args.task_id, "factor": "std_p_only",
                        "inputs": res["provenance"]["inputs"]},
                       sort_keys=True).encode()).hexdigest(),
    }
    with open(out / "ACC_fix1_run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    (out / "RUN_DONE").write_text(
        f"TASK {args.task_id} ACC-FIX1 {res['status']} {res['provenance']['timestamp_utc']}\n",
        encoding="utf-8")

    print(json.dumps({
        "status": res["status"],
        "control_mae": res["control_mae"],
        "candidate_mae": res["candidate_mae"],
        "delta_mae": res["delta_mae"],
        "delta_pearson": res["delta_pearson"],
        "min_per_dim_r2": res["min_per_dim_r2"],
        "per_dim_delta_mae": {d: per_dim_delta[d]["delta"] for d in DIMS},
        "variants_macro_mae": {k: v["macro"]["mae"] for k, v in variant_evals.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
