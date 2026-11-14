#!/usr/bin/env python3
"""JSR pilot summary: Student Raw / Student Final metrics, paired bootstrap, frozen gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ("V", "A", "D")


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fast_macro(y, p):
    """Macro MAE / Pearson / CCC / R2 on the original 1-5 scale (no spearman)."""
    yt = y * 4.0 + 1.0
    yp = p * 4.0 + 1.0
    mae, pear, ccc, r2 = [], [], [], []
    for k in range(3):
        yy, pp = yt[:, k], yp[:, k]
        err = yy - pp
        ym, pm = yy.mean(), pp.mean()
        yv, pv = ((yy - ym) ** 2).mean(), ((pp - pm) ** 2).mean()
        cov = ((yy - ym) * (pp - pm)).mean()
        den = yv + pv + (ym - pm) ** 2
        mae.append(np.abs(err).mean())
        pear.append(cov / np.sqrt(yv * pv) if yv > 1e-12 and pv > 1e-12 else np.nan)
        ccc.append(2.0 * cov / den if den > 1e-12 else np.nan)
        r2.append(1.0 - (err ** 2).sum() / ((yy - ym) ** 2).sum())
    return {"mae": float(np.mean(mae)), "pearson": float(np.mean(pear)),
            "ccc": float(np.mean(ccc)), "r2": float(np.mean(r2))}


def deltas(a, b):
    return {f"d_{k}": float(a[k] - b[k]) for k in ("mae", "pearson", "ccc", "r2")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-root", type=Path, required=True)
    ap.add_argument("--gate0", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261106)
    a = ap.parse_args()

    data = {}
    for arm in ("ctrl", "jsr", "shuf"):
        d = a.arm_root / arm
        oof = pd.read_parquet(d / "sup96" / "oof_predictions.parquet")
        base = pd.read_parquet(d / "sup_predictions.parquet")
        base = base.set_index("id").loc[oof["id"].tolist()].reset_index()
        y = oof[["y_V", "y_A", "y_D"]].to_numpy(np.float64)
        raw = oof[["raw_V", "raw_A", "raw_D"]].to_numpy(np.float64)
        vrr = oof[["vrr_V", "vrr_A", "vrr_D"]].to_numpy(np.float64)
        yb = base[["y_V", "y_A", "y_D"]].to_numpy(np.float64)
        pb = base[["p_V", "p_A", "p_D"]].to_numpy(np.float64)
        assert np.allclose(y, yb), "OOF label alignment mismatch"
        data[arm] = {"y": y, "raw": raw, "vrr": vrr, "base": pb,
                     "raw_metrics": metric_report(y, raw),
                     "vrr_metrics": metric_report(y, vrr),
                     "base_metrics": metric_report(yb, pb),
                     "sha256": {"oof": sha256(d / "sup96" / "oof_predictions.parquet"),
                                "base_pred": sha256(d / "sup_predictions.parquet")}}

    y = data["ctrl"]["y"]
    n = len(y)
    rng = np.random.default_rng(a.seed)
    boot = {}
    for other in ("jsr", "shuf"):
        A, B = data[other]["raw"], data["ctrl"]["raw"]
        d_mae, d_ccc, d_r2, d_pear = [], [], [], []
        for _ in range(a.bootstrap):
            idx = rng.integers(0, n, n)
            ma, mb = fast_macro(y[idx], A[idx]), fast_macro(y[idx], B[idx])
            d_mae.append(ma["mae"] - mb["mae"])
            d_ccc.append(ma["ccc"] - mb["ccc"])
            d_r2.append(ma["r2"] - mb["r2"])
            d_pear.append(ma["pearson"] - mb["pearson"])
        boot[f"{other}_minus_ctrl"] = {
            "d_mae": {"mean": float(np.mean(d_mae)),
                      "ci95": [float(np.percentile(d_mae, 2.5)),
                               float(np.percentile(d_mae, 97.5))]},
            "d_ccc": {"mean": float(np.mean(d_ccc)),
                      "ci95": [float(np.percentile(d_ccc, 2.5)),
                               float(np.percentile(d_ccc, 97.5))]},
            "d_r2": {"mean": float(np.mean(d_r2)),
                     "ci95": [float(np.percentile(d_r2, 2.5)),
                              float(np.percentile(d_r2, 97.5))]},
            "d_pearson": {"mean": float(np.mean(d_pear)),
                          "ci95": [float(np.percentile(d_pear, 2.5)),
                                   float(np.percentile(d_pear, 97.5))]},
        }

    # jsr vs shuf (raw) point deltas and a paired bootstrap on the same samples
    A, B = data["jsr"]["raw"], data["shuf"]["raw"]
    d_mae, d_ccc = [], []
    for _ in range(a.bootstrap):
        idx = rng.integers(0, n, n)
        ma, mb = fast_macro(y[idx], A[idx]), fast_macro(y[idx], B[idx])
        d_mae.append(ma["mae"] - mb["mae"])
        d_ccc.append(ma["ccc"] - mb["ccc"])
    boot["jsr_minus_shuf"] = {
        "d_mae": {"mean": float(np.mean(d_mae)),
                  "ci95": [float(np.percentile(d_mae, 2.5)),
                           float(np.percentile(d_mae, 97.5))]},
        "d_ccc": {"mean": float(np.mean(d_ccc)),
                  "ci95": [float(np.percentile(d_ccc, 2.5)),
                           float(np.percentile(d_ccc, 97.5))]},
    }

    raw = {arm: fast_macro(y, data[arm]["raw"]) for arm in data}
    vrr = {arm: fast_macro(y, data[arm]["vrr"]) for arm in data}
    base = {arm: fast_macro(y, data[arm]["base"]) for arm in data}

    per_dim = {}
    for arm in data:
        m = data[arm]["raw_metrics"]
        per_dim[arm] = {d: {k: m[d][k] for k in ("mae", "pearson", "ccc", "r2")}
                        for d in DIMS}
        per_dim[arm]["sd_ratio"] = {}
        for j, d in enumerate(DIMS):
            per_dim[arm]["sd_ratio"][d] = float(
                (data[arm]["raw"][:, j] * 4).std() / ((y[:, j] * 4).std() + 1e-12))

    d_raw_jsr_ctrl = deltas(raw["jsr"], raw["ctrl"])
    d_raw_jsr_shuf = deltas(raw["jsr"], raw["shuf"])
    p1 = bool(d_raw_jsr_ctrl["d_mae"] <= -0.0020
              and boot["jsr_minus_ctrl"]["d_mae"]["ci95"][1] < 0)
    p2 = bool(d_raw_jsr_ctrl["d_ccc"] >= 0.0050
              and boot["jsr_minus_ctrl"]["d_ccc"]["ci95"][0] > 0)
    p3 = bool(d_raw_jsr_shuf["d_mae"] <= -0.0010 or d_raw_jsr_shuf["d_ccc"] >= 0.0030)
    p4 = bool(all(per_dim["jsr"][d]["r2"] >= -0.10 for d in DIMS))
    p5 = bool(all(per_dim["jsr"]["sd_ratio"][d] - per_dim["ctrl"]["sd_ratio"][d] >= -0.03
                  for d in DIMS))
    decision = "GO_CANDIDATE" if all((p1, p2, p3, p4, p5)) else "NO-GO"

    gate0 = json.loads(a.gate0.read_text())
    out = {
        "decision": decision,
        "checks": {"P1_mae_le_-0.0020_ci_lt0": p1, "P2_ccc_ge_+0.0050_ci_gt0": p2,
                   "P3_specific_vs_shuf": p3, "P4_no_dim_r2_below_-0.10": p4,
                   "P5_no_sd_ratio_drop_gt_0.03": p5},
        "raw": raw, "vrr": vrr, "base_stage": base,
        "deltas_raw": {"jsr_minus_ctrl": d_raw_jsr_ctrl,
                       "jsr_minus_shuf": d_raw_jsr_shuf,
                       "shuf_minus_ctrl": deltas(raw["shuf"], raw["ctrl"])},
        "deltas_vrr": {"jsr_minus_ctrl": deltas(vrr["jsr"], vrr["ctrl"])},
        "per_dim": per_dim,
        "paired_bootstrap": boot,
        "gate0": {"path": str(a.gate0), "decision": gate0["decision"],
                  "checks": gate0["checks"], "lambda_c_5pct_budget":
                  gate0["gradient"]["lambda_c_5pct_budget"],
                  "drift": gate0["drift"], "sha256": sha256(a.gate0)},
        "arm_hashes": {arm: data[arm]["sha256"] for arm in data},
        "n_holdout": n, "bootstrap": a.bootstrap, "bootstrap_seed": a.seed,
    }
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "checks": out["checks"],
                      "deltas_raw": d_raw_jsr_ctrl,
                      "raw": raw["jsr"], "ctrl": raw["ctrl"]}, indent=2))
    print("SUMMARY", a.out)


if __name__ == "__main__":
    main()
