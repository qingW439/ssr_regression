#!/usr/bin/env python3
"""Summarise the FSCV seed0/fold0 pilot.

Arms: ctrl (canonical SimCSE baseline), fw (function-word-masked init), cw
(content-word-masked negative-control init).  Student Raw is primary; Student
Final (VRR) is reported for completeness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mae = float(np.mean(np.abs(y - p)))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    sy, sp = np.std(y), np.std(p)
    ccc = float(2 * r * sy * sp / (sy**2 + sp**2 + (np.mean(y) - np.mean(p))**2 + 1e-12))
    r2 = float(1 - np.sum((y - p)**2) / np.sum((y - np.mean(y))**2))
    return dict(mae=mae, pearson=r, ccc=ccc, r2=r2, pred_std=float(sp), true_std=float(sy),
                sd_ratio=float(sp / sy) if sy > 1e-12 else None)


def load_arm(path):
    d = pd.read_parquet(path)
    for c in ("y_V", "raw_V", "vrr_V"):
        if c not in d.columns:
            raise ValueError(f"missing {c} in {path}")
    return d.sort_values("id").reset_index(drop=True)


def boot_delta(y, pa, pb, B=10000, seed=20261106):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = {"d_mae": [], "d_ccc": []}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ma = [metrics(y[idx, j], pa[idx, j]) for j in range(3)]
        mb = [metrics(y[idx, j], pb[idx, j]) for j in range(3)]
        vals["d_mae"].append(np.mean([ma[j]["mae"] - mb[j]["mae"] for j in range(3)]))
        vals["d_ccc"].append(np.mean([ma[j]["ccc"] - mb[j]["ccc"] for j in range(3)]))
    return {k: dict(mean=float(np.mean(v)),
                    ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
            for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--ctrl-oof", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = {"ctrl": load_arm(a.ctrl_oof)}
    for arm in ("fw", "cw"):
        p = a.base / arm / "sup96" / "oof_predictions.parquet"
        if not p.is_file():
            raise FileNotFoundError(p)
        data[arm] = load_arm(p)
    ids = data["ctrl"]["id"].tolist()
    for arm in data:
        if data[arm]["id"].tolist() != ids:
            raise ValueError(f"id order mismatch for {arm}")
    y = data["ctrl"][["y_V", "y_A", "y_D"]].to_numpy(float) * 4 + 1
    res = {}
    for arm in data:
        res[arm] = {}
        for kind in ("raw", "vrr"):
            P = data[arm][[f"{kind}_{d}" for d in DIMS]].to_numpy(float) * 4 + 1
            per = [metrics(y[:, j], P[:, j]) for j in range(3)]
            res[arm][kind] = dict(
                per_dim={d: per[j] for j, d in enumerate(DIMS)},
                macro={k: float(np.mean([per[j][k] for j in range(3)]))
                       for k in ("mae", "pearson", "ccc", "r2", "sd_ratio")},
            )
    deltas = {}
    for kind in ("raw", "vrr"):
        P = {arm: data[arm][[f"{kind}_{d}" for d in DIMS]].to_numpy(float) * 4 + 1
             for arm in data}
        deltas[kind] = {}
        for pair, (A, B) in {"fw_minus_ctrl": (P["fw"], P["ctrl"]),
                             "cw_minus_ctrl": (P["cw"], P["ctrl"]),
                             "fw_minus_cw": (P["fw"], P["cw"])}.items():
            boot = boot_delta(y, A, B)
            ma = [metrics(y[:, j], A[:, j]) for j in range(3)]
            mb = [metrics(y[:, j], B[:, j]) for j in range(3)]
            deltas[kind][pair] = dict(
                bootstrap=boot,
                d_mae=float(np.mean([ma[j]["mae"] - mb[j]["mae"] for j in range(3)])),
                d_ccc=float(np.mean([ma[j]["ccc"] - mb[j]["ccc"] for j in range(3)])),
                d_r2=float(np.mean([ma[j]["r2"] - mb[j]["r2"] for j in range(3)])),
                d_pearson=float(np.mean([ma[j]["pearson"] - mb[j]["pearson"] for j in range(3)])),
            )
    raw = res["fw"]["raw"]
    d = deltas["raw"]["fw_minus_ctrl"]
    checks = dict(
        P1_mae_le_minus_0_0020=bool(d["d_mae"] <= -0.0020
                                    and d["bootstrap"]["d_mae"]["ci95"][1] < 0),
        P2_ccc_ge_plus_0_0050=bool(d["d_ccc"] >= 0.0050
                                   and d["bootstrap"]["d_ccc"]["ci95"][0] > 0),
        P3_fw_vs_cw=bool(deltas["raw"]["fw_minus_cw"]["d_mae"] <= -0.0010
                         or deltas["raw"]["fw_minus_cw"]["d_ccc"] >= 0.0030),
        P4_no_dim_r2_below_minus_0_10=bool(all(raw["per_dim"][x]["r2"] >= -0.10 for x in DIMS)),
        P5_no_sd_ratio_drop_gt_0_03=bool(all(
            res["ctrl"]["raw"]["per_dim"][x]["sd_ratio"] - raw["per_dim"][x]["sd_ratio"] <= 0.03
            for x in DIMS)),
    )
    payload = dict(level="seed0_fold0_pilot", n=100, arms=res, deltas=deltas,
                   checks=checks, gate1_pass=bool(all(checks.values())),
                   note="Student Raw is primary; Student Final (vrr) reported for completeness. "
                        "ctrl is the frozen component-1 SimCSE seed0/fold0 1600+96 baseline.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"gate1_pass": payload["gate1_pass"], "checks": checks}, indent=2))
    for arm in ("ctrl", "fw", "cw"):
        print(arm, "raw", json.dumps(res[arm]["raw"]["macro"]))
        print(arm, "vrr", json.dumps(res[arm]["vrr"]["macro"]))
    print("deltas raw fw-ctrl", json.dumps(deltas["raw"]["fw_minus_ctrl"], indent=2))
    print("deltas raw fw-cw", json.dumps(deltas["raw"]["fw_minus_cw"], indent=2))


if __name__ == "__main__":
    main()
