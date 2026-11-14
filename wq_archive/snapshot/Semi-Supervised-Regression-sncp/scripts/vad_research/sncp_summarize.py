#!/usr/bin/env python3
"""Summarise SNCP seed0/fold0 arms against the frozen SimCSE control."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sncp_common import (  # noqa: E402
    CANDIDATE, CTRL_BASE, CTRL_PRED, DIMS, TASK_ID, compare, file_hash,
    git_commit, load_predictions, macro, now_iso, pred_matrix, write_json, y_matrix,
)

REPO = Path(__file__).resolve().parents[2]


def arm_metrics(df):
    y = y_matrix(df)
    return {"raw": macro(pred_matrix(df, "raw"), y),
            "final_vrr": macro(pred_matrix(df, "vrr"), y)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/sncp/seed0_fold0"))
    ap.add_argument("--out", type=Path, default=Path("outputs/sncp/seed0_fold0/sncp_summary.json"))
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()

    ctrl = load_predictions(CTRL_PRED)
    nn = load_predictions(a.root / "nn" / "oof_predictions.parquet")
    rnd_path = a.root / "rnd" / "oof_predictions.parquet"
    rnd_trained = rnd_path.exists()
    rnd = load_predictions(rnd_path) if rnd_trained else None
    # align by id
    ids = ctrl["id"].tolist()
    for name, d in (("nn", nn), ("rnd", rnd)):
        if d is not None and d["id"].tolist() != ids:
            raise ValueError(f"{name} id order != ctrl")
    y = y_matrix(ctrl)
    if not np.array_equal(y, y_matrix(nn)):
        raise ValueError("label mismatch nn vs ctrl")
    if rnd is not None and not np.array_equal(y, y_matrix(rnd)):
        raise ValueError("label mismatch rnd vs ctrl")

    preds = {"ctrl": ctrl, "nn": nn}
    if rnd is not None:
        preds["rnd"] = rnd
    metrics = {k: arm_metrics(v) for k, v in preds.items()}

    contrasts = {}
    for name_a, name_b in (("nn", "ctrl"), ("nn", "rnd"), ("rnd", "ctrl")):
        if name_a not in preds or name_b not in preds:
            continue
        contrasts[f"{name_a}_minus_{name_b}"] = compare(
            name_a, pred_matrix(preds[name_a], "raw"),
            name_b, pred_matrix(preds[name_b], "raw"), y, b=a.bootstrap)

    ctrl_m = metrics["ctrl"]["raw"]
    nn_m = metrics["nn"]["raw"]
    p1 = bool(contrasts["nn_minus_ctrl"]["d_mae"] <= -0.0020
              and contrasts["nn_minus_ctrl"]["d_mae_ci95"][1] < 0)
    p2 = bool(contrasts["nn_minus_ctrl"]["d_ccc"] >= 0.0050
              and contrasts["nn_minus_ctrl"]["d_ccc_ci95"][0] > 0)
    if rnd_trained:
        p3 = bool(contrasts["nn_minus_rnd"]["d_mae"] <= -0.0010
                  or contrasts["nn_minus_rnd"]["d_ccc"] >= 0.0030)
    else:
        p3 = None
    p4 = bool(min(nn_m["per_dim"][d]["r2"] for d in DIMS) >= -0.10)
    p5 = bool(all(ctrl_m["per_dim"][d]["sd_ratio"] - nn_m["per_dim"][d]["sd_ratio"] <= 0.03
                  for d in DIMS))
    checks = {"P1_dMAE_ci": p1, "P2_dCCC_ci": p2,
              "P3_specificity": p3 if rnd_trained else "not_run",
              "P4_no_R2_collapse": p4, "P5_no_SD_collapse": p5}
    gate1_pass = bool(p1 and p2 and (p3 is True) and p4 and p5)
    decision = "GO_CANDIDATE" if gate1_pass else "NO-GO"

    summary = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "ts": now_iso(),
        "level": "seed0_fold0",
        "n_holdout": len(ctrl),
        "rnd_trained": bool(rnd_trained),
        "decision": decision, "gate1_pass": gate1_pass, "checks": checks,
        "arms": metrics,
        "contrasts_raw": contrasts,
        "sources": {
            "ctrl_predictions": str(CTRL_PRED),
            "ctrl_predictions_sha256": file_hash(CTRL_PRED),
            "ctrl_base_sha256": file_hash(CTRL_BASE),
            "nn_predictions_sha256": file_hash(a.root / "nn" / "oof_predictions.parquet"),
            "rnd_predictions_sha256": file_hash(rnd_path) if rnd_trained else None,
        },
        "git_commit": git_commit(REPO),
        "dev_read": False, "test_read": False,
    }
    write_json(a.out, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("DECISION", decision, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
