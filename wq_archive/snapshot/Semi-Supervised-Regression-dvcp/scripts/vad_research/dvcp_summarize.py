#!/usr/bin/env python3
"""Score the DVCP seed0/fold0 pilot against the frozen P1-P6 gate.

Raw macro metrics are primary; Student Final (VRR) is reported for completeness
and never used for the gate.  No training, no DEV/TEST.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import (  # noqa: E402
    CANDIDATE, DIMS, TASK_ID, compare, load_predictions, macro, now_iso,
    pred_matrix, write_json, y_matrix,
)

ARMS = ("ctrl", "dvc", "lbidf", "perm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/dvcp/seed0_fold0"))
    ap.add_argument("--out", type=Path, default=Path("outputs/dvcp/dvcp_summary.json"))
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()
    data = {arm: load_predictions(a.root / arm / "oof_predictions.parquet") for arm in ARMS}
    ids = data["ctrl"]["id"].tolist()
    for arm in ARMS[1:]:
        if data[arm]["id"].tolist() != ids:
            raise ValueError(f"{arm} id order differs from ctrl")
    y = y_matrix(data["ctrl"])
    for arm in ARMS[1:]:
        if not np.allclose(y, y_matrix(data[arm])):
            raise ValueError(f"target mismatch: {arm}")

    out = {"task_id": TASK_ID, "candidate": CANDIDATE, "level": "seed0_fold0_pilot",
           "ts": now_iso(), "n": len(y), "arms": {}, "deltas": {}}
    for arm in ARMS:
        out["arms"][arm] = {
            "student_raw": macro(pred_matrix(data[arm], "raw"), y),
            "student_final_vrr": macro(pred_matrix(data[arm], "vrr"), y),
            "base_only_raw": macro(pred_matrix(data[arm], "base_raw"), y),
        }
    pairs = (("dvc", "ctrl"), ("dvc", "perm"), ("dvc", "lbidf"), ("perm", "ctrl"),
             ("lbidf", "ctrl"))
    for a_, b_ in pairs:
        out["deltas"][f"{a_}_minus_{b_}"] = compare(
            a_, pred_matrix(data[a_], "raw"), b_, pred_matrix(data[b_], "raw"),
            y, b=a.bootstrap)
        out["deltas"][f"{a_}_minus_{b_}_vrr"] = compare(
            a_, pred_matrix(data[a_], "vrr"), b_, pred_matrix(data[b_], "vrr"),
            y, b=a.bootstrap)

    ctrl = out["arms"]["ctrl"]["student_raw"]
    dvc = out["arms"]["dvc"]["student_raw"]
    perm = out["arms"]["perm"]["student_raw"]
    lbidf = out["arms"]["lbidf"]["student_raw"]
    dc = out["deltas"]["dvc_minus_ctrl"]
    dp = out["deltas"]["dvc_minus_perm"]
    dl = out["deltas"]["dvc_minus_lbidf"]
    checks = {
        "P1_mae_gain": bool(dc["d_mae"] <= -0.0020),
        "P2_ccc_gain_ci": bool(dc["d_ccc"] >= 0.0050 and dc["d_ccc_ci95"][0] > 0.0),
        "P3_vs_perm": bool(dp["d_mae"] <= -0.0010 or dp["d_ccc"] >= 0.0030),
        "P4_vs_lbidf": bool(dl["d_mae"] <= -0.0010 or dl["d_ccc"] >= 0.0030),
        "P5_no_severe_degradation": bool(
            min(dvc["per_dim"][d]["r2"] for d in DIMS) >= -0.10
            and max(ctrl["per_dim"][d]["sd_ratio"] - dvc["per_dim"][d]["sd_ratio"]
                    for d in DIMS) <= 0.03
        ),
        "P6_r2_non_inferior": bool(
            dvc["macro"]["r2"] - ctrl["macro"]["r2"] >= -0.0100),
    }
    out["checks"] = checks
    out["gate1_pass"] = bool(all(checks.values()))
    out["decision"] = "GO_CANDIDATE" if out["gate1_pass"] else "NO-GO"
    out["note"] = ("Raw macro metrics are primary; VRR is Student Final and is "
                   "reported for completeness only. P3/P4 use point estimates; "
                   "their paired CIs are reported in deltas.")
    write_json(a.out, out)
    print(json.dumps({
        "decision": out["decision"], "checks": checks,
        "raw": {arm: out["arms"][arm]["student_raw"]["macro"] for arm in ARMS},
        "dvc_minus_ctrl": dc, "dvc_minus_perm": dp, "dvc_minus_lbidf": dl,
    }, indent=2))
    if not out["gate1_pass"]:
        sys.exit(4)


if __name__ == "__main__":
    main()
