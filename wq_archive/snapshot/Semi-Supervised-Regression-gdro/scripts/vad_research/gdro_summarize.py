#!/usr/bin/env python3
"""Score the UG-DRO seed0/fold0 pilot against the frozen P1-P5 gate.

Reads the ctrl/dro/rand oof_predictions.parquet files.  Raw macro metrics are
primary; Student Final (VRR) is reported for completeness and never used for
the gate.  No training, no DEV/TEST.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gdro_common import (  # noqa: E402
    TASK_ID, CANDIDATE, DIMS, compare, load_predictions, macro, now_iso,
    pred_matrix, write_json, y_matrix,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/gdro/seed0_fold0"))
    ap.add_argument("--out", type=Path, default=Path("outputs/gdro/gdro_summary.json"))
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()
    data = {}
    for arm in ("ctrl", "dro", "rand"):
        p = a.root / arm / "oof_predictions.parquet"
        data[arm] = load_predictions(p)
    ids = data["ctrl"]["id"].tolist()
    for arm in ("dro", "rand"):
        if data[arm]["id"].tolist() != ids:
            raise ValueError(f"{arm} id order differs from ctrl")
    y = y_matrix(data["ctrl"])
    if not np.allclose(y, y_matrix(data["dro"])) or not np.allclose(y, y_matrix(data["rand"])):
        raise ValueError("target mismatch across arms")

    out = {"task_id": TASK_ID, "candidate": CANDIDATE, "level": "seed0_fold0_pilot",
           "ts": now_iso(), "n": len(y), "arms": {}, "deltas": {}}
    for arm in ("ctrl", "dro", "rand"):
        out["arms"][arm] = {
            "student_raw": macro(pred_matrix(data[arm], "raw"), y),
            "student_final_vrr": macro(pred_matrix(data[arm], "vrr"), y),
            "base_only_raw": macro(pred_matrix(data[arm], "base_raw"), y),
        }
    for a_, b_ in (("dro", "ctrl"), ("dro", "rand"), ("rand", "ctrl")):
        out["deltas"][f"{a_}_minus_{b_}"] = compare(
            a_, pred_matrix(data[a_], "raw"), b_, pred_matrix(data[b_], "raw"),
            y, b=a.bootstrap)
        out["deltas"][f"{a_}_minus_{b_}_vrr"] = compare(
            a_, pred_matrix(data[a_], "vrr"), b_, pred_matrix(data[b_], "vrr"),
            y, b=a.bootstrap)

    ctrl = out["arms"]["ctrl"]["student_raw"]["macro"]
    dro = out["arms"]["dro"]["student_raw"]["macro"]
    dc = out["deltas"]["dro_minus_ctrl"]
    dr = out["deltas"]["dro_minus_rand"]
    per_dim = out["arms"]["dro"]["student_raw"]["per_dim"]
    ctrl_dim = out["arms"]["ctrl"]["student_raw"]["per_dim"]
    checks = {
        "P1_mae_non_inferior": bool(dc["d_mae"] <= 0.0020),
        "P2_ccc_gain": bool(dc["d_ccc"] >= 0.0050 and dc["d_ccc_ci95"][0] > 0.0),
        "P3_r2_non_inferior": bool((dro["r2"] - ctrl["r2"]) >= -0.0100),
        "P4_group_specificity": bool(dr["d_mae"] <= -0.0010 or dr["d_ccc"] >= 0.0030),
        "P5_no_severe_degradation": bool(
            min(per_dim[d]["r2"] for d in DIMS) >= -0.10
            and max(ctrl_dim[d]["sd_ratio"] - per_dim[d]["sd_ratio"] for d in DIMS) <= 0.03
        ),
    }
    out["checks"] = checks
    out["gate1_pass"] = bool(all(checks.values()))
    out["decision"] = "GO_CANDIDATE" if out["gate1_pass"] else "NO-GO"
    out["note"] = ("Raw macro metrics are primary; VRR is Student Final and is reported "
                   "for completeness only. P3 uses the macro R2 difference.")
    write_json(a.out, out)
    print(json.dumps({"decision": out["decision"], "checks": checks,
                      "ctrl_raw": ctrl, "dro_raw": dro,
                      "rand_raw": out["arms"]["rand"]["student_raw"]["macro"],
                      "dro_minus_ctrl": dc, "dro_minus_rand": dr}, indent=2))
    if not out["gate1_pass"]:
        sys.exit(4)


if __name__ == "__main__":
    main()
