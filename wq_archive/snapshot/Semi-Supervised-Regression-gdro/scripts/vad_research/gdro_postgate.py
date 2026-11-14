#!/usr/bin/env python3
"""Combine the offline cluster Gate 0 with the ctrl-model G0.4/G0.5 checks.

Exit 0 only if all G0.1-G0.5 pass.  This script performs no training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gdro_common import TASK_ID, CANDIDATE, now_iso, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters-gate", type=Path,
                    default=Path("outputs/gdro/clusters/gate0.json"))
    ap.add_argument("--ctrl-diag", type=Path,
                    default=Path("outputs/gdro/seed0_fold0/ctrl/ctrl_diagnostics.json"))
    ap.add_argument("--out", type=Path, default=Path("outputs/gdro/gate0_full.json"))
    a = ap.parse_args()
    g0 = json.loads(a.clusters_gate.read_text())
    cd = json.loads(a.ctrl_diag.read_text())
    checks = dict(g0["checks"])
    checks["G0_4_group_loss_signal"] = bool(cd["G0_4_group_loss_signal"])
    checks["G0_5_dro_sanity"] = bool(cd["G0_5_dro_sanity"])
    decision = "PASS" if all(checks.values()) else "FAIL"
    out = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "gate0_full",
        "ts": now_iso(), "decision": decision, "checks": checks,
        "cluster_gate": str(a.clusters_gate.resolve()),
        "ctrl_diagnostics": str(a.ctrl_diag.resolve()),
        "G0_4": {"group_l1_fit": cd["group_l1_fit"],
                 "spread": cd["group_l1_spread"],
                 "threshold": 0.0005},
        "G0_5": {"q_dry_max_ratio": cd["q_dry_max_ratio"],
                 "threshold": 1.05,
                 "q_dry_final": cd["q_dry_final"]},
        "artifacts": [str(a.out.resolve()), str(a.clusters_gate.resolve()),
                      str(a.ctrl_diag.resolve())],
    }
    write_json(a.out, out)
    print(json.dumps({"decision": decision, "checks": checks}, indent=2))
    if decision != "PASS":
        sys.exit(3)


if __name__ == "__main__":
    main()
