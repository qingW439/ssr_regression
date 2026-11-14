#!/usr/bin/env python3
"""Append the RESEARCH_0022_FIX1 / MRR transductive pilot to run_history.jsonl (idempotent)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

COMP2 = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
BASE = COMP2 / "outputs/rankup_m1/mrr_fix1_fold0"
HIST = COMP2 / "outputs/auto_search/run_history.jsonl"
RUN_ID = "R20261111-RESEARCH0022-MRR-FIX1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    m = json.loads((BASE / "RESEARCH_0022_FIX1_metrics.json").read_text())
    cfg = json.loads((BASE / "FIX1_run_config.json").read_text())
    rec = {
        "run_id": RUN_ID,
        "task_id": "RESEARCH_0022_FIX1",
        "candidate": "MRR (Manifold-Regularized Readout)",
        "level": "seed0_fold0_fix1_transductive_pilot",
        "status": "failed",
        "verdict": m["status"],
        "exit_code": 0,
        "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "python outputs/rankup_m1/mrr_fix1_fold0/scripts/mrr_fix1.py "
                   "(CPU closed-form; transductive graph 400 train + 7562 unlabeled + 100 fold0 texts)",
        "config_hash": m["config_hash"],
        "single_factor": m["single_factor"],
        "metrics": {
            "control_mae": m["control_mae"],
            "candidate_mae": m["candidate_mae"],
            "delta_mae": m["delta_mae"],
            "delta_pearson": m["delta_pearson"],
            "min_per_dim_r2": m["min_per_dim_r2"],
            "c1_mae": m["arms"]["C1"]["macro"]["mae"],
            "c2_inductive_mae": m["arms"]["C2"]["macro"]["mae"],
            "c3t_random_mae": m["arms"]["C3T"]["macro"]["mae"],
            "checks": m["checks"],
            "reproduction": m["reproduction"],
        },
        "artifacts": [
            str(BASE / "RESEARCH_0022_FIX1_metrics.json"),
            str(BASE / "FIX1_predictions.parquet"),
            str(BASE / "FIX1_readout_weights.npz"),
            str(BASE / "FIX1_run_config.json"),
            str(BASE / "logs/fix1.log"),
            str(BASE / "RESEARCH_0022_FIX1_PREREG_20261111.md"),
        ],
        "diagnostic_recommendation": "F1 FAILED: close MRR and do not run FIX2; do not treat 'better than C1' as a gain over B2.",
        "notes": "Only the graph node set changed (inductive -> transductive). fold0 labels were not used in the graph or the fit; they were read only after all readout weights were frozen. C0/C1/C2 reproduction matches the research run exactly.",
    }

    lines_before = 0
    lines = []
    if HIST.exists():
        lines = HIST.read_text(encoding="utf-8").splitlines()
        lines_before = len(lines)
        for line in lines:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("run_id") == RUN_ID:
                print(json.dumps({"already_present": True, "lines_before": lines_before}, indent=2))
                (BASE / "FIX1_history_record.json").write_text(
                    json.dumps({"record": rec, "already_present": True,
                                "history_path": str(HIST), "lines_before": lines_before}, indent=2))
                return 0

    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    with HIST.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    lines_after = lines_before + 1
    sha = sha256_file(HIST)
    out = {"record": rec, "already_present": False, "history_path": str(HIST),
           "lines_before": lines_before, "lines_after": lines_after, "sha256_after": sha}
    (BASE / "FIX1_history_record.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"already_present": False, "lines_before": lines_before,
                      "lines_after": lines_after, "sha256_after": sha}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
