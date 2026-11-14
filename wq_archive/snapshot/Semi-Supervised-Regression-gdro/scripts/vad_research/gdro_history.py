#!/usr/bin/env python3
"""Append one canonical RESEARCH_0018 record to the shared run_history.jsonl.

Every record has id, ISO time, command/config hash, status, exit code, metrics
and absolute artifact paths.  Appends are atomic under fcntl.flock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gdro_common import (  # noqa: E402
    TASK_ID, CANDIDATE, HISTORY, append_history, now_iso, write_json,
)

ROOT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gdro")
INFO_SOURCE = ("6,657 unlabeled EmoBank train sentences (lb500_s0/s1/s2 train_ulb "
               "intersection, ids sha256 b079749f...); frozen RoBERTa-SimCSE mean-pool "
               "features; k-means cluster membership only; no labels of unlabeled text, "
               "no pseudo-labels, no teacher, no lexicon, no DEV/TEST")
LOCK_NOTE = ("Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; "
             "the Worker did not re-acquire it and ran the protected GPU commands directly")


def git_commit():
    p = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def read(p: Path):
    return json.loads(Path(p).read_text())


def build(phase: str):
    base = ROOT / "outputs/gdro"
    common = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "ts": now_iso(),
        "git_commit": git_commit(), "dev_read": False, "test_read": False,
        "gpu_lock": LOCK_NOTE, "info_source": INFO_SOURCE,
    }
    if phase == "gate0":
        g = read(base / "gate0_full.json")
        status = "diagnostic_pass" if g["decision"] == "PASS" else "no_go"
        cfg = g.get("config_hash") or hashlib.sha256(
            json.dumps(g, sort_keys=True).encode()).hexdigest()
        rec = {**common,
               "run_id": "R20261106-RESEARCH0018-GDRO-GATE0",
               "level": "offline_gate", "status": status,
               "exit_code": 0 if g["decision"] == "PASS" else 3,
               "command": "gdro_cluster.py (label-free k-means) + gdro_postgate.py",
               "config_hash": "sha256:" + str(cfg).split("sha256:")[-1],
               "gpu_seconds": 0.0,
               "metrics": {"decision": g["decision"], "checks": g["checks"],
                           "G0_4": g["G0_4"], "G0_5": g["G0_5"]},
               "artifacts": [str((base / "gate0_full.json").resolve()),
                             str((base / "clusters/gate0.json").resolve()),
                             str((base / "clusters/clusters.npz").resolve()),
                             str((base / "seed0_fold0/ctrl/ctrl_diagnostics.json").resolve()),
                             str(HISTORY)],
               "stop_reason": None if g["decision"] == "PASS" else "Gate-0 failure"}
    elif phase in ("ctrl", "dro", "rand"):
        d = base / "seed0_fold0" / phase
        s = read(d / "train_stats.json")
        c = read(d / "run_config.json")
        rec = {**common,
               "run_id": f"R20261106-RESEARCH0018-GDRO-{phase.upper()}",
               "level": "seed0_fold0_base_plus_readout", "status": "ok",
               "exit_code": 0, "command": f"train_gdro_arm.py --arm {phase} "
                                          f"(1600 base + 96 pure-supervision readout)",
               "config_hash": c.get("config_hash") or ("sha256:" + c["model_state_sha256"]),
               "gpu_seconds": float(s.get("gpu_seconds", 0.0)),
               "metrics": {"student_raw": s["raw_metrics"],
                           "student_final_vrr": s["final_vrr_metrics"],
                           "base_only_raw": s["base_raw_metrics"],
                           "group_sizes_fit": s["group_sizes_fit"],
                           "q_final": s["q_final"],
                           "G": s["G"],
                           "ctrl_diagnostics": s.get("ctrl_diagnostics")},
               "artifacts": [str((d / "oof_predictions.parquet").resolve()),
                             str((d / "train_stats.json").resolve()),
                             str((d / "run_config.json").resolve()),
                             str((d / "label_isolation.json").resolve()),
                             str(HISTORY)],
               "stop_reason": None}
        if phase == "ctrl" and s.get("ctrl_diagnostics") is not None:
            rec["artifacts"].append(str((d / "ctrl_diagnostics.json").resolve()))
    elif phase == "finalize":
        s = read(base / "gdro_summary.json")
        status = "go_candidate" if s["gate1_pass"] else "no_go"
        rec = {**common,
               "run_id": "R20261106-RESEARCH0018-GDRO-FINALIZE",
               "level": "result_finalize", "status": status,
               "exit_code": 0 if s["gate1_pass"] else 4,
               "command": "gdro_summarize.py (no additional GPU run)",
               "config_hash": "sha256:" + hashlib.sha256(
                   json.dumps(s, sort_keys=True).encode()).hexdigest(),
               "gpu_seconds": 0.0,
               "metrics": {"decision": s["decision"], "checks": s["checks"],
                           "ctrl_raw_macro": s["arms"]["ctrl"]["student_raw"]["macro"],
                           "dro_raw_macro": s["arms"]["dro"]["student_raw"]["macro"],
                           "rand_raw_macro": s["arms"]["rand"]["student_raw"]["macro"],
                           "dro_minus_ctrl": s["deltas"]["dro_minus_ctrl"],
                           "dro_minus_rand": s["deltas"]["dro_minus_rand"]},
               "artifacts": [str((base / "gdro_summary.json").resolve()),
                             str((ROOT / "docs/M1_GDRO_PREREG_20261106.md").resolve()),
                             str((ROOT / "docs/M1_GDRO_RESULT_20261106.md").resolve()),
                             str((base / "seed0_fold0/dro/oof_predictions.parquet").resolve()),
                             str((base / "seed0_fold0/ctrl/oof_predictions.parquet").resolve()),
                             str((base / "seed0_fold0/rand/oof_predictions.parquet").resolve()),
                             str(HISTORY)],
               "stop_reason": None if s["gate1_pass"] else "Pilot failed frozen P1-P5"}
    else:
        raise ValueError(phase)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "ctrl", "dro", "rand", "finalize"),
                    required=True)
    a = ap.parse_args()
    rec = build(a.phase)
    # copy a record artifact before appending for auditability
    rec_path = ROOT / "outputs/gdro/history" / f"{rec['run_id']}.json"
    write_json(rec_path, rec)
    res = append_history(rec)
    print(json.dumps({"appended": rec["run_id"], **res}, indent=2))


if __name__ == "__main__":
    main()
