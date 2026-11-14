#!/usr/bin/env python3
"""Append one FSCV record to the shared append-only run_history.jsonl.

Only the history file itself is locked; the Supervisor's
/root/autodl-tmp/rankup_project/supervisor_gpu.lock is never acquired here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path

HISTORY = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl")
REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-fscv")


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "pilot", "finalize"), required=True)
    ap.add_argument("--gate0", type=Path,
                    default=REPO / "outputs/fscv/gate0/gate0.json")
    ap.add_argument("--summary", type=Path,
                    default=REPO / "outputs/fscv/seed0_fold0/fscv_summary.json")
    ap.add_argument("--result-doc", type=Path,
                    default=REPO / "docs/M1_FSCV_RESULT_20261106.md")
    ap.add_argument("--out", type=Path,
                    default=REPO / "outputs/fscv/history_record.json")
    ap.add_argument("--gpu-seconds", type=float, default=0.0)
    ap.add_argument("--command", default="")
    ap.add_argument("--suffix", default="", help="optional run_id suffix (e.g. V2)")
    a = ap.parse_args()

    rec = {
        "run_id": f"R20261106-RESEARCH0017-FSCV-{a.phase.upper()}{a.suffix}",
        "task_id": "RESEARCH_0017",
        "candidate": "FSCV (Frequency-Structured Contrastive Views)",
        "level": {"gate0": "offline_gate", "pilot": "seed0_fold0_pilot",
                  "finalize": "result_finalize"}[a.phase],
        "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": a.command,
        "git_commit": git(),
        "gpu_seconds": a.gpu_seconds,
        "dev_read": False,
        "test_read": False,
        "gpu_lock": "Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; "
                    "the Worker did not re-acquire it and ran protected GPU commands directly",
        "info_source": "6657 unlabeled EmoBank train sentences (lb500_s0/s1/s2 train_ulb "
                       "intersection, ids sha256 b079749f...); top-50 corpus-frequency "
                       "function-word mask set; no VAD labels, no pseudo-labels, no teacher, "
                       "no external lexicon, no DEV/TEST",
    }
    artifacts = [str(HISTORY)]
    if a.phase == "gate0":
        g = json.loads(a.gate0.read_text())
        rec["status"] = "diagnostic_pass" if g["decision"] == "PASS" else "no_go"
        rec["exit_code"] = 0
        rec["metrics"] = g
        rec["config_hash"] = "sha256:" + sha(a.gate0)
        rec["stop_reason"] = None if g["decision"] == "PASS" else "Gate 0 failed"
        artifacts += [str(a.gate0), str(a.gate0.parent / "view_stats.json")]
    elif a.phase == "pilot":
        s = json.loads(a.summary.read_text())
        rec["status"] = "go_candidate" if s["gate1_pass"] else "no_go"
        rec["exit_code"] = 0
        rec["metrics"] = s
        rec["config_hash"] = "sha256:" + sha(a.summary)
        rec["stop_reason"] = None if s["gate1_pass"] else "Pilot failed frozen P1-P5"
        artifacts += [str(a.summary),
                      str(a.summary.parent / "fw/sup96/oof_predictions.parquet"),
                      str(a.summary.parent / "cw/sup96/oof_predictions.parquet")]
    else:
        s = json.loads(a.summary.read_text())
        rec["status"] = "go_candidate" if s["gate1_pass"] else "no_go"
        rec["exit_code"] = 0
        rec["metrics"] = {"gate1_pass": s["gate1_pass"], "checks": s["checks"]}
        rec["config_hash"] = "sha256:" + sha(a.result_doc) if a.result_doc.is_file() else None
        rec["stop_reason"] = None if s["gate1_pass"] else "FSCV seed0/fold0 pilot NO-GO"
        artifacts += [str(a.result_doc), str(a.summary)]

    rec["artifacts"] = artifacts
    if a.suffix:
        rec["note"] = ("Supplemental final record with the complete artifact list; "
                       "does not change the status of the earlier RESEARCH_0017 records.")
        rec["supersedes_status_of"] = "R20261106-RESEARCH0017-FSCV-FINALIZE"

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0, 2)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                f.write("\n")
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        import os
        os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    text = HISTORY.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        json.loads(ln)
    rec["history"] = dict(path=str(HISTORY), lines_after=len(lines),
                          sha256_after=hashlib.sha256(HISTORY.read_bytes()).hexdigest(),
                          all_lines_valid_json=True)
    rec["artifacts"] = artifacts
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"run_id": rec["run_id"], "status": rec["status"],
                      "history_lines": len(lines), "sha256_after": rec["history"]["sha256_after"]},
                     indent=2))


if __name__ == "__main__":
    main()
