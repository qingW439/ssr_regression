#!/usr/bin/env python3
"""Append the JSR result-doc finalization record (absolute artifact paths) to run_history."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path

HISTORY = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
               "outputs/auto_search/run_history.jsonl")


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worktree", type=Path, required=True)
    ap.add_argument("--gate0", type=Path, required=True)
    ap.add_argument("--doc", type=Path, required=True)
    ap.add_argument("--record-out", type=Path, required=True)
    a = ap.parse_args()
    r = a.worktree.resolve()
    g0 = json.loads(a.gate0.read_text())
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    artifacts = [str(a.gate0), str(a.doc), str(a.record_out), str(HISTORY)]
    for rel in ("outputs/jsr/gate0/run_config.json", "outputs/jsr/logs/jsr_gate0.log",
                "outputs/jsr/gate0/history_record.json",
                "scripts/vad_research/sfcr_gate0.py",
                "scripts/vad_research/train_jsr_fit.py",
                "scripts/vad_research/jsr_summarize.py",
                "docs/M1_JSR_PREREG_20261106.md"):
        p = r / rel
        if p.exists():
            artifacts.append(str(p))
    entry = {
        "run_id": f"R{dt.datetime.now().strftime('%Y%m%d')}-RESEARCH0014-JSR-FINALIZE",
        "task_id": "RESEARCH_0014",
        "candidate": "JSR (Joint SimCSE Rehearsal)",
        "info_source": g0.get("corpus", {}),
        "level": "result_finalize",
        "status": "no_go" if g0["decision"] != "PASS" else "diagnostic_pass",
        "exit_code": 0,
        "ts": ts,
        "command": "result documentation only; no additional GPU run",
        "prereg_sha256": sha256(r / "docs" / "M1_JSR_PREREG_20261106.md"),
        "gate0_sha256": sha256(a.gate0),
        "result_doc_sha256": sha256(a.doc),
        "git_commit": g0.get("git_commit"),
        "gpu_seconds": 0.0,
        "metrics": {"gate0_decision": g0["decision"], "gate0_checks": g0["checks"],
                    "drift": g0["drift"], "gradient": g0["gradient"]},
        "pilot_trained": False,
        "stop_reason": ("Gate 0 failed G0_2_gradient_budget (ratio 0.002495 < 0.01); per the frozen "
                        "stop rule no optimizer step, no ctrl/jsr/shuf fit, no 96-step readout, "
                        "no seeds 1/2 and no five-fold. G0.1 (drift) and G0.3 (conflict) passed."),
        "artifacts": artifacts,
        "dev_read": False,
        "test_read": False,
        "gpu_lock": ("Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; the "
                     "Worker did not re-acquire it"),
    }
    line = json.dumps(entry, ensure_ascii=False)
    with open(HISTORY, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                f.write("\n")
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)
    raw = HISTORY.read_bytes()
    entry["history"] = {"path": str(HISTORY), "lines_after_append": raw.count(b"\n"),
                        "sha256_after_append": hashlib.sha256(raw).hexdigest()}
    a.record_out.parent.mkdir(parents=True, exist_ok=True)
    a.record_out.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    print(json.dumps({"run_id": entry["run_id"], "status": entry["status"],
                      "lines_after_append": entry["history"]["lines_after_append"],
                      "sha256_after_append": entry["history"]["sha256_after_append"]},
                     indent=2))


if __name__ == "__main__":
    main()
