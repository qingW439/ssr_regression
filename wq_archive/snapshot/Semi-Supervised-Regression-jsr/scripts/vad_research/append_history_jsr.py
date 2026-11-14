#!/usr/bin/env python3
"""Append one JSR execution record to the shared run_history.jsonl (flock-protected)."""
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
DIMS = ("V", "A", "D")


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "pilot"), required=True)
    ap.add_argument("--gate0", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--gpu-seconds", type=float, default=0.0)
    ap.add_argument("--exit-code", type=int, default=0)
    ap.add_argument("--worktree", type=Path, required=True)
    ap.add_argument("--command", default="")
    ap.add_argument("--record-out", type=Path, required=True)
    a = ap.parse_args()

    g0 = json.loads(a.gate0.read_text())
    worktree = a.worktree.resolve()
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    prereg = worktree / "docs" / "M1_JSR_PREREG_20261106.md"
    artifacts = [str(a.gate0)]
    entry = {
        "run_id": f"R{dt.datetime.now().strftime('%Y%m%d')}-RESEARCH0014-JSR-"
                  f"{a.phase.upper()}",
        "task_id": "RESEARCH_0014",
        "candidate": "JSR (Joint SimCSE Rehearsal)",
        "info_source": ("6657 unlabeled EmoBank train sentences (three-seed train_ulb intersection), "
                        "same corpus as component-1 SimCSE; no VAD labels, no pseudo-labels, "
                        "no teacher, no lexicon, no DEV/TEST"),
        "level": "offline_gate" if a.phase == "gate0" else "seed0_fold0_pilot",
        "status": ("no_go" if g0["decision"] != "PASS" else "diagnostic_pass")
                  if a.phase == "gate0" else None,
        "exit_code": a.exit_code,
        "ts": ts,
        "command": a.command,
        "prereg_sha256": sha256(prereg) if prereg.is_file() else None,
        "code_hash": {
            "gate0_script": sha256(worktree / "scripts" / "vad_research" / "sfcr_gate0.py"),
            "fit_script": sha256(worktree / "scripts" / "vad_research" / "train_jsr_fit.py"),
            "summarize_script": sha256(worktree / "scripts" / "vad_research" / "jsr_summarize.py"),
        },
        "gate0_sha256": sha256(a.gate0),
        "git_commit": g0.get("git_commit"),
        "gpu_seconds": a.gpu_seconds,
        "matched_control": ("ctrl: identical SimCSE init, 400 labels, 1600 steps, lr 1e-4, "
                            "bs 64, same data-order generator, contrast_weight=0; same 96-step "
                            "pure-supervision readout (lambda_u=0)"),
        "negative_control": ("shuf: same lambda_c/loss/compute, but the second dropout view is "
                             "deranged by a fixed per-step permutation so the positive pair is a "
                             "different sentence"),
        "gpu_lock": ("Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; the "
                     "Worker did not re-acquire it and ran the protected commands directly"),
        "dev_read": False,
        "test_read": False,
        "metrics": {"gate0": {"decision": g0["decision"], "checks": g0["checks"],
                              "drift": g0["drift"],
                              "gradient": g0["gradient"],
                              "corpus": g0["corpus"]}},
    }
    if a.summary is not None:
        s = json.loads(a.summary.read_text())
        entry["metrics"]["pilot"] = {
            "decision": s["decision"], "checks": s["checks"],
            "raw": s["raw"], "vrr": s["vrr"], "base_stage": s["base_stage"],
            "deltas_raw": s["deltas_raw"], "per_dim": s["per_dim"],
            "paired_bootstrap": s["paired_bootstrap"],
        }
        entry["status"] = "go_candidate" if s["decision"] == "GO_CANDIDATE" else "no_go"
        artifacts.append(str(a.summary))
        for arm in ("ctrl", "jsr", "shuf"):
            for name in ("sup_predictions.parquet", "base.pth"):
                p = worktree / "outputs" / "jsr" / "seed0_fold0" / arm / name
                if p.is_file():
                    artifacts.append(str(p))
            p = worktree / "outputs" / "jsr" / "seed0_fold0" / arm / "sup96" / "oof_predictions.parquet"
            if p.is_file():
                artifacts.append(str(p))
        for name in ("jsr_fit.log", "jsr_readout.log", "jsr_summarize.log"):
            p = worktree / "outputs" / "jsr" / "logs" / name
            if p.is_file():
                artifacts.append(str(p))
    if a.phase == "gate0":
        entry["stop_reason"] = (
            "Gate 0 failed; no optimizer step, no pilot, no matched-control training. "
            f"checks={g0['checks']}" if g0["decision"] != "PASS" else
            "Gate 0 passed; pilot authorized.")
    else:
        s = json.loads(a.summary.read_text())
        if s["decision"] == "GO_CANDIDATE":
            entry["stop_reason"] = ("Pilot met all five frozen criteria; candidate would proceed "
                                    "to seeds 1/2 and five-fold in a follow-up round.")
        else:
            entry["stop_reason"] = (
                "Pilot failed the frozen decision rule; no seeds 1/2, no five-fold, no "
                "lambda/tau/step/lr scan. checks=" + json.dumps(s["checks"]))
    artifacts.append("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
                     "outputs/auto_search/run_history.jsonl")
    artifacts.append(str(worktree / "docs" / "M1_JSR_PREREG_20261106.md"))
    entry["artifacts"] = list(dict.fromkeys(artifacts))

    line = json.dumps(entry, ensure_ascii=False)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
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
    entry["history"] = {"path": str(HISTORY), "lines_after_append":
                        raw.count(b"\n"), "sha256_after_append":
                        hashlib.sha256(raw).hexdigest()}
    a.record_out.parent.mkdir(parents=True, exist_ok=True)
    a.record_out.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    print(json.dumps({"status": entry["status"], "run_id": entry["run_id"],
                      "lines_after_append": entry["history"]["lines_after_append"],
                      "sha256_after_append": entry["history"]["sha256_after_append"]},
                     indent=2))
    print("RECORD", a.record_out)


if __name__ == "__main__":
    main()
