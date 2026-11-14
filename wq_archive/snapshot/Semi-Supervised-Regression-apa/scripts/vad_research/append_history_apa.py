#!/usr/bin/env python3
"""Append-only APA records to the shared run_history.jsonl, with flock."""
from __future__ import annotations
import argparse, datetime, fcntl, hashlib, json
from pathlib import Path

HIST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl")
LOCK = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl.lock")
WORKTREE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def append(rec):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            before = HIST.read_text(encoding="utf-8").splitlines() if HIST.is_file() else []
            with open(HIST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            after = HIST.read_text(encoding="utf-8").splitlines()
            for line in after:
                json.loads(line)
            print(json.dumps({"appended": rec["run_id"], "lines_before": len(before),
                              "lines_after": len(after),
                              "sha256_after": sha_file(HIST)}, ensure_ascii=False))
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "pilot", "finalize"), required=True)
    ap.add_argument("--gate0", type=Path, default=WORKTREE / "outputs/apa/gate0/gate0.json")
    ap.add_argument("--summary", type=Path, default=WORKTREE / "outputs/apa/seed0_fold0/apa_summary.json")
    ap.add_argument("--doc", type=Path, default=WORKTREE / "docs/M1_APA_RESULT_20261106.md")
    ap.add_argument("--gpu-seconds", type=float, default=0.0)
    ap.add_argument("--exit-code", type=int, default=0)
    a = ap.parse_args()
    common = dict(task_id="RESEARCH_0015", candidate="APA (Affect-Preserving Augmentation)",
                  info_source="6657 unlabeled EmoBank sentences -> frozen roberta-base-dapt generator; NRC-VAD v2 only as an independent profile filter; no EmoBank labels for unlabeled text",
                  git_commit="m1/apa from 8cd2a34", dev_read=False, test_read=False,
                  holdout_labels_used=False,
                  gpu_lock="Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; Worker did not re-acquire it and ran protected GPU commands directly")
    if a.phase == "gate0":
        g = json.loads(a.gate0.read_text())
        status = "diagnostic_pass" if g["decision"] == "PASS" else "no_go"
        rec = dict(run_id="R20261106-RESEARCH0015-APA-GATE0", level="offline_gate",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u scripts/vad_research/apa_gate0.py --out-dir outputs/apa/gate0 --device cuda",
                   config_hash="sha256:" + sha_file(a.gate0),
                   metrics=dict(decision=g["decision"], checks=g["checks"], stats=g["stats"],
                                thresholds=g["thresholds"]),
                   artifacts=[str(a.gate0), str(a.gate0.parent / "paraphrases.jsonl"),
                              str(a.gate0.parent / "random_paraphrases.jsonl"),
                              str(a.gate0.parent / "run_config.json"),
                              str(WORKTREE / "docs/M1_APA_PREREG_20261106.md"),
                              str(HIST)],
                   stop_reason=None if status == "diagnostic_pass" else "Gate 0 failed; no optimizer step",
                   gpu_seconds=a.gpu_seconds, **common)
        append(rec)
    elif a.phase == "pilot":
        s = json.loads(a.summary.read_text())
        status = "go_candidate" if s["gate1_pass"] else "no_go"
        raw = {arm: s["arms"][arm]["raw"]["macro"] for arm in ("ctrl", "apa", "rand")}
        rec = dict(run_id="R20261106-RESEARCH0015-APA-PILOT", level="seed0_fold0_pilot",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="train_apa_base.py --arm {ctrl,apa,rand}; train_oof_fold.py --init-ckpt <arm>/base.pth --p1-epochs 0 --jacf-steps 96 --lambda-u 0; apa_summarize.py",
                   config_hash="sha256:" + sha_file(a.summary),
                   metrics=dict(raw=raw,
                                vrr={arm: s["arms"][arm]["vrr"]["macro"] for arm in ("ctrl", "apa", "rand")},
                                deltas=s["deltas"]["raw"], checks=s["checks"],
                                gate1_pass=s["gate1_pass"]),
                   artifacts=[str(a.summary),
                              str(WORKTREE / "outputs/apa/seed0_fold0/ctrl/base.pth"),
                              str(WORKTREE / "outputs/apa/seed0_fold0/apa/base.pth"),
                              str(WORKTREE / "outputs/apa/seed0_fold0/rand/base.pth"),
                              str(WORKTREE / "outputs/apa/seed0_fold0/ctrl/sup96/oof_predictions.parquet"),
                              str(WORKTREE / "outputs/apa/seed0_fold0/apa/sup96/oof_predictions.parquet"),
                              str(WORKTREE / "outputs/apa/seed0_fold0/rand/sup96/oof_predictions.parquet"),
                              str(HIST)],
                   stop_reason=None if status == "go_candidate" else "Pilot failed frozen P1-P5; no seeds 1/2, no five-fold, no tuning",
                   gpu_seconds=a.gpu_seconds, **common)
        append(rec)
    else:
        s = json.loads(a.summary.read_text())
        status = "go_candidate" if s["gate1_pass"] else "no_go"
        rec = dict(run_id="R20261106-RESEARCH0015-APA-FINALIZE", level="result_finalize",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="result documentation only; no additional GPU run",
                   config_hash="sha256:" + sha_file(a.doc),
                   metrics=dict(gate1_pass=s["gate1_pass"], checks=s["checks"]),
                   artifacts=[str(a.doc), str(a.summary), str(HIST)],
                   stop_reason=None if status == "go_candidate" else "APA seed0/fold0 pilot NO-GO",
                   gpu_seconds=0.0, **common)
        append(rec)


if __name__ == "__main__":
    main()
