#!/usr/bin/env python3
"""Append-only UFA records to the shared run_history.jsonl, with flock."""
from __future__ import annotations
import argparse, datetime, fcntl, hashlib, json
from pathlib import Path

HIST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl")
LOCK = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl.lock")
WORKTREE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ufa")
ARMS = ("ctrl", "ufa", "shuf")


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
    ap.add_argument("--gate0", type=Path, default=WORKTREE / "outputs/ufa/gate0/gate0.json")
    ap.add_argument("--summary", type=Path, default=WORKTREE / "outputs/ufa/seed0_fold0/ufa_summary.json")
    ap.add_argument("--doc", type=Path, default=WORKTREE / "docs/M1_UFA_RESULT_20261106.md")
    ap.add_argument("--gpu-seconds", type=float, default=0.0)
    ap.add_argument("--exit-code", type=int, default=0)
    a = ap.parse_args()
    common = dict(
        task_id="RESEARCH_0016",
        candidate="UFA (Unlabeled Feature Anchoring)",
        info_source="6657 unlabeled EmoBank sentences (three-seed train_ulb intersection); frozen SimCSE pooled features z0 as the per-sentence anchor; no EmoBank labels, no pseudo-labels, no teacher, no lexicon, no DEV/TEST",
        git_commit="m1/ufa from 8cd2a34",
        dev_read=False, test_read=False,
        holdout_labels_used_in_training=False, holdout_labels_used_for_metrics_only=True,
        gpu_lock="Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; the Worker did not re-acquire it and ran protected GPU commands directly")
    if a.phase == "gate0":
        g = json.loads(a.gate0.read_text())
        status = "diagnostic_pass" if g["decision"] == "PASS" else "no_go"
        rec = dict(run_id="R20261106-RESEARCH0016-UFA-GATE0", level="offline_gate",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u scripts/vad_research/ufa_gate0.py --z0-dir outputs/ufa/gate0 --out-dir outputs/ufa/gate0 --base-ckpt /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth --device cuda",
                   config_hash="sha256:" + sha_file(a.gate0),
                   metrics=dict(decision=g["decision"], checks=g["checks"],
                                stats=g["stats"], thresholds=g["thresholds"],
                                motivation_drift=g["motivation_drift"]),
                   artifacts=[str(a.gate0), str(a.gate0.parent / "run_config.json"),
                              str(a.gate0.parent / "z0.npy"), str(a.gate0.parent / "perm.npy"),
                              str(a.gate0.parent / "stats.json"),
                              str(WORKTREE / "docs/M1_UFA_PREREG_20261106.md"), str(HIST)],
                   stop_reason=None if status == "diagnostic_pass" else "Gate 0 failed; no optimizer step",
                   gpu_seconds=a.gpu_seconds, **common)
        append(rec)
    elif a.phase == "pilot":
        s = json.loads(a.summary.read_text())
        status = "go_candidate" if s["gate1_pass"] else "no_go"
        raw = {arm: s["arms"][arm]["raw"]["macro"] for arm in ARMS}
        rec = dict(run_id="R20261106-RESEARCH0016-UFA-PILOT", level="seed0_fold0_pilot",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="train_ufa_arm.py --arm {ctrl,ufa,shuf} (1600 L1 steps, lambda=0.05); readout_ufa.py (96-step pure-supervision readout + VRR); ufa_summarize.py",
                   config_hash="sha256:" + sha_file(a.summary),
                   metrics=dict(raw=raw,
                                vrr={arm: s["arms"][arm]["vrr"]["macro"] for arm in ARMS},
                                deltas=s["deltas"]["raw"], checks=s["checks"],
                                gate1_pass=s["gate1_pass"],
                                base_only_holdout=json.loads((WORKTREE / "outputs/ufa/seed0_fold0/base_only_holdout.json").read_text()),
                                checkpoint_sha256={
                                    "ctrl_base": "3abb26660dec61f9bc8879104b976a0749f735e1bfc6c9ba286420066f3d61d1",
                                    "ufa_base": "cb7a4677071ca52807be96a5a150f4a054ee8d5167a8d073c5d5e80fba25a2ff",
                                    "shuf_base": "96f3133bcf6e2e898b6afe8b0804916023e776b9d878ec6c8e3e6437e4b9a559"},
                                checkpoint_note="The three new base.pth files were deleted after hashing to free the 100%-full /root/autodl-tmp (they were 478 MB each); no historical asset was touched. OOF predictions, summaries, logs and hashes are retained."),
                   artifacts=[str(a.summary),
                              str(WORKTREE / "outputs/ufa/seed0_fold0/base_only_holdout.json"),
                              str(WORKTREE / "outputs/ufa/seed0_fold0/ctrl/sup96/oof_predictions.parquet"),
                              str(WORKTREE / "outputs/ufa/seed0_fold0/ufa/sup96/oof_predictions.parquet"),
                              str(WORKTREE / "outputs/ufa/seed0_fold0/shuf/sup96/oof_predictions.parquet"),
                              str(WORKTREE / "outputs/ufa/logs/train_ctrl.log"),
                              str(WORKTREE / "outputs/ufa/logs/train_ufa.log"),
                              str(WORKTREE / "outputs/ufa/logs/train_shuf.log"),
                              str(WORKTREE / "outputs/ufa/logs/readout_ufa.log"),
                              str(HIST)],
                   stop_reason=None if status == "go_candidate" else "Pilot failed frozen P1-P5; no seeds 1/2, no five-fold, no tuning",
                   gpu_seconds=a.gpu_seconds, **common)
        append(rec)
    else:
        s = json.loads(a.summary.read_text())
        status = "go_candidate" if s["gate1_pass"] else "no_go"
        rec = dict(run_id="R20261106-RESEARCH0016-UFA-FINALIZE", level="result_finalize",
                   status=status, exit_code=a.exit_code, ts=now(),
                   command="result documentation only; no additional GPU run",
                   config_hash="sha256:" + sha_file(a.doc),
                   metrics=dict(gate1_pass=s["gate1_pass"], checks=s["checks"]),
                   artifacts=[str(a.doc), str(a.summary), str(HIST)],
                   stop_reason=None if status == "go_candidate" else "UFA seed0/fold0 pilot NO-GO",
                   gpu_seconds=0.0, **common)
        append(rec)


if __name__ == "__main__":
    main()
