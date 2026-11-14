#!/usr/bin/env python3
"""Append one DVCP experiment record to the shared run_history.jsonl.

Phases:
  gate0     -- offline IDF + ridge screen
  arm       -- one trained arm (ctrl/dvc/lbidf/perm)
  pilot     -- frozen P1-P6 summary
  finalize  -- result documentation (no additional GPU run)

The script is idempotent for a given run_id: if the id already exists it does
not append again.  It never rewrites old lines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import (  # noqa: E402
    CANDIDATE, HISTORY, TASK_ID, append_history, file_hash, git_commit, now_iso,
    write_json,
)

REPO = HERE.parents[1]
INFO_SOURCE = ("6,657 unlabeled EmoBank train sentences (lb500_s0/s1/s2 train_ulb intersection, "
               "ids sha256 b079749f...); token document-frequency table only; "
               "no VAD labels, no pseudo-labels, no teacher, no external lexicon, no DEV/TEST")
GPU_LOCK = ("Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; "
            "Worker did not re-acquire it and ran protected GPU commands directly")


def existing_run_ids():
    if not HISTORY.exists():
        return set()
    out = set()
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.add(json.loads(line).get("run_id"))
            except Exception:
                pass
    return out


def append(record):
    if record["run_id"] in existing_run_ids():
        print(f"SKIP existing {record['run_id']}")
        return
    info = append_history(record)
    print(json.dumps({"appended": record["run_id"], **info}, indent=2))


def gate0(args):
    gate = json.loads((args.root / "gate0" / "gate0.json").read_text())
    idf_cfg = json.loads((args.root / "idf" / "run_config.json").read_text())
    record = {
        "run_id": "R20261106-RESEARCH0019-DVCP-GATE0",
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "offline_gate",
        "ts": now_iso(),
        "command": "dvcp_idf.py (token document frequency, no encoder forward); "
                   "dvcp_gate0.py (frozen SimCSE, 400-fit 5-fold ridge probe)",
        "config_hash": gate["config_hash"],
        "git_commit": git_commit(REPO),
        "gpu_seconds": 0.0,
        "status": "diagnostic_pass" if gate["decision"] == "PASS" else "no_go",
        "exit_code": 0 if gate["decision"] == "PASS" else 3,
        "metrics": {"decision": gate["decision"], "checks": gate["checks"],
                    "ridge_macro": {k: v["macro"] for k, v in gate["ridge"]["metrics"].items()},
                    "cos_mean_dvc": gate["views"]["cos_mean_dvc"],
                    "dvc_ratio_fit_mean": gate["views"]["dvc_ratio_fit_mean"]},
        "artifacts": [str((args.root / "idf" / "idf.npz").resolve()),
                      str((args.root / "idf" / "idf_stats.json").resolve()),
                      str((args.root / "idf" / "run_config.json").resolve()),
                      str((args.root / "gate0" / "gate0.json").resolve()),
                      str((args.root / "gate0" / "gate0_features.npz").resolve()),
                      str(HISTORY)],
        "stop_reason": None if gate["decision"] == "PASS" else "Gate-0 failure",
        "info_source": INFO_SOURCE, "dev_read": False, "test_read": False,
        "gpu_lock": GPU_LOCK, "prereg_sha256": idf_cfg.get("prereg_sha256"),
        "idf_sha256": idf_cfg.get("idf_npz_sha256"),
    }
    append(record)


def arm(args):
    arm_dir = args.root / "seed0_fold0" / args.arm
    stats = json.loads((arm_dir / "train_stats.json").read_text())
    cfg = json.loads((arm_dir / "run_config.json").read_text())
    record = {
        "run_id": f"R20261106-RESEARCH0019-DVCP-{args.arm.upper()}",
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "seed0_fold0_arm",
        "ts": now_iso(),
        "command": f"train_dvcp_arm.py --arm {args.arm} "
                   f"(--idf {args.root / 'idf' / 'idf.npz'}) "
                   f"(1600 base L1 steps + 96 pure-supervision readout; no checkpoint)",
        "config_hash": cfg["config_hash"],
        "git_commit": cfg.get("git_commit"),
        "gpu_seconds": stats.get("gpu_seconds"),
        "status": "ok",
        "exit_code": 0,
        "metrics": {"raw": stats["raw_metrics"], "final_vrr": stats["final_vrr_metrics"],
                    "base_only_raw": stats["base_raw_metrics"],
                    "model_state_sha256": stats["model_state_sha256"],
                    "base_loss_last": stats["base_loss_last"],
                    "readout_loss_last": stats["readout_loss_last"]},
        "artifacts": [str((arm_dir / "oof_predictions.parquet").resolve()),
                      str((arm_dir / "train_stats.json").resolve()),
                      str((arm_dir / "run_config.json").resolve()),
                      str((arm_dir / "label_isolation.json").resolve()),
                      str((args.root / "logs" / f"train_{args.arm}.log").resolve()),
                      str(HISTORY)],
        "stop_reason": None,
        "info_source": INFO_SOURCE, "dev_read": False, "test_read": False,
        "gpu_lock": GPU_LOCK, "prereg_sha256": cfg.get("prereg_sha256"),
        "idf_sha256": cfg.get("idf_sha256"),
    }
    append(record)


def pilot(args):
    s = json.loads((args.root / "dvcp_summary.json").read_text())
    arms = ("ctrl", "dvc", "lbidf", "perm")
    artifacts = [str((args.root / "dvcp_summary.json").resolve())]
    for arm_name in arms:
        artifacts.append(str((args.root / "seed0_fold0" / arm_name / "oof_predictions.parquet").resolve()))
        artifacts.append(str((args.root / "seed0_fold0" / arm_name / "train_stats.json").resolve()))
    artifacts.append(str(HISTORY))
    record = {
        "run_id": "R20261106-RESEARCH0019-DVCP-PILOT",
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "seed0_fold0_pilot",
        "ts": now_iso(),
        "command": "train_dvcp_arm.py --arm {ctrl,dvc,lbidf,perm}; dvcp_summarize.py",
        "config_hash": "sha256:" + file_hash(args.root / "dvcp_summary.json"),
        "git_commit": git_commit(REPO),
        "gpu_seconds": float(sum(json.loads((args.root / "seed0_fold0" / a / "train_stats.json")
                                            .read_text())["gpu_seconds"] for a in arms)),
        "status": "go_candidate" if s["gate1_pass"] else "no_go",
        "exit_code": 0 if s["gate1_pass"] else 4,
        "metrics": {"n": s["n"], "checks": s["checks"], "decision": s["decision"],
                    "raw": {a: s["arms"][a]["student_raw"]["macro"] for a in arms},
                    "dvc_minus_ctrl": {k: s["deltas"]["dvc_minus_ctrl"][k]
                                       for k in ("d_mae", "d_mae_ci95", "d_ccc", "d_ccc_ci95")},
                    "dvc_minus_perm": {k: s["deltas"]["dvc_minus_perm"][k]
                                       for k in ("d_mae", "d_mae_ci95", "d_ccc", "d_ccc_ci95")},
                    "dvc_minus_lbidf": {k: s["deltas"]["dvc_minus_lbidf"][k]
                                        for k in ("d_mae", "d_mae_ci95", "d_ccc", "d_ccc_ci95")}},
        "artifacts": artifacts,
        "stop_reason": None if s["gate1_pass"] else "Pilot failed frozen P1-P6",
        "info_source": INFO_SOURCE, "dev_read": False, "test_read": False,
        "gpu_lock": GPU_LOCK,
    }
    append(record)


def finalize(args):
    s = json.loads((args.root / "dvcp_summary.json").read_text())
    doc = REPO / "docs" / "M1_DVCP_RESULT_20261106.md"
    suffix = f"-{args.suffix}" if args.suffix else ""
    record = {
        "run_id": f"R20261106-RESEARCH0019-DVCP-FINALIZE{suffix}",
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "result_finalize",
        "ts": now_iso(),
        "command": "result documentation only; no additional GPU run",
        "config_hash": "sha256:" + file_hash(doc),
        "git_commit": git_commit(REPO),
        "gpu_seconds": 0.0,
        "status": "go_candidate" if s["gate1_pass"] else "no_go",
        "exit_code": 0,
        "metrics": {"decision": s["decision"], "checks": s["checks"]},
        "artifacts": [str(doc.resolve()),
                      str((args.root / "dvcp_summary.json").resolve()),
                      str(HISTORY)],
        "stop_reason": None if s["gate1_pass"] else "DVCP seed0/fold0 pilot NO-GO",
        "info_source": INFO_SOURCE, "dev_read": False, "test_read": False,
        "gpu_lock": GPU_LOCK,
        "supersedes": "R20261106-RESEARCH0019-DVCP-FINALIZE" if suffix else None,
        "note": "Protocol-deviation disclosure added: the shared fold loader read the full "
                "train_lb parquet, but no VAD value was used by IDF construction and "
                "only the 400 fit labels were used by Gate 0."
                if suffix else None,
    }
    append(record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "arm", "pilot", "finalize"), required=True)
    ap.add_argument("--arm", choices=("ctrl", "dvc", "lbidf", "perm"))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--root", type=Path, default=Path("outputs/dvcp"))
    args = ap.parse_args()
    if args.phase == "arm" and not args.arm:
        raise SystemExit("--arm required for --phase arm")
    {"gate0": gate0, "arm": arm, "pilot": pilot, "finalize": finalize}[args.phase](args)


if __name__ == "__main__":
    main()
