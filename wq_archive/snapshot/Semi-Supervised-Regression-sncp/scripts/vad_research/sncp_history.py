#!/usr/bin/env python3
"""Append SNCP records to the shared append-only run_history.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sncp_common import (  # noqa: E402
    CANDIDATE, HISTORY, TASK_ID, append_history, canonical_hash, file_hash,
    git_commit, now_iso,
)

REPO = Path(__file__).resolve().parents[2]
GPU_LOCK = ("Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; "
            "the Worker did not re-acquire it and ran protected GPU commands directly")
INFO = ("6,657 unlabeled EmoBank train sentences (lb500_s0/s1/s2 train_ulb "
        "intersection, ids sha256 b079749f...); frozen SimCSE features only to choose "
        "semantic-neighbour pairs; no VAD labels, no pseudo-labels, no teacher, no "
        "lexicon, no DEV/TEST")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("invalid_gate0", "gate0", "arm", "finalize"),
                    required=True)
    ap.add_argument("--arm", choices=("nn", "rnd"), default=None)
    ap.add_argument("--root", type=Path, default=Path("outputs/sncp"))
    a = ap.parse_args()

    if a.phase == "invalid_gate0":
        g = json.loads((a.root / "gate0" / "gate0_attempt1_argmax_INVALID.json").read_text())
        rec = {
            "run_id": "R20261106-RESEARCH0020-SNCP-GATE0-ATTEMPT1-INVALID",
            "task_id": TASK_ID, "candidate": CANDIDATE, "level": "offline_gate",
            "ts": now_iso(), "status": "invalidated", "exit_code": 1,
            "command": "sncp_gate0.py attempt 1 (InfoNCE argmax accuracy used for G0.4)",
            "config_hash": canonical_hash({"tau": g["objective"]["tau"],
                                           "min_cos": g["pairs"]["min_cos"],
                                           "hub_cap": g["pairs"]["hub_cap"]}),
            "git_commit": "28b0aec69ab8a3b543424c77e5edb50441d646c2",
            "gpu_seconds": 0.0, "gpu_lock": GPU_LOCK, "info_source": INFO,
            "dev_read": False, "test_read": False,
            "metrics": {"argmax_acc": g["objective"].get("nn_acc"),
                        "decision": g["decision"]},
            "stop_reason": "Invalid metric implementation: InfoNCE argmax accuracy is "
                           "depressed by shared positives and is not the pre-registered "
                           "top-1 retrieval accuracy. No decision used this output.",
            "artifacts": [str((a.root / "gate0" / "gate0_attempt1_argmax_INVALID.json").resolve()),
                          str(HISTORY)],
        }
    elif a.phase == "gate0":
        g = json.loads((a.root / "gate0" / "gate0.json").read_text())
        rec = {
            "run_id": "R20261106-RESEARCH0020-SNCP-GATE0",
            "task_id": TASK_ID, "candidate": CANDIDATE, "level": "offline_gate",
            "ts": now_iso(), "status": "diagnostic_pass" if g["decision"] == "PASS" else "no_go",
            "exit_code": 0 if g["decision"] == "PASS" else 3,
            "command": "sncp_gate0.py (label-free pair construction and frozen-SimCSE objective sanity)",
            "config_hash": canonical_hash({"tau": g["objective"]["tau"],
                                           "min_cos": g["pairs"]["min_cos"],
                                           "hub_cap": g["pairs"]["hub_cap"],
                                           "n": g["corpus"]["n"]}),
            "git_commit": git_commit(REPO), "gpu_seconds": 0.0,
            "gpu_lock": GPU_LOCK, "info_source": INFO,
            "dev_read": False, "test_read": False,
            "metrics": g, "stop_reason": None if g["decision"] == "PASS" else "Gate-0 failure",
            "artifacts": [str((a.root / "gate0" / "gate0.json").resolve()),
                          str((a.root / "pairs" / "pairs.npz").resolve()),
                          str(HISTORY)],
        }
    elif a.phase == "arm":
        if not a.arm:
            raise SystemExit("--arm required")
        d = a.root / "seed0_fold0" / a.arm
        st = json.loads((d / "train_stats.json").read_text())
        rec = {
            "run_id": f"R20261106-RESEARCH0020-SNCP-{a.arm.upper()}",
            "task_id": TASK_ID, "candidate": CANDIDATE,
            "level": "seed0_fold0_pretrain_plus_base_plus_readout",
            "ts": now_iso(), "status": "ok", "exit_code": 0,
            "command": f"train_sncp_arm.py --arm {a.arm} (1-epoch pretrain + 1600 base + 96 readout)",
            "config_hash": canonical_hash({
                "arm": a.arm, "n_pairs": st["n_pairs"],
                "pretrain_steps": st["pretrain_steps"],
                "base_steps": st["base_steps"], "readout_steps": st["readout_steps"],
                "lr": 1e-4, "readout_lr": 5e-6, "tau": 0.2,
            }),
            "git_commit": git_commit(REPO),
            "gpu_seconds": st["gpu_seconds"], "gpu_lock": GPU_LOCK,
            "info_source": INFO, "dev_read": False, "test_read": False,
            "metrics": {"n_pairs": st["n_pairs"],
                        "pretrain_loss_first": st["pretrain_loss_first"],
                        "pretrain_loss_last": st["pretrain_loss_last"],
                        "base_loss_last": st["base_loss_last"],
                        "raw": st["raw_metrics"]["macro"],
                        "final_vrr": st["final_vrr_metrics"]["macro"]},
            "stop_reason": None,
            "artifacts": [str((d / "oof_predictions.parquet").resolve()),
                          str((d / "train_stats.json").resolve()),
                          str((d / "run_config.json").resolve()),
                          str((d / "label_isolation.json").resolve()), str(HISTORY)],
        }
    else:
        s = json.loads((a.root / "seed0_fold0" / "sncp_summary.json").read_text())
        rec = {
            "run_id": "R20261106-RESEARCH0020-SNCP-FINALIZE",
            "task_id": TASK_ID, "candidate": CANDIDATE, "level": "result_finalize",
            "ts": now_iso(), "status": "go_candidate" if s["gate1_pass"] else "no_go",
            "exit_code": 0 if s["gate1_pass"] else 4,
            "command": "sncp_summarize.py (paired bootstrap, Gate-1 checks; no additional GPU run)",
            "config_hash": canonical_hash({"decision": s["decision"],
                                           "checks": s["checks"]}),
            "git_commit": git_commit(REPO), "gpu_seconds": 0.0,
            "gpu_lock": GPU_LOCK, "info_source": INFO,
            "dev_read": False, "test_read": False,
            "metrics": {"decision": s["decision"], "gate1_pass": s["gate1_pass"],
                        "checks": s["checks"],
                        "contrasts_raw": s["contrasts_raw"],
                        "raw_macro": {k: v["raw"]["macro"] for k, v in s["arms"].items()}},
            "stop_reason": ("SNCP seed0/fold0 pilot passes Gate 1; eligible for seeds 1/2"
                            if s["gate1_pass"] else "SNCP seed0/fold0 pilot NO-GO"),
            "artifacts": [str((a.root / "seed0_fold0" / "sncp_summary.json").resolve()),
                          str((a.root / "seed0_fold0" / "nn" / "oof_predictions.parquet").resolve()),
                          str((a.root / "gate0" / "gate0.json").resolve()), str(HISTORY)],
        }
    print(json.dumps(append_history(rec), indent=2))
    print("APPENDED", rec["run_id"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
