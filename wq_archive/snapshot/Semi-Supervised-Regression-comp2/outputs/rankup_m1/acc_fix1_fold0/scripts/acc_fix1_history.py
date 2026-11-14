#!/usr/bin/env python3
"""Build and append the ACC FIX1 record to the shared run_history.jsonl (flock)."""
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
           "outputs/rankup_m1/acc_fix1_fold0")
HIST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
            "outputs/auto_search/run_history.jsonl")
LOCK = HIST.with_name(HIST.name + ".lock")
RUN_ID = "R20261111-RESEARCH0021-ACC-FIX1"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    m = json.loads((OUT / "ACC_fix1_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((OUT / "ACC_fix1_run_config.json").read_text(encoding="utf-8"))
    rec = {
        "run_id": RUN_ID,
        "task_id": "RESEARCH_0021_FIX1",
        "candidate": "ACC FIX1 (within-fold standardized p-only calibration)",
        "level": "seed0_fold0_pilot",
        "status": "failed",
        "exit_code": 0,
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "command": ("/root/autodl-tmp/rankup_project/envs/rankup/bin/python "
                    "outputs/rankup_m1/acc_fix1_fold0/scripts/acc_fix1_calib.py "
                    "--data outputs/rankup_m1/acc_fix1_fold0/_inputs "
                    "--out outputs/rankup_m1/acc_fix1_fold0 "
                    "(CPU-only, frozen B2 seed0 predictions, no training)"),
        "config_hash": cfg["config_hash"],
        "metrics": {
            "control_mae": m["control_mae"],
            "candidate_mae": m["candidate_mae"],
            "delta_mae": m["delta_mae"],
            "delta_pearson": m["delta_pearson"],
            "min_per_dim_r2": m["min_per_dim_r2"],
            "checks": m["checks"],
            "per_dim_delta_mae": {d: v["delta"] for d, v in m["per_dim_delta_mae"].items()},
            "paired_bootstrap": m["paired_boot"],
            "per_dim_bootstrap": m["per_dim_boot"],
            "variant_macro_mae": {k: v["macro_mae"] for k, v in m["variants"].items()},
            "control_macro": m["control"]["macro"],
            "candidate_macro": m["candidate_eval"]["macro"],
        },
        "artifacts": [
            str(OUT / "ACC_fix1_metrics.json"),
            str(OUT / "ACC_fix1_run_config.json"),
            str(OUT / "ACC_fix1_predictions.parquet"),
            str(OUT / "RUN_DONE"),
            str(OUT / "logs" / "acc_fix1.log"),
            str(OUT / "scripts" / "acc_fix1_calib.py"),
            "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/acc_fix1_calib.py",
        ],
        "gpu_lock": "not acquired: CPU-only post-hoc calibration, no GPU command issued",
        "gpu_seconds": 0.0,
        "info_source": ("EmoBank lb500 seed0 fold0: frozen B2 supervised (UVR-SimCSE) "
                        "seed0 predictions; folds1-4 OOF (400 rows) fit the calibrator; "
                        "100 fold0 holdout labels used only for metrics after predictions "
                        "were frozen; p standardization uses predictions only; no training, "
                        "no DEV/TEST"),
        "dev_read": False,
        "test_read": False,
        "stop_reason": (
            "F1 (within-fold standardized p, p-only) reproduces the DIAG expectation: "
            "control 0.151865, candidate 0.150575, delta_mae -0.001290 (95% CI "
            "[-0.004184,+0.001621], p=0.387; 55 improved/45 worsened), delta_pearson "
            "-5.2e-8, min per-dim R2 0.1951. It fails the -0.0020 bar and the +0.0050 "
            "Pearson bar. The repair removes the cross-fold p-scale/offset transfer "
            "(vs raw-p-only 0.157108) and restores A (delta -0.003076), but the gain is "
            "inside noise and below the pre-registered margin. Density terms remain "
            "harmful under standardization (std p + density 0.152144). ACC stays NO-GO; "
            "output-stage calibration has no robust >0.002 headroom here."),
    }
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            before = HIST.read_text(encoding="utf-8").splitlines() if HIST.is_file() else []
            for line in before:
                row = json.loads(line)
                if row.get("run_id") == RUN_ID:
                    raise SystemExit(f"duplicate run_id {RUN_ID}")
            with open(HIST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            after = HIST.read_text(encoding="utf-8").splitlines()
            for line in after:
                json.loads(line)
            print(json.dumps({
                "appended": RUN_ID,
                "lines_before": len(before),
                "lines_after": len(after),
                "sha256_after": sha_file(HIST),
                "last_line": json.loads(after[-1])["run_id"],
            }, ensure_ascii=False))
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
