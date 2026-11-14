#!/usr/bin/env python3
"""Append the RESEARCH_0022 / MRR record to run_history.jsonl (idempotent)."""
import datetime
import hashlib
import json
from pathlib import Path

COMP2 = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
OUT = COMP2 / "outputs/rankup_m1/mrr_fold0"
HIST = COMP2 / "outputs/auto_search/run_history.jsonl"
RUN_ID = "R20261111-RESEARCH0022-MRR"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


m = json.loads((OUT / "MRR_metrics.json").read_text())
cfg = json.loads((OUT / "MRR_run_config.json").read_text())
ev = m["arms"]
rec = {
    "run_id": RUN_ID,
    "task_id": "RESEARCH_0022",
    "candidate": "MRR (Manifold-Regularized Readout)",
    "level": "seed0_fold0_pilot",
    "status": "no_go",
    "exit_code": 0,
    "ts": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat(),
    "command": "python outputs/rankup_m1/mrr_fold0/scripts/mrr_lap.py (amendment 1: exact closed-form L2 Laplacian-regularised readout; frozen B2 hidden states)",
    "config_hash": cfg["config_hash"],
    "metrics": {
        "control_C0_mae": ev["C0"]["macro"]["mae"],
        "control_C1_mae": ev["C1"]["macro"]["mae"],
        "candidate_C2_mae": ev["C2"]["macro"]["mae"],
        "delta_C2_vs_C1": m["delta_C2_vs_C1"]["delta_macro_mae"],
        "delta_C2_vs_C0": m["delta_C2_vs_C0"]["delta_macro_mae"],
        "delta_pearson_C2_vs_C1": m["delta_C2_vs_C1"]["delta_macro_pearson"],
        "min_per_dim_r2_C2": m["checks"]["min_per_dim_r2_C2"],
        "checks": m["checks"],
        "arms_macro": {k: ev[k]["macro"] for k in ("C0", "C1", "C2", "C3", "C4")},
        "paired_bootstrap_C2_vs_C1": m["paired_bootstrap_C2_vs_C1"],
        "paired_bootstrap_C2_vs_C0": m["paired_bootstrap_C2_vs_C0"],
        "random_graph_C3_mae": ev["C3"]["macro"]["mae"],
        "labeled_only_C4_mae": ev["C4"]["macro"]["mae"],
    },
    "artifacts": [
        str(OUT / "MRR_PREREG_20261111.md"),
        str(OUT / "MRR_PREREG_AMENDMENT_20261111.md"),
        str(OUT / "MRR_20261111.md"),
        str(OUT / "MRR_run_config.json"),
        str(OUT / "MRR_metrics.json"),
        str(OUT / "MRR_metrics_adam_failed.json"),
        str(OUT / "MRR_predictions.parquet"),
        str(OUT / "MRR_graph_diag.json"),
        str(OUT / "features" / "feature_meta.json"),
        str(OUT / "scripts" / "mrr_extract.py"),
        str(OUT / "scripts" / "mrr_pilot.py"),
        str(OUT / "scripts" / "mrr_lap.py"),
        str(OUT / "logs" / "extract.log"),
        str(OUT / "logs" / "pilot_adam_failed.log"),
        str(OUT / "logs" / "pilot_lap.log"),
        str(OUT / "RUN_DONE"),
    ],
    "gpu_lock": "Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock (flock -n reports LOCK_HELD); nvidia-smi compute-apps empty; protected GPU commands were run directly per the task instruction, no second flock.",
    "gpu_seconds": None,
    "gpu_note": "GPU used only for frozen feature extraction; final readout is closed-form CPU linear algebra.",
    "info_source": "EmoBank lb500 seed0 fold0: 400 train labels (folds 1-4) for readout fit; 100 fold0 holdout labels only after predictions were frozen; 7562 unlabeled texts only as graph nodes (no VAD); no DEV/TEST.",
    "dev_read": False,
    "test_read": False,
    "stop_reason": (
        "MRR is NO-GO. C2 0.268379 vs C1 0.387789 (delta -0.119410) but C2 is far worse than C0 B2 "
        "0.151865 (delta +0.116514); delta_pearson C2-vs-C1 -0.103257; min per-dim R2 -1.0919; "
        "guard C2<=C0+0.0020 fails. Random-graph C3 0.262124 is not worse than C2 in MAE (Pearson 0.0275), "
        "and labeled-only C4 0.358939, so the unlabeled UVR geometry shows no usable incremental signal. "
        "Dominant failure is cross-fold readout transfer/overfitting (C1 correction std 0.09-0.13 vs residual "
        "scale ~0.04). The original Adam/L1 run diverged and is retained only as MRR_metrics_adam_failed.json; "
        "the final judgement uses the pre-registered amendment-1 closed-form L2 LapRLS result. No seeds/folds/"
        "alpha-lambda-k sweeps, no post-hoc dimension selection."
    ),
}

lines = HIST.read_text(encoding="utf-8").splitlines()
if any(json.loads(line).get("run_id") == RUN_ID for line in lines):
    print("ALREADY_PRESENT", len(lines))
    raise SystemExit(0)
assert len(lines) == 53, f"unexpected history length {len(lines)}"
before = sha256_file(HIST)
with open(HIST, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
after = sha256_file(HIST)
lines2 = HIST.read_text(encoding="utf-8").splitlines()
assert len(lines2) == 54, f"unexpected post length {len(lines2)}"
assert json.loads(lines2[-1])["run_id"] == RUN_ID
(OUT / "MRR_history_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
print(json.dumps({"before_lines": len(lines), "after_lines": len(lines2),
                  "sha256_before": before, "sha256_after": after,
                  "run_id": RUN_ID}, indent=2))
print("HISTORY_OK")
