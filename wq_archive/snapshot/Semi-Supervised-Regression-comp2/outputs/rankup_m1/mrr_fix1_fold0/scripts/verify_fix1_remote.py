import json
import os

BASE = "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/rankup_m1/mrr_fix1_fold0"
HIST = "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl"
ARTS = [
    "RESEARCH_0022_FIX1_metrics.json",
    "FIX1_predictions.parquet",
    "FIX1_readout_weights.npz",
    "FIX1_run_config.json",
    "FIX1_history_record.json",
    "RESEARCH_0022_FIX1_20261111.md",
    "RESEARCH_0022_FIX1_PREREG_20261111.md",
    "RESEARCH_0022_fix1_artifact_hashes.json",
    "RUN_DONE",
    "logs/fix1.log",
    "scripts/mrr_fix1.py",
    "scripts/mrr_lap.py",
    "scripts/append_history_mrr_fix1.py",
]
for a in ARTS:
    p = os.path.join(BASE, a)
    print("OK" if os.path.isfile(p) and os.path.getsize(p) > 0 else "MISSING", os.path.getsize(p) if os.path.exists(p) else -1, a)
m = json.load(open(os.path.join(BASE, "RESEARCH_0022_FIX1_metrics.json"), encoding="utf-8"))
print("status", m["status"], "delta_mae", m["delta_mae"], "delta_pearson", m["delta_pearson"], "min_r2", m["min_per_dim_r2"])
print("required", all(k in m for k in ["control_mae", "candidate_mae", "delta_mae", "delta_pearson", "min_per_dim_r2"]))
lines = open(HIST, encoding="utf-8").read().splitlines()
print("history lines", len(lines))
last = json.loads(lines[-1])
print("last", last["run_id"], last["status"], last["verdict"], last["config_hash"])
assert last["run_id"] == "R20261111-RESEARCH0022-MRR-FIX1"
assert last["status"] == "failed"
assert last["verdict"] == "FAILED"
print("REMOTE_VERIFY_OK")
