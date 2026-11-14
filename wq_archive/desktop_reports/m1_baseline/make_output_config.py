import hashlib
import json
from pathlib import Path

import pandas as pd

ids = pd.read_csv("work/m1_baseline/causal_v2/seed0_P1U_fold0_predictions.csv")["id"].astype(str).tolist()
h = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
cfg = {
    "arm": "P1U_m0",
    "seed": 0,
    "fold": 0,
    "n_train": 320,
    "n_val": 80,
    "steps": 3200,
    "batch_size": 16,
    "lr": 1e-5,
    "weight_decay": 5e-4,
    "layer_decay": 0.75,
    "readout_steps": 96,
    "readout_batch_size": 16,
    "readout_lr": 5e-6,
    "arc_weight": 0.2,
    "arc_ulb_weight": 1.0,
    "p_cutoff": 0.95,
    "temperature": 0.5,
    "margin": 0.0,
    "strong_view": "token_masking_15pct",
    "code_sha256": "5065855d57a2b96139107cd16005b1ab98ae4997bfc50d62865d942b574a44f6",
    "p1p2_code_sha256": "c9d3680aa3dc1c0b1249d904484b1bf9d06e6d3d667e8309b634fdccae76bf2f",
    "sample_ids_sha256": h,
    "sample_ids_unique": len(set(ids)),
    "strict_reuse": "P1/P2 80 IDs exactly match; outer 100 not used",
}
Path("work/m1_baseline/M1_C1_OUTPUT_RANK_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(cfg)
