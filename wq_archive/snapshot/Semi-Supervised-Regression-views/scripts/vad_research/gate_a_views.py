#!/usr/bin/env python3
"""Gate A: audit rule-based emotion-preserving / emotion-changing text views."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text_ops import tense_past, tense_present, negate, intensify, diminish

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
OUT = ROOT / "Semi-Supervised-Regression-views/outputs/views"
DIMS = ("V", "A", "D")
OPS = {"tense_past": tense_past, "tense_present": tense_present,
       "negate": negate, "intensify": intensify, "diminish": diminish}


def main():
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
    rep = {"data": "lb500_s0 labelled TRAIN, 500 items", "ops": {},
           "unlabeled_vad_labels_read": False}
    for name, fn in OPS.items():
        rows = []
        for i, t in enumerate(lb["text"]):
            v = fn(t)
            if v is None or v == t:
                continue
            rows.append((i, t, v, y[i]))
        if not rows:
            rep["ops"][name] = {"coverage": 0.0}
            continue
        d = np.array([r[3] for r in rows])
        # recompute transformed VAD? We do not have labels for transformed text.
        # Gate A only measures operator applicability and surface validity here;
        # VAD effect needs a separate oracle/probe and is not assumed.
        rep["ops"][name] = {
            "coverage": len(rows) / len(lb),
            "n": len(rows),
            "mean_abs_len_change": float(np.mean([abs(len(r[2]) - len(r[1])) / max(len(r[1]), 1) for r in rows])),
            "examples": [{"orig": r[1], "view": r[2]} for r in rows[:8]],
        }
        print(name, rep["ops"][name]["coverage"], rep["ops"][name]["examples"][:3], flush=True)
    (OUT / "gate_a_views.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "gate_a_views.json")


if __name__ == "__main__":
    main()
