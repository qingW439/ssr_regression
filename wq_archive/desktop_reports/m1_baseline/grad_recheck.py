import json
import numpy as np
from pathlib import Path

for arm in ("P1", "P2"):
    logs = []
    for s in (0, 1, 2):
        p = Path(f"work/m1_baseline/causal/causal_p0p1p2/seed{s}_{arm}_fold0/result.json")
        d = json.loads(p.read_text())
        logs.extend(d["grad_logs"])
    l1 = np.array([g["l1_grad"] for g in logs])
    arc = np.array([g["arc_grad"] for g in logs])
    ratios = arc / l1
    cos = np.array([g["cosine"] for g in logs])
    print(arm, "n", len(logs), "l1_mean", round(float(l1.mean()), 4),
          "arc_mean", round(float(arc.mean()), 4),
          "ratio_of_means", round(float(arc.mean() / l1.mean()), 4),
          "ratio_mean", round(float(ratios.mean()), 4),
          "ratio_median", round(float(np.median(ratios)), 4),
          "cos_mean", round(float(cos.mean()), 4))
