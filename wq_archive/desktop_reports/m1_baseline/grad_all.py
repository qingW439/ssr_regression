import json
import glob
from pathlib import Path

import numpy as np

out = {}
for arm in ("P1", "P2"):
    logs = []
    for p in glob.glob(f"work/m1_baseline/causal/causal_p0p1p2/seed*_{arm}_fold*/result.json"):
        logs.extend(json.loads(Path(p).read_text())["grad_logs"])
    l1 = np.array([g["l1_grad"] for g in logs])
    arc = np.array([g["arc_grad"] for g in logs])
    rat = arc / l1
    out[arm] = {"n": len(logs), "l1_mean": float(l1.mean()), "arc_mean": float(arc.mean()),
                "ratio_of_means": float(arc.mean() / l1.mean()),
                "ratio_mean": float(rat.mean()), "ratio_median": float(np.median(rat)),
                "cos_mean": float(np.mean([g["cosine"] for g in logs]))}
print(json.dumps(out, indent=2))

