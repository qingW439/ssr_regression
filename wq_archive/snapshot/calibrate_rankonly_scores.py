import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from scipy.stats import spearmanr

OUT = Path("/root/autodl-tmp/rankup_project/m1_rankonly_pilot.json")
DIMS = ["V", "A", "D"]
rows = []
for arm in ("A", "B", "C"):
    z = np.load(f"/tmp/rankonly_{arm}0/scores.npz")
    S, Y, Sv, Yv = z["train"], z["y_train"], z["val"], z["y_val"]
    P = np.zeros_like(Sv)
    signs = []
    for d in range(3):
        sign = 1.0 if np.corrcoef(S[:, d], Y[:, d])[0, 1] >= 0 else -1.0
        signs.append(sign)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(sign * S[:, d], Y[:, d])
        P[:, d] = iso.predict(sign * Sv[:, d])
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Yv[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2])
        tails = (y < q[0]) | (y > q[3])
        per[d] = {
            "mae": float(np.abs(p - y).mean() * 4),
            "ccc": float(2 * ((p - p.mean()) * (y - y.mean())).mean() /
                         (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
            "pearson": float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
            "sd_ratio": float(p.std() / (y.std() + 1e-12)),
            "mid_mae": float(np.abs(p[mid] - y[mid]).mean() * 4),
            "tail_mae": float(np.abs(p[tails] - y[tails]).mean() * 4),
            "mid_n": int(mid.sum()), "tail_n": int(tails.sum()),
            "score_spearman_train": float(spearmanr(S[:, i], Y[:, i]).statistic),
            "score_spearman_val": float(spearmanr(Sv[:, i], Yv[:, i]).statistic),
        }
    rows.append({"arm": arm, "signs": signs,
                 "macro_mae": float(np.abs(P - Yv).mean() * 4),
                 "macro_ccc": float(np.mean([v["ccc"] for v in per.values()])),
                 "mid_mae": float(np.mean([v["mid_mae"] for v in per.values()])),
                 "tail_mae": float(np.mean([v["tail_mae"] for v in per.values()])),
                 "per_dim": per})

OUT.write_text(json.dumps({"fold": 0, "rows": rows}, indent=2) + "\n")
print(json.dumps({"fold": 0, "rows": rows}, indent=2))
