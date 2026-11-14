import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
DIMS = ["V", "A", "D"]


def split_320_80(y, seed=20261111):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates="drop")
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * 0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    while len(va) > 80: tr.append(va.pop())
    while len(va) < 80: va.append(tr.pop())
    return np.array(tr), np.array(va)


out = {}
for seed in (0, 1, 2):
    lb = pd.read_parquet(DATA / f"lb500_s{seed}/train_lb.parquet")
    man = json.loads((AV / ("p0" if seed == 0 else f"p0_s{seed}") / "fold_manifest.json").read_text())
    for fold in (0, 1):
        hold = set(man["fold_ids"][str(fold)])
        outer = lb[~lb["id"].isin(hold)].reset_index(drop=True)
        itr, iva = split_320_80(outer[["V_norm", "A_norm", "D_norm"]].to_numpy())
        tr = outer.iloc[itr]
        Y = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
        n = len(Y); total = n * (n - 1)
        row = {"seed": seed, "fold": fold, "n": n, "total_pairs_per_dim": total}
        for i, d in enumerate(DIMS):
            diff = Y[:, i][:, None] - Y[:, i][None, :]
            iu = np.triu_indices(n, 1)
            dv = diff[iu]
            row[d] = {"non_tie": int((dv != 0).sum()), "ties": int((dv == 0).sum()),
                      "tie_rate": float((dv == 0).mean()),
                      "positive": int((dv > 0).sum()), "negative": int((dv < 0).sum())}
        out[f"seed{seed}_fold{fold}"] = row
print(json.dumps(out, indent=2))
