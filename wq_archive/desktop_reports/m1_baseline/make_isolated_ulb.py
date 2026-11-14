import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
man = json.loads((AV / "p0/fold_manifest.json").read_text())
hold = set(man["fold_ids"]["0"])
outer = lb[~lb["id"].isin(hold)].reset_index(drop=True)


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


_, iva = split_320_80(outer[["V_norm", "A_norm", "D_norm"]].to_numpy())
va = outer.iloc[iva]
val_texts = set(va["text"].astype(str))
iso = ulb[~ulb["text"].astype(str).isin(val_texts)].reset_index(drop=True)
iso.to_parquet(DATA / "lb500_s0/train_ulb_iso.parquet", index=False)
print(json.dumps({"original": len(ulb), "removed": len(ulb) - len(iso), "isolated": len(iso),
                  "val_text_overlap_after": int(iso["text"].astype(str).isin(val_texts).sum()),
                  "val_id_overlap_after": int(iso["id"].astype(str).isin(set(va["id"].astype(str))).sum())}, indent=2))
