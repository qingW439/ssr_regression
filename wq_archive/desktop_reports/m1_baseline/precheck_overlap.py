import hashlib
import json
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
man = json.loads((AV / "p0/fold_manifest.json").read_text())
hold = set(man["fold_ids"]["0"])
outer = lb[~lb["id"].isin(hold)].reset_index(drop=True)
# exact split function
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
itr, iva = split_320_80(outer[["V_norm", "A_norm", "D_norm"]].to_numpy())
tr = outer.iloc[itr]; va = outer.iloc[iva]
uids = set(ulb["id"].astype(str))
print(json.dumps({
    "lb": len(lb), "ulb": len(ulb), "outer_train": len(outer),
    "inner_train": len(tr), "inner_val": len(va),
    "val_overlap_ulb": len(set(va["id"].astype(str)) & uids),
    "train_overlap_ulb": len(set(tr["id"].astype(str)) & uids),
    "val_ids_sha256": hashlib.sha256("\n".join(sorted(va["id"].astype(str))).encode()).hexdigest(),
    "train_ids_sha256": hashlib.sha256("\n".join(sorted(tr["id"].astype(str))).encode()).hexdigest(),
    "val_label_min": va[["V_norm", "A_norm", "D_norm"]].min().round(6).to_dict(),
    "val_label_max": va[["V_norm", "A_norm", "D_norm"]].max().round(6).to_dict(),
    "ulb_text_duplicate_rows": int(ulb["text"].duplicated().sum()),
    "val_text_in_ulb": int(va["text"].isin(set(ulb["text"])).sum()),
}, indent=2))
