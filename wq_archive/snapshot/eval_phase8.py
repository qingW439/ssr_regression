import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import sys
sys.path.insert(0, "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
UVR = ROOT / "pretrained/roberta-base-simcse"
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


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2]); tail = (y < q[0]) | (y > q[3])
        per[d] = {"mae": float(np.abs(x - y).mean() * 4),
                  "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
                  "ccc": float(2 * ((x - x.mean()) * (y - y.mean())).mean() /
                               (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)),
                  "r2": float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                  "sd_ratio": float(x.std() / (y.std() + 1e-12)),
                  "mid_mae": float(np.abs(x[mid] - y[mid]).mean() * 4) if mid.sum() else None,
                  "tail_mae": float(np.abs(x[tail] - y[tail]).mean() * 4) if tail.sum() else None}
    return {"mae": float(np.mean([v["mae"] for v in per.values()])),
            "ccc": float(np.mean([v["ccc"] for v in per.values()])),
            "pearson": float(np.mean([v["pearson"] for v in per.values()])),
            "r2": float(np.mean([v["r2"] for v in per.values()])),
            "sd_ratio": float(np.mean([v["sd_ratio"] for v in per.values()])),
            "mid_mae": float(np.mean([v["mid_mae"] for v in per.values() if v["mid_mae"] is not None])),
            "tail_mae": float(np.mean([v["tail_mae"] for v in per.values() if v["tail_mae"] is not None])),
            "per_dim": per}


def main():
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    man = json.loads((AV / "p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"]["0"])
    outer = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    _, iva = split_320_80(outer[["V_norm", "A_norm", "D_norm"]].to_numpy())
    va = outer.iloc[iva].reset_index(drop=True)
    for arm in ("LU", "LL"):
        out = ROOT / f"causal_phase8/seed0_{arm}_fold0"
        model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).cuda()
        model.load_state_dict(torch.load(out / "readout.pth", map_location="cpu", weights_only=False)["model"])
        model.eval()
        with torch.no_grad():
            b = tok(va["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
            b = {k: v.cuda() for k, v in b.items()}
            P = model(**b).float().cpu().numpy()
        Y = va[["V_norm", "A_norm", "D_norm"]].to_numpy()
        rep = metrics(Y, P)
        (out / "eval.json").write_text(json.dumps(rep, indent=2) + "\n")
        pd.DataFrame({"id": va["id"], "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                      "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]}).to_csv(out / "predictions.csv", index=False)
        print(arm, round(rep["mae"], 6), len(va), list(va["id"].astype(str)) == list(pd.read_csv(out / "predictions.csv")["id"].astype(str)))


if __name__ == "__main__":
    main()
