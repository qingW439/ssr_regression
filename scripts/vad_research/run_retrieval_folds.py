#!/usr/bin/env python3
"""Five-fold retrieval memory evaluation for RARU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

ROOT = Path("/hy-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"
OUT = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"


def pool(s, m):
    m = m.unsqueeze(-1).to(s.dtype)
    return (s * m).sum(1) / m.sum(1).clamp_min(1)


@torch.inference_mode()
def encode(model, tok, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        h = model.encoder(**b, return_dict=True).last_hidden_state
        out.append(pool(h, b["attention_mask"]).float().cpu())
    x = torch.cat(out).numpy()
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@torch.inference_mode()
def predict(model, tok, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    tok = AutoTokenizer.from_pretrained(str(ROOT / "pretrained/roberta-base-simcse"), local_files_only=True, use_fast=True)
    rows = []
    for f in range(5):
        lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
        man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
        hold = set(man["fold_ids"][str(f)])
        tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
        ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
        ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
        model = RobertaVADRegressor(str(ROOT / "pretrained/roberta-base-simcse"), dropout=0.1, offline=True).cuda()
        ck = torch.load(B2 / f"seed0_fold{f}/base.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); model.eval()
        Xl = encode(model, tok, tr["text"].tolist())
        Xh = encode(model, tok, ho["text"].tolist())
        Xu = encode(model, tok, ulb["text"].tolist())
        Yl = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
        Pu = predict(model, tok, ulb["text"].tolist())
        P2 = pd.read_parquet(B2 / f"seed0_fold{f}/sup96/oof_predictions.parquet")
        P2 = P2.set_index("id").loc[ho["id"], ["raw_V", "raw_A", "raw_D"]].to_numpy()
        for tag, X, Y in (("l", Xl, Yl), ("lu", np.vstack([Xl, Xu]), np.vstack([Yl, Pu]))):
            nn = NearestNeighbors(n_neighbors=50).fit(X)
            dist, idx = nn.kneighbors(Xh)
            w = 1 / (dist + 1e-3); w /= w.sum(1, keepdims=True)
            K = (Y[idx] * w[..., None]).sum(1)
            for a in (0.0, 0.5):
                P = a * P2 + (1 - a) * K
                for i, (sid, y) in enumerate(zip(ho["id"], ho[["V_norm", "A_norm", "D_norm"]].to_numpy())):
                    rows.append({"id": sid, "fold": f, "arm": f"{tag}_a{a}", "y_V": y[0], "y_A": y[1], "y_D": y[2],
                                 "p_V": P[i, 0], "p_A": P[i, 1], "p_D": P[i, 2]})
        print("fold", f, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "retrieval_folds.csv", index=False)
    print("WROTE", OUT / "retrieval_folds.csv")


if __name__ == "__main__":
    main()
