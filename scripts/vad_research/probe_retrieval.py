#!/usr/bin/env python3
"""Probe: retrieval over labeled + pseudo-labeled unlabeled texts in UVR space."""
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
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

ROOT = Path("/hy-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


@torch.inference_mode()
def encode(model, tok, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        h = model.encoder(**b, return_dict=True).last_hidden_state
        out.append(pool(h, b["attention_mask"]).float().cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def predict(model, tok, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    dev = "cuda"
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"]["0"])
    tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "pretrained/roberta-base-simcse"), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(ROOT / "pretrained/roberta-base-simcse"), dropout=0.1, offline=True).to(dev)
    ck = torch.load(B2 / "seed0_fold0/base.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    Xl = encode(model, tok, tr["text"].tolist()); Xh = encode(model, tok, ho["text"].tolist())
    Xu = encode(model, tok, ulb["text"].tolist())
    Yl = tr[["V_norm", "A_norm", "D_norm"]].to_numpy(); Yh = ho[["V_norm", "A_norm", "D_norm"]].to_numpy()
    Pu = predict(model, tok, ulb["text"].tolist()); Ph = predict(model, tok, ho["text"].tolist())
    Xl = Xl / np.linalg.norm(Xl, axis=1, keepdims=True)
    Xh = Xh / np.linalg.norm(Xh, axis=1, keepdims=True)
    Xu = Xu / np.linalg.norm(Xu, axis=1, keepdims=True)
    # pool: labeled true + unlabeled pseudo
    for use_ulb in (False, True):
        if use_ulb:
            X = np.vstack([Xl, Xu]); Y = np.vstack([Yl, Pu]); tag = "l+u"
        else:
            X = Xl; Y = Yl; tag = "l"
        for k in (10, 20, 50):
            nn = NearestNeighbors(n_neighbors=k).fit(X); dist, idx = nn.kneighbors(Xh)
            w = 1 / (dist + 1e-3); w = w / w.sum(1, keepdims=True)
            K = (Y[idx] * w[..., None]).sum(1)
            for a in (0.0, 0.5, 0.7):
                P = a * Ph + (1 - a) * K
                print(tag, k, a, round(np.abs(P - Yh).mean() * 4, 4),
                      round(np.corrcoef(P.reshape(-1), Yh.reshape(-1))[0, 1], 4))


if __name__ == "__main__":
    main()
