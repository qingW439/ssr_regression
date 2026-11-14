#!/usr/bin/env python3
"""Conditional Residual Transfer (CRT): low-capacity output-stage correction.

The B2 encoder is frozen.  A small residual head sees [feature, base VAD] and
predicts a bounded correction for A/D.  Labeled data trains the correction;
unlabeled texts provide a dropout-consistency signal on the correction.  C2 is
the identical head trained without the unlabeled term.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

import sys
REPO = Path("/hy-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1")
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

ROOT = Path("/hy-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


def pool(s, m):
    m = m.unsqueeze(-1).to(s.dtype)
    return (s * m).sum(1) / m.sum(1).clamp_min(1)


@torch.inference_mode()
def forward(model, tok, texts, bs=64):
    feats, preds = [], []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        h = model.encoder(**b, return_dict=True).last_hidden_state
        feats.append(pool(h, b["attention_mask"]).float().cpu())
        preds.append(model(**b).float().cpu())
    return torch.cat(feats), torch.cat(preds)


def head(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(771, 64), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--ulb", type=int, default=2000)
    a = ap.parse_args()
    dev = "cuda"
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet").head(a.ulb)
    tok = AutoTokenizer.from_pretrained(str(ROOT / "pretrained/roberta-base-simcse"), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(ROOT / "pretrained/roberta-base-simcse"), dropout=0.1, offline=True).cuda()
    ck = torch.load(B2 / f"seed0_fold{a.fold}/base.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    Xl, Pl = forward(model, tok, tr["text"].tolist())
    Xh, Ph = forward(model, tok, ho["text"].tolist())
    Xu, Pu = forward(model, tok, ulb["text"].tolist())
    Yl = torch.tensor(tr[["V_norm", "A_norm", "D_norm"]].to_numpy(), dtype=torch.float)
    Yh = ho[["V_norm", "A_norm", "D_norm"]].to_numpy()
    for mode in ("c1", "c2"):
        net = head(0).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        dl = DataLoader(TensorDataset(Xl, Pl, Yl), batch_size=64, shuffle=True)
        it = iter(dl)
        for step in range(a.steps):
            try: xb, pb, yb = next(it)
            except StopIteration: it = iter(dl); xb, pb, yb = next(it)
            xb, pb, yb = xb.cuda(), pb.cuda(), yb.cuda()
            res = 0.1 * net(torch.cat([xb, pb], -1))
            loss = F.l1_loss(pb + res, yb) + 1e-3 * res.square().mean()
            if mode == "c1":
                idx = torch.randint(0, len(Xu), (min(64, len(Xu)),))
                xu, pu = Xu[idx].cuda(), Pu[idx].cuda()
                r1 = 0.1 * net(torch.cat([xu, pu], -1))
                r2 = 0.1 * net(torch.cat([F.dropout(xu, 0.1, True), pu], -1))
                loss = loss + 0.05 * F.mse_loss(r1, r2.detach())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            res = 0.1 * net(torch.cat([Xh.cuda(), Ph.cuda()], -1)).cpu().numpy()
        P = Ph.numpy() + res
        out = []
        for d in range(3):
            y, x = Yh[:, d], P[:, d]; r = np.corrcoef(x, y)[0, 1]
            out.append((np.abs(x - y).mean() * 4, r, 2 * r * x.std() * y.std() / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)))
        print(mode, "MAE", np.abs(P - Yh).mean() * 4, "perdim", out, "base", np.abs(Ph.numpy() - Yh).mean() * 4, flush=True)
        np.save(f"/hy-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1/crt_{mode}_fold{a.fold}.npy", P)


if __name__ == "__main__":
    main()
