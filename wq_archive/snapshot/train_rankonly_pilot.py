#!/usr/bin/env python3
"""Rank-only SDRC pilot on a fixed inner 320/80 split.

Arms:
  A: rank-only, labeled pairs only
  B: rank-only, labeled + unlabeled ARC
  C: B with shuffled unlabeled pair relations
No pointwise L1. Isotonic calibration is fit on the 320 inner-train scores only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from sklearn.isotonic import IsotonicRegression

ROOT = Path("/root/autodl-tmp/rankup_project")
sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from scripts.vad_research.train_acvr import mask_tokens  # noqa: E402

DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
DIMS = ["V", "A", "D"]


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def forward_arc(model, arc, batch, dropout):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    feat = pool(states, batch["attention_mask"])
    pred = model.head(dropout(feat))
    logits = arc(feat).view(-1, 3, 2)
    return pred, logits


def soft_rank_loss(logits, targets):
    diff = targets[:, None, :] - targets[None, :, :]
    p0 = 0.5 * (1.0 + torch.sign(diff))
    eye = torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None]
    p0 = torch.where(eye, torch.zeros_like(p0), p0)
    logp = F.log_softmax(logits, dim=-1)
    valid = ~eye
    loss = -(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])
    return loss[valid.expand_as(loss)].mean()


def unlabeled_rank_loss(weak, strong, temp=0.5, cutoff=0.95, shuffle=False):
    wp = weak.unsqueeze(1) - weak.unsqueeze(0)
    sp = strong.unsqueeze(1) - strong.unsqueeze(0)
    with torch.no_grad():
        conf = wp.softmax(-1).max(-1).values
        pseudo = (wp / temp).softmax(-1).argmax(-1)
        eye = torch.eye(len(weak), dtype=torch.bool, device=weak.device)[:, :, None]
        mask = (conf >= cutoff) & ~eye.expand(-1, -1, 3)
    if shuffle:
        perm = torch.randperm(len(weak), device=weak.device)
        sp = sp[perm][:, perm]
    if mask.sum() == 0:
        return sp.sum() * 0.0, 0.0, 0
    loss = F.cross_entropy(sp[mask], pseudo[mask])
    return loss, float(mask.float().mean()), int(mask.sum())


def param_groups(model, base_lr, decay):
    groups = [{"params": list(model.encoder.embeddings.parameters()), "lr": base_lr * (decay ** 12)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({"params": list(layer.parameters()), "lr": base_lr * (decay ** (11 - i))})
    groups.append({"params": list(model.head.parameters()), "lr": base_lr})
    return groups


def split_320_80(ids, y, seed=20261111):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates="drop")
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]
        rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * 0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    # enforce exactly 320/80 without touching the outer holdout
    while len(va) > 80:
        tr.append(va.pop())
    while len(va) < 80:
        va.append(tr.pop())
    return np.array(tr), np.array(va)


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        per[d] = {"mae": float(np.abs(x - y).mean() * 4),
                  "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
                  "ccc": float(2 * ((x - x.mean()) * (y - y.mean())).mean() /
                               (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)),
                  "r2": float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                  "sd_ratio": float(x.std() / (y.std() + 1e-12))}
    return {"mae": float(np.mean([v["mae"] for v in per.values()])),
            "pearson": float(np.mean([v["pearson"] for v in per.values()])),
            "ccc": float(np.mean([v["ccc"] for v in per.values()])),
            "r2": float(np.mean([v["r2"] for v in per.values()])),
            "sd_ratio": float(np.mean([v["sd_ratio"] for v in per.values()])),
            "per_dim": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("A", "B", "C"), required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    out = a.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads((AV / "p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    outer_train = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    # fixed inner 320/80 split, based on outer-train only
    itr, iva = split_320_80(outer_train["id"].tolist(),
                            outer_train[["V_norm", "A_norm", "D_norm"]].to_numpy(), 20261111 + a.fold)
    tr = outer_train.iloc[itr].reset_index(drop=True)
    va = outer_train.iloc[iva].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    set_seed(1000 + a.fold)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    arc = torch.nn.Linear(768, 6).to(dev)
    params = param_groups(model, 1e-5, 0.75) + [{"params": list(arc.parameters()), "lr": 1e-5}]
    opt = torch.optim.AdamW(params, weight_decay=5e-4)
    lb_dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + a.fold))
    lb_it = iter(lb_dl)
    ulb_dl = DataLoader(Texts(corpus), batch_size=16, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + a.fold))
    ulb_it = iter(ulb_dl)
    logs = []
    for step in range(3200):
        model.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        pred, logits = forward_arc(model, arc, b, model.dropout)
        loss = soft_rank_loss(logits, y)
        cov = 0.0; npair = 0
        if a.arm in ("B", "C"):
            try: ub = next(ulb_it)
            except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            _, weak = forward_arc(model, arc, ub, model.dropout)
            strong_tok = mask_tokens(ub, tok, 0.15)
            _, strong = forward_arc(model, arc, strong_tok, model.dropout)
            lu, cov, npair = unlabeled_rank_loss(weak, strong, shuffle=(a.arm == "C"))
            loss = loss + lu
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(arc.parameters()), 1.0)
        opt.step()
        if (step + 1) % 320 == 0:
            logs.append({"step": step + 1, "loss": float(loss.detach()), "coverage": cov, "pairs": npair,
                         "score_std": float((logits[..., 0] - logits[..., 1]).detach().std().item())})
            print(json.dumps(logs[-1]), flush=True)
    model.eval()
    with torch.inference_mode():
        def score(df):
            b = tok(df["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            states = model.encoder(**b, return_dict=True).last_hidden_state
            feat = pool(states, b["attention_mask"])
            lg = arc(feat).view(-1, 3, 2)
            return (lg[..., 0] - lg[..., 1]).float().cpu().numpy()
        Str, Sva = score(tr), score(va)
    Ytr = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
    Yva = va[["V_norm", "A_norm", "D_norm"]].to_numpy()
    Pva = np.zeros_like(Sva)
    for d in range(3):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(Str[:, d], Ytr[:, d])
        Pva[:, d] = iso.predict(Sva[:, d])
    rep = {"arm": a.arm, "fold": a.fold, "n_train": len(tr), "n_val": len(va),
           "metrics": metrics(Yva, Pva), "logs": logs,
           "score_std_train": [float(x) for x in Str.std(0).tolist()],
           "score_std_val": [float(x) for x in Sva.std(0).tolist()]}
    (out / "result.json").write_text(json.dumps(rep, indent=2) + "\n")
    np.savez(out / "scores.npz", train=Str, val=Sva, y_train=Ytr, y_val=Yva,
             ids_train=tr["id"].to_numpy(), ids_val=va["id"].to_numpy())
    print("DONE", a.arm, a.fold, rep["metrics"]["mae"])


if __name__ == "__main__":
    main()
