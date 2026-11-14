#!/usr/bin/env python3
"""Factorized VICReg adaptation on the fixed 6657 unlabeled texts.

Negative-free alternative to SimCSE after the offline gate showed that fine-grained
VAD neighbour relations are not identifiable at 500 labels.  Three independently
regularized projection channels are trained on the shared encoder; no labels, no
pseudo-labels, no negatives.  Downstream can read the pooled encoder state and/or
the three channel outputs.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
BASE = "/root/autodl-tmp/rankup_project/pretrained/roberta-base"
OUT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-fvicreg")
DIMS = ("V", "A", "D")


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg(z1, z2, inv=25.0, var=25.0, cov=1.0, gamma=1.0):
    sim = F.mse_loss(z1, z2)
    std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
    std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
    v = (F.relu(gamma - std1).mean() + F.relu(gamma - std2).mean()) * 0.5
    z1c = z1 - z1.mean(0, keepdim=True); z2c = z2 - z2.mean(0, keepdim=True)
    c1 = (z1c.T @ z1c) / max(len(z1) - 1, 1)
    c2 = (z2c.T @ z2c) / max(len(z2) - 1, 1)
    c = (off_diagonal(c1).pow(2).sum() / z1.shape[1] +
         off_diagonal(c2).pow(2).sum() / z2.shape[1]) * 0.5
    return inv * sim + var * v + cov * c, float(sim), float(v), float(c)


class Heads(nn.Module):
    def __init__(self, d_in=768, d_hidden=512, d_out=128):
        super().__init__()
        self.net = nn.ModuleList([
            nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))
            for _ in DIMS])

    def forward(self, x):
        return [h(x) for h in self.net]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--orth", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=0, help="debug cap")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda" or a.device == "cpu"

    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(BASE, local_files_only=True).to(dev)
    heads = Heads().to(dev)
    model.train(); heads.train()
    opt = torch.optim.AdamW(list(model.parameters()) + list(heads.parameters()),
                            lr=a.lr, weight_decay=0.01)

    def collate(b):
        return tok(b, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")

    dl = DataLoader(corpus, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                    drop_last=True, generator=torch.Generator().manual_seed(20261105))
    losses = []
    seen = 0
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            e1 = pool(model(**batch, return_dict=True).last_hidden_state, batch["attention_mask"])
            e2 = pool(model(**batch, return_dict=True).last_hidden_state, batch["attention_mask"])
            z1 = heads(e1); z2 = heads(e2)
            loss = 0.0
            parts = []
            for d in range(3):
                l, s, v, c = vicreg(z1[d], z2[d])
                loss = loss + l
                parts.append((s, v, c))
            orth = 0.0
            for d in range(3):
                for e in range(d + 1, 3):
                    zd = z1[d] - z1[d].mean(0, keepdim=True)
                    ze = z1[e] - z1[e].mean(0, keepdim=True)
                    orth = orth + ((zd.T @ ze) / len(zd)).pow(2).mean()
            loss = loss + a.orth * orth
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {seen + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()), 1.0)
            opt.step()
            tot += float(loss); n += 1; seen += 1
            if (i + 1) % 25 == 0:
                print(f"ep{ep+1} step{i+1}/{len(dl)} loss={float(loss):.4f} "
                      f"inv={sum(p[0] for p in parts)/3:.4f} var={sum(p[1] for p in parts)/3:.4f} "
                      f"cov={sum(p[2] for p in parts)/3:.4f} orth={float(orth):.4f}", flush=True)
            if a.steps and seen >= a.steps:
                break
        losses.append(tot / max(1, n))
        print(f"EPOCH {ep+1} mean_loss={losses[-1]:.4f}", flush=True)
        if a.steps and seen >= a.steps:
            break

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out); tok.save_pretrained(out)
    torch.save({"heads": heads.state_dict(), "losses": losses, "steps": seen}, out / "heads.pth")
    lg = Path("outputs/auto_search/logs/fvicreg.json"); lg.parent.mkdir(parents=True, exist_ok=True)
    lg.write_text(json.dumps({"corpus": len(corpus), "epochs": a.epochs, "lr": a.lr,
                              "batch_size": a.batch_size, "orth": a.orth,
                              "loss_per_epoch": losses, "steps": seen}, indent=2) + "\n")
    print("WROTE", out, lg)


if __name__ == "__main__":
    main()
