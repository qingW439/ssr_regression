#!/usr/bin/env python3
"""Shared backbone and helpers for the four unified-encoder matched models.

Base representation (frozen): RoBERTa-base + clean UVR init + mask-aware mean
pooling + Dropout + Linear(h,h)-GELU-Linear(h,3) regression head. Ranking models
(RankUp+RDA / SSR-RCUS) additionally carry the official 3x2 ARC head.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wq_paths

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel


A = wq_paths.DATASET_ROOT
REPO = Path(__file__).resolve().parents[2]
UVR = A / 'pretrained/roberta-base-uvr-clean'
DIMS = ('V', 'A', 'D')


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RobertaVADArc(nn.Module):
    """RoBERTa(UVR-clean) + mask-aware mean pooling + Linear-GELU-Linear + 3x2 ARC.

    Mirrors the OfficialBertVAD interface used by RankUp / SSR-RCUS:
        forward(ids, mask) -> (pred [*,3], pooled [*,h], arc [*,3,2])
    """

    def __init__(self, drop: float = 0.1, *, initialization=UVR):
        super().__init__()
        self.model = AutoModel.from_pretrained(str(initialization), local_files_only=True)
        self.config = self.model.config
        h = self.config.hidden_size
        self.num_features = h
        self.dropout = nn.Dropout(drop)
        self.regressor = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3))
        self.arc = nn.Linear(h, 3 * 2)

    def forward(self, ids, mask):
        last = self.model(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        m = mask.unsqueeze(-1).to(dtype=last.dtype)
        pooled = (last * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
        pooled = self.dropout(pooled)
        pred = self.regressor(pooled)
        arc = self.arc(pooled).view(-1, 3, 2)
        return pred, pooled, arc


def layerwise_groups(model, lr: float, decay: float):
    n = model.config.num_hidden_layers
    out = [{'params': list(model.model.embeddings.parameters()), 'lr': lr * (decay ** n)}]
    for i, layer in enumerate(model.model.encoder.layer):
        out.append({'params': list(layer.parameters()), 'lr': lr * (decay ** (n - 1 - i))})
    out.append({'params': list(model.regressor.parameters()) + list(model.arc.parameters()), 'lr': lr})
    return out


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4),
            'ccc': ccc(y, p),
            'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
            'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        }
    return {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}, per


@torch.inference_mode()
def predict_arc(model, texts, tok, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        pred, _, _ = model(b['input_ids'], b['attention_mask'])
        out.append(pred.float().cpu())
    return torch.cat(out).numpy()
