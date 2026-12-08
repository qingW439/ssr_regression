#!/usr/bin/env python3
"""Standard supervised RoBERTa-VAD baseline on EmoBank (public RoBERTa-base)."""
import argparse
import json
import random
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
ROBERTA = A / 'pretrained/roberta-base'
DIMS = ('V', 'A', 'D')


class DS(Dataset):
    def __init__(self, df):
        self.text = df['text'].tolist(); self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.text[i], self.y[i]


class VAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(ROBERTA), local_files_only=True)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1); self.head = nn.Linear(h, 3)
    def forward(self, **b):
        out = self.encoder(**b, return_dict=True).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).to(out.dtype)
        pooled = self.drop((out * m).sum(1) / m.sum(1).clamp_min(1))
        return self.head(pooled)


def groups(model, lr, decay):
    n = model.encoder.config.num_hidden_layers
    out = [{'params': list(model.encoder.embeddings.parameters()), 'lr': lr * decay ** n}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        out.append({'params': list(layer.parameters()), 'lr': lr * decay ** (n - 1 - i)})
    out.append({'params': list(model.head.parameters()), 'lr': lr})
    return out


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(df):
    Y = df[['y_V', 'y_A', 'y_D']].to_numpy(float); P = df[['p_V', 'p_A', 'p_D']].to_numpy(float)
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
                  'pearson': float(np.corrcoef(p, y)[0, 1]),
                  'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    return {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    seed = 1000 * a.seed + a.fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(str(ROBERTA), local_files_only=True, use_fast=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit(); tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    model = VAD().to(dev)
    opt = torch.optim.AdamW(groups(model, a.lr, a.layer_decay), weight_decay=a.wd)
    dl = DataLoader(DS(tr), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    it = iter(dl)
    def tokb(texts): return tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    steps = 3 if a.smoke else a.steps
    model.train()
    for step in range(steps):
        try: tb, y = next(it)
        except StopIteration: it = iter(dl); tb, y = next(it)
        b = {k: v.to(dev) for k, v in tokb(tb).items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    with torch.inference_mode():
        b = {k: v.to(dev) for k, v in tokb(ho['text'].tolist()).items()}
        pred = model(**b).cpu().numpy()
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': pred[:, 0], 'p_A': pred[:, 1], 'p_D': pred[:, 2]})
    mac, per = metrics(df)
    od = Path(os.environ.get('EXT_OUT_ROOT', A / 'm1_clean_final/external')) / 'roberta_vad' / f'roberta_vad_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    torch.save({'model': model.state_dict(), 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / 'model.pt')
    (od / 'result.json').write_text(json.dumps({
        'model': 'RoBERTa-VAD', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'encoder': str(ROBERTA), 'steps': steps, 'batch_size': a.batch_size,
        'lr': a.lr, 'wd': a.wd, 'layer_decay': a.layer_decay,
        'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'RoBERTa-VAD', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
