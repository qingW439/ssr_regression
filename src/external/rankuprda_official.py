#!/usr/bin/env python3
"""Faithful RankUp+RDA on EmoBank VAD (official RDAHook + RankUp losses).

No GCF, no retrieval bank, no local calibration, no UVR, no readout.
"""
import argparse
import json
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

BERT = A / 'pretrained/bert_uncased_L-4_H-512_A-8'
DIMS = ('V', 'A', 'D')


class DS(Dataset):
    def __init__(self, df):
        self.text = df['text'].tolist()
        self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.text[i], self.y[i]


class UDS(Dataset):
    def __init__(self, texts):
        self.text = texts
    def __len__(self): return len(self.text)
    def __getitem__(self, i): return i, self.text[i]


class RankUp(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(BERT), local_files_only=True)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, 3)
        self.arc = nn.Linear(h, 6)
    def forward(self, **batch):
        out = self.encoder(**batch, return_dict=True).last_hidden_state
        m = batch['attention_mask'].unsqueeze(-1).to(out.dtype)
        pooled = self.drop((out * m).sum(1) / m.sum(1).clamp_min(1))
        return self.head(pooled), self.arc(pooled).view(-1, 3, 2)


def pair_targets(y):
    d = y.unsqueeze(0) - y.unsqueeze(1)
    t = (1.0 + torch.sign(d)) / 2.0
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)[:, :, None]
    t = torch.where(eye, torch.zeros_like(t), t)
    return t, ~eye.expand_as(t)


def arc_ce(logits, y):
    t, valid = pair_targets(y)
    lp = F.log_softmax(logits, -1)
    loss = -(t * lp[..., 0] + (1 - t) * lp[..., 1])
    return loss[valid].mean()


def arc_consistency(strong, weak, cutoff):
    with torch.no_grad():
        prob = torch.softmax(weak, -1)
        conf, pseudo = prob.max(-1)
        mask = conf >= cutoff
    logp = F.log_softmax(strong, -1)
    loss = -logp.gather(-1, pseudo.unsqueeze(-1)).squeeze(-1)
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def groups(model, lr, decay):
    n = model.encoder.config.num_hidden_layers
    out = [{'params': list(model.encoder.embeddings.parameters()), 'lr': lr * decay ** n}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        out.append({'params': list(layer.parameters()), 'lr': lr * decay ** (n - 1 - i)})
    out.append({'params': list(model.head.parameters()) + list(model.arc.parameters()), 'lr': lr})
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
    ap.add_argument('--arc-ratio', type=float, default=0.2)
    ap.add_argument('--arc-ulb', type=float, default=1.0)
    ap.add_argument('--ulb-ratio', type=float, default=1.0)
    ap.add_argument('--cutoff', type=float, default=0.95)
    ap.add_argument('--rda-iter', type=int, default=1024)
    ap.add_argument('--warmup', type=int, default=1280)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(str(BERT), local_files_only=True, use_fast=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit(); u_ids, u_texts = P.load_unlabeled()
    tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    model = RankUp().to(dev)
    opt = torch.optim.AdamW(groups(model, a.lr, a.layer_decay), weight_decay=a.wd)
    dl = DataLoader(DS(tr), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    udl = DataLoader(UDS(u_texts), batch_size=a.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(2000 + 100 * a.seed + a.fold))
    lit, uit = iter(dl), iter(udl)
    def tokb(texts):
        return tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    pseudo_raw = torch.ones(len(u_texts), 3)
    pseudo_ref = torch.ones(len(u_texts), 3)
    sorted_lb = torch.sort(torch.tensor(tr[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)), dim=0).values
    def align():
        n = len(pseudo_raw)
        cdf_p = np.linspace(0, 1, n)
        cdf_t = np.linspace(0, 1, len(sorted_lb))
        for d in range(3):
            vals = np.interp(cdf_p, cdf_t, sorted_lb[:, d].numpy())
            order = torch.argsort(pseudo_raw[:, d])
            pseudo_ref[order, d] = torch.tensor(vals, dtype=torch.float32)
    steps = 3 if a.smoke else a.steps
    model.train()
    for step in range(steps):
        try:
            tb, y = next(lit)
        except StopIteration:
            lit = iter(dl); tb, y = next(lit)
        y = y.to(dev)
        b = {k: v.to(dev) for k, v in tokb(tb).items()}
        pred, arc = model(**b)
        l1 = F.l1_loss(pred, y); ls = arc_ce(arc, y)
        try:
            idx, ut = next(uit)
        except StopIteration:
            uit = iter(udl); idx, ut = next(uit)
        uw = {k: v.to(dev) for k, v in tokb(ut).items()}
        us = {k: v.clone() for k, v in uw.items()}
        ids = us['input_ids']; am = us['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        us['input_ids'][am.bool() & (ids > 2) & (r < 0.15)] = 103
        pred_w, arc_w = model(**uw)
        _, arc_s = model(**us)
        lu = arc_consistency(arc_s, arc_w.detach(), a.cutoff)
        with torch.no_grad():
            pseudo_raw[idx] = pred_w.detach().cpu().float()
        if (step + 1) % a.rda_iter == 0:
            align()
        tgt = pseudo_ref[idx].to(dev) if step + 1 >= a.rda_iter else pred_w.detach()
        reg_u = F.mse_loss(pred_w, tgt)
        warm = min(step / max(1, a.warmup), 1.0)
        loss = l1 + a.arc_ratio * (ls + a.arc_ulb * lu) + a.ulb_ratio * warm * reg_u
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'l1': float(l1), 'arc': float(ls), 'reg_u': float(reg_u)}), flush=True)
    model.eval()
    with torch.inference_mode():
        hb = {k: v.to(dev) for k, v in tokb(ho['text'].tolist()).items()}
        pred, _ = model(**hb); pred = pred.cpu().numpy()
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': pred[:, 0], 'p_A': pred[:, 1], 'p_D': pred[:, 2]})
    mac, per = metrics(df)
    od = Path(os.environ.get('EXT_OUT_ROOT', A / 'm1_clean_final/external')) / 'rankup_rda' / f'rankup_rda_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    torch.save({'model': model.state_dict(), 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / 'model.pt')
    (od / 'result.json').write_text(json.dumps({
        'model': 'RankUp+RDA', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'source': 'official rankuprda.py + RDAHook', 'encoder': str(BERT), 'steps': steps,
        'batch_size': a.batch_size, 'lr': a.lr, 'wd': a.wd, 'layer_decay': a.layer_decay,
        'arc_ratio': a.arc_ratio, 'arc_ulb': a.arc_ulb, 'ulb_ratio': a.ulb_ratio,
        'rda_iter': a.rda_iter, 'warmup': a.warmup, 'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'RankUp+RDA', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
