#!/usr/bin/env python3
"""SSR-RCUS with the official rcus.py manifold-mixup ARC mechanism, 3-D VAD."""
import argparse
import json
import random
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm')); sys.path.insert(0, str(REPO / 'src/external'))
from budget_protocol import BudgetProtocol  # noqa: E402
from bert_vad import BERT, OfficialBertVAD  # noqa: E402
DIMS = ('V', 'A', 'D')


class DS(Dataset):
    def __init__(self, df):
        self.text = df['text'].tolist(); self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.text[i], self.y[i]


class UDS(Dataset):
    def __init__(self, texts): self.text = texts
    def __len__(self): return len(self.text)
    def __getitem__(self, i): return self.text[i]


def pair_targets(y):
    t = (1.0 + torch.sign(y.unsqueeze(0) - y.unsqueeze(1))) / 2.0
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)[:, :, None]
    return torch.stack([t, 1 - t], dim=-1), ~eye.expand_as(t)


def ce_masked(pair_logits, target, mask=None):
    lp = F.log_softmax(pair_logits, -1)
    loss = -(target[..., 0] * lp[..., 0] + target[..., 1] * lp[..., 1])
    if mask is not None:
        return (loss * mask.to(loss.dtype)).mean()
    return loss.mean()


def mixup(model, feat, arc, lam):
    b = feat.shape[0]
    mix = lam * feat.unsqueeze(0) + (1 - lam) * feat.unsqueeze(1)
    am = model.arc(mix).view(b, b, 3, 2)
    l1 = (arc.unsqueeze(1) - am.transpose(0, 1)).transpose(0, 1)
    l2 = am - arc.unsqueeze(1)
    return l1, l2


def groups(model, lr, decay):
    n = model.config.num_hidden_layers
    out = [{'params': list(model.model.embeddings.parameters()), 'lr': lr * decay ** n}]
    for i, layer in enumerate(model.model.encoder.layer):
        out.append({'params': list(layer.parameters()), 'lr': lr * decay ** (n - 1 - i)})
    out.append({'params': list(model.regressor.parameters()) + list(model.arc.parameters()), 'lr': lr})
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
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--arc-lb', type=float, default=0.05)
    ap.add_argument('--arc-ulb', type=float, default=1.0)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--cutoff', type=float, default=0.95)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    seed = 1000 * a.seed + a.fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(str(BERT), local_files_only=True, use_fast=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit(); _, u_texts = P.load_unlabeled()
    tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    model = OfficialBertVAD(out_dim=3, arc=True).to(dev)
    opt = torch.optim.AdamW(groups(model, a.lr, a.layer_decay), weight_decay=a.wd)
    dl = DataLoader(DS(tr), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    udl = DataLoader(UDS(u_texts), batch_size=a.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(2000 + 100 * a.seed + a.fold))
    lit, uit = iter(dl), iter(udl)
    def tokb(texts): return tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    steps = 3 if a.smoke else a.steps
    model.train()
    for step in range(steps):
        try: tb, y = next(lit)
        except StopIteration: lit = iter(dl); tb, y = next(lit)
        y = y.to(dev); b = {k: v.to(dev) for k, v in tokb(tb).items()}
        pred, feat, arc = model(b['input_ids'], b['attention_mask'])
        l1 = F.l1_loss(pred, y)
        lam = float(np.random.beta(a.alpha, a.alpha)); lam = max(lam, 1 - lam)
        target, _ = pair_targets(y)
        m1, m2 = mixup(model, feat, arc, lam)
        lsup = ce_masked(m1, target) + ce_masked(m2, target)
        try: ut = next(uit)
        except StopIteration: uit = iter(udl); ut = next(uit)
        uw = {k: v.to(dev) for k, v in tokb(ut).items()}
        us = {k: v.clone() for k, v in uw.items()}
        ids = us['input_ids']; amask = us['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        us['input_ids'][amask.bool() & (ids > 2) & (r < 0.15)] = 103
        with torch.no_grad():
            _, _, arc_w = model(uw['input_ids'], uw['attention_mask'])
            pw = arc_w.unsqueeze(0) - arc_w.unsqueeze(1)
            prob = torch.softmax(pw, -1)
            conf, pseudo = prob.max(-1)
            mask = conf >= a.cutoff
            pt = torch.stack([(pseudo == 0).float(), (pseudo == 1).float()], -1)
        _, feat_s, arc_s = model(us['input_ids'], us['attention_mask'])
        ms1, ms2 = mixup(model, feat_s, arc_s, lam)
        luns = ce_masked(ms1, pt, mask) + ce_masked(ms2, pt, mask)
        loss = l1 + a.arc_lb * lsup + a.arc_ulb * luns
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'l1': float(l1), 'lsup': float(lsup), 'luns': float(luns), 'mask': float(mask.float().mean())}), flush=True)
    model.eval()
    with torch.inference_mode():
        hb = {k: v.to(dev) for k, v in tokb(ho['text'].tolist()).items()}
        pred, _, _ = model(hb['input_ids'], hb['attention_mask']); pred = pred.cpu().numpy()
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': pred[:, 0], 'p_A': pred[:, 1], 'p_D': pred[:, 2]})
    mac, per = metrics(df)
    od = Path(os.environ.get('EXT_OUT_ROOT', A / 'm1_clean_final/external')) / 'rcus' / f'rcus_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    torch.save({'model': model.state_dict(), 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / 'model.pt')
    (od / 'result.json').write_text(json.dumps({'model': 'SSR-RCUS', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'source': 'official RegressionBert + rcus.py manifold mixup', 'steps': steps, 'batch_size': a.batch_size,
        'arc_lb': a.arc_lb, 'arc_ulb': a.arc_ulb, 'alpha': a.alpha, 'cutoff': a.cutoff,
        'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'SSR-RCUS', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
