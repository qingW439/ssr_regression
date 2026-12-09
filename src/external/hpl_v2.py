#!/usr/bin/env python3
"""HPL single-sentence adaptation with official Highway + 2xBiLSTM + masked max pooling.

Uses per-dimension official UncertaintyLearner(2,1), higher.innerloop_ctx bilevel,
independent labeled / unlabeled / meta iterators, and per-fold GloVe subsets.
"""
import argparse
import json
import random
import os
import pickle
import re
import sys
from pathlib import Path

import higher
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
DIMS = ('V', 'A', 'D')


def tokenize(s):
    s = str(s).lower(); s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s); s = s.replace("'", '')
    return s.split()


class Emb:
    def __init__(self, path, max_len=128):
        z = np.load(path, allow_pickle=True)
        self.words = [str(w) for w in z['words']]
        self.stoi = {w: i + 1 for i, w in enumerate(self.words)}
        v = torch.tensor(z['vectors'], dtype=torch.float32)
        self.weight = torch.cat([torch.zeros(1, v.size(1)), v], 0)
        self.max_len = max_len
    def encode(self, texts):
        ids = np.zeros((len(texts), self.max_len), np.int64)
        m = np.zeros((len(texts), self.max_len), np.float32)
        for i, t in enumerate(texts):
            for j, w in enumerate(tokenize(t)[:self.max_len]):
                ids[i, j] = self.stoi.get(w, 0); m[i, j] = 1
        return torch.from_numpy(ids), torch.from_numpy(m)


class DS(Dataset):
    def __init__(self, df, emb):
        self.ids, self.m = emb.encode(df['text'].tolist())
        self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.ids[i], self.m[i], self.y[i]


class Unc(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 1))
        for mm in self.modules():
            if isinstance(mm, nn.Linear):
                nn.init.xavier_normal_(mm.weight); mm.bias.data.zero_()
    def forward(self, x): return self.fc(x)


class Highway(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim)
        self.trans = nn.Linear(dim, dim)
    def forward(self, x):
        g = torch.sigmoid(self.gate(x))
        return g * F.relu(self.trans(x)) + (1 - g) * x


class HPL(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=0)
        self.highway = Highway(300)
        self.lstm = nn.LSTM(300, 1024, num_layers=2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(2048, 3)
    def encode(self, ids, m):
        x = self.highway(self.embed(ids))
        h, _ = self.lstm(x)
        mm = m.unsqueeze(-1)
        h = self.drop(h)
        mx = h.masked_fill(mm <= 0, -1e9).max(1).values
        # Empty-after-cleaning text: use the zero feature, never the -1e9 sentinel.
        valid = m.sum(1, keepdim=True) > 0
        mx = torch.where(valid, mx, torch.zeros_like(mx))
        return mx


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
    ap.add_argument('--head-lr', type=float, default=1e-4)
    ap.add_argument('--unc-lr', type=float, default=1e-4)
    ap.add_argument('--lambda2', type=float, default=1.0)
    ap.add_argument('--w-ulb', type=float, default=1.0)
    ap.add_argument('--inner-every', type=int, default=5)
    ap.add_argument('--mask-p', type=float, default=0.15)
    ap.add_argument('--glove-path', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    seed = 1000 * a.seed + a.fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    emb = Emb(a.glove_path)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit(); _, u_texts = P.load_unlabeled()
    tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    main_ds = DS(tr, emb); unc_ds = DS(tr, emb)
    main_dl = DataLoader(main_ds, batch_size=a.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    meta_dl = DataLoader(unc_ds, batch_size=a.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(4000 + a.seed))
    uds = type('U', (Dataset,), {'__len__': lambda self: len(u_texts), '__getitem__': lambda self, i: u_texts[i]})()
    udl = DataLoader(uds, batch_size=a.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(2000 + 100 * a.seed + a.fold))
    lit, mit, uit = iter(main_dl), iter(meta_dl), iter(udl)
    model = HPL(emb.weight).to(dev)
    uncs = [Unc().to(dev) for _ in range(3)]
    opt_enc = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith('head.')], lr=a.lr)
    opt_head = torch.optim.Adam(model.head.parameters(), lr=a.head_lr)
    opt_unc = [torch.optim.Adam(u.parameters(), lr=a.unc_lr) for u in uncs]
    def tok_u(texts):
        ids, m = emb.encode(texts); return ids.to(dev), m.to(dev)
    steps = 3 if a.smoke else a.steps
    usum = usq = umin = umax = 0.0; un = uclamp = 0
    for step in range(steps):
        try: ids, m, y = next(lit)
        except StopIteration: lit = iter(main_dl); ids, m, y = next(lit)
        ids, m, y = ids.to(dev), m.to(dev), y.to(dev)
        feat_l = model.encode(ids, m)
        try: ub = next(uit)
        except StopIteration: uit = iter(udl); ub = next(uit)
        uids, um = tok_u(ub)
        usids = uids.clone(); usm = um
        r = torch.rand(usids.shape, device=dev)
        usids[(usm.bool()) & (r < a.mask_p)] = 0
        feat_w = model.encode(uids, um); feat_s = model.encode(usids, usm)
        try: mids, mm, my = next(mit)
        except StopIteration: mit = iter(meta_dl); mids, mm, my = next(mit)
        mids, mm, my = mids.to(dev), mm.to(dev), my.to(dev)
        with torch.no_grad(): feat_meta = model.encode(mids, mm)
        if step % a.inner_every == 0:
            with higher.innerloop_ctx(model.head, opt_head, copy_initial_weights=False) as (fh, dif):
                pl = fh(feat_l.detach()); loss_l = F.mse_loss(pl, y)
                with torch.no_grad(): pw = fh(feat_w.detach())
                ps = fh(feat_s.detach())
                err = (ps - pw).detach()
                us = []
                for d in range(3): us.append(uncs[d](torch.cat([err[:, d:d+1], ps[:, d:d+1].detach()], -1)))
                u = torch.cat(us, -1).clamp(-10, 10)
                loss_u = (torch.exp(-u) / 2 * (ps - pw) ** 2).mean()
                dif.step(loss_l + a.w_ulb * loss_u)
                pm = fh(feat_meta.detach())
                ums = []
                for d in range(3): ums.append(uncs[d](torch.cat([(pm[:, d:d+1] - my[:, d:d+1]).detach(), pm[:, d:d+1].detach()], -1)))
                um = torch.cat(ums, -1).clamp(-10, 10)
                loss_m = F.mse_loss(pm, my) - a.lambda2 * um.mean()
                for d in range(3): opt_unc[d].zero_grad(set_to_none=True)
                loss_m.backward()
                for d in range(3): opt_unc[d].step()
        pl = model.head(feat_l); ps = model.head(feat_s)
        with torch.no_grad(): pw = model.head(feat_w)
        err = (ps - pw).detach()
        us = []
        for d in range(3): us.append(uncs[d](torch.cat([err[:, d:d+1], ps[:, d:d+1].detach()], -1)))
        u = torch.cat(us, -1).clamp(-10, 10)
        loss = F.mse_loss(pl, y) + a.w_ulb * (torch.exp(-u) / 2 * (ps - pw) ** 2).mean()
        opt_enc.zero_grad(set_to_none=True); opt_head.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_enc.step(); opt_head.step()
        with torch.no_grad():
            uv = u; usum += float(uv.sum()); usq += float((uv ** 2).sum()); un += uv.numel()
            umin = min(umin, float(uv.min())); umax = max(umax, float(uv.max()))
            uclamp += int(((uv <= -10) | (uv >= 10)).sum())
    model.eval()
    with torch.inference_mode():
        hb = DS(ho, emb)
        pred = model.head(model.encode(hb.ids.to(dev), hb.m.to(dev))).cpu().numpy()
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': pred[:, 0], 'p_A': pred[:, 1], 'p_D': pred[:, 2]})
    mac, per = metrics(df)
    od = Path(os.environ.get('EXT_OUT_ROOT', A / 'm1_clean_final/external')) / 'hpl' / f'hpl_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    torch.save({'model': model.state_dict(), 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / 'model.pt')
    (od / 'result.json').write_text(json.dumps({'model': 'HPL', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'source': 'official HPL model/bilevel, single-sentence adaptation', 'steps': steps, 'batch_size': a.batch_size,
        'u_stats': {'mean': usum / max(1, un), 'std': (max(0.0, usq / max(1, un) - (usum / max(1, un)) ** 2)) ** 0.5,
                    'min': umin, 'max': umax, 'clamp_frac': uclamp / max(1, un)},
        'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'HPL', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
