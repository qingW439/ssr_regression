#!/usr/bin/env python3
"""Quick probe: frozen-UVR readout quality on cross-fit groups."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

ROOT = Path('/root/autodl-tmp/rankup_project')
A = ROOT / 'm1_v2_assets'
DATA = ROOT / 'data/emobank_processed'
AV = ROOT / 'Semi-Supervised-Regression-avrrc/outputs'


def split4(y, seed):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates='drop')
    groups = [[] for _ in range(4)]
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        for i, ix in enumerate(idx):
            groups[i % 4].append(int(ix))
    return [np.array(sorted(g)) for g in groups]


def metrics(Y, P):
    per = {}
    for i, d in enumerate('VAD'):
        y, x = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(x-y).mean()*4),
                  'ccc': float(2*((x-x.mean())*(y-y.mean())).mean()/(x.var()+y.var()+(x.mean()-y.mean())**2+1e-12)),
                  'bias': float((x-y).mean()*4), 'sd': float(x.std())}
    return {'mae': float(np.mean([v['mae'] for v in per.values()])),
            'ccc': float(np.mean([v['ccc'] for v in per.values()])), 'per': per}


class Head(torch.nn.Module):
    def __init__(self, d=768, h=768):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(),
                                       torch.nn.Dropout(0.1), torch.nn.Linear(h, 3))
    def forward(self, x): return self.net(x)


def fit_head(Xtr, Ytr, steps=1500, lr=1e-3, bs=64, seed=0):
    torch.manual_seed(seed)
    m = Head().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.tensor(Xtr, device='cuda'); Y = torch.tensor(Ytr, device='cuda')
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, n, (min(bs, n),), generator=g).cuda()
        loss = F.l1_loss(m(X[idx]), Y[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    return m


def ridge(Xtr, Ytr, Xte, alphas=(0.1, 1, 10, 100)):
    # closed form on centered features, bic off; return best by train residual (fixed alpha list)
    mu = Xtr.mean(0, keepdims=True); Xc = Xtr - mu
    K = Xc.T @ Xc
    out = {}
    for al in alphas:
        W = np.linalg.solve(K + al*np.eye(K.shape[0]), Xc.T @ (Ytr - Ytr.mean(0)))
        P = (Xte - mu) @ W + Ytr.mean(0)
        out[al] = P
    return out


def main():
    seed = 0; fold = 0
    lb = pd.read_parquet(DATA / f'lb500_s{seed}/train_lb.parquet')
    man = json.loads((AV/'p0/fold_manifest.json').read_text())
    hold = set(man['fold_ids'][str(fold)])
    L = lb[~lb['id'].isin(hold)].reset_index(drop=True)
    Q = lb[lb['id'].isin(hold)].reset_index(drop=True)
    Xall = np.load(A / f'lb_s{seed}_feat.npy')
    idxL = lb.index[~lb['id'].isin(hold)].to_numpy()
    idxQ = lb.index[lb['id'].isin(hold)].to_numpy()
    XL, YL = Xall[idxL], L[['V_norm','A_norm','D_norm']].to_numpy(np.float32)
    XQ, YQ = Xall[idxQ], Q[['V_norm','A_norm','D_norm']].to_numpy(np.float32)

    # full 400 -> holdout 100 (upper bound of this family)
    m = fit_head(XL, YL, steps=1500, seed=0)
    P = m(torch.tensor(XQ, device='cuda')).detach().cpu().numpy()
    print('FULL400 head', json.dumps(metrics(YQ, P)), flush=True)
    r = ridge(XL, YL, XQ)
    for al, P in r.items():
        print('FULL400 ridge', al, json.dumps(metrics(YQ, P)), flush=True)

    # cross-fit: groups of L, train 300 -> H 100
    groups = split4(YL, 20261111 + 100*seed + fold)
    print('group sizes', [len(g) for g in groups])
    for j in range(4):
        hi = groups[j]
        ti = np.concatenate([groups[k] for k in range(4) if k != j])
        m = fit_head(XL[ti], YL[ti], steps=1500, seed=1000*j)
        P = m(torch.tensor(XL[hi], device='cuda')).detach().cpu().numpy()
        print('XH head', j, json.dumps(metrics(YL[hi], P)), flush=True)
        r = ridge(XL[ti], YL[ti], XL[hi], alphas=(10,))
        print('XH ridge10', j, json.dumps(metrics(YL[hi], r[10])), flush=True)


if __name__ == '__main__':
    main()
