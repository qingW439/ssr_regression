#!/usr/bin/env python3
"""Compare frozen-UVR readouts with inner-validation selection."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

ROOT = Path('/root/autodl-tmp/rankup_project'); A = ROOT/'m1_v2_assets'; DATA = ROOT/'data/emobank_processed'; AV = ROOT/'Semi-Supervised-Regression-avrrc/outputs'


def split4(y, seed):
    rng = np.random.default_rng(seed); q = pd.qcut(y[:, 0], 4, labels=False, duplicates='drop')
    groups = [[] for _ in range(4)]
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        for i, ix in enumerate(idx): groups[i % 4].append(int(ix))
    return [np.array(sorted(g)) for g in groups]


def metrics(Y, P):
    P = np.clip(P, 0, 1)
    return {'mae': float(np.mean([np.abs(P[:,i]-Y[:,i]).mean()*4 for i in range(3)])),
            'ccc': float(np.mean([2*((P[:,i]-P[:,i].mean())*(Y[:,i]-Y[:,i].mean())).mean()/(P[:,i].var()+Y[:,i].var()+(P[:,i].mean()-Y[:,i].mean())**2+1e-12) for i in range(3)])),
            'sd': [float(P[:,i].std()) for i in range(3)], 'bias': [float((P[:,i]-Y[:,i]).mean()*4) for i in range(3)]}


def ridge_fit(Xtr, Ytr, al):
    mu = Xtr.mean(0, keepdims=True); Xc = Xtr - mu
    W = np.linalg.solve(Xc.T@Xc + al*np.eye(Xc.shape[1]), Xc.T@(Ytr-Ytr.mean(0)))
    return lambda X: np.clip((X-mu)@W + Ytr.mean(0), 0, 1)


def knn_fit(Xtr, Ytr, k=20):
    def f(X):
        S = X @ Xtr.T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        w = np.take_along_axis(S, idx, 1); w = np.exp((w-w.max(1, keepdims=True))/0.05)
        out = np.einsum('nk,nkd->nd', w, Ytr[idx]) / w.sum(1, keepdims=True)
        return np.clip(out, 0, 1)
    return f


class Head(torch.nn.Module):
    def __init__(self, d=768, h=768, p=0.3):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(d,h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h,3))
    def forward(self,x): return self.net(x)


def mlp_fit(Xtr, Ytr, Xva, Yva, steps=600, lr=3e-4, bs=32, wd=1e-2, seed=0):
    torch.manual_seed(seed); m = Head().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    X = torch.tensor(Xtr, device='cuda'); Y = torch.tensor(Ytr, device='cuda')
    Xv = torch.tensor(Xva, device='cuda'); g = torch.Generator().manual_seed(seed)
    best = (1e9, None)
    for step in range(steps):
        idx = torch.randint(0, len(X), (min(bs,len(X)),), generator=g).cuda()
        loss = F.l1_loss(m(X[idx]), Y[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (step+1) % 30 == 0:
            m.eval()
            with torch.no_grad(): v = float(F.l1_loss(m(Xv), torch.tensor(Yva, device='cuda')))
            m.train()
            if v < best[0]: best = (v, {k:v2.clone() for k,v2 in m.state_dict().items()})
    m.load_state_dict(best[1]); m.eval(); return m


def main():
    seed=0; fold=0
    lb = pd.read_parquet(DATA/f'lb500_s{seed}/train_lb.parquet')
    man = json.loads((AV/'p0/fold_manifest.json').read_text()); hold=set(man['fold_ids'][str(fold)])
    iL = lb.index[~lb['id'].isin(hold)].to_numpy(); iQ = lb.index[lb['id'].isin(hold)].to_numpy()
    X = np.load(A/f'lb_s{seed}_feat.npy')
    YL = lb.loc[iL, ['V_norm','A_norm','D_norm']].to_numpy(np.float32)
    XL = X[iL]; YQ = lb.loc[iQ, ['V_norm','A_norm','D_norm']].to_numpy(np.float32); XQ = X[iQ]
    groups = split4(YL, 20261111)
    for j in range(4):
        hi = groups[j]; ti = np.concatenate([groups[k] for k in range(4) if k != j])
        # inner split of ti for alpha/step selection
        rng=np.random.default_rng(7+j); perm=rng.permutation(len(ti)); nva=int(0.2*len(ti))
        iva=ti[perm[:nva]]; itr=ti[perm[nva:]]
        best=(1e9,None)
        for al in (0.1,0.3,1,3,10,30):
            f=ridge_fit(XL[itr],YL[itr],al); p=f(XL[iva]); e=float(np.abs(p-YL[iva]).mean())
            if e<best[0]: best=(e,('ridge',al))
        print(j,'inner best',best[1],round(best[0],5),flush=True)
        f=ridge_fit(XL[ti],YL[ti],best[1][1]); P=f(XL[hi])
        print(j,'ridge',json.dumps(metrics(YL[hi],P)),flush=True)
        for k in (10,20,50):
            P=knn_fit(XL[ti],YL[ti],k)(XL[hi]); print(j,'knn',k,json.dumps(metrics(YL[hi],P)),flush=True)
        # mlp with inner val
        m=mlp_fit(XL[itr],YL[itr],XL[iva],YL[iva],seed=j)
        P=m(torch.tensor(XL[hi],device='cuda')).detach().cpu().numpy()
        print(j,'mlp',json.dumps(metrics(YL[hi],P)),flush=True)


if __name__=='__main__': main()
