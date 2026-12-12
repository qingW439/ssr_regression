#!/usr/bin/env python3
"""AAN (ACL 2019) pairwise adaptation: word2vec + LSTM attention + BiLSTM + Wasserstein critics.

Original source: sriyash421/Adversarial-Attention (notebook; 2D V/A only).
This adapter trains three pairwise models (V-A, V-D, A-D), freezes 300-d word2vec,
uses LSTM attention / BiLSTM features / MSE regression / Wasserstein score difference,
and clips discriminator weights (paper Section 3; no WGAN-GP).
Predictions are aggregated by dimension with a fixed rule: mean of the two pairs
containing that dimension.
"""
import argparse
import json
import random
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

A = Path(os.environ.get('WQ_PROJECT_ROOT', '/root/autodl-tmp/rankup_project'))
E = A / '01_EmoBank'
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402

DIMS = ('V', 'A', 'D')
PAIRS = ((0, 1), (0, 2), (1, 2))
VOCAB_PATH = Path(os.environ.get('AAN_VOCAB', A / '04_Shared/repositories/third_party/AAN/vocab.pkl'))
OUT_ROOT = Path(os.environ.get('EXT_OUT_ROOT', E / 'm1_clean_final/external/formal')) / 'aan'
DIM = 300


def tokenize(s):
    s = str(s).lower()
    s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s)
    s = s.replace("'", '')
    return s.split()


class Embedding:
    def __init__(self, path=VOCAB_PATH, max_len=128):
        z = pickle.load(open(path, 'rb'))
        self.words = sorted(z)
        self.stoi = {w: i + 1 for i, w in enumerate(self.words)}  # 0 = pad
        self.max_len = max_len
        w = np.zeros((len(self.words) + 1, DIM), dtype=np.float32)
        for i, t in enumerate(self.words):
            w[i + 1] = np.asarray(z[t], dtype=np.float32)
        self.weight = torch.tensor(w)

    def encode(self, texts):
        ids = np.zeros((len(texts), self.max_len), dtype=np.int64)
        mask = np.zeros((len(texts), self.max_len), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)[:self.max_len]
            for j, w in enumerate(toks):
                ids[i, j] = self.stoi.get(w, 0)
                mask[i, j] = 1.0
        return torch.from_numpy(ids), torch.from_numpy(mask)


class TextDS(Dataset):
    def __init__(self, df, emb):
        self.ids, self.mask = emb.encode(df['text'].tolist())
        self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.y[i]


class Attention(nn.Module):
    def __init__(self, dim=300):
        super().__init__()
        self.lstm = nn.LSTM(dim, 1, batch_first=True, bias=False)

    def forward(self, x, mask):
        h, _ = self.lstm(x)
        h = h.squeeze(-1)
        h = h.masked_fill(mask <= 0, -1e9)
        a = torch.softmax(h, dim=1)
        return a.unsqueeze(-1) * x


class FeatureExtraction(nn.Module):
    def __init__(self, dim=300, hidden=150):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True, bias=False)

    def forward(self, x, mask):
        h, _ = self.lstm(x)
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        idx = mask.sum(1).clamp_min(1).long() - 1
        last = h[torch.arange(h.size(0), device=h.device), idx]
        return torch.tanh(torch.cat([mean, last], dim=-1))


class PairAAN(nn.Module):
    def __init__(self, emb_weight):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(emb_weight, freeze=True, padding_idx=0)
        self.attn1 = Attention()
        self.attn2 = Attention()
        self.attn_s = Attention()
        self.features = FeatureExtraction()
        self.reg1 = nn.Sequential(nn.Linear(1200, 1), nn.ReLU(True))
        self.reg2 = nn.Sequential(nn.Linear(1200, 1), nn.ReLU(True))
        # Official notebook uses ReLU; initialize output bias positive to avoid dead ReLU.
        self.reg1[0].bias.data.fill_(0.5)
        self.reg2[0].bias.data.fill_(0.5)
        self.disc = nn.Sequential(nn.Linear(600, 1), nn.Tanh())

    def forward(self, ids, mask):
        x = self.embed(ids)
        f1 = self.features(self.attn1(x, mask), mask)
        f2 = self.features(self.attn2(x, mask), mask)
        fs = self.features(self.attn_s(x, mask), mask)
        v1 = self.reg1(torch.cat([f1, fs], dim=-1))
        v2 = self.reg2(torch.cat([f2, fs], dim=-1))
        p1 = self.disc(f1)
        p2 = self.disc(f2)
        return v1, v2, p1, p2


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(df):
    Y = df[['y_V', 'y_A', 'y_D']].to_numpy(float)
    P = df[['p_V', 'p_A', 'p_D']].to_numpy(float)
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
                  'pearson': float(np.corrcoef(p, y)[0, 1]),
                  'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
    return macro, per


def train_pair(model, dl, epochs, lr_attn, lr_feat, lr_reg, lr_disc, clip, device, steps=None):
    opt_a = torch.optim.Adam(list(model.attn1.parameters()) + list(model.attn2.parameters()) +
                             list(model.attn_s.parameters()), lr=lr_attn)
    opt_f = torch.optim.Adam(model.features.parameters(), lr=lr_feat)
    opt_r = torch.optim.RMSprop(list(model.reg1.parameters()) + list(model.reg2.parameters()), lr=lr_reg)
    opt_d = torch.optim.RMSprop(model.disc.parameters(), lr=lr_disc)
    opt_a_adv = torch.optim.Adam(list(model.attn1.parameters()) + list(model.attn2.parameters()) +
                                 list(model.attn_s.parameters()), lr=lr_attn)
    n = 0
    for _ in range(epochs):
        for ids, mask, y in dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt_a.zero_grad(); opt_f.zero_grad(); opt_r.zero_grad()
            v1, v2, p1, p2 = model(ids, mask)
            loss = F.mse_loss(torch.cat([v1, v2], 1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            opt_a.step(); opt_f.step(); opt_r.step()
            opt_d.zero_grad()
            _, _, q1, q2 = model(ids, mask)
            wl = (q2 - q1).mean()
            wl.backward()
            torch.nn.utils.clip_grad_norm_(model.disc.parameters(), 1.0)
            opt_d.step()
            opt_a_adv.zero_grad()
            _, _, r1, r2 = model(ids, mask)
            al = (r1 - r2).mean()
            al.backward()
            torch.nn.utils.clip_grad_norm_(list(model.attn1.parameters()) + list(model.attn2.parameters()) +
                                           list(model.attn_s.parameters()), 1.0)
            opt_a_adv.step()
            n += 1
            if steps and n >= steps:
                return n
        for p in model.disc.parameters():
            p.data.clamp_(-clip, clip)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--clip', type=float, default=0.01)
    ap.add_argument('--lr-attn', type=float, default=1e-5)
    ap.add_argument('--lr-feat', type=float, default=8e-6)
    ap.add_argument('--lr-reg', type=float, default=4e-6)
    ap.add_argument('--lr-disc', type=float, default=4e-6)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    seed = 1000 * a.seed + a.fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    emb = Embedding()
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit()
    tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    dl = DataLoader(TextDS(tr, emb), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    hold_ds = TextDS(ho, emb)
    hold_ids, hold_mask = hold_ds.ids, hold_ds.mask
    preds = {}
    states = {}
    n_steps = {}
    for pi, (i, j) in enumerate(PAIRS):
        model = PairAAN(emb.weight).to(dev)
        y2 = torch.stack([hold_ds.y[:, i], hold_ds.y[:, j]], 1)
        # dataset yields full 3D labels; restrict inside the loader via a wrapper
        class PairDS(Dataset):
            def __len__(self): return len(tr)
            def __getitem__(self, k):
                ids = dl.dataset.ids[k]; mask = dl.dataset.mask[k]
                return ids, mask, torch.stack([dl.dataset.y[k, i], dl.dataset.y[k, j]])
        pdl = DataLoader(PairDS(), batch_size=a.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(1000 * a.seed + a.fold + pi))
        st = 3 if a.smoke else a.steps
        ep = max(1, (st + len(pdl) - 1) // len(pdl))
        n_steps[f'{i}{j}'] = train_pair(model, pdl, ep, a.lr_attn, a.lr_feat,
                                        a.lr_reg, a.lr_disc, a.clip, dev, steps=st)
        model.eval()
        with torch.inference_mode():
            v1, v2, _, _ = model(hold_ids.to(dev), hold_mask.to(dev))
        pr = torch.cat([v1, v2], 1).cpu().numpy()
        preds[(i, j)] = pr
        states[(i, j)] = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith('embed.')}
    out = np.zeros((len(ho), 3), dtype=np.float32)
    for d in range(3):
        vals = [preds[p][:, 0 if p[0] == d else 1] for p in PAIRS if d in p]
        out[:, d] = np.mean(vals, axis=0)
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': out[:, 0], 'p_A': out[:, 1], 'p_D': out[:, 2]})
    mac, per = metrics(df)
    od = OUT_ROOT / f'aan_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    for (i, j), sd in states.items():
        torch.save({'model': sd, 'pair': [i, j], 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / f'pair_{i}{j}.pt')
    rep = {'model': 'AAN', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
           'implementation': 'pairwise AAN (V-A,V-D,A-D), word2vec frozen, LSTM attention, BiLSTM, MSE + Wasserstein, weight clipping',
           'source': 'sriyash421/Adversarial-Attention + ACL 2019', 'pairs': [list(p) for p in PAIRS],
           'aggregation': 'per-dim mean over the two pairs containing the dim',
           'epochs': 1 if a.smoke else a.epochs, 'batch_size': a.batch_size, 'clip': a.clip,
           'lr': {'attn': a.lr_attn, 'feat': a.lr_feat, 'reg': a.lr_reg, 'disc': a.lr_disc},
           'steps': n_steps, 'metrics': {'macro': mac, 'per_dim': per}, 'n_oof': len(df)}
    (od / 'result.json').write_text(json.dumps(rep, indent=2))
    print(json.dumps({'budget': a.budget, 'seed': a.seed, 'fold': a.fold, 'mae': mac['mae'],
                      'ccc': mac['ccc'], 'steps': n_steps}, indent=1))


if __name__ == '__main__':
    main()
