#!/usr/bin/env python3
"""HPL (NeurIPS 2025) single-sentence adaptation for EmoBank VAD.

Official structure: word embeddings + BiLSTM encoder, heteroscedastic uncertainty
learner, exp(-u)/2 * (strong-weak)^2, bilevel head update every 5 steps.
The official sentence-pair encoder is adapted to one sentence (shared encoder,
one branch), as required for EmoBank single-sentence input.
Embedding: GloVe 840B.300d if --glove-path is given; otherwise AAN word2vec is
allowed only for smoke/adaptation, not as the faithful formal initialization.
"""
import argparse
import json
import os
import pickle
import re
import sys
from pathlib import Path

import copy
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
AAN_VOCAB = A / 'third_party/AAN/vocab.pkl'


def tokenize(s):
    s = str(s).lower(); s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s); s = s.replace("'", '')
    return s.split()


class Emb:
    def __init__(self, mode, glove_path=None, max_len=128):
        self.max_len = max_len
        if mode == 'glove_npz':
            z = np.load(glove_path, allow_pickle=True)
            words = [str(w) for w in z['words']]
            self.stoi = {w: i + 1 for i, w in enumerate(words)}
            v = torch.tensor(z['vectors'], dtype=torch.float32)
            self.weight = torch.cat([torch.zeros(1, v.size(1)), v], 0)
        elif mode == 'aan':
            z = pickle.load(open(AAN_VOCAB, 'rb'))
            words = sorted(z)
            self.stoi = {w: i + 1 for i, w in enumerate(words)}
            w = np.zeros((len(words) + 1, 300), np.float32)
            for i, t in enumerate(words):
                w[i + 1] = z[t]
            self.weight = torch.tensor(w)
        else:
            if not glove_path or not Path(glove_path).is_file():
                raise SystemExit('GloVe path missing; pass --glove-path')
            need = set()
            # two-pass: collect corpus tokens lazily is caller-side; here read all words in vocab file
            z = {}
            with open(glove_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    parts = line.rstrip().split(' ')
                    if len(parts) != 301:
                        continue
                    z[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
            words = sorted(z)
            self.stoi = {w: i + 1 for i, w in enumerate(words)}
            w = np.zeros((len(words) + 1, 300), np.float32)
            for i, t in enumerate(words):
                w[i + 1] = z[t]
            self.weight = torch.tensor(w)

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
        self.fc = nn.Sequential(nn.Linear(6, 128), nn.ReLU(), nn.Linear(128, 3))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); m.bias.data.zero_()
    def forward(self, x): return self.fc(x)


class HPL(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(300, 1024, num_layers=2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 3))
    def encode(self, ids, m):
        x = self.embed(ids); h, _ = self.lstm(x)
        mm = m.unsqueeze(-1)
        mean = (h * mm).sum(1) / mm.sum(1).clamp_min(1)
        mx = h.masked_fill(mm <= 0, -1e9).max(1).values
        return self.drop(torch.cat([mean, mx], -1))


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
    ap.add_argument('--embedding', choices=('glove', 'glove_npz', 'aan'), default='glove')
    ap.add_argument('--glove-path', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    if a.embedding in ('glove', 'glove_npz') and not a.smoke:
        if not a.glove_path:
            raise SystemExit('formal HPL requires --glove-npz subset built from 6000 unlabeled texts')
    emb = Emb(a.embedding, a.glove_path)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit(); tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    # fixed labeled split for uncertainty learner; outer holdout untouched
    rng = np.random.RandomState(1234 + a.seed * 10 + a.fold)
    perm = rng.permutation(len(tr)); n_unc = max(8, len(tr) // 5)
    unc_idx, tr_idx = perm[:n_unc], perm[n_unc:]
    tr_main, tr_unc = tr.iloc[tr_idx].reset_index(drop=True), tr.iloc[unc_idx].reset_index(drop=True)
    main_ds, unc_ds = DS(tr_main, emb), DS(tr_unc, emb)
    main_dl = DataLoader(main_ds, batch_size=a.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    unc_dl = DataLoader(unc_ds, batch_size=a.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(3000 + a.seed))
    it, uit = iter(main_dl), iter(unc_dl)
    model = HPL(emb.weight).to(dev)
    unc = Unc().to(dev)
    opt_feat = torch.optim.AdamW(model.parameters(), lr=a.lr)
    opt_head = torch.optim.Adam(model.head.parameters(), lr=a.head_lr)
    opt_unc = torch.optim.Adam(unc.parameters(), lr=a.unc_lr)
    steps = 3 if a.smoke else a.steps
    u_sum = u_sq = u_min = u_max = 0.0
    u_n = u_clamp = 0
    for step in range(steps):
        model.train()
        try: ids, m, y = next(it)
        except StopIteration: it = iter(main_dl); ids, m, y = next(it)
        ids, m, y = ids.to(dev), m.to(dev), y.to(dev)
        sids = ids.clone(); sm = m
        r = torch.rand(sids.shape, device=dev)
        sids[(sm.bool()) & (r < a.mask_p)] = 0
        feat_lb = model.encode(ids, m); feat_s = model.encode(sids, sm)
        with torch.no_grad():
            feat_w = feat_lb
        if step % a.inner_every == 0:
            inner = copy.deepcopy(model.head)
            oi = torch.optim.Adam(inner.parameters(), lr=a.head_lr)
            pl = inner(feat_lb.detach()); loss_lb = F.mse_loss(pl, y)
            with torch.no_grad():
                pw = inner(feat_w.detach())
            ps = inner(feat_s.detach())
            u = unc(torch.cat([(ps - pw).detach(), ps.detach()], -1)).clamp(-10, 10).clamp(-10, 10)
            loss_ulb = (torch.exp(-u) / 2 * (ps - pw) ** 2).mean()
            oi.zero_grad(set_to_none=True); (loss_lb + a.w_ulb * loss_ulb).backward(); oi.step()
            try: ui, um, uy = next(uit)
            except StopIteration: uit = iter(unc_dl); ui, um, uy = next(uit)
            ui, um, uy = ui.to(dev), um.to(dev), uy.to(dev)
            with torch.no_grad():
                feat_unc = model.encode(ui, um)
                pu = inner(feat_unc)
            u2 = unc(torch.cat([(pu - uy).detach(), pu.detach()], -1)).clamp(-10, 10)
            loss_unc = F.mse_loss(pu, uy) - a.lambda2 * u2.mean()
            opt_unc.zero_grad(set_to_none=True); loss_unc.backward(); opt_unc.step()
        pl = model.head(feat_lb)
        ps = model.head(feat_s)
        with torch.no_grad():
            pw = model.head(feat_w)
        u = unc(torch.cat([(ps - pw).detach(), ps.detach()], -1)).clamp(-10, 10)
        loss_lb = F.mse_loss(pl, y)
        loss_ulb = (torch.exp(-u) / 2 * (ps - pw) ** 2).mean()
        loss = loss_lb + a.w_ulb * loss_ulb
        with torch.no_grad():
            uv = u.detach(); u_sum += float(uv.sum()); u_sq += float((uv ** 2).sum()); u_n += uv.numel()
            u_min = min(u_min, float(uv.min())); u_max = max(u_max, float(uv.max()))
            u_clamp += int(((uv <= -10) | (uv >= 10)).sum())
        opt_feat.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_feat.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'loss': float(loss)}), flush=True)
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
    (od / 'result.json').write_text(json.dumps({
        'model': 'HPL', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'source': 'official HPL main_ours.py, single-sentence adaptation',
        'embedding': a.embedding, 'steps': steps, 'batch_size': a.batch_size,
        'lambda2': a.lambda2, 'w_ulb': a.w_ulb,
        'u_stats': {'mean': u_sum / max(1, u_n), 'std': (max(0.0, u_sq / max(1, u_n) - (u_sum / max(1, u_n)) ** 2)) ** 0.5,
                    'min': u_min, 'max': u_max, 'clamp_frac': u_clamp / max(1, u_n)},
        'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'HPL', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
