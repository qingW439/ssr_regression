#!/usr/bin/env python3
"""SRV-SLSTM (Wu et al., KBS 2019) adapted to the new protocol VAD regression.

Architecture recovered from the author notebook (wuch15/SRV-DSA/emobank.ipynb):
  word emb (GloVe 300d, substitute for GoogleNews word2vec) + POS emb (50d)
  -> concat 350 -> 2-layer BiLSTM(100) -> Dropout -> Dense(3)          (VAD head)
  VAE branch: LSTM(100) -> concat[h, outer] -> z_mean/z_log_var
              -> reparameterized z -> conditional LSTM decoder -> vocab logits
  loss = sup_weight * masked-MAE(labeled) + CE(reconstruction, non-pad) + KL

Documented adaptations:
  - GloVe 840B 300d instead of GoogleNews word2vec (both 300d)
  - z_log_sigma in the original KL formula is log-VARIANCE (standard reparam)
  - 3200 steps / batch 16 (notebook undefined), RMSprop lr=1e-3 as Keras default
  - readout = 96 steps L1 on the labeled train (frozen protocol choice)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import nltk

A = Path('/root/autodl-tmp/rankup_project/01_EmoBank')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from backbone import DIMS, set_seed, metrics  # noqa: E402

VOCAB_NPZ = A / 'pretrained/srv_vocab_glove.npz'
OUT_ROOT = A / 'matched' / 'formal'
MAXLEN = 70


def build_pos2id(texts):
    pos2id = {'PADDING': 0, 'UNK': 1}
    for t in texts:
        for _, p in nltk.pos_tag(t.lower().split()):
            if p not in pos2id:
                pos2id[p] = len(pos2id)
    return pos2id


def encode(texts, pos2id, vocab):
    ids = np.zeros((len(texts), MAXLEN), np.int64)
    pos = np.zeros((len(texts), MAXLEN), np.int64)
    lens = np.zeros(len(texts), np.int64)
    for i, t in enumerate(texts):
        words = t.lower().split()[:MAXLEN]
        tags = [p for _, p in nltk.pos_tag(words)]
        for j, (w, p) in enumerate(zip(words, tags)):
            ids[i, j] = vocab.get(w, 1)
            pos[i, j] = pos2id.get(p, 1)
        lens[i] = max(1, len(words))
    return ids, pos, lens


class SRV(nn.Module):
    def __init__(self, emb, n_pos, hidden=100, latent=32, dropout=0.5, word_dim=300, pos_dim=50):
        super().__init__()
        self.word = nn.Embedding(emb.shape[0], word_dim, padding_idx=0)
        self.word.weight.data.copy_(torch.from_numpy(emb))
        self.pos = nn.Embedding(n_pos, pos_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.enc = nn.LSTM(word_dim + pos_dim, hidden, num_layers=2, bidirectional=True, batch_first=True)
        self.head = nn.Linear(2 * hidden, 3)
        self.vae_lstm = nn.LSTM(word_dim + pos_dim, hidden, batch_first=True)
        self.z_mean = nn.Linear(hidden + 3, latent)
        self.z_logvar = nn.Linear(hidden + 3, latent)
        self.dec_h = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(word_dim + pos_dim, hidden, batch_first=True)
        self.dec_out = nn.Linear(hidden, emb.shape[0])

    def encode(self, ids, pos, lens):
        e = self.drop(torch.cat([self.word(ids), self.pos(pos)], -1))
        out, _ = self.enc(e)
        idx = (lens - 1).clamp(min=0)
        ctx = out[torch.arange(out.size(0), device=out.device), idx]
        outer = self.head(self.drop(ctx))
        vout, _ = self.vae_lstm(e)
        vctx = vout[torch.arange(vout.size(0), device=vout.device), idx]
        return outer, torch.cat([vctx, outer], -1), e

    def forward(self, ids, pos, lens):
        outer, hcat, e = self.encode(ids, pos, lens)
        mu = self.z_mean(hcat)
        logvar = self.z_logvar(hcat)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        h0 = torch.tanh(self.dec_h(z)).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        dout, _ = self.dec(e, (h0, c0))
        logits = self.dec_out(dout)
        return outer, logits, mu, logvar


class DS(Dataset):
    def __init__(self, ids, pos, lens, y, m):
        self.ids, self.pos, self.lens, self.y, self.m = ids, pos, lens, y, m

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.pos[i], self.lens[i], self.y[i], self.m[i]


def make_loader(ids, pos, lens, y, m, bs, seed):
    return DataLoader(DS(ids, pos, lens, y, m), batch_size=bs, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--latent-dim', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=100)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=1e-4)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    set_seed(1000 * a.seed + a.fold)
    z = np.load(VOCAB_NPZ, allow_pickle=True)
    union_vocab = {str(w): i for i, w in enumerate(z['vocab'])}
    union_emb = z['emb'].astype(np.float32)

    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit()
    _, u_texts = P.load_unlabeled()
    tr = tr.reset_index(drop=True); ho = ho.reset_index(drop=True)
    from collections import Counter
    cnt = Counter()
    for t in tr['text'].tolist() + u_texts:
        for w in t.lower().split():
            cnt[w] += 1
    vocab = {'PADDING': 0, 'UNK': 1}
    for w, c in cnt.most_common():
        if c >= 2 and w not in vocab:
            vocab[w] = len(vocab)
    emb = np.zeros((len(vocab), 300), np.float32)
    rng = np.random.default_rng(2026)
    for w, i in vocab.items():
        if i < 2:
            continue
        emb[i] = union_emb[union_vocab[w]] if w in union_vocab else rng.uniform(-0.1, 0.1, 300).astype(np.float32)
    pos2id = build_pos2id(tr['text'].tolist() + u_texts)
    tr_ids, tr_pos, tr_lens = encode(tr['text'].tolist(), pos2id, vocab)
    ho_ids, ho_pos, ho_lens = encode(ho['text'].tolist(), pos2id, vocab)
    u_ids, u_pos, u_lens = encode(u_texts, pos2id, vocab)
    Ytr = tr[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    Yho = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    mask_tr = np.ones((len(tr), 3), np.float32)
    mask_u = np.zeros((len(u_ids), 3), np.float32)
    z_u = np.zeros((len(u_ids), 3), np.float32)

    ids = torch.from_numpy(np.concatenate([tr_ids, u_ids])).to(dev)
    pos = torch.from_numpy(np.concatenate([tr_pos, u_pos])).to(dev)
    lens = torch.from_numpy(np.concatenate([tr_lens, u_lens])).to(dev)
    Y = torch.from_numpy(np.concatenate([Ytr, z_u])).to(dev)
    M = torch.from_numpy(np.concatenate([mask_tr, mask_u])).to(dev)
    n = ids.size(0)

    model = SRV(emb, len(pos2id), hidden=a.hidden, latent=a.latent_dim, dropout=a.dropout).to(dev)
    labeled_ratio = len(tr) / 3200.0
    # original: 0.5*(1/labeled_ratio)*mean_over_all(mask*|p-y|); our masked MAE is
    # normalized over labeled only, so the equivalent coefficient is 0.5 (documented).
    sup_w = 0.5
    opt = torch.optim.RMSprop(model.parameters(), lr=a.lr)

    g = torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold)
    for step in range(a.steps):
        model.train()
        idx = torch.randint(0, n, (a.batch_size,), generator=g).to(dev)
        outer, logits, mu, logvar = model(ids[idx], pos[idx], lens[idx])
        y = Y[idx]; m = M[idx]
        sup = (torch.abs(outer - y).mean(1) * m.mean(1)).sum() / m.mean(1).sum().clamp_min(1.0)
        tgt = ids[idx][:, 1:].reshape(-1)
        lg = logits[:, :-1].reshape(-1, logits.size(-1))
        valid = tgt != 0
        ce = F.cross_entropy(lg[valid], tgt[valid])
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = sup_w * sup + ce + kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'sup': float(sup), 'ce': float(ce),
                              'kl': float(kl), 'sup_w': sup_w}), flush=True)

    @torch.inference_mode()
    def pred(ids_, pos_, lens_):
        model.eval()
        out = []
        for i in range(0, len(ids_), 256):
            o, _, _, _ = model(ids_.to(dev)[i:i + 256], pos_.to(dev)[i:i + 256],
                               lens_.to(dev)[i:i + 256])
            out.append(o.float().cpu())
        return torch.cat(out).numpy()

    hi = torch.from_numpy(ho_ids).to(dev); hp = torch.from_numpy(ho_pos).to(dev); hl = torch.from_numpy(ho_lens).to(dev)
    base_ho = pred(hi, hp, hl)
    out = OUT_ROOT / f'lb{a.budget}' / 'srv_slstm' / f'srv_slstm_b{a.budget}_s{a.seed}_f{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'steps': a.steps}, out / 'base.pth')

    ro = SRV(emb, len(pos2id), hidden=a.hidden, latent=a.latent_dim, dropout=a.dropout).to(dev)
    ro.load_state_dict(model.state_dict())
    ro.train()
    opt2 = torch.optim.RMSprop(ro.parameters(), lr=a.readout_lr)
    g2 = torch.Generator().manual_seed(17_000 + a.fold)
    for _ in range(a.readout_steps):
        idx = torch.randint(0, len(tr), (a.batch_size,), generator=g2).to(dev)
        o, _, _, _ = ro(ids[:len(tr)][idx], pos[:len(tr)][idx], lens[:len(tr)][idx])
        opt2.zero_grad(set_to_none=True)
        F.l1_loss(o, Y[:len(tr)][idx]).backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    with torch.inference_mode():
        out2 = []
        for i in range(0, len(hi), 256):
            o, _, _, _ = ro(hi[i:i + 256], hp[i:i + 256], hl[i:i + 256])
            out2.append(o.float().cpu())
        ro_ho = torch.cat(out2).numpy()
    torch.save({'model': ro.state_dict(), 'readout_steps': a.readout_steps}, out / 'readout.pth')

    df = pd.DataFrame({'id': ho['id'].astype(str), 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Yho[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)
    bm, bp = metrics(Yho, base_ho)
    rm, rp = metrics(Yho, ro_ho)
    rep = {'model': 'SRV-SLSTM', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
           'encoder': 'GloVe-840B-300d + POS-50d (author: GoogleNews word2vec + POS)',
           'arch': '2-layer BiLSTM(100) + VAE(conditional LSTM decoder)',
           'steps': a.steps, 'batch_size': a.batch_size, 'lr': a.lr, 'latent_dim': a.latent_dim,
           'sup_weight': sup_w, 'labeled_ratio': labeled_ratio, 'readout_steps': a.readout_steps,
           'readout_lr': a.readout_lr, 'n_pos_tags': len(pos2id),
           'adaptation': 'GloVe substitutes GoogleNews word2vec; 3200 steps/batch16/RMSprop; see SRV_SLSTM_ADMISSION.md',
           'base_metrics': {'macro': bm, 'per_dim': bp}, 'metrics': {'macro': rm, 'per_dim': rp}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps({'model': 'SRV-SLSTM', 'seed': a.seed, 'fold': a.fold,
                      'base_mae': bm['mae'], 'readout_mae': rm['mae']}, indent=1))


if __name__ == '__main__':
    main()
