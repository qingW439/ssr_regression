#!/usr/bin/env python3
"""GaussianMatch adapted to RoBERTa+UVR VAD regression (CPU code prep).

Core algorithm from the CVPR 2026 supplemental (Eq 1-10 + Algorithm 1):
  K weak views -> mu, raw sigma, Bayesian-smoothed sigma_hat,
  S = exp(-(q-mu)^2/(2 sigma_hat^2)), mask = min_k S >= tau.
Loss = MAE(lb) + lambda_u * MAE(ulb, mu) * mask.

Adaptation notes (documented, see CANDIDATE_STATUS.md):
  - encoder: RoBERTa-base + UVR (paper: BERT-Small)
  - VAD 3D: per-dimension GCF, AND mask across dims
  - steps 3200 (paper 102400); warmup scaled t_w = round(3000/102400*3200) = 94
  - text weak/strong aug = token masking (paper: image augmentation)
  - MixUp (paper: MixMatch-style) is NOT reimplemented in v1; recorded as a difference
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

A = Path('/root/autodl-tmp/rankup_project/01_EmoBank')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'src/matched'))

from budget_protocol import BudgetProtocol  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from backbone import UVR, DIMS, set_seed, metrics  # noqa: E402

OUT_ROOT = A / 'matched' / 'formal'


class UDS(Dataset):
    def __init__(self, texts):
        self.text = texts

    def __len__(self):
        return len(self.text)

    def __getitem__(self, i):
        return self.text[i]


def aug(tok, texts, dev, p):
    b = tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    b = {k: v.to(dev) for k, v in b.items()}
    if p > 0:
        ids, am = b['input_ids'], b['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        m = am.bool() & (ids > 3) & (r < p)
        b['input_ids'] = torch.where(m, torch.full_like(ids, tok.mask_token_id), ids)
    return b


def gcf(model, texts, tok, dev, K, tau, beta_t, alpha0):
    """Algorithm 1: returns mu (N,3), joint mask (N,), per-dim mask (N,3)."""
    preds = []
    with torch.no_grad():
        for _ in range(K):
            b = aug(tok, texts, dev, 0.10)  # weak aug
            preds.append(model(**b))
    Q = torch.stack(preds, 0)                      # (K,N,3)
    mu = Q.mean(0)                                  # (N,3)
    var = ((Q - mu.unsqueeze(0)) ** 2).sum(0)       # (N,3) sum over K
    sig_hat = torch.sqrt((beta_t + 0.5 * var) / (alpha0 + K / 2.0 - 1.0))  # (N,3)
    S = torch.exp(-((Q - mu.unsqueeze(0)) ** 2) / (2 * sig_hat.unsqueeze(0) ** 2 + 1e-12))
    per_dim = (S.min(0).values >= tau).float()      # (N,3)
    joint = (per_dim.min(1).values >= 1.0).float()  # (N,) AND across dims
    return mu, joint, per_dim


@torch.inference_mode()
def predict(model, texts, tok, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--lambda-u', type=float, default=15.0)
    ap.add_argument('--tau', type=float, default=0.95)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--beta0', type=float, default=2e-2)
    ap.add_argument('--beta-min', type=float, default=1e-3)
    ap.add_argument('--alpha0', type=float, default=2.0)
    ap.add_argument('--warmup', type=int, default=None, help='default: round(3000/102400*steps)')
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    set_seed(1000 * a.seed + a.fold)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit()
    _, u_texts = P.load_unlabeled()
    tr = tr.reset_index(drop=True)
    ho = ho.reset_index(drop=True)
    t_w = a.warmup if a.warmup is not None else max(1, round(3000 / 102400 * a.steps))

    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)

    def pg():
        n = model.encoder.config.num_hidden_layers
        out = [{'params': list(model.encoder.embeddings.parameters()), 'lr': a.lr * (a.layer_decay ** n)}]
        for i, layer in enumerate(model.encoder.encoder.layer):
            out.append({'params': list(layer.parameters()), 'lr': a.lr * (a.layer_decay ** (n - 1 - i))})
        out.append({'params': list(model.head.parameters()), 'lr': a.lr})
        return out

    opt = torch.optim.AdamW(pg(), weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    udl = DataLoader(UDS(u_texts), batch_size=a.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
    lit, uit = iter(dl), iter(udl)

    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lit)
        except StopIteration:
            lit = iter(dl)
            b, y, _ = next(lit)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        sup = F.l1_loss(pred, y)

        try:
            ubatch = next(uit)
        except StopIteration:
            uit = iter(udl)
            ubatch = next(uit)
        if step <= t_w:
            beta_t = a.beta0
        else:
            gamma = (step - t_w) / max(1, a.steps - t_w)
            beta_t = max(a.beta0 * (1 - gamma), a.beta_min)
        mu, mask, per_dim = gcf(model, ubatch, tok, dev, a.K, a.tau, beta_t, a.alpha0)
        sb = aug(tok, ubatch, dev, 0.25)  # strong aug
        sp = model(**sb)
        cons = (torch.abs(sp - mu).mean(1) * mask).sum() / mask.sum().clamp_min(1.0)
        loss = sup + a.lambda_u * cons
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'sup': float(sup), 'cons': float(cons),
                              'mask': float(mask.mean()), 'beta_t': beta_t}), flush=True)

    base_ho = predict(model, ho['text'].tolist(), tok, dev)
    out = OUT_ROOT / f'lb{a.budget}' / 'gaussian_match' / f'gaussian_match_b{a.budget}_s{a.seed}_f{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'steps': a.steps}, out / 'base.pth')

    ro = type(model)(str(UVR), dropout=0.1, offline=True).to(dev)
    ro.load_state_dict(model.state_dict())
    ro.train()
    opt2 = torch.optim.AdamW(ro.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
    ro_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + a.fold))
    ro_it = iter(ro_dl)
    for _ in range(a.readout_steps):
        try:
            rb, ry, _ = next(ro_it)
        except StopIteration:
            ro_it = iter(ro_dl)
            rb, ry, _ = next(ro_it)
        rb = {k: v.to(dev) for k, v in rb.items()}
        ry = ry.to(dev)
        opt2.zero_grad(set_to_none=True)
        F.l1_loss(ro(**rb), ry).backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    ro_ho = predict(ro, ho['text'].tolist(), tok, dev)
    torch.save({'model': ro.state_dict(), 'readout_steps': a.readout_steps}, out / 'readout.pth')

    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    df = pd.DataFrame({'id': ho['id'].astype(str), 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    bm, bp = metrics(Y, base_ho)
    rm, rp = metrics(Y, ro_ho)
    rep = {'model': 'GaussianMatch', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
           'encoder': str(UVR), 'steps': a.steps, 'K': a.K, 'tau': a.tau, 'lambda_u': a.lambda_u,
           'beta0': a.beta0, 'beta_min': a.beta_min, 'alpha0': a.alpha0, 'warmup': t_w,
           'readout_steps': a.readout_steps, 'readout_lr': a.readout_lr, 'readout_wd': a.readout_wd,
           'adaptation': 'RoBERTa+UVR (paper BERT-Small); VAD 3D per-dim GCF AND mask; text token-mask aug; no MixUp in v1',
           'base_metrics': {'macro': bm, 'per_dim': bp}, 'metrics': {'macro': rm, 'per_dim': rp}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps({'model': 'GaussianMatch', 'seed': a.seed, 'fold': a.fold,
                      'base_mae': bm['mae'], 'readout_mae': rm['mae']}, indent=1))


if __name__ == '__main__':
    main()
