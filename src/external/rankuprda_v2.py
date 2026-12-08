#!/usr/bin/env python3
"""RankUp+RDA with official RegressionBert, pairwise ARC and per-dimension RDAHook."""
import argparse
import json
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
    def __getitem__(self, i): return i, self.text[i]


def pair_targets(y):
    t = (1.0 + torch.sign(y.unsqueeze(0) - y.unsqueeze(1))) / 2.0
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)[:, :, None]
    t = torch.where(eye, torch.zeros_like(t), t)
    return torch.stack([t, 1 - t], dim=-1), ~eye.expand_as(t)


def arc_ce(pair_logits, target, mask=None):
    lp = F.log_softmax(pair_logits, -1)
    loss = -(target[..., 0] * lp[..., 0] + target[..., 1] * lp[..., 1])
    if mask is not None:
        return (loss * mask.to(loss.dtype)).mean()
    return loss.mean()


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
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--arc-ratio', type=float, default=0.2)
    ap.add_argument('--arc-ulb', type=float, default=1.0)
    ap.add_argument('--ulb-ratio', type=float, default=1.0)
    ap.add_argument('--rda-iter', type=int, default=1024)
    ap.add_argument('--warmup', type=int, default=1280)
    ap.add_argument('--cutoff', type=float, default=0.95)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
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
    steps_per_epoch = max(1, (len(tr) + a.batch_size - 1) // a.batch_size)
    pseudo_raw = torch.ones(len(u_texts), 3)
    pseudo_ref = torch.ones(len(u_texts), 3)
    sorted_lb = torch.sort(torch.tensor(tr[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)), dim=0).values
    def align():
        n = len(pseudo_raw)
        cdf_p = np.linspace(0, 1, n); cdf_t = np.linspace(0, 1, len(sorted_lb))
        for d in range(3):
            vals = np.interp(cdf_p, cdf_t, sorted_lb[:, d].numpy())
            order = torch.argsort(pseudo_raw[:, d])
            pseudo_ref[order, d] = torch.tensor(vals, dtype=torch.float32)
    model.train()
    epoch = 0
    for step in range(steps):
        if step > 0 and step % steps_per_epoch == 0:
            epoch += 1
        try: tb, y = next(lit)
        except StopIteration: lit = iter(dl); tb, y = next(lit)
        y = y.to(dev); b = {k: v.to(dev) for k, v in tokb(tb).items()}
        pred, _, arc = model(b['input_ids'], b['attention_mask'])
        l1 = F.l1_loss(pred, y)
        target, _ = pair_targets(y)
        pair = arc.unsqueeze(0) - arc.unsqueeze(1)
        lsup = arc_ce(pair, target)
        try: idx, ut = next(uit)
        except StopIteration: uit = iter(udl); idx, ut = next(uit)
        uw = {k: v.to(dev) for k, v in tokb(ut).items()}
        us = {k: v.clone() for k, v in uw.items()}
        ids = us['input_ids']; am = us['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        us['input_ids'][am.bool() & (ids > 2) & (r < 0.15)] = 103
        pred_w, _, arc_w = model(uw['input_ids'], uw['attention_mask'])
        _, _, arc_s = model(us['input_ids'], us['attention_mask'])
        pw = arc_w.unsqueeze(0) - arc_w.unsqueeze(1)
        prob = torch.softmax(pw, -1); conf, pseudo = prob.max(-1); mask = conf >= a.cutoff
        ps = arc_s.unsqueeze(0) - arc_s.unsqueeze(1)
        loss_u = F.cross_entropy(ps.reshape(-1, 2), pseudo.reshape(-1), reduction='none').view_as(mask)
        lu = (loss_u * mask.to(loss_u.dtype)).mean()
        with torch.no_grad():
            pseudo_raw[idx] = pred_w.detach().cpu().float()
        if (step + 1) % a.rda_iter == 0:
            align()
        use_ref = epoch > 0 and (step + 1) >= a.rda_iter
        tgt = pseudo_ref[idx].to(dev) if use_ref else pred_w.detach()
        reg_u = F.mse_loss(pred_w, tgt)
        warm = min(step / max(1, a.warmup), 1.0)
        loss = l1 + a.arc_ratio * (lsup + a.arc_ulb * lu) + a.ulb_ratio * warm * reg_u
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'l1': float(l1), 'lsup': float(lsup), 'reg_u': float(reg_u), 'epoch': epoch}), flush=True)
    model.eval()
    with torch.inference_mode():
        hb = {k: v.to(dev) for k, v in tokb(ho['text'].tolist()).items()}
        pred, _, _ = model(hb['input_ids'], hb['attention_mask']); pred = pred.cpu().numpy()
    df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'], 'y_D': ho['D_norm'],
                       'p_V': pred[:, 0], 'p_A': pred[:, 1], 'p_D': pred[:, 2]})
    mac, per = metrics(df)
    od = Path(os.environ.get('EXT_OUT_ROOT', A / 'm1_clean_final/external')) / 'rankup_rda' / f'rankup_rda_b{a.budget}_s{a.seed}_f{a.fold}'
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / 'oof_predictions.parquet', index=False)
    torch.save({'model': model.state_dict(), 'budget': a.budget, 'seed': a.seed, 'fold': a.fold}, od / 'model.pt')
    (od / 'result.json').write_text(json.dumps({'model': 'RankUp+RDA', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'source': 'official RegressionBert/ARC + RDAHook', 'steps': steps, 'batch_size': a.batch_size,
        'arc_ratio': a.arc_ratio, 'arc_ulb': a.arc_ulb, 'ulb_ratio': a.ulb_ratio,
        'rda_iter': a.rda_iter, 'warmup': a.warmup, 'metrics': {'macro': mac, 'per_dim': per}}, indent=2))
    print(json.dumps({'model': 'RankUp+RDA', 'mae': mac['mae'], 'ccc': mac['ccc']}, indent=1))


if __name__ == '__main__':
    main()
