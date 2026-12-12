#!/usr/bin/env python3
"""SSR-RCUS with unified RoBERTa-UVR encoder, 500-label matched model.

Frozen mechanism (verbatim from src/external/rcus_v3.py): official bidirectional
manifold-mixup pairwise ARC. Only the base network is swapped BERT-4L -> RoBERTa-UVR.
Adds the common 96-step L1 readout. Saves base.pth / readout.pth / result.json / OOF.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wq_paths

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

A = wq_paths.DATASET_ROOT
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'src/matched'))

from budget_protocol import BudgetProtocol  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator  # noqa: E402
from backbone import UVR, DIMS, RobertaVADArc, layerwise_groups, metrics, set_seed, predict_arc  # noqa: E402

OUT_ROOT = wq_paths.OUTPUT_ROOT / 'formal' / 'lb500'


class DS(Dataset):
    def __init__(self, df):
        self.text = df['text'].tolist()
        self.y = torch.tensor(df[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.text[i], self.y[i]


class UDS(Dataset):
    def __init__(self, texts):
        self.text = texts

    def __len__(self):
        return len(self.text)

    def __getitem__(self, i):
        return self.text[i]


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


def tokb(tok, texts, dev):
    b = tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    return {k: v.to(dev) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--save-base', type=int, default=1)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--arc-lb', type=float, default=0.05)
    ap.add_argument('--arc-ulb', type=float, default=1.0)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--cutoff', type=float, default=0.95)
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

    model = RobertaVADArc(drop=0.1).to(dev)
    opt = torch.optim.AdamW(layerwise_groups(model, a.lr, a.layer_decay), weight_decay=a.wd)
    dl = DataLoader(DS(tr), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(1000 * a.seed + a.fold))
    udl = DataLoader(UDS(u_texts), batch_size=a.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(2000 + 100 * a.seed + a.fold))
    lit, uit = iter(dl), iter(udl)

    model.train()
    for step in range(a.steps):
        try:
            tb, y = next(lit)
        except StopIteration:
            lit = iter(dl)
            tb, y = next(lit)
        y = y.to(dev)
        b = tokb(tok, tb, dev)
        pred, feat, arc = model(b['input_ids'], b['attention_mask'])
        l1 = F.l1_loss(pred, y)
        lam = float(np.random.beta(a.alpha, a.alpha))
        lam = max(lam, 1 - lam)
        target, _ = pair_targets(y)
        m1, m2 = mixup(model, feat, arc, lam)
        lsup = ce_masked(m1, target) + ce_masked(m2, target)

        try:
            ut = next(uit)
        except StopIteration:
            uit = iter(udl)
            ut = next(uit)
        uw = tokb(tok, ut, dev)
        us = {k: v.clone() for k, v in uw.items()}
        ids = us['input_ids']
        amask = us['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        us['input_ids'] = torch.where(amask.bool() & (ids > 3) & (r < 0.15), torch.full_like(ids, tok.mask_token_id), ids)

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
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'l1': float(l1), 'lsup': float(lsup), 'luns': float(luns), 'mask': float(mask.float().mean())}), flush=True)

    # base OOF
    base_ho = predict_arc(model, ho['text'].tolist(), tok, dev)
    out = A / 'matched' / 'formal' / f'lb{a.budget}' / 'rcus_uvr' / f'rcus_uvr_b{a.budget}_s{a.seed}_f{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    if a.save_base:
        torch.save({'model': model.state_dict(), 'steps': a.steps}, out / 'base.pth')

    # common 96-step L1 readout (full params, regression head)
    ro = type(model)()
    ro.load_state_dict(model.state_dict())
    ro.to(dev)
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
        pred, _, _ = ro(rb['input_ids'], rb['attention_mask'])
        loss = F.l1_loss(pred, ry)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    ro_ho = predict_arc(ro, ho['text'].tolist(), tok, dev)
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
    rep = {
        'model': 'SSR-RCUS-UVR', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'encoder': str(UVR), 'steps': a.steps, 'batch_size': a.batch_size,
        'lr': a.lr, 'wd': a.wd, 'layer_decay': a.layer_decay,
        'arc_lb': a.arc_lb, 'arc_ulb': a.arc_ulb, 'alpha': a.alpha, 'cutoff': a.cutoff,
        'readout_steps': a.readout_steps, 'readout_lr': a.readout_lr, 'readout_wd': a.readout_wd,
        'base_metrics': {'macro': bm, 'per_dim': bp},
        'metrics': {'macro': rm, 'per_dim': rp},
    }
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps({'model': 'SSR-RCUS-UVR', 'seed': a.seed, 'fold': a.fold,
                      'base_mae': bm['mae'], 'readout_mae': rm['mae']}, indent=1))


if __name__ == '__main__':
    main()
