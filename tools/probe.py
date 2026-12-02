#!/usr/bin/env python3
"""Frozen-encoder probe: UVR vs P-CE encoder, same light head, same 400 labels, same budget.

Reports MAE, CCC, Pearson, SRCC and R² per dimension, and saves per-sample
predictions.  CCC is a consistency measure, not a ranking measure; SRCC is the
ranking statistic.  Encoders are reused from the formal 500-label runs.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

DIMS = ('V', 'A', 'D')
DEV = torch.device('cuda')


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(y, p):
    return {
        'mae': float(np.abs(p - y).mean() * 4),
        'ccc': ccc(y, p),
        'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
        'srcc': float(spearmanr(p, y).statistic),
        'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'sd_ratio': float(p.std() / (y.std() + 1e-12)),
    }


class Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RobertaVADRegressor(str(A / 'pretrained/roberta-base-uvr-clean'), dropout=0.1, offline=True).encoder

    def forward(self, **b):
        st = self.encoder(**b, return_dict=True).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).to(st.dtype)
        return (st * m).sum(1) / m.sum(1).clamp_min(1)


def run(init, s, f, tok, tr, ho, steps=400):
    torch.manual_seed(1000 * s + f)
    enc = Enc().to(DEV)
    if init is not None:
        enc.encoder.load_state_dict(torch.load(init, map_location='cpu', weights_only=False)['encoder'])
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    head = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.GELU(), torch.nn.Linear(256, 3)).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True, collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(7000 + 100 * s + f))
    it = iter(dl)
    head.train()
    for _ in range(steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(DEV) for k, v in b.items()}
        y = y.to(DEV)
        with torch.no_grad():
            h = enc(**b)
        loss = F.l1_loss(head(h), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    head.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(ho), 64):
            b = tok(ho['text'].tolist()[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors='pt')
            b = {k: v.to(DEV) for k, v in b.items()}
            out.append(head(enc(**b)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=A / 'm1_report')
    ap.add_argument('--pce-dir', type=Path, default=A / 'm1_hdt_gate/pretrain')
    ap.add_argument('--units', default='0:1,1:2,2:3')
    ap.add_argument('--steps', type=int, default=400)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(A / 'pretrained/roberta-base-uvr-clean'), local_files_only=True, use_fast=True)
    rows, preds = [], []
    for unit in a.units.split(','):
        s, f = (int(x) for x in unit.split(':'))
        lb = read_gold(A / f'data/emobank_processed/lb500_s{s}/train_lb.parquet', expected_n=500)
        man = json.loads((A / ('Semi-Supervised-Regression-avrrc/outputs/p0' if s == 0
                               else f'Semi-Supervised-Regression-avrrc/outputs/p0_s{s}') / 'fold_manifest.json').read_text())
        hold = set(man['fold_ids'][str(f)])
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(hold)].reset_index(drop=True)
        Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
        for name, init in (('UVR', None), ('PCE', a.pce_dir / f'pce_s{s}_f{f}.pth')):
            P = run(init, s, f, tok, tr, ho, steps=a.steps)
            rec = {'init': name, 'seed': s, 'fold': f}
            for i, d in enumerate(DIMS):
                m = metrics(Y[:, i], P[:, i])
                for k, v in m.items():
                    rec[f'{d}_{k}'] = v
            for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio'):
                rec[k] = float(np.mean([rec[f'{d}_{k}'] for d in DIMS]))
            rows.append(rec)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            for i, d in enumerate(DIMS):
                preds.append(pd.DataFrame({'init': name, 'seed': s, 'fold': f, 'dim': d,
                                           'id': ho['id'].values, 'y': Y[:, i], 'pred': P[:, i]}))
    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / 'PROBE.csv', index=False)
    pred_df = pd.concat(preds, ignore_index=True)
    pred_df.to_parquet(a.out_dir / 'PROBE_PREDICTIONS.parquet', index=False)
    pred_df.to_csv(a.out_dir / 'PROBE_PREDICTIONS.csv', index=False)
    summary = df.groupby('init')[['mae', 'ccc', 'pearson', 'srcc', 'r2'] +
                                  [f'{d}_{k}' for d in DIMS for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')]
                                  ].mean().round(5)
    summary.to_csv(a.out_dir / 'PROBE_SUMMARY.csv')
    print(summary.to_string())
    (a.out_dir / 'PROBE.json').write_text(df.to_json(orient='records', indent=2) + '\n')


if __name__ == '__main__':
    main()
