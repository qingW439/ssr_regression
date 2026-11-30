#!/usr/bin/env python3
"""500-label formal 15-fold summary: H-S, HDT-M, P-CE, HDT-D (+ paired)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
DIMS = ('V', 'A', 'D')
UNITS = [(s, s + 1) if s < 2 else (2, 3) for s in range(3)]  # unused
UNITS = [(s, f) for s in range(3) for f in range(5)]
MODELS = {'H-S': ('hs', A / 'm1_hist_runs'), 'HDT-M': ('hdtm', A / 'm1_hdt_runs'),
          'P-CE': ('pce', A / 'm1_hdt_runs'), 'HDT-D': ('hdtd', A / 'm1_hdt_runs')}


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4),
                  'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                               / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
                  'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
                  'srcc': float(spearmanr(p, y).statistic),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                  'sd_ratio': float(p.std() / (y.std() + 1e-12))}
    out = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio')}
    out['per_dim'] = per
    return out


def load(arm, root, s, f):
    d = root / f'{arm}_s{s}_f{f}'
    if not (d / 'oof_predictions.parquet').is_file():
        return None
    return pd.read_parquet(d / 'oof_predictions.parquet')


units, seeds = [], []
for name, (arm, root) in MODELS.items():
    for s, f in UNITS:
        df = load(arm, root, s, f)
        if df is None:
            continue
        Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
        P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
        m = metrics(Y, P)
        units.append({'model': name, 'unit': f's{s}f{f}', 'seed': s, 'fold': f,
                      **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio')}})
    for s in range(3):
        frames = [load(arm, root, s, f) for f in range(5)]
        if any(x is None for x in frames):
            continue
        df = pd.concat(frames, ignore_index=True)
        Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
        P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
        m = metrics(Y, P)
        seeds.append({'model': name, 'seed': s, **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio')}})
u = pd.DataFrame(units)
s = pd.DataFrame(seeds)
out = A / 'm1_report'
u.to_csv(out / 'FORMAL_B500_UNITS.csv', index=False)
s.to_csv(out / 'FORMAL_B500_SEEDS.csv', index=False)
rows = []
for cand, base in (('HDT-M', 'H-S'), ('P-CE', 'H-S'), ('P-CE', 'HDT-M'), ('HDT-D', 'HDT-M')):
    for _, r in u[u.model == cand].iterrows():
        b = u[(u.model == base) & (u.unit == r.unit)]
        if len(b) != 1:
            continue
        b = b.iloc[0]
        rows.append({'comparison': f'{cand} - {base}', 'unit': r.unit,
                     'd_mae': r.mae - b.mae, 'd_ccc': r.ccc - b.ccc, 'd_srcc': r.srcc - b.srcc})
p = pd.DataFrame(rows)
p.to_csv(out / 'FORMAL_B500_PAIRED.csv', index=False)
summary = {'fold_mean': u.groupby('model')[['mae', 'ccc', 'srcc', 'r2']].mean().round(6).to_dict('index'),
           'seed_mean': s.groupby('model')[['mae', 'ccc', 'srcc', 'r2']].mean().round(6).to_dict('index'),
           'paired': p.groupby('comparison')[['d_mae', 'd_ccc', 'd_srcc']].mean().round(6).to_dict('index') if len(p) else {}}
(out / 'FORMAL_B500_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
