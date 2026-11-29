#!/usr/bin/env python3
"""Stage 2: per-dimension response to continuous target construction (hard / linear / gaussian)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
DIMS = ('V', 'A', 'D')
UNITS = [(0, 1), (1, 2), (2, 3)]


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def recon_error(y, mode, k=20):
    """Theoretical reconstruction error (1..5 scale) of each target construction."""
    centers = (np.arange(k) + 0.5) / k
    y = np.clip(y, 0, 1)
    if mode == 'hard':
        idx = np.clip(np.floor(y * k).astype(int), 0, k - 1)
        return np.abs(y - centers[idx]) * 4
    # linear: exact inside [c0, c_{k-1}], clamped outside
    pos = y * k - 0.5
    lo = np.clip(np.floor(pos).astype(int), 0, k - 1)
    hi = np.clip(lo + 1, 0, k - 1)
    frac = np.clip(pos - np.floor(pos), 0, 1)
    exp = (1 - frac) * centers[lo] + frac * centers[hi]
    return np.abs(y - exp) * 4


rows = []
for s, f in UNITS:
    for j in range(4):
        g = np.load(A / f'm1_hdt_gate/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
        y = g['hold_y']
        for mode, path in (('gauss', g), ('hard', np.load(A / f'm1_hdt_gate/teachers_targets/hard_s{s}_f{f}_j{j}.npz', allow_pickle=True)),
                           ('linear', np.load(A / f'm1_hdt_gate/teachers_targets/linear_s{s}_f{f}_j{j}.npz', allow_pickle=True))):
            pred = path['hold_pred']
            for i, d in enumerate(DIMS):
                yi, pi = y[:, i], pred[:, i]
                rows.append({'seed': s, 'fold': f, 'j': j, 'mode': mode, 'dim': d,
                             'mae': float(np.abs(pi - yi).mean() * 4), 'ccc': ccc(yi, pi),
                             'sd_ratio': float(pi.std() / yi.std()), 'bias': float((pi - yi).mean() * 4),
                             'recon': float(recon_error(yi, mode).mean()) if mode != 'gauss' else 0.0})
df = pd.DataFrame(rows)
df.to_csv(A / 'm1_report/TARGET_CONSTRUCTION.csv', index=False)
print(df.groupby(['mode', 'dim'])[['mae', 'ccc', 'sd_ratio', 'bias', 'recon']].mean().round(5).to_string())
print('\nmacro by mode')
print(df.groupby('mode')[['mae', 'ccc', 'sd_ratio']].mean().round(5).to_string())
print('\nper-unit macro MAE by mode')
print(df.groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0).round(5).to_string())
out = {'means_mode_dim': df.groupby(['mode', 'dim'])[['mae', 'ccc', 'sd_ratio', 'bias', 'recon']].mean().round(8).to_dict(),
       'macro': df.groupby('mode')[['mae', 'ccc', 'sd_ratio']].mean().round(8).to_dict()}
piv = df.groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0)
for a in ('hard', 'linear'):
    if a in piv.columns and 'gauss' in piv.columns:
        dd = piv[a] - piv['gauss']
        out[f'{a}_minus_gauss_macro'] = {'dmae': float(dd.mean()), 'per_unit': [float(x) for x in dd],
                                          'wins': int((dd < 0).sum())}
        for d in DIMS:
            sub = df[df.dim == d].groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0)
            if a in sub.columns:
                out.setdefault('per_dim_delta', {}).setdefault(d, {})[a] = float((sub[a] - sub['gauss']).mean())
(A / 'm1_report/TARGET_CONSTRUCTION.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: v for k, v in out.items() if k != 'means_mode_dim'}, indent=2)[:1800])
