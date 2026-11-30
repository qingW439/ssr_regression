#!/usr/bin/env python3
"""Formal 500-label HDT-D vs HDT-M paired summary (15 units)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
RUN = A / 'm1_hdt_runs'
DIMS = ('V', 'A', 'D')
UNITS = [(s, f) for s in range(3) for f in range(5)]


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4),
            'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                         / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
            'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
            'srcc': float(spearmanr(p, y).statistic),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'sd_ratio': float(p.std() / (y.std() + 1e-12)),
            'bias': float((p - y).mean() * 4),
        }
    out = {k: float(np.mean([per[d][k] for d in DIMS]))
           for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias')}
    out['per_dim'] = per
    return out


def load(arm, s, f):
    d = RUN / f'{arm}_s{s}_f{f}'
    if not (d / 'oof_predictions.parquet').is_file():
        return None
    return pd.read_parquet(d / 'oof_predictions.parquet')


def table(units_only=True):
    rows = []
    for arm in ('hdtm', 'hdtd'):
        for s, f in UNITS:
            df = load(arm, s, f)
            if df is None:
                continue
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            m = metrics(Y, P)
            rec = {'model': arm.upper(), 'arm': arm, 'seed': s, 'fold': f, 'unit': f's{s}f{f}',
                   **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias')}}
            for d in DIMS:
                rec[f'{d}_mae'] = m['per_dim'][d]['mae']
                rec[f'{d}_ccc'] = m['per_dim'][d]['ccc']
            rows.append(rec)
    return pd.DataFrame(rows)


def seed_table():
    rows = []
    for arm in ('hdtm', 'hdtd'):
        for s in range(3):
            frames = [load(arm, s, f) for f in range(5)]
            if any(x is None for x in frames):
                continue
            df = pd.concat(frames, ignore_index=True)
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            m = metrics(Y, P)
            rec = {'model': arm.upper(), 'seed': s,
                   **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias')}}
            for d in DIMS:
                rec[f'{d}_mae'] = m['per_dim'][d]['mae']
                rec[f'{d}_ccc'] = m['per_dim'][d]['ccc']
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    out = A / 'm1_report'
    out.mkdir(exist_ok=True)
    u = table()
    s = seed_table()
    u.to_csv(out / 'FORMAL_HDTD_UNITS.csv', index=False)
    s.to_csv(out / 'FORMAL_HDTD_SEEDS.csv', index=False)
    summary = {}
    if len(u):
        summary['fold_mean'] = u.groupby('model')[['mae', 'ccc', 'srcc', 'r2']].mean().round(6).to_dict('index')
        piv = u.pivot_table(index='unit', columns='model', values='mae')
        if {'HDTM', 'HDTD'} <= set(piv.columns):
            d = (piv['HDTD'] - piv['HDTM']).dropna()
            summary['hdtd_minus_hdtm'] = {'mean': round(float(d.mean()), 6),
                                         'per_unit': {k: round(float(v), 6) for k, v in d.items()},
                                         'wins_hdtd': int((d < 0).sum()), 'n': int(len(d))}
        for dim in DIMS:
            piv = u.pivot_table(index='unit', columns='model', values=f'{dim}_mae')
            if {'HDTM', 'HDTD'} <= set(piv.columns):
                summary.setdefault('per_dim', {})[dim] = round(float((piv['HDTD'] - piv['HDTM']).mean()), 6)
    if len(s):
        summary['seed_oof_mean'] = s.groupby('model')[['mae', 'ccc', 'srcc', 'r2']].mean().round(6).to_dict('index')
    (out / 'FORMAL_HDTD_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
