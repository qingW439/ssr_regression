#!/usr/bin/env python3
"""Single-teacher vs 4-teacher fusion ablation (500-label dev3, matched HDT-M)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
DIMS = ('V', 'A', 'D')
UNITS = [(0, 1), (1, 2), (2, 3)]


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4),
                  'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                               / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
                  'srcc': float(spearmanr(p, y).statistic),
                  'sd_ratio': float(p.std() / (y.std() + 1e-12))}
    return {'mae': float(np.mean([per[d]['mae'] for d in DIMS])),
            'ccc': float(np.mean([per[d]['ccc'] for d in DIMS])),
            'srcc': float(np.mean([per[d]['srcc'] for d in DIMS])),
            'per_dim': per}


rows = []
for s, f in UNITS:
    for name, d in (('4-teacher', A / f'm1_hdt_runs/hdtm_s{s}_f{f}'),
                    ('1-teacher-j0', A / f'm1_ablation/runs/hdtm_single_s{s}_f{f}')):
        if not (d / 'oof_predictions.parquet').is_file():
            print('missing', d)
            continue
        df = pd.read_parquet(d / 'oof_predictions.parquet')
        Y = df[[f'y_{x}' for x in DIMS]].to_numpy(float)
        P = df[[f'raw_{x}' for x in DIMS]].to_numpy(float)
        m = metrics(Y, P)
        rec = {'fusion': name, 'unit': f's{s}f{f}', 'seed': s, 'fold': f,
               'mae': m['mae'], 'ccc': m['ccc'], 'srcc': m['srcc'],
               **{f'{d}_mae': m['per_dim'][d]['mae'] for d in DIMS}}
        rows.append(rec)
df = pd.DataFrame(rows)
out = A / 'm1_report'
out.mkdir(exist_ok=True)
df.to_csv(out / 'SINGLE_TEACHER_ABLATION.csv', index=False)
piv = df.pivot_table(index='unit', columns='fusion', values='mae')
summary = {'means': df.groupby('fusion')[['mae', 'ccc', 'srcc']].mean().round(6).to_dict('index')}
if {'4-teacher', '1-teacher-j0'} <= set(piv.columns):
    d = piv['1-teacher-j0'] - piv['4-teacher']
    summary['single_minus_multi'] = {'mean_d_mae': round(float(d.mean()), 6),
                                     'per_unit': {k: round(float(v), 6) for k, v in d.items()},
                                     'single_worse_units': int((d > 0).sum()), 'n': int(len(d))}
    for dim in DIMS:
        pdim = df.pivot_table(index='unit', columns='fusion', values=f'{dim}_mae')
        summary.setdefault('per_dim_d_mae', {})[dim] = round(float((pdim['1-teacher-j0'] - pdim['4-teacher']).mean()), 6)
(out / 'SINGLE_TEACHER_ABLATION.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
