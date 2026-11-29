#!/usr/bin/env python3
"""P-CE formal 15-fold vs HDT-M, plus P-VAD-fixed vs P-CE/HDT-M on the dev units."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
DIMS = ('V', 'A', 'D')
PATHS = {'HDTM': 'm1_hdt_runs/hdtm_s{s}_f{f}', 'PCE': 'm1_hdt_runs/pce_s{s}_f{f}',
         'PVAD': 'm1_hdt_runs/pvad_s{s}_f{f}', 'PVADFIX': 'm1_hdt_runs/pvadfix_s{s}_f{f}'}
DEV = [(0, 1), (1, 2), (2, 3)]


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def met(d):
    per = {}
    for x in DIMS:
        y, p = d[f'y_{x}'].to_numpy(), d[f'raw_{x}'].to_numpy()
        q = np.quantile(y, [0.2, 0.8])
        tail = (y < q[0]) | (y > q[1])
        per[x] = {'mae': float(np.abs(y - p).mean() * 4), 'ccc': ccc(y, p),
                  'pearson': float(np.corrcoef(y, p)[0, 1]), 'srcc': float(spearmanr(y, p).statistic),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                  'tail': float(np.abs(y[tail] - p[tail]).mean() * 4),
                  'sd_ratio': float(p.std() / y.std()), 'bias': float((p - y).mean() * 4)}
    return {'mae': float(np.mean([v['mae'] for v in per.values()])),
            'ccc': float(np.mean([v['ccc'] for v in per.values()])),
            'pearson': float(np.mean([v['pearson'] for v in per.values()])),
            'srcc': float(np.mean([v['srcc'] for v in per.values()])),
            'r2': float(np.mean([v['r2'] for v in per.values()])),
            'tail': float(np.mean([v['tail'] for v in per.values()])),
            'sd_ratio': float(np.mean([v['sd_ratio'] for v in per.values()])),
            'bias': float(np.mean([v['bias'] for v in per.values()])),
            'per_dim': per}


rows = []
for s in range(3):
    for f in range(5):
        for arm, pat in PATHS.items():
            d = A / pat.format(s=s, f=f)
            if not (d / 'oof_predictions.parquet').is_file():
                continue
            r = json.loads((d / 'result.json').read_text())
            m = met(pd.read_parquet(d / 'oof_predictions.parquet'))
            rows.append({'arm': arm, 'seed': s, 'fold': f, **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'tail', 'sd_ratio', 'bias')},
                         'base_mae': r['base_metrics']['mae'], 'base_ccc': r['base_metrics']['ccc'],
                         **{f'{x}_mae': m['per_dim'][x]['mae'] for x in DIMS},
                         **{f'{x}_ccc': m['per_dim'][x]['ccc'] for x in DIMS},
                         **{f'{x}_sd': m['per_dim'][x]['sd_ratio'] for x in DIMS}})
df = pd.DataFrame(rows)
df.to_csv(A / 'm1_report/PCE_FINAL.csv', index=False)
cols = ['mae', 'ccc', 'pearson', 'srcc', 'r2', 'tail', 'sd_ratio', 'bias', 'base_mae', 'base_ccc']
print(df.groupby('arm')[cols].agg(['mean', 'std']).round(6).to_string())
print('\nn:', df.groupby('arm').size().to_dict())

out = {'means': df.groupby('arm')[cols].mean().round(8).to_dict(),
       'std': df.groupby('arm')[cols].std().round(8).to_dict(),
       'n': df.groupby('arm').size().to_dict()}
for a, b in (('PCE', 'HDTM'), ('PVADFIX', 'PCE'), ('PVADFIX', 'HDTM'), ('PVADFIX', 'PVAD')):
    if a not in set(df.arm) or b not in set(df.arm):
        continue
    piv = df.pivot_table(index=['seed', 'fold'], columns='arm', values='mae')
    pc = df.pivot_table(index=['seed', 'fold'], columns='arm', values='ccc')
    keep = piv[[a, b]].dropna().index
    dm, dc = piv.loc[keep, a] - piv.loc[keep, b], pc.loc[keep, a] - pc.loc[keep, b]
    out[f'{a}_minus_{b}'] = {'n': int(len(dm)), 'dmae': float(dm.mean()),
                             'dmae_se': float(dm.std(ddof=1) / np.sqrt(len(dm))),
                             'dccc': float(dc.mean()), 'wins': int((dm < 0).sum()),
                             'losses': int((dm > 0).sum()), 'per_unit': [float(x) for x in dm]}
# per-seed
for arm in ('PCE', 'HDTM'):
    sub = df[df.arm == arm]
    if len(sub):
        out[f'per_seed_{arm}'] = sub.groupby('seed')[['mae', 'ccc']].mean().round(6).to_dict()
(A / 'm1_report/PCE_FINAL.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: v for k, v in out.items() if k not in ('means', 'std', 'per_seed_PCE', 'per_seed_HDTM')}, indent=2)[:2400])
