#!/usr/bin/env python3
"""P-CE / P-VAD vs matched HDT-M on the three development units."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
DIMS = ('V', 'A', 'D')
UNITS = [(0, 1), (1, 2), (2, 3)]
PATHS = {'HDTM': 'm1_hdt_runs/hdtm_s{s}_f{f}', 'PCE': 'm1_hdt_runs/pce_s{s}_f{f}',
         'PVAD': 'm1_hdt_runs/pvad_s{s}_f{f}'}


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
for s, f in UNITS:
    for arm, pat in PATHS.items():
        d = A / pat.format(s=s, f=f)
        if not (d / 'oof_predictions.parquet').is_file():
            print('MISSING', arm, s, f)
            continue
        m = met(pd.read_parquet(d / 'oof_predictions.parquet'))
        r = json.loads((d / 'result.json').read_text())
        rows.append({'arm': arm, 'seed': s, 'fold': f, **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'tail', 'sd_ratio', 'bias')},
                     'base_mae': r['base_metrics']['mae'], 'base_ccc': r['base_metrics']['ccc'],
                     **{f'{x}_mae': m['per_dim'][x]['mae'] for x in DIMS},
                     **{f'{x}_ccc': m['per_dim'][x]['ccc'] for x in DIMS},
                     **{f'{x}_sd': m['per_dim'][x]['sd_ratio'] for x in DIMS}})
df = pd.DataFrame(rows)
df.to_csv(A / 'm1_report/PVAD_DEV3.csv', index=False)
cols = ['mae', 'ccc', 'pearson', 'srcc', 'r2', 'tail', 'sd_ratio', 'bias', 'base_mae', 'base_ccc']
print(df.groupby('arm')[cols].mean().round(6).to_string())
print('\nper unit MAE')
print(df.pivot_table(index=['seed', 'fold'], columns='arm', values='mae').round(6).to_string())

summ = {'means': df.groupby('arm')[cols].mean().round(8).to_dict(), 'n': df.groupby('arm').size().to_dict()}
piv = df.pivot_table(index=['seed', 'fold'], columns='arm', values='mae')
pc = df.pivot_table(index=['seed', 'fold'], columns='arm', values='ccc')
for a, b in (('PVAD', 'PCE'), ('PVAD', 'HDTM'), ('PCE', 'HDTM')):
    if a in piv.columns and b in piv.columns:
        dm = (piv[a] - piv[b]).dropna()
        dc = (pc[a] - pc[b]).dropna()
        summ[f'{a}_minus_{b}'] = {'n': int(len(dm)), 'per_unit': [float(x) for x in dm],
                                   'dmae': float(dm.mean()),
                                   'dmae_se': float(dm.std(ddof=1) / np.sqrt(len(dm))),
                                   'dccc': float(dc.mean()), 'wins': int((dm < 0).sum()),
                                   'losses': int((dm > 0).sum())}
# relation diagnostics
rel = []
for s, f in UNITS:
    lg = A / f'm1_hdt_gate/pretrain/pvad_s{s}_f{f}.log'
    if lg.is_file():
        for line in lg.read_text().splitlines():
            try:
                j = json.loads(line)
            except Exception:
                continue
            if 'rel' in j:
                rel.append({'unit': f's{s}f{f}', **j})
if rel:
    rdf = pd.DataFrame(rel)
    first = rdf.groupby('unit').first()
    last = rdf.groupby('unit').last()
    summ['relation_loss'] = {'first': first['rel'].round(4).to_dict(), 'last': last['rel'].round(4).to_dict(),
                             'first_VAD': first[['relV', 'relA', 'relD']].round(4).to_dict(),
                             'last_VAD': last[['relV', 'relA', 'relD']].round(4).to_dict()}
(A / 'm1_report/PVAD_DEV3.json').write_text(json.dumps(summ, indent=2) + '\n')
print(json.dumps({k: v for k, v in summ.items() if k != 'means'}, indent=2)[:2600])
