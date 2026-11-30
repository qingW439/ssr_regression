#!/usr/bin/env python3
"""Compare the 500-label and 250-label dev3 results on the same three units."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
UNITS = [(0, 1), (1, 2), (2, 3)]
DIMS = ('V', 'A', 'D')
MODELS = [
    ('H-S', A / 'm1_hist_runs', A / 'm1_lb250/students'),
    ('HDT-M', A / 'm1_hdt_runs', A / 'm1_lb250/students'),
    ('P-CE', A / 'm1_hdt_runs', A / 'm1_lb250/students'),
]
ARMS = {'H-S': 'hs', 'HDT-M': 'hdtm', 'P-CE': 'pce'}


def load(root, arm, s, f):
    p = root / f'{arm}_s{s}_f{f}' / 'result.json'
    if not p.is_file():
        return None
    return json.loads(p.read_text())['metrics']


rows = []
for name, root500, root250 in MODELS:
    arm = ARMS[name]
    for s, f in UNITS:
        m500 = load(root500, arm, s, f)
        m250 = load(root250, arm, s, f)
        if not m500 or not m250:
            print('MISSING', name, s, f, bool(m500), bool(m250))
            continue
        rec = {'model': name, 'unit': f's{s}f{f}',
               'mae500': m500['mae'], 'mae250': m250['mae'], 'd_mae': m250['mae'] - m500['mae'],
               'ccc500': m500['ccc'], 'ccc250': m250['ccc'], 'd_ccc': m250['ccc'] - m500['ccc'],
               'srcc500': m500['srcc'], 'srcc250': m250['srcc'],
               'r2_500': m500['r2'], 'r2_250': m250['r2']}
        for d in DIMS:
            rec[f'{d}_mae500'] = m500['per_dim'][d]['mae']
            rec[f'{d}_mae250'] = m250['per_dim'][d]['mae']
            rec[f'{d}_dmae'] = m250['per_dim'][d]['mae'] - m500['per_dim'][d]['mae']
        rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv(A / 'm1_report/LB500_VS_LB250.csv', index=False)
agg = df.groupby('model')[['mae500', 'mae250', 'd_mae', 'ccc500', 'ccc250', 'd_ccc', 'srcc500', 'srcc250']].mean().round(6)
print(agg.to_string())
print()
print(df.groupby('model')[[f'{d}_mae500' for d in DIMS] + [f'{d}_mae250' for d in DIMS]].mean().round(6).to_string())

print('\n500 teachers (expectation decode):')
r = []
for s, f in UNITS:
    vals = []
    for j in range(4):
        z = np.load(A / f'm1_hdt_gate/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
        vals.append(float(np.abs(z['hold_pred'] - z['hold_y']).mean() * 4))
    r.append(vals)
    print(f's{s}f{f}', [round(v, 4) for v in vals], 'mean', round(float(np.mean(vals)), 4))
print('macro', round(float(np.mean(r)), 6))

print('\n250 teachers (expectation decode):')
r = []
for s, f in UNITS:
    vals = []
    for j in range(4):
        z = np.load(A / f'm1_lb250/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
        vals.append(float(np.abs(z['hold_pred'] - z['hold_y']).mean() * 4))
    r.append(vals)
    print(f's{s}f{f}', [round(v, 4) for v in vals], 'mean', round(float(np.mean(vals)), 4))
print('macro', round(float(np.mean(r)), 6))
