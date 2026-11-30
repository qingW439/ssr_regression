#!/usr/bin/env python3
"""Stage 3: GGL vs GGG teacher comparison (per dimension, same holdouts)."""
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


rows = []
for s, f in UNITS:
    for j in range(4):
        g = np.load(A / f'm1_hdt_gate/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
        gg = np.load(A / f'm1_hdt_gate/teachers_targets/ggl_s{s}_f{f}_j{j}.npz', allow_pickle=True)
        y = g['hold_y']
        for mode, pred in (('GGG', g['hold_pred']), ('GGL', gg['hold_pred'])):
            for i, d in enumerate(DIMS):
                yi, pi = y[:, i], pred[:, i]
                rows.append({'seed': s, 'fold': f, 'j': j, 'mode': mode, 'dim': d,
                             'mae': float(np.abs(pi - yi).mean() * 4), 'ccc': ccc(yi, pi),
                             'sd': float(pi.std() / yi.std()), 'bias': float((pi - yi).mean() * 4)})
df = pd.DataFrame(rows)
df.to_csv(A / 'm1_report/GGL_TEACHER.csv', index=False)
print(df.groupby(['mode', 'dim'])[['mae', 'ccc', 'sd', 'bias']].mean().round(5).to_string())
print('\nmacro')
print(df.groupby('mode')[['mae', 'ccc']].mean().round(5).to_string())
print('\nper-unit macro MAE')
print(df.groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0).round(5).to_string())
out = {}
for d in DIMS:
    sub = df[df.dim == d].groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0)
    cc = df[df.dim == d].groupby(['mode', 'seed', 'fold'])['ccc'].mean().unstack(0)
    out[d] = {'dmae_ggl_minus_ggg': [float(x) for x in (sub['GGL'] - sub['GGG'])],
              'dccc': [float(x) for x in (cc['GGL'] - cc['GGG'])], 'units': [f's{s}f{f}' for s, f in UNITS]}
    print(f'{d}: dMAE {np.round(out[d]["dmae_ggl_minus_ggg"], 5).tolist()} dCCC {np.round(out[d]["dccc"], 5).tolist()}')
(A / 'm1_report/GGL_TEACHER.json').write_text(json.dumps(out, indent=2) + '\n')
