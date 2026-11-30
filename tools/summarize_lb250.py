#!/usr/bin/env python3
"""Summarize the LB250 dev experiment (teachers + H-S / HDT-M / P-CE students)."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
RUN = A / 'm1_lb250'
DIMS = ('V', 'A', 'D')
UNITS = [(0, 1), (1, 2), (2, 3)]
MODELS = {'hs': 'H-S', 'hdtm': 'HDT-M', 'pce': 'P-CE', 'rankup3d': 'RankUp-3D'}


def ccc(y, p):
    return float(2 * ((y - y.mean()) * (p - p.mean())).mean()
                 / (y.var() + p.var() + (y.mean() - p.mean()) ** 2 + 1e-12))


def teacher_table():
    rows = []
    for s, f in UNITS:
        for j in range(4):
            p = RUN / f'teachers/B_s{s}_f{f}_j{j}.npz'
            if not p.is_file():
                continue
            z = np.load(p, allow_pickle=True)
            y = z['hold_y']
            for dec in ('hold_pred', 'hold_pred_corrected'):
                pr = z[dec]
                rec = {'unit': f's{s}f{f}', 'seed': s, 'fold': f, 'teacher': j, 'decode': dec,
                       'mae': float(np.abs(pr - y).mean() * 4), 'ccc': float(np.mean([ccc(y[:, i], pr[:, i]) for i in range(3)])),
                       'sd_ratio': float(np.mean([pr[:, i].std() / (y[:, i].std() + 1e-12) for i in range(3)]))}
                for i, d in enumerate(DIMS):
                    rec[f'{d}_mae'] = float(np.abs(pr[:, i] - y[:, i]).mean() * 4)
                rows.append(rec)
    return pd.DataFrame(rows)


def student_table():
    rows = []
    for arm in MODELS:
        for s, f in UNITS:
            p = RUN / f'students/{arm}_s{s}_f{f}/result.json'
            if not p.is_file():
                continue
            rep = json.loads(p.read_text())
            m = rep['metrics']
            rec = {'model': MODELS[arm], 'arm': arm, 'unit': f's{s}f{f}', 'seed': s, 'fold': f,
                   'mae': m['mae'], 'ccc': m['ccc'], 'pearson': m['pearson'], 'srcc': m['srcc'], 'r2': m['r2'],
                   'sd_ratio': m.get('sd_ratio'), 'bias': m.get('bias'), 'tail_mae': m.get('tail_mae'),
                   'n_params': rep.get('n_params')}
            for d in DIMS:
                rec[f'{d}_mae'] = m['per_dim'][d]['mae']
                rec[f'{d}_ccc'] = m['per_dim'][d]['ccc']
                rec[f'{d}_srcc'] = m['per_dim'][d].get('srcc')
            rows.append(rec)
    return pd.DataFrame(rows)


def cost_table():
    log = RUN / 'dev_queue.log'
    rows = []
    if log.is_file():
        for line in log.read_text().splitlines():
            m = re.search(r'DONE (teacher|fused|hs|hdtm|pce|pretrain) s(\d) f(\d)(?: j(\d))? (\d+)s', line)
            if m:
                rows.append({'stage': m.group(1), 'unit': f's{m.group(2)}f{m.group(3)}',
                             'teacher': int(m.group(4)) if m.group(4) else None, 'sec': int(m.group(5))})
    return pd.DataFrame(rows)


def paired(df):
    rows = []
    names = {'H-S': 'hs', 'HDT-M': 'hdtm', 'P-CE': 'pce', 'RankUp-3D': 'rankup3d'}
    for base in ('H-S',):
        for cand in ('HDT-M', 'P-CE', 'RankUp-3D'):
            if base not in set(df['model']) or cand not in set(df['model']):
                continue
            for unit in [f's{s}f{f}' for s, f in UNITS]:
                a = df[(df['model'] == base) & (df['unit'] == unit)]
                b = df[(df['model'] == cand) & (df['unit'] == unit)]
                if len(a) == 0 or len(b) == 0:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                rec = {'comparison': f'{cand} - {base}', 'unit': unit,
                       'd_mae': b['mae'] - a['mae'], 'd_ccc': b['ccc'] - a['ccc'],
                       'd_srcc': b['srcc'] - a['srcc'], 'd_r2': b['r2'] - a['r2']}
                for d in DIMS:
                    rec[f'd_{d}_mae'] = b[f'{d}_mae'] - a[f'{d}_mae']
                rows.append(rec)
    for unit in [f's{s}f{f}' for s, f in UNITS]:
        a = df[(df['model'] == 'HDT-M') & (df['unit'] == unit)]
        b = df[(df['model'] == 'P-CE') & (df['unit'] == unit)]
        if len(a) and len(b):
            a, b = a.iloc[0], b.iloc[0]
            rows.append({'comparison': 'P-CE - HDT-M', 'unit': unit, 'd_mae': b['mae'] - a['mae'],
                         'd_ccc': b['ccc'] - a['ccc'], 'd_srcc': b['srcc'] - a['srcc'], 'd_r2': b['r2'] - a['r2'],
                         **{f'd_{d}_mae': b[f'{d}_mae'] - a[f'{d}_mae'] for d in DIMS}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=A / 'm1_report')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = teacher_table()
    s = student_table()
    c = cost_table()
    if len(t):
        t.to_csv(a.out / 'LB250_TEACHERS.csv', index=False)
        agg = t[t['decode'] == 'hold_pred_corrected'].groupby('unit')[['mae', 'ccc', 'sd_ratio']].mean().round(6)
        print('TEACHERS (corrected decode)\n', agg.to_string())
    if len(s):
        s.to_csv(a.out / 'LB250_STUDENTS.csv', index=False)
        print('\nSTUDENTS\n',
              s.groupby('model')[['mae', 'ccc', 'pearson', 'srcc', 'r2']].mean().round(6).to_string())
        p = paired(s)
        p.to_csv(a.out / 'LB250_PAIRED.csv', index=False)
        mean = p.groupby('comparison')[['d_mae', 'd_ccc', 'd_srcc', 'd_r2']].mean().round(6)
        print('\nPAIRED (mean over dev units)\n', mean.to_string())
        sd = p.groupby('comparison')[['d_mae', 'd_ccc']].std().round(6)
        print('\nPAIRED SD\n', sd.to_string())
    if len(c):
        c.to_csv(a.out / 'LB250_COST.csv', index=False)
        print('\nCOST (sec, total per stage)\n', c.groupby('stage')['sec'].agg(['count', 'sum', 'mean']).round(1).to_string())


if __name__ == '__main__':
    main()
