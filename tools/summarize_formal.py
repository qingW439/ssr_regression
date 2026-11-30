#!/usr/bin/env python3
"""Formal 15-fold LB250 summary: per fold, per seed full-OOF, paired deltas, cost."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
RUN = A / 'm1_lb250'
DIMS = ('V', 'A', 'D')
MODELS = {'hs': 'H-S', 'hdtm': 'HDT-M', 'pce': 'P-CE', 'rankup3d': 'RankUp-3D-adapt'}
UNITS = [(s, f) for s in range(3) for f in range(5)]


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2])
        tail = (y < q[0]) | (y > q[3])
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4),
            'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                         / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
            'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
            'srcc': float(spearmanr(p, y).statistic),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'sd_ratio': float(p.std() / (y.std() + 1e-12)),
            'bias': float((p - y).mean() * 4),
            'mid_mae': float(np.abs(p[mid] - y[mid]).mean() * 4),
            'tail_mae': float(np.abs(p[tail] - y[tail]).mean() * 4),
        }
    out = {k: float(np.mean([per[d][k] for d in DIMS]))
           for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias', 'mid_mae', 'tail_mae')}
    out['per_dim'] = per
    return out


def load(arm, s, f):
    d = RUN / f'students/{arm}_s{s}_f{f}'
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        return None
    rep = json.loads(rj.read_text())
    df = pd.read_parquet(oof)
    return rep, df


def unit_table():
    rows = []
    for arm in MODELS:
        for s, f in UNITS:
            got = load(arm, s, f)
            if got is None:
                continue
            rep, df = got
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            m = metrics(Y, P)
            rec = {'model': MODELS[arm], 'arm': arm, 'seed': s, 'fold': f, 'unit': f's{s}f{f}',
                   **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias', 'mid_mae', 'tail_mae')}}
            for d in DIMS:
                rec[f'{d}_mae'] = m['per_dim'][d]['mae']
                rec[f'{d}_ccc'] = m['per_dim'][d]['ccc']
                rec[f'{d}_srcc'] = m['per_dim'][d]['srcc']
            rec['n_params'] = rep.get('n_params')
            rows.append(rec)
    return pd.DataFrame(rows)


def seed_table():
    rows = []
    for arm in MODELS:
        for s in range(3):
            frames = []
            for f in range(5):
                got = load(arm, s, f)
                if got is None:
                    continue
                frames.append(got[1])
            if len(frames) != 5:
                continue
            df = pd.concat(frames, ignore_index=True)
            if len(df) != 250 or not df['id'].is_unique:
                print('WARN bad seed OOF', arm, s, len(df))
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            P = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            m = metrics(Y, P)
            rec = {'model': MODELS[arm], 'arm': arm, 'seed': s,
                   **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'sd_ratio', 'bias', 'mid_mae', 'tail_mae')}}
            for d in DIMS:
                rec[f'{d}_mae'] = m['per_dim'][d]['mae']
                rec[f'{d}_ccc'] = m['per_dim'][d]['ccc']
                rec[f'{d}_srcc'] = m['per_dim'][d]['srcc']
            rows.append(rec)
    return pd.DataFrame(rows)


def paired(units, seeds):
    rows = []
    pairs = [('HDT-M', 'H-S'), ('P-CE', 'H-S'), ('P-CE', 'HDT-M'), ('RankUp-3D-adapt', 'H-S')]
    for cand, base in pairs:
        for _, r in units[units['model'] == cand].iterrows():
            b = units[(units['model'] == base) & (units['unit'] == r['unit'])]
            if len(b) != 1:
                continue
            b = b.iloc[0]
            rec = {'comparison': f'{cand} - {base}', 'unit': r['unit'], 'seed': r['seed'], 'fold': r['fold'],
                   'd_mae': r['mae'] - b['mae'], 'd_ccc': r['ccc'] - b['ccc'],
                   'd_srcc': r['srcc'] - b['srcc'], 'd_r2': r['r2'] - b['r2']}
            for d in DIMS:
                rec[f'd_{d}_mae'] = r[f'{d}_mae'] - b[f'{d}_mae']
            rows.append(rec)
    pf = pd.DataFrame(rows)
    rows = []
    if len(seeds) and 'model' in seeds.columns:
        for cand, base in pairs:
            for _, r in seeds[seeds['model'] == cand].iterrows():
                b = seeds[(seeds['model'] == base) & (seeds['seed'] == r['seed'])]
                if len(b) != 1:
                    continue
                b = b.iloc[0]
                rec = {'comparison': f'{cand} - {base}', 'seed': int(r['seed']),
                       'd_mae': r['mae'] - b['mae'], 'd_ccc': r['ccc'] - b['ccc'],
                       'd_srcc': r['srcc'] - b['srcc'], 'd_r2': r['r2'] - b['r2']}
                for d in DIMS:
                    rec[f'd_{d}_mae'] = r[f'{d}_mae'] - b[f'{d}_mae']
                rows.append(rec)
    return pf, pd.DataFrame(rows)


def teacher_table():
    rows = []
    for s, f in UNITS:
        for j in range(4):
            p = RUN / f'teachers/B_s{s}_f{f}_j{j}.npz'
            if not p.is_file():
                continue
            z = np.load(p, allow_pickle=True)
            y, pred = z['hold_y'], z['hold_pred']
            m = metrics(y, pred)
            rows.append({'unit': f's{s}f{f}', 'seed': s, 'fold': f, 'teacher': j,
                         **{k: m[k] for k in ('mae', 'ccc', 'srcc')}})
    return pd.DataFrame(rows)


def cost_table():
    log = RUN / 'formal_queue.log'
    rows = []
    if log.is_file():
        for line in log.read_text().splitlines():
            m = re.search(r'DONE (teacher|fused|hs|hdtm|pce|pretrain|rankup3d) s(\d) f(\d)(?: j(\d))? (\d+)s', line)
            if m:
                rows.append({'stage': m.group(1), 'unit': f's{m.group(2)}f{m.group(3)}',
                             'teacher': int(m.group(4)) if m.group(4) else None, 'sec': int(m.group(5))})
    return pd.DataFrame(rows)


def main():
    global RUN, UNITS
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=A / 'm1_report')
    ap.add_argument('--budget', type=int, default=250, choices=(250, 1000))
    ap.add_argument('--units', default='all', choices=('all', 'dev'))
    a = ap.parse_args()
    RUN = A / f'm1_lb{a.budget}'
    UNITS = [(s, f) for s in range(3) for f in range(5)] if a.units == 'all' else [(0, 1), (1, 2), (2, 3)]
    prefix = f'FORMAL_LB{a.budget}'
    a.out.mkdir(parents=True, exist_ok=True)
    units = unit_table()
    seeds = seed_table()
    teachers = teacher_table()
    costs = cost_table()
    pf, ps = paired(units, seeds)
    units.to_csv(a.out / f'{prefix}_UNITS.csv', index=False)
    seeds.to_csv(a.out / f'{prefix}_SEEDS.csv', index=False)
    if len(pf):
        pf.to_csv(a.out / f'{prefix}_PAIRED_FOLDS.csv', index=False)
        ps.to_csv(a.out / f'{prefix}_PAIRED_SEEDS.csv', index=False)
    if len(teachers):
        teachers.to_csv(a.out / f'{prefix}_TEACHERS.csv', index=False)
    if len(costs):
        costs.to_csv(a.out / f'{prefix}_COST.csv', index=False)

    summary = {'n_units': int(units['unit'].nunique()) if len(units) else 0,
               'n_units_by_model': {m: int((units['model'] == m).sum()) for m in MODELS.values()},
               'fold_mean': {}, 'seed_oof_mean': {}}
    if len(units):
        summary['fold_mean'] = units.groupby('model')[['mae', 'ccc', 'pearson', 'srcc', 'r2']].mean().round(6).to_dict('index')
    if len(seeds):
        summary['seed_oof_mean'] = seeds.groupby('model')[['mae', 'ccc', 'pearson', 'srcc', 'r2']].mean().round(6).to_dict('index')
    if len(pf):
        summary['paired_fold_mean'] = pf.groupby('comparison')[['d_mae', 'd_ccc', 'd_srcc', 'd_r2']].mean().round(6).to_dict('index')
        summary['paired_fold_std'] = pf.groupby('comparison')[['d_mae', 'd_ccc']].std().round(6).to_dict('index')
    if len(ps):
        summary['paired_seed_mean'] = ps.groupby('comparison')[['d_mae', 'd_ccc', 'd_srcc', 'd_r2']].mean().round(6).to_dict('index')
    if len(teachers):
        summary['teacher_fold_mean'] = teachers[['mae', 'ccc', 'srcc']].mean().round(6).to_dict()
    if len(costs):
        summary['cost_by_stage'] = costs.groupby('stage')['sec'].agg(['count', 'sum', 'mean']).round(1).to_dict('index')
    (a.out / f'{prefix}_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
