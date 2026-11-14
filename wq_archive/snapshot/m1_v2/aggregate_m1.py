#!/usr/bin/env python3
"""Aggregate M1-v2 arm results and paired comparisons against frozen R and off-U."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path('/root/autodl-tmp/rankup_project')
DIMS = ('V','A','D')


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2]); tail = (y < q[0]) | (y > q[3])
        per[d] = {
            'mae': float(np.abs(x-y).mean()*4),
            'pearson': float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
            'ccc': float(2*((x-x.mean())*(y-y.mean())).mean()/(x.var()+y.var()+(x.mean()-y.mean())**2+1e-12)),
            'r2': float(1-((y-x)**2).sum()/((y-y.mean())**2).sum()),
            'srcc': float(spearmanr(x, y).statistic),
            'sd_ratio': float(x.std()/(y.std()+1e-12)),
            'bias': float((x-y).mean()*4),
            'mid_mae': float(np.abs(x[mid]-y[mid]).mean()*4),
            'tail_mae': float(np.abs(x[tail]-y[tail]).mean()*4),
        }
    return {'mae': float(np.mean([v['mae'] for v in per.values()])),
            'ccc': float(np.mean([v['ccc'] for v in per.values()])),
            'r2': float(np.mean([v['r2'] for v in per.values()])),
            'pearson': float(np.mean([v['pearson'] for v in per.values()])),
            'srcc': float(np.mean([v['srcc'] for v in per.values()])),
            'sd_ratio': float(np.mean([v['sd_ratio'] for v in per.values()])),
            'bias': float(np.mean([v['bias'] for v in per.values()])),
            'mid_mae': float(np.mean([v['mid_mae'] for v in per.values()])),
            'tail_mae': float(np.mean([v['tail_mae'] for v in per.values()])),
            'per_dim': per}


def baseline(seed, fold, use_base=False):
    if use_base:
        p = ROOT/f'Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1_v2/off_b3v2_seed{seed}_fold{fold}/sup_predictions.parquet'
        d = pd.read_parquet(p)
        return d[['id']].assign(y_V=d.y_V, y_A=d.y_A, y_D=d.y_D,
                                p_V=d.p_V, p_A=d.p_A, p_D=d.p_D)
    p = ROOT/f'Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1_v2/off_b3v2_seed{seed}_fold{fold}/sup96/oof_predictions.parquet'
    d = pd.read_parquet(p)
    return d[['id']].assign(y_V=d.y_V, y_A=d.y_A, y_D=d.y_D,
                            p_V=d.raw_V, p_A=d.raw_A, p_D=d.raw_D)


def arm_df(seed, fold, arm, use_base=False):
    if arm == 'R':
        return baseline(seed, fold, use_base)
    p = ROOT/f'm1_v2_runs/m1/{arm}_s{seed}_f{fold}/oof_predictions.parquet'
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    pre = 'base' if use_base else 'raw'
    return d[['id']].assign(y_V=d.y_V, y_A=d.y_A, y_D=d.y_D,
                            p_V=d[f'{pre}_V'], p_A=d[f'{pre}_A'], p_D=d[f'{pre}_D'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--folds', default='0,1')
    ap.add_argument('--arms', default='R,off,raw,direct,graph,perm')
    ap.add_argument('--use-base', action='store_true', help='use pre-readout base predictions')
    ap.add_argument('--out', type=Path, default=ROOT/'m1_v2_assets/aggregate.json')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')]
    folds = [int(x) for x in a.folds.split(',')]
    arms = a.arms.split(',')
    rows, merged = [], {}
    for arm in arms:
        for seed in seeds:
            parts = []
            for fold in folds:
                d = arm_df(seed, fold, arm, a.use_base)
                if d is None:
                    print('MISSING', arm, seed, fold); continue
                Y = d[['y_V','y_A','y_D']].to_numpy(); P = d[['p_V','p_A','p_D']].to_numpy()
                m = metrics(Y, P)
                rows.append({'arm': arm, 'seed': seed, 'fold': fold, **{k: m[k] for k in
                             ('mae','ccc','r2','pearson','srcc','sd_ratio','bias','mid_mae','tail_mae')}})
                parts.append(d)
            if parts:
                dd = pd.concat(parts).sort_values('id').reset_index(drop=True)
                Y = dd[['y_V','y_A','y_D']].to_numpy(); P = dd[['p_V','p_A','p_D']].to_numpy()
                merged[(arm, seed)] = (metrics(Y, P), dd)
    out = {'config': vars(a), 'units': rows, 'merged': {}, 'paired': {}}
    for (arm, seed), (m, dd) in merged.items():
        out['merged'][f'{arm}_s{seed}'] = {k: m[k] for k in ('mae','ccc','r2','pearson','srcc','sd_ratio','bias','mid_mae','tail_mae')}
        out['merged'][f'{arm}_s{seed}']['per_dim'] = m['per_dim']
    # paired per-seed deltas (merged IDs)
    for seed in seeds:
        for arm in arms:
            if (arm, seed) not in merged or ('R', seed) not in merged:
                continue
            d1 = merged[(arm, seed)][1].set_index('id')
            d0 = merged[('R', seed)][1].set_index('id')
            ids = d1.index.intersection(d0.index)
            e1 = np.abs(d1.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d1.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
            e0 = np.abs(d0.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d0.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
            out['paired'][f'{arm}_vs_R_s{seed}'] = {'delta': float((e1.mean()-e0.mean())*4),
                                                     'wins': int((e1 < e0).sum()), 'n': len(ids)}
        if ('off', seed) in merged:
            d0 = merged[('off', seed)][1].set_index('id')
            for arm in arms:
                if arm in ('off','R') or (arm, seed) not in merged: continue
                d1 = merged[(arm, seed)][1].set_index('id')
                ids = d1.index.intersection(d0.index)
                e1 = np.abs(d1.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d1.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
                e0 = np.abs(d0.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d0.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
                out['paired'][f'{arm}_vs_off_s{seed}'] = {'delta': float((e1.mean()-e0.mean())*4),
                                                           'wins': int((e1 < e0).sum()), 'n': len(ids)}
    # per-fold paired deltas (fold-level, same 100 IDs)
    out['paired_fold'] = {}
    for arm in arms:
        for seed in seeds:
            for fold in folds:
                d1 = arm_df(seed, fold, arm, a.use_base)
                d0 = arm_df(seed, fold, 'R', a.use_base)
                if d1 is None or d0 is None:
                    continue
                d1 = d1.set_index('id'); d0 = d0.set_index('id')
                ids = d1.index.intersection(d0.index)
                e1 = np.abs(d1.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d1.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
                e0 = np.abs(d0.loc[ids, ['p_V','p_A','p_D']].to_numpy() - d0.loc[ids, ['y_V','y_A','y_D']].to_numpy()).mean(1)
                out['paired_fold'][f'{arm}_vs_R_s{seed}_f{fold}'] = {
                    'delta': float((e1.mean()-e0.mean())*4),
                    'wins': int((e1 < e0).sum()), 'n': len(ids)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=str) + '\n')
    pd.DataFrame(rows).to_csv(a.out.with_suffix('.csv'), index=False)
    # print table
    df = pd.DataFrame(rows)
    if len(df):
        print(df.pivot_table(index='arm', columns='fold', values='mae', aggfunc='mean').round(6).to_string())
    print(json.dumps(out['paired'], indent=1))
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
