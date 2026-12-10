#!/usr/bin/env python3
"""Final main-comparison aggregation for the WQ first-innovation paper.

Models: Supervised-MLP, AAN, Mean Teacher, RankUp+RDA-UVR, HPL-UVR, SSR-RCUS-UVR, H-S, HDT-M.
Reads acceptance-gated units; per-seed concat 5 folds -> metrics; 3-seed Mean+-Std(ddof=1).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
NS = A / 'm1_clean_final'
REPO = A / 'ssr_compare'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol

DIMS = ('V', 'A', 'D')
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)

MODELS = [
    ('supervised_mlp', 'Supervised-MLP', 'matched'),
    ('aan', 'AAN', 'external'),
    ('mean_teacher', 'Mean Teacher', 'matched'),
    ('rankup_rda_uvr', 'RankUp+RDA-UVR', 'matched'),
    ('hpl', 'HPL-UVR', 'internal_hpl'),
    ('rcus_uvr', 'SSR-RCUS-UVR', 'matched'),
    ('hs', 'H-S', 'internal'),
    ('hdtm', 'HDT-M', 'internal'),
]


def unit_dir(key, fam, b, s, f):
    if fam == 'matched':
        return A / 'matched' / 'formal' / f'lb{b}' / key / f'{key}_b{b}_s{s}_f{f}'
    if fam == 'internal':
        return NS / f'formal/lb{b}/init-uvr_clean/target-gauss/students/{key}_s{s}_f{f}'
    if fam == 'internal_hpl':
        return NS / f'formal/lb{b}/init-uvr_clean/target-gauss/students/hpl_s{s}_f{f}'
    if fam == 'external':
        return NS / f'external/formal/{key}/{key}_b{b}_s{s}_f{f}'
    raise ValueError(fam)


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
            'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
            'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        }
    return {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}, per


def load_unit(key, fam, b, s, f):
    d = unit_dir(key, fam, b, s, f)
    o = d / 'oof_predictions.parquet'
    r = d / 'result.json'
    if not o.is_file():
        return None, 'missing_oof'
    df = pd.read_parquet(o)
    df['id'] = df['id'].astype(str)
    if 'raw_V' in df.columns:
        df = df.rename(columns={'raw_V': 'p_V', 'raw_A': 'p_A', 'raw_D': 'p_D'})
    need = ['id', 'y_V', 'y_A', 'y_D', 'p_V', 'p_A', 'p_D']
    if any(c not in df.columns for c in need):
        return None, 'missing_cols'
    rep = json.loads(r.read_text()) if r.is_file() else {}
    if not rep.get('metrics'):
        return None, 'no_metrics'
    hold = set(BudgetProtocol(b, s, f).outer_hold_ids())
    if set(df['id']) != hold:
        return None, 'gold_mismatch'
    base_cols = [f'base_{d}' for d in DIMS]
    return df[need + [c for c in base_cols if c in df.columns]].copy(), 'ok'


def seed_metrics(key, fam, b, s, which='final'):
    frames = []
    for f in FOLDS:
        df, why = load_unit(key, fam, b, s, f)
        if df is None:
            return None, why
        if which == 'base' and not all(f'base_{d}' in df.columns for d in DIMS):
            return None, 'no_base'
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    prefix = 'base' if which == 'base' else 'p'
    m = metrics(combined[[f'y_{d}' for d in DIMS]].to_numpy(float),
                combined[[f'{prefix}_{d}' for d in DIMS]].to_numpy(float))
    return m, 'ok'


def summarize(which='final'):
    rows, gaps = [], []
    for key, name, fam in MODELS:
        for b in BUDGETS:
            macros, perdims = [], []
            ok = True
            for s in SEEDS:
                m, why = seed_metrics(key, fam, b, s, which)
                if m is None:
                    ok = False
                    gaps.append({'model': name, 'budget': b, 'seed': s, 'reason': why})
                    break
                macros.append(m[0]); perdims.append(m[1])
            if not ok:
                continue
            rec = {'model': key, 'name': name, 'family': fam, 'budget': b, 'which': which, 'n_seeds': 3,
                   'n_readout_weights': sum((unit_dir(key, fam, b, seed, fold) / 'readout.pth').is_file()
                                            for seed in SEEDS for fold in FOLDS)}
            for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2'):
                vals = [m[k] for m in macros]
                rec[f'{k}_mean'] = float(np.mean(vals)); rec[f'{k}_sd'] = float(np.std(vals, ddof=1))
            for d in DIMS:
                for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2'):
                    vals = [p[d][k] for p in perdims]
                    rec[f'{d}_{k}_mean'] = float(np.mean(vals)); rec[f'{d}_{k}_sd'] = float(np.std(vals, ddof=1))
            rows.append(rec)
    return rows, gaps


def main(out_dir=None):
    OUT = Path(out_dir) if out_dir is not None else A / 'matched' / 'reports'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, gaps = summarize('final')
    rb, gaps_b = summarize('base')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'main_comparison.csv', index=False, encoding='utf-8-sig')
    df[df.budget.isin((250, 500))].to_csv(OUT / 'main_comparison_250_500.csv', index=False, encoding='utf-8-sig')
    base_df = pd.DataFrame(rb)
    base_df.to_csv(OUT / 'main_comparison_base.csv', index=False, encoding='utf-8-sig')
    base_df[base_df.budget.isin((250, 500))].to_csv(OUT / 'main_comparison_base_250_500.csv', index=False, encoding='utf-8-sig')
    if not df.empty and not base_df.empty:
        keys = ['model', 'budget']
        value_cols = [c for c in df if c.endswith('_mean')]
        paired = df[keys + value_cols].merge(base_df[keys + value_cols], on=keys, suffixes=('_readout', '_base'))
        delta = paired[keys].copy()
        for c in value_cols:
            delta[c] = paired[f'{c}_readout'] - paired[f'{c}_base']
        delta.to_csv(OUT / 'main_comparison_delta.csv', index=False, encoding='utf-8-sig')
        delta[delta.budget.isin((250, 500))].to_csv(OUT / 'main_comparison_delta_250_500.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(gaps).to_csv(OUT / 'main_comparison_gaps.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(gaps_b).to_csv(OUT / 'main_comparison_base_gaps.csv', index=False, encoding='utf-8-sig')
    print('rows', len(df), 'gaps', len(gaps))
    if len(df):
        print(df[['name', 'budget', 'mae_mean', 'mae_sd', 'ccc_mean', 'srcc_mean', 'r2_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
