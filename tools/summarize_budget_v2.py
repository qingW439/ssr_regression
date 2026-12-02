#!/usr/bin/env python3
"""15-fold OOF summary for one or more frozen V2 budgets.

For every model arm and initialization this reports:
  * the 15 unit-fold metrics (3 seeds x 5 outer folds),
  * the 3 seed-level pooled OOF metrics (5 folds each, n=budget),
  * macro and V/A/D MAE, CCC, Pearson, SRCC, R2.

No model output is modified; the tool refuses incomplete matrices.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402

CANONICAL_BUDGETS = (500, 250, 1000)
DIMS = ('V', 'A', 'D')
MODELS = {
    'hs': 'H-S', 'hdtm': 'HDT-M', 'hdtd': 'HDT-D',
    'hu': 'H-U', 'pce': 'P-CE', 'rankup3d': 'RankUp-3D',
}
METRICS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean()
                 / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4),
            'ccc': ccc(y, p),
            'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 and y.std() > 1e-12 else 0.0,
            'srcc': float(spearmanr(p, y).statistic),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        }
    out = {k: float(np.mean([per[d][k] for d in DIMS])) for k in METRICS}
    out['per_dim'] = per
    return out


def load_unit(P, arm):
    d = P.student_dir(arm)
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        raise SystemExit(f'missing OOF for {P.budget}/{P.seed}/{P.fold}/{P.init_kind}/{arm}: {d}')
    rep = json.loads(rj.read_text())
    df = pd.read_parquet(oof)
    return rep, df


def summarize_budget(budget: int) -> dict:
    unit_rows, seed_rows = [], []
    model_rows = {}
    for arm, model in MODELS.items():
        for init in ('raw', 'uvr_v2'):
            for seed in range(3):
                frames = []
                for fold in range(5):
                    P = BudgetProtocol(budget, seed, fold, protocol='v2', init=init, target='gauss')
                    rep, df = load_unit(P, arm)
                    Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
                    Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
                    m = metrics(Y, Pm)
                    rec = {'model': model, 'arm': arm, 'init': init,
                           'budget': budget, 'seed': seed, 'fold': fold,
                           'n': int(len(df)),
                           **{k: m[k] for k in METRICS},
                           'n_params': rep.get('n_params')}
                    for d in DIMS:
                        for k in METRICS:
                            rec[f'{d}_{k}'] = m['per_dim'][d][k]
                    unit_rows.append(rec)
                    frames.append(df)
                seed_df = pd.concat(frames, ignore_index=True)
                if len(seed_df) != budget or not seed_df['id'].is_unique:
                    raise SystemExit(f'bad seed OOF {budget}/{init}/{arm}/s{seed}: '
                                     f'rows={len(seed_df)} unique={seed_df["id"].is_unique}')
                Y = seed_df[[f'y_{d}' for d in DIMS]].to_numpy(float)
                Pm = seed_df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
                m = metrics(Y, Pm)
                rec = {'model': model, 'arm': arm, 'init': init, 'budget': budget,
                       'seed': seed, 'n': int(len(seed_df)),
                       **{k: m[k] for k in METRICS}}
                for d in DIMS:
                    for k in METRICS:
                        rec[f'{d}_{k}'] = m['per_dim'][d][k]
                seed_rows.append(rec)
            # 15-unit mean and 3-seed-OOF mean
            u = pd.DataFrame([r for r in unit_rows if r['arm'] == arm and r['init'] == init])
            s = pd.DataFrame([r for r in seed_rows if r['arm'] == arm and r['init'] == init])
            summary = {'model': model, 'arm': arm, 'init': init, 'budget': budget,
                       'n_unit_folds': int(len(u)), 'n_seed_oof': int(len(s)),
                       'unit_fold_mean': {k: float(u[k].mean()) for k in METRICS},
                       'unit_fold_std': {k: float(u[k].std(ddof=1)) for k in METRICS},
                       'seed_oof_mean': {k: float(s[k].mean()) for k in METRICS},
                       'seed_oof_std': {k: float(s[k].std(ddof=1)) for k in METRICS},
                       'per_dim_unit_fold_mean': {
                           d: {k: float(u[f'{d}_{k}'].mean()) for k in METRICS} for d in DIMS},
                       'per_dim_seed_oof_mean': {
                           d: {k: float(s[f'{d}_{k}'].mean()) for k in METRICS} for d in DIMS}}
            model_rows.setdefault((model, arm), {})[init] = summary
    # model-level combined (both inits) based on unit means
    combined = []
    for arm, model in MODELS.items():
        u = pd.DataFrame([r for r in unit_rows if r['arm'] == arm])
        s = pd.DataFrame([r for r in seed_rows if r['arm'] == arm])
        rec = {'model': model, 'arm': arm, 'budget': budget, 'n_unit_folds': int(len(u)),
               'n_seed_oof': int(len(s)),
               'unit_fold_mean': {k: float(u[k].mean()) for k in METRICS},
               'seed_oof_mean': {k: float(s[k].mean()) for k in METRICS},
               'per_dim_unit_fold_mean': {d: {k: float(u[f'{d}_{k}'].mean()) for k in METRICS} for d in DIMS},
               'per_dim_seed_oof_mean': {d: {k: float(s[f'{d}_{k}'].mean()) for k in METRICS} for d in DIMS}}
        combined.append(rec)
    units = pd.DataFrame(unit_rows)
    seeds = pd.DataFrame(seed_rows)
    outdir = A / 'm1_v2_final/reports' / f'budget_{budget}'
    outdir.mkdir(parents=True, exist_ok=True)
    units.to_csv(outdir / 'OOF_UNITS.csv', index=False)
    seeds.to_csv(outdir / 'OOF_SEEDS.csv', index=False)
    by_init = []
    for (model, arm), per_init in model_rows.items():
        for init, rec in per_init.items():
            flat = {'model': model, 'arm': arm, 'init': init, 'budget': budget,
                    'n_unit_folds': rec['n_unit_folds'], 'n_seed_oof': rec['n_seed_oof']}
            for k in METRICS:
                flat[f'unit_fold_mean_{k}'] = rec['unit_fold_mean'][k]
                flat[f'unit_fold_std_{k}'] = rec['unit_fold_std'][k]
                flat[f'seed_oof_mean_{k}'] = rec['seed_oof_mean'][k]
                flat[f'seed_oof_std_{k}'] = rec['seed_oof_std'][k]
            for d in DIMS:
                for k in METRICS:
                    flat[f'{d}_unit_fold_mean_{k}'] = rec['per_dim_unit_fold_mean'][d][k]
                    flat[f'{d}_seed_oof_mean_{k}'] = rec['per_dim_seed_oof_mean'][d][k]
            by_init.append(flat)
    pd.DataFrame(by_init).to_csv(outdir / 'OOF_MODEL_SUMMARY.csv', index=False)
    result = {'budget': budget, 'status': 'PASS',
              'units': int(len(units)), 'seed_runs': int(len(seeds)),
              'models': combined, 'by_init': by_init,
              'files': {'units': str(outdir / 'OOF_UNITS.csv'),
                        'seeds': str(outdir / 'OOF_SEEDS.csv'),
                        'model_summary': str(outdir / 'OOF_MODEL_SUMMARY.csv')}}
    (A / 'm1_v2_final/audits').mkdir(parents=True, exist_ok=True)
    (A / 'm1_v2_final/audits' / f'summary_budget_{budget}.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    a = ap.parse_args()
    budgets = canonical_budgets(a.budgets)
    all_results = []
    for b in budgets:
        res = summarize_budget(b)
        all_results.append(res)
        print(json.dumps({'budget': b, 'status': res['status'],
                          'units': res['units'], 'seed_runs': res['seed_runs'],
                          'models': {r['model']: r['unit_fold_mean'] for r in res['models']}},
                         indent=2))
    combined = {'status': 'PASS', 'budgets': budgets, 'per_budget': all_results}
    (A / 'm1_v2_final/audits' / 'OOF_ALL_BUDGETS.json').write_text(json.dumps(combined, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
