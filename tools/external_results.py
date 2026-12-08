#!/usr/bin/env python3
"""Unified OOF/result reading and metric interface for internal + external models.

Read-only: never writes over formal OOF or weights.
Internal OOF uses raw_V/A/D; external OOF uses p_V/A/D.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
NS = A / 'm1_clean_final'
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402

DIMS = ('V', 'A', 'D')
INTERNAL = [('hs', 'H-S'), ('hdtm', 'HDT-M'), ('pce', 'P-CE'), ('hu', 'H-U'), ('ths', 'T-HS'), ('hdtd', 'HDT-D')]
EXTERNAL = [('roberta_vad', 'RoBERTa-VAD'), ('aan', 'AAN'), ('rankup', 'RankUp'),
            ('rankup_rda', 'RankUp+RDA'), ('hpl', 'HPL'), ('rcus', 'SSR-RCUS')]
ALL = [(k, n, 'internal') for k, n in INTERNAL] + [(k, n, 'external') for k, n in EXTERNAL]
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def unit_dir(key, budget, seed, fold):
    if key in dict(INTERNAL):
        return NS / f'formal/lb{budget}/init-uvr_clean/target-gauss/students/{key}_s{seed}_f{fold}'
    return NS / f'external/formal/{key}/{key}_b{budget}_s{seed}_f{fold}'


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics_from_df(df):
    Y = df[['y_V', 'y_A', 'y_D']].to_numpy(float)
    P = df[['p_V', 'p_A', 'p_D']].to_numpy(float)
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
            'pearson': float(np.corrcoef(p, y)[0, 1]),
            'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
            'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'bias': float((p.mean() - y.mean()) * 4),
            'sd_ratio': float(p.std(ddof=0) / (y.std(ddof=0) + 1e-12)),
        }
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'bias', 'sd_ratio')}
    return {'macro': macro, 'per_dim': per, 'n': len(df)}


def load_unit(key, budget, seed, fold):
    """Return a normalized DataFrame or None; read-only."""
    d = unit_dir(key, budget, seed, fold)
    o = d / 'oof_predictions.parquet'
    r = d / 'result.json'
    if not o.is_file():
        return None
    df = pd.read_parquet(o)
    df['id'] = df['id'].astype(str)
    if 'raw_V' in df.columns:
        df = df.rename(columns={'raw_V': 'p_V', 'raw_A': 'p_A', 'raw_D': 'p_D'})
    need = ['id', 'y_V', 'y_A', 'y_D', 'p_V', 'p_A', 'p_D']
    for c in need:
        if c not in df.columns:
            return None
    rep = json.loads(r.read_text()) if r.is_file() else {}
    return {'df': df[need].copy(), 'result': rep, 'dir': d}


def result_macro(rep):
    m = rep.get('metrics', {})
    if 'macro' in m:
        return m['macro']
    return m


def unit_record(key, name, family, budget, seed, fold):
    u = load_unit(key, budget, seed, fold)
    if u is None:
        return None
    df, rep, d = u['df'], u['result'], u['dir']
    P = BudgetProtocol(budget, seed, fold)
    tr, ho = P.student_unit()
    mac = metrics_from_df(df)
    steps = rep.get('steps')
    if isinstance(steps, dict):
        steps_ok = all(int(v) == 3200 for v in steps.values()) and len(steps) == 3
        steps_val = '3200x3'
    else:
        steps_ok = int(steps) == 3200 if steps is not None else False
        steps_val = int(steps) if steps is not None else 'UNKNOWN'
    weights = []
    for fn in ('base.pth', 'readout.pth', 'model.pt', 'pair_01.pt', 'pair_02.pt', 'pair_12.pt'):
        if (d / fn).is_file():
            weights.append(str(d / fn))
    code = 'UNKNOWN'
    if family == 'internal':
        ap = NS / f'model_gates/{key}_{budget}_AUDIT.json'
        if ap.is_file():
            try:
                code = json.loads(ap.read_text()).get('git_commit', 'UNKNOWN')
            except Exception:
                pass
    else:
        mp = NS / 'reports/external_run_manifest.json'
        if mp.is_file():
            try:
                code = json.loads(mp.read_text()).get('code_commit', 'UNKNOWN')
            except Exception:
                pass
    cfg = rep.get('config', rep.get('config', {}))
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest() if cfg else 'UNKNOWN'
    return {
        'model': key, 'name': name, 'family': family, 'budget': budget, 'seed': seed, 'fold': fold,
        'seed_value': 1000 * seed + fold, 'steps': steps_val, 'steps_ok': steps_ok,
        'n_train': len(tr), 'n_eval': len(ho),
        'code_commit': code, 'config_sha256': cfg_sha,
        'dataset_sha256': '1cb80192562c45677a2cfb6b4b5f6426a141b9786c8d7892d353aa8a5d0f9932',
        'init_sha256': 'a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c' if family == 'internal' else 'UNKNOWN',
        'weights': weights, 'oof': str(d / 'oof_predictions.parquet'), 'result': str(d / 'result.json'),
        'metrics': mac,
    }


def seed_summary(records):
    rows = []
    for key, name, family in ALL:
        for b in BUDGETS:
            for s in SEEDS:
                frames = []
                for f in FOLDS:
                    u = load_unit(key, b, s, f)
                    if u is not None:
                        frames.append(u['df'])
                if len(frames) != 5:
                    continue
                df = pd.concat(frames, ignore_index=True)
                m = metrics_from_df(df)
                rows.append({'model': key, 'name': name, 'family': family, 'budget': b, 'seed': s,
                             'n': len(df), **{f'macro_{k}': m['macro'][k] for k in m['macro']},
                             **{f'{d}_{k}': m['per_dim'][d][k] for d in DIMS for k in m['macro']}})
    R = pd.DataFrame(rows)
    out = []
    for (key, b), g in R.groupby(['model', 'budget']):
        rec = {'model': key, 'budget': b, 'n_seeds': len(g)}
        for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2', 'bias', 'sd_ratio'):
            rec[f'{k}_mean'] = float(g[f'macro_{k}'].mean())
            rec[f'{k}_sd'] = float(g[f'macro_{k}'].std(ddof=1))
        out.append(rec)
    return rows, out


if __name__ == '__main__':
    recs = []
    for key, name, family in ALL:
        for b in BUDGETS:
            for s in SEEDS:
                for f in FOLDS:
                    r = unit_record(key, name, family, b, s, f)
                    if r:
                        recs.append(r)
    OUT = NS / 'reports/unified'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'unit_manifest.json').write_text(json.dumps(recs, indent=2))
    seeds, summary = seed_summary(recs)
    pd.DataFrame(seeds).to_csv(OUT / 'seed_metrics.csv', index=False)
    pd.DataFrame(summary).to_csv(OUT / 'seed_summary.csv', index=False)
    print(json.dumps({'units': len(recs), 'seed_rows': len(seeds), 'summary_rows': len(summary)}, indent=1))
    print(pd.DataFrame(summary).head(10).to_string(index=False))
