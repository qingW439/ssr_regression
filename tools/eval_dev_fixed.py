#!/usr/bin/env python3
"""Unified fixed-Dev evaluation for the six core models (single models + ensembles).

Run only after the 1000 queue is idle.  --check is CPU-only and loads no weights.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
NS = A / 'm1_clean_final'
UVR = A / 'pretrained/roberta-base-uvr-clean'
DEV = A / 'data/emobank_processed/dev_gold.parquet'
OUT = NS / 'reports/dev_eval_20261208'
DIMS = ('V', 'A', 'D')
METRICS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')
SEEDS = (0, 1, 2)
FOLDS = range(5)
REGISTRY = {
    'hs': ('baselines.train_hist', 'HistVAD', 'predict'),
    'hu': ('baselines.train_hist', 'HistVAD', 'predict'),
    'hdtm': ('hdtm.train_hdt', 'HistVAD', 'predict_texts'),
    'pce': ('hdtm.train_hdt', 'HistVAD', 'predict_texts'),
    'hdtd': ('hdtm.train_hdt', 'HistVAD', 'predict_texts'),
    'ths': ('baselines.train_m1_clean', 'RobertaVADRegressor', 'predict_texts'),
}
NAMES = {'hs': 'H-S', 'hdtm': 'HDT-M', 'pce': 'P-CE', 'hu': 'H-U', 'ths': 'T-HS', 'hdtd': 'HDT-D'}


def ccc(y, p):
    my, mp = float(y.mean()), float(p.mean())
    return float(2 * ((y - my) * (p - mp)).mean()
                 / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(df):
    Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
    P = df[[f'p_{d}' for d in DIMS]].to_numpy(float)
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
                  'pearson': float(np.corrcoef(p, y)[0, 1]),
                  'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in METRICS}
    return macro, per


def unit_dir(b, key, s, f):
    return NS / f'formal/lb{b}/init-uvr_clean/target-gauss/students/{key}_s{s}_f{f}'


def load_module(modpath):
    sys.path.insert(0, str(REPO / 'src'))
    sys.path.insert(0, str(REPO / 'src/hdtm'))
    return importlib.import_module(modpath)


def check(budgets):
    dev = pd.read_parquet(DEV)
    dev['id'] = dev['id'].astype(str)
    lab = set()
    for b in (250, 500, 1000):
        for s in SEEDS:
            d = pd.read_parquet(A / f'data/emobank_protocol_v2_clean/labeled/lb{b}_s{s}.parquet')
            lab |= set(d['id'].astype(str))
    ulb = set(map(str, np.load(A / 'data/emobank_protocol_v2_clean/unlabeled_ids.npy', allow_pickle=True)))
    report = {'dev_n': len(dev), 'dev_unique': len(set(dev['id'])),
              'dev_label_overlap': len(set(dev['id']) & lab),
              'dev_unlabeled_overlap': len(set(dev['id']) & ulb),
              'budgets': list(budgets), 'units': {}}
    total = 0
    for b in budgets:
        for key in REGISTRY:
            if b == 250 and key not in ('hs', 'hdtm'):
                continue
            miss = []
            for s in SEEDS:
                for f in FOLDS:
                    p = unit_dir(b, key, s, f) / 'readout.pth'
                    if not p.is_file() or p.stat().st_size < 100_000_000:
                        miss.append(f's{s}f{f}')
            report['units'][f'{key}_{b}'] = {'have': 15 - len(miss), 'missing': miss}
            total += 15 - len(miss)
    report['total_units'] = total
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'dev_eval_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))
    return report


def execute(budgets):
    import torch
    from transformers import AutoTokenizer
    dev = pd.read_parquet(DEV)
    dev['id'] = dev['id'].astype(str)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    dev_t = torch.device('cuda')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'dev_preds').mkdir(exist_ok=True)
    unit_rows, preds = [], {}
    mods = {}
    for key, (mp, cls, fn) in REGISTRY.items():
        if mp not in mods:
            mods[mp] = load_module(mp)
    for b in budgets:
        for key, (mp, cls, fn) in REGISTRY.items():
            if b == 250 and key not in ('hs', 'hdtm'):
                continue
            mod = mods[mp]
            for s in SEEDS:
                for f in FOLDS:
                    p = unit_dir(b, key, s, f) / 'readout.pth'
                    if key == 'ths':
                        m = mod.RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev_t)
                    else:
                        m = getattr(mod, cls)().to(dev_t)
                    ck = torch.load(p, map_location='cpu', weights_only=False)
                    m.load_state_dict(ck['model'])
                    m.eval()
                    with torch.inference_mode():
                        pred = getattr(mod, fn)(m, dev['text'].tolist(), tok, dev_t)
                    del ck, m
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    df = pd.DataFrame({'id': dev['id'], 'y_V': dev['V_norm'], 'y_A': dev['A_norm'],
                                       'y_D': dev['D_norm'], 'p_V': pred[:, 0], 'p_A': pred[:, 1],
                                       'p_D': pred[:, 2]})
                    tag = f'{key}_{b}_s{s}_f{f}'
                    df.to_parquet(OUT / 'dev_preds' / f'{tag}.parquet', index=False)
                    mac, per = metrics(df)
                    unit_rows.append({'model': NAMES[key], 'key': key, 'budget': b, 'seed': s, 'fold': f,
                                      'n': len(df), **{f'macro_{k}': mac[k] for k in METRICS},
                                      **{f'{d}_{k}': per[d][k] for d in DIMS for k in METRICS}})
                    preds.setdefault((key, b, s, f), df)
                    print('DONE', tag, mac['mae'], mac['ccc'], flush=True)
    U = pd.DataFrame(unit_rows)
    U.to_csv(OUT / 'dev_metrics_units.csv', index=False, float_format='%.10f')
    # seed summary: mean of 5 fold metrics -> mean/std over 3 seeds
    seeds = []
    for (key, b, s), g in U.groupby(['key', 'budget', 'seed']):
        rec = {'model': NAMES[key], 'key': key, 'budget': b, 'seed': s, 'n_units': len(g)}
        for k in METRICS:
            rec[f'macro_{k}'] = float(g[f'macro_{k}'].mean())
        seeds.append(rec)
    S = pd.DataFrame(seeds)
    S.to_csv(OUT / 'dev_metrics_seeds.csv', index=False, float_format='%.10f')
    summ = {}
    for (key, b), g in S.groupby(['key', 'budget']):
        rec = {'model': NAMES[key], 'budget': b}
        for k in METRICS:
            rec[f'{k}_mean'] = float(g[f'macro_{k}'].mean())
            rec[f'{k}_std'] = float(g[f'macro_{k}'].std(ddof=1))
        summ[f'{NAMES[key]}_{b}'] = rec
    # ensembles: average predictions over 15 units, and per seed over 5
    ens = []
    for b in budgets:
        for key in REGISTRY:
            if b == 250 and key not in ('hs', 'hdtm'):
                continue
            for s in list(SEEDS) + ['all']:
                keys = [(key, b, s, f) for f in FOLDS] if s != 'all' else [(key, b, ss, f) for ss in SEEDS for f in FOLDS]
                if not all(k in preds for k in keys):
                    continue
                arr = np.mean([preds[k][['p_V', 'p_A', 'p_D']].to_numpy() for k in keys], axis=0)
                df = preds[keys[0]][['id', 'y_V', 'y_A', 'y_D']].copy()
                df[['p_V', 'p_A', 'p_D']] = arr
                mac, per = metrics(df)
                ens.append({'model': NAMES[key], 'budget': b, 'seed': s, 'n_units': len(keys),
                            **{f'macro_{k}': mac[k] for k in METRICS},
                            **{f'{d}_{k}': per[d][k] for d in DIMS for k in METRICS}})
    pd.DataFrame(ens).to_csv(OUT / 'dev_ensemble.csv', index=False, float_format='%.10f')
    (OUT / 'dev_summary.json').write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=[500, 1000])
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args()
    if a.check:
        check(a.budgets)
    elif a.execute:
        execute(a.budgets)
    else:
        raise SystemExit('use --check or --execute')


if __name__ == '__main__':
    main()
