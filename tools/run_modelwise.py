#!/usr/bin/env python3
"""Model-major clean queue: finish one model's 15 folds before the next."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
PY = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol
from run_clean_core import status, run, write_meta
from clean_recovery import ensure_clean

DIMS = ('V', 'A', 'D')
SEEDS = (0, 1, 2)
FOLDS = range(5)


def log(msg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def audit(P, arm, logp):
    rc = run([PY, REPO / 'tools/audit_clean_artifacts.py', '--budget', P.budget,
              '--seed', P.seed, '--fold', P.fold, '--arm', arm], logp)
    return rc == 0


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean()
                 / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], P[:, i]
        per[d] = {'mae': float(np.abs(p - y).mean() * 4), 'ccc': ccc(y, p),
                  'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0,
                  'srcc': float(spearmanr(p, y).statistic),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    out = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
    out['per_dim'] = per
    return out


def summarize(model, budget):
    arm = model
    rows, seed_frames = [], {}
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(budget, s, f)
            oofp = P.student_dir(arm) / 'oof_predictions.parquet'
            df = pd.read_parquet(oofp)
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            m = metrics(Y, Pm)
            rows.append({'model': model, 'budget': budget, 'seed': s, 'fold': f, 'n': len(df),
                         **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')},
                         **{f'{d}_{k}': m['per_dim'][d][k] for d in DIMS
                            for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}})
            seed_frames.setdefault(s, []).append(df)
    units = pd.DataFrame(rows)
    seeds = []
    for s in SEEDS:
        df = pd.concat(seed_frames[s], ignore_index=True)
        assert len(df) == budget and df['id'].is_unique, (s, len(df))
        Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
        Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
        m = metrics(Y, Pm)
        seeds.append({'model': model, 'budget': budget, 'seed': s, 'n': len(df),
                      **{k: m[k] for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')},
                      **{f'{d}_{k}': m['per_dim'][d][k] for d in DIMS
                         for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}})
    seeds = pd.DataFrame(seeds)
    macro = {k: float(units[k].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
    macro_seed = {k: float(seeds[k].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
    per_dim = {d: {k: float(units[f'{d}_{k}'].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
               for d in DIMS}
    outdir = NS / 'reports'
    outdir.mkdir(parents=True, exist_ok=True)
    units.to_csv(outdir / f'{model}_{budget}_UNITS.csv', index=False)
    seeds.to_csv(outdir / f'{model}_{budget}_SEEDS.csv', index=False)
    summary = {'model': model, 'budget': budget, 'status': 'COMPLETE' if len(units) == 15 else 'INCOMPLETE',
               'n_units': len(units), 'macro_15fold_mean': macro,
               'macro_seed_oof_mean': macro_seed, 'per_dim_15fold_mean': per_dim,
               'units': units.to_dict('records'), 'seeds': seeds.to_dict('records')}
    (outdir / f'{model}_{budget}_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('model', 'budget', 'status', 'n_units',
                                             'macro_15fold_mean', 'macro_seed_oof_mean',
                                             'per_dim_15fold_mean')}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=('hdtm', 'pce'), required=True)
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args()
    logp = NS / 'logs' / f'{a.model}_{a.budget}_modelwise.log'
    if not a.execute:
        print(json.dumps({'model': a.model, 'budget': a.budget, 'units': 15}, indent=2))
        return 0
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(a.budget, s, f)
            tag = f'lb{a.budget}_s{s}_f{f}'
            log(f'UNIT {tag} {a.model}', logp)
            # Ensure teachers/fused (HDT-M and P-CE both depend on them).
            for j in range(4):
                out = P.teacher_path(j)
                reuse, dest = ensure_clean(out, tag, f'teacher{j}',
                                           lambda j=j: status(P, 'teacher', j=j))
                if reuse:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                rc = run([PY, REPO / 'src/hdtm/train_teacher_hist.py', '--budget', a.budget,
                          '--seed', s, '--fold', f, '--j', j, '--out', out], logp)
                if rc or not status(P, 'teacher', j=j):
                    log(f'FAIL teacher{j} {tag} rc={rc}', logp)
                    raise SystemExit(f'failed teacher{j} {tag}')
            fused = P.fused_path()
            reuse, dest = ensure_clean(fused, tag, 'fused', lambda: status(P, 'fused'))
            if not reuse:
                rc = run([PY, REPO / 'src/hdtm/make_fused_fold.py', '--budget', a.budget,
                          '--seed', s, '--fold', f], logp)
                if rc or not status(P, 'fused'):
                    log(f'FAIL fused {tag} rc={rc}', logp)
                    raise SystemExit(f'failed fused {tag}')
            if a.model == 'hdtm':
                reuse, dest = ensure_clean(P.student_dir('hdtm'), tag, 'hdtm',
                                           lambda: status(P, 'run', 'hdtm'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--budget', a.budget,
                              '--arm', 'hdtm', '--seed', s, '--fold', f,
                              '--fused', fused, '--out-dir', P.student_dir('hdtm')], logp)
                    if rc or not status(P, 'run', 'hdtm'):
                        log(f'FAIL hdtm {tag} rc={rc}', logp)
                        raise SystemExit(f'failed hdtm {tag}')
                write_meta(P, 'hdtm', {'steps': 3200, 'batch_size': 16, 'lam': 0.25})
                if not audit(P, 'hdtm', logp):
                    raise SystemExit(f'audit failed hdtm {tag}')
            else:
                ck = P.pretrain_path('pce')
                reuse, dest = ensure_clean(ck, tag, 'pce_pretrain', lambda: status(P, 'pce'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/pretrain_vad_repr.py', '--budget', a.budget,
                              '--mode', 'pce', '--seed', s, '--fold', f, '--out', ck], logp)
                    if rc or not status(P, 'pce'):
                        log(f'FAIL pce_pretrain {tag} rc={rc}', logp)
                        raise SystemExit(f'failed pce pretrain {tag}')
                reuse, dest = ensure_clean(P.student_dir('pce'), tag, 'pce_student',
                                           lambda: status(P, 'run', 'pce'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--budget', a.budget,
                              '--arm', 'hdtm', '--seed', s, '--fold', f,
                              '--fused', fused, '--encoder-init', ck,
                              '--out-dir', P.student_dir('pce')], logp)
                    if rc or not status(P, 'run', 'pce'):
                        log(f'FAIL pce_student {tag} rc={rc}', logp)
                        raise SystemExit(f'failed pce student {tag}')
                write_meta(P, 'pce', {'steps': 3200, 'batch_size': 16, 'readout_steps': 96,
                                      'pretrain_steps': P.pce_steps()})
                if not audit(P, 'pce', logp):
                    raise SystemExit(f'audit failed pce {tag}')
            log(f'UNIT DONE {tag} {a.model}', logp)
    summarize(a.model, a.budget)
    log(f'MODEL DONE {a.model} {a.budget}', logp)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
