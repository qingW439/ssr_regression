#!/usr/bin/env python3
"""Phase-2 clean comparison queue: H-U, T-HS, HDT-D, RankUp, AAN, SUP-6, UUL-6, HPL, RCUS."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
P2 = A / 'rankup_project_phase2'
PY = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_protocol import BudgetProtocol
from phase2_guard import point_cache_valid, hist_teacher_valid, fused_valid, target_valid, target_path, hu_student_valid, ths_student_valid, hdtd_student_valid, rankup_valid, aan_valid, shallow_valid, hpl_valid, rcus_valid

DIMS = ('V', 'A', 'D')
SEEDS = (0, 1, 2)
FOLDS = range(5)
MODELS = ('hu', 'ths', 'hdtd', 'rankup', 'aan', 'sup6', 'uul6', 'hpl', 'rcus')


def log(msg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def run(cmd, path, env=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT,
                              env=env).returncode


def status_generic(P, arm):
    if arm == 'hu' and P.budget == 250:
        return hu_student_valid(P)
    if arm == 'ths':
        return ths_student_valid(P)
    if arm == 'hdtd':
        return hdtd_student_valid(P)
    if arm == 'rankup3d':
        return rankup_valid(P)
    if arm == 'aan':
        return aan_valid(P)
    if arm in ('sup6','uul6'):
        return shallow_valid(P,arm)
    if arm == 'hpl':
        return hpl_valid(P)
    if arm == 'rcus':
        return rcus_valid(P)
    d = P.student_dir(arm)
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        return False
    try:
        rep = json.loads(rj.read_text())
        if int(rep.get('seed', -1)) != P.seed or int(rep.get('fold', -1)) != P.fold:
            return False
        df = pd.read_parquet(oof)
        if len(df) != len(P.outer_hold_ids()) or set(df['id'].astype(str)) != set(P.outer_hold_ids()):
            return False
        if not df['id'].is_unique:
            return False
        return all(f'y_{d}' in df and f'raw_{d}' in df for d in DIMS)
    except Exception:
        return False


def point_teachers(P, logp):
    for j in range(4):
        p = NS / 'point_teachers' / f'lb{P.budget}' / f'B_s{P.seed}_f{P.fold}_j{j}.npz'
        if point_cache_valid(P, j):
            continue
        if p.exists():
            raise SystemExit(f'invalid existing point teacher cache, refusing overwrite: {p}')
        rc = run([PY, REPO / 'tools/train_point_teacher.py', '--budget', P.budget,
                  '--seed', P.seed, '--fold', P.fold, '--j', j, '--out', p], logp)
        if rc or not point_cache_valid(P, j):
            raise SystemExit(f'point teacher {j} failed validation')



def make_target(P, kind, logp):
    out = target_path(P, kind)
    if out.is_file():
        if target_valid(P, kind):
            return out
        raise SystemExit(f'invalid existing target, refusing overwrite: {out}')
    rc = run([PY, REPO / 'tools/make_targets_phase2.py', '--budget', P.budget,
              '--seed', P.seed, '--fold', P.fold, '--type', kind, '--out', out], logp)
    if rc or not target_valid(P, kind):
        raise SystemExit(f'target {kind} failed validation')
    return out


def ensure_fused(P, logp):
    if fused_valid(P):
        return P.fused_path()
    if P.fused_path().exists():
        raise SystemExit(f'invalid existing fused cache, refusing overwrite: {P.fused_path()}')
    for j in range(4):
        p = P.teacher_path(j)
        if p.is_file():
            if not hist_teacher_valid(P, j):
                raise SystemExit(f'invalid existing histogram teacher, refusing overwrite: {p}')
            continue
        rc = run([PY, REPO / 'src/hdtm/train_teacher_hist.py', '--budget', P.budget,
                  '--seed', P.seed, '--fold', P.fold, '--j', j, '--out', p], logp)
        if rc or not hist_teacher_valid(P, j):
            raise SystemExit(f'HDT teacher {j} failed validation')
    rc = run([PY, REPO / 'src/hdtm/make_fused_fold.py', '--budget', P.budget,
              '--seed', P.seed, '--fold', P.fold], logp)
    if rc or not fused_valid(P):
        raise SystemExit('fused failed validation')
    return P.fused_path()


def summary(model, budget, arm):
    rows, seed_frames = [], {}
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(budget, s, f)
            df = pd.read_parquet(P.student_dir(arm) / 'oof_predictions.parquet')
            Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
            q = np.quantile(Y, [0.2, 0.4, 0.6, 0.8], axis=0)
            per = {}
            for i, d in enumerate(DIMS):
                y, p = Y[:, i], Pm[:, i]
                per[d] = {'mae': float(np.abs(p - y).mean() * 4),
                          'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                                       / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
                          'pearson': float(np.corrcoef(p, y)[0, 1]),
                          'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                          'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
            m = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
            rows.append({'model': model, 'budget': budget, 'seed': s, 'fold': f,
                         **m, **{f'{d}_{k}': per[d][k] for d in DIMS for k in m}})
            seed_frames.setdefault(s, []).append(df)
    units = pd.DataFrame(rows)
    seeds = []
    for s in SEEDS:
        df = pd.concat(seed_frames[s], ignore_index=True)
        Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
        Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
        per = {}
        for i, d in enumerate(DIMS):
            y, p = Y[:, i], Pm[:, i]
            per[d] = {'mae': float(np.abs(p - y).mean() * 4),
                      'ccc': float(2 * ((p - p.mean()) * (y - y.mean())).mean()
                                   / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
                      'pearson': float(np.corrcoef(p, y)[0, 1]),
                      'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                      'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
        m = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
        seeds.append({'model': model, 'budget': budget, 'seed': s, **m,
                      **{f'{d}_{k}': per[d][k] for d in DIMS for k in m}})
    seeds = pd.DataFrame(seeds)
    outdir = NS / 'reports'
    outdir.mkdir(parents=True, exist_ok=True)
    units.to_csv(outdir / f'{model}_{budget}_UNITS.csv', index=False)
    seeds.to_csv(outdir / f'{model}_{budget}_SEEDS.csv', index=False)
    summ = {'model': model, 'arm': arm, 'budget': budget, 'n_units': len(units),
            'status': 'COMPLETE' if len(units) == 15 else 'INCOMPLETE',
            'macro_15fold_mean': {k: float(units[k].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')},
            'macro_seed_oof_mean': {k: float(seeds[k].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')},
            'per_dim_15fold_mean': {d: {k: float(units[f'{d}_{k}'].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')} for d in DIMS},
            'units': units.to_dict('records'), 'seeds': seeds.to_dict('records')}
    (outdir / f'{model}_{budget}_SUMMARY.json').write_text(json.dumps(summ, indent=2) + '\n')
    print(json.dumps({k: summ[k] for k in ('model', 'budget', 'status', 'n_units', 'macro_15fold_mean')}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args()
    logp = NS / 'logs' / f'{a.model}_{a.budget}_phase2.log'
    if not a.execute:
        print(json.dumps({'model': a.model, 'budget': a.budget}, indent=2))
        return 0
    if a.budget != 500:
        if (a.model, a.budget) == ('hu', 250):
            from hu_250_gate import release_valid
        elif (a.model, a.budget) == ('ths', 250):
            from ths_250_gate import release_valid
        elif (a.model, a.budget) == ('hdtd', 250):
            from hdtd_250_gate import release_valid
        elif (a.model, a.budget) == ('rankup', 250):
            from rankup_250_gate import release_valid
        elif (a.model, a.budget) == ('aan', 250):
            from aan_250_gate import release_valid
        elif (a.model, a.budget) == ('sup6', 250):
            from sup6_250_gate import release_valid
        elif (a.model, a.budget) == ('uul6', 250):
            from uul6_250_gate import release_valid
        elif (a.model, a.budget) == ('hpl', 250):
            from hpl_250_gate import release_valid
        elif (a.model, a.budget) == ('rcus', 250):
            from rcus_250_gate import release_valid
        else:
            raise SystemExit('unsupported non-500 model/budget')
        valid, reason = release_valid()
        if not valid:
            raise SystemExit(f'{a.model} {a.budget} release rejected: {reason}')
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(a.budget, s, f)
            tag = f'lb{a.budget}_s{s}_f{f}'
            log(f'UNIT {tag} {a.model}', logp)
            if a.model in ('hu', 'ths'):
                if a.model == 'hu':
                    point_teachers(P, logp)
                fused = ensure_fused(P, logp)
                if a.model == 'hu':
                    target = make_target(P, 'point', logp)
                    arm, cmd = 'hu', [PY, REPO / 'src/baselines/train_hist.py', '--budget', a.budget,
                                      '--arm', 'hu', '--seed', s, '--fold', f, '--targets', target,
                                      '--out-dir', P.student_dir('hu')]
                else:
                    target = make_target(P, 'hist', logp)
                    arm, cmd = 'ths', [PY, REPO / 'src/baselines/train_m1_clean.py', '--budget', a.budget,
                                        '--arm', 'raw', '--seed', s, '--fold', f, '--targets', target,
                                        '--out-dir', P.student_dir('ths')]
            elif a.model == 'hdtd':
                fused = ensure_fused(P, logp)
                arm, cmd = 'hdtd', [PY, REPO / 'src/hdtm/train_hdt.py', '--budget', a.budget,
                                    '--arm', 'hdtd', '--seed', s, '--fold', f, '--fused', fused,
                                    '--out-dir', P.student_dir('hdtd')]
            elif a.model == 'rankup':
                arm, cmd = 'rankup3d', [PY, REPO / 'scripts/vad_research/train_rankup3d_oof.py',
                                        '--budget', a.budget, '--seed', s, '--fold', f,
                                        '--pretrain-path', A / 'pretrained/roberta-base-uvr-clean',
                                        '--out', P.student_dir('rankup3d')]
            else:
                arm = a.model
                script = {'aan': 'train_aan.py', 'hpl': 'train_hpl.py', 'rcus': 'train_rcus.py',
                          'sup6': 'train_shallow.py', 'uul6': 'train_shallow.py'}[a.model]
                cmd = [PY, REPO / 'src/baselines' / script, '--seed', s, '--fold', f,
                       '--out-dir', P.student_dir(arm)]
                if a.model in ('aan','sup6','uul6','hpl','rcus'):
                    cmd += ['--budget', a.budget]
                if a.model in ('sup6', 'uul6'):
                    cmd += ['--arm', a.model]
                if a.model == 'uul6':
                    point_teachers(P, logp)
                    target = make_target(P, 'point', logp)
                    cmd += ['--targets', target]
            if status_generic(P, arm):
                log(f'SKIP_VALID {tag} {arm}', logp)
                continue
            if a.model in ('hu', 'ths', 'hdtd', 'rankup', 'aan', 'sup6', 'uul6', 'hpl', 'rcus') and P.student_dir(arm).exists() and any(P.student_dir(arm).iterdir()):
                raise SystemExit(f'invalid existing {arm} student, refusing overwrite: {P.student_dir(arm)}')
            env = (dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                   if a.model == 'rankup' else None)
            rc = run(cmd, logp, env=env)
            if rc or not status_generic(P, arm):
                log(f'FAIL {tag} {arm} rc={rc}', logp)
                raise SystemExit(f'failed {a.model} {tag}')
            log(f'DONE {tag} {arm}', logp)
    summary(a.model, a.budget, arm)
    log(f'MODEL DONE {a.model} {a.budget}', logp)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
