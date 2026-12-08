#!/usr/bin/env python3
"""Serial formal queue for the six faithful external models (250/500/1000)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
NS = A / 'm1_clean_final'
FORMAL = NS / 'external/formal'
LOGS = NS / 'logs'
STATE = NS / 'reports/external_queue_state.json'
LEDGER = NS / 'reports/external_queue_ledger.json'
SUBSET = A / 'pretrained/glove_840b_300d_subset.npz'
PY = A / 'envs/rankup/bin/python'
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)
MODELS = [
    ('roberta_vad', 'RoBERTa-VAD', 'src/external/roberta_vad.py', []),
    ('aan', 'AAN', 'src/external/aan_pairwise.py', ['--device', 'cuda', '--steps', '3200']),
    ('rankup', 'RankUp', 'src/external/rankup_official.py', []),
    ('rankup_rda', 'RankUp+RDA', 'src/external/rankuprda_official.py', []),
    ('hpl', 'HPL', 'src/external/hpl_single.py', ['--embedding', 'glove_npz', '--device', 'cuda']),
    ('rcus', 'SSR-RCUS', 'src/external/rcus_official_v2.py', []),
]


def load(p, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))


def free_gib():
    st = shutil.disk_usage(A)
    return st.free / 2**30


def unit_dir(model, b, s, f):
    return FORMAL / model / f'{model}_b{b}_s{s}_f{f}'


def valid_unit(model, b, s, f):
    d = unit_dir(model, b, s, f)
    if not (d / 'result.json').is_file() or not (d / 'oof_predictions.parquet').is_file():
        return False
    try:
        df = pd.read_parquet(d / 'oof_predictions.parquet')
        if len(df) == 0 or df[['p_V', 'p_A', 'p_D']].isna().any().any():
            return False
        rep = json.loads((d / 'result.json').read_text())
        m = rep['metrics']['macro']
        if any(v != v for v in m.values()):
            return False
        if model == 'aan':
            return all((d / f'pair_{i}{j}.pt').is_file() for i, j in ((0, 1), (0, 2), (1, 2)))
        return (d / 'model.pt').is_file()
    except Exception:
        return False


def run_unit(model, b, s, f):
    d = unit_dir(model, b, s, f)
    if valid_unit(model, b, s, f):
        print(f'SKIP {model} {b} s{s}f{f}', flush=True)
        return True
    if d.exists():
        bad = NS / 'external/quarantine' / f'{model}_{b}_s{s}_f{f}_{int(time.time())}'
        bad.parent.mkdir(parents=True, exist_ok=True)
        d.rename(bad)
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f'external_{model}_{b}_s{s}_f{f}.log'
    env = dict(os.environ, EXT_OUT_ROOT=str(FORMAL), PYTHONUNBUFFERED='1')
    spec = next(m for m in MODELS if m[0] == model)
    cmd = [str(PY), str(REPO / spec[2]), '--budget', str(b), '--seed', str(s), '--fold', str(f)] + spec[3]
    if model == 'hpl':
        cmd += ['--glove-path', str(A / f'pretrained/glove_folds/b{b}_s{s}_f{f}.npz')]
    with open(log, 'a') as lf:
        lf.write(f'[{time.strftime("%F %T")}] $ {" ".join(cmd)}\n')
        lf.flush()
        rc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and valid_unit(model, b, s, f)
    print(f'{"DONE" if ok else "FAIL"} {model} {b} s{s}f{f} rc={rc}', flush=True)
    return ok


def audit(model, b):
    issues = []
    rows = []
    for s in SEEDS:
        for f in FOLDS:
            d = unit_dir(model, b, s, f)
            if not valid_unit(model, b, s, f):
                issues.append(f's{s}f{f} invalid')
                continue
            rep = json.loads((d / 'result.json').read_text())
            rows.append({'seed': s, 'fold': f, **rep['metrics']['macro']})
    df = pd.DataFrame(rows)
    mac = {k: float(df[k].mean()) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')} if len(df) else {}
    rec = {'model': model, 'budget': b, 'n_units': len(df), 'issues': issues,
           'macro': mac, 'PASS': len(df) == 15 and not issues}
    save(NS / 'model_gates' / f'external_{model}_{b}_AUDIT.json', rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--budgets', type=int, nargs='*', default=list(BUDGETS))
    ap.add_argument('--min-free-gib', type=float, default=25.0)
    a = ap.parse_args()
    FORMAL.mkdir(parents=True, exist_ok=True)
    order = [m[0] for m in MODELS if a.models is None or m[0] in a.models]
    state = load(STATE, {'completed': [], 'status': 'RUNNING'})
    state['status'] = 'RUNNING'; state['order'] = order; state['updated'] = time.strftime('%F %T')
    save(STATE, state)
    print(f'START free={free_gib():.2f}GiB order={order}', flush=True)
    for model in order:
        for b in a.budgets:
            if free_gib() < a.min_free_gib:
                state['status'] = 'FAILED'; state['stop_reason'] = f'disk {free_gib():.2f} < {a.min_free_gib}'
                save(STATE, state); raise SystemExit(state['stop_reason'])
            for s in SEEDS:
                for f in FOLDS:
                    state['current'] = f'{model}_{b}_s{s}_f{f}'
                    save(STATE, state)
                    if not run_unit(model, b, s, f):
                        state['status'] = 'FAILED'; state['stop_reason'] = f'unit failed {model}_{b}_s{s}_f{f}'
                        save(STATE, state); raise SystemExit(state['stop_reason'])
            au = audit(model, b)
            rec = {'model': model, 'budget': b, 'audit': au, 'free_gib': free_gib(),
                   'time': time.strftime('%F %T')}
            led = load(LEDGER, [])
            led.append(rec); save(LEDGER, led)
            print('AUDIT', json.dumps(au), flush=True)
            if not au['PASS']:
                state['status'] = 'FAILED'; state['stop_reason'] = f'audit failed {model}_{b}'
                save(STATE, state); raise SystemExit(state['stop_reason'])
            key = f'{model}_{b}'
            if key not in state['completed']:
                state['completed'].append(key)
            save(STATE, state)
    state['status'] = 'COMPLETE'; state['updated'] = time.strftime('%F %T')
    save(STATE, state)
    print('ALL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
