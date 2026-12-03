#!/usr/bin/env python3
"""Reproduce missing H-U point teachers without changing existing caches/results."""
import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'ssr_clean'
NS = ROOT / 'm1_clean_final'
PYTHON = ROOT / 'envs/rankup/bin/python'
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol
from phase2_guard import point_cache_path, point_cache_valid

MISSING = [(0, f, j) for f in range(4) for j in range(4)]
LOG = NS / 'logs/hu_teacher_recovery.log'
STATE = NS / 'reports/hu_teacher_recovery_state.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def state(status, **details):
    doc = {'status':status, 'time':time.strftime('%F %T'), **details}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.json.part')
    tmp.write_text(json.dumps(doc, indent=2) + '\n')
    tmp.replace(STATE)
    print(json.dumps(doc), flush=True)


def arrays_equal(original, reproduced):
    with np.load(original, allow_pickle=True) as a, np.load(reproduced, allow_pickle=True) as b:
        if set(a.files) != set(b.files):
            return False, {'different_keys':True}
        gaps = {}
        for key in a.files:
            x, y = a[key], b[key]
            if x.shape != y.shape:
                return False, {'shape':key}
            if x.dtype.kind in 'f' and y.dtype.kind in 'f':
                if not np.array_equal(x, y):
                    gaps[key] = float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
            elif not np.array_equal(x, y):
                return False, {'identity':key}
        return not gaps, gaps


def checkpoint_ok(path, s, f, j):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if (ck.get('arm'), ck.get('seed'), ck.get('fold'), ck.get('j')) != ('point',s,f,j):
        return False
    if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
        return False
    return True


def recover(s, f, j):
    unit = BudgetProtocol(500,s,f)
    original = point_cache_path(unit,j)
    if not point_cache_valid(unit,j):
        raise RuntimeError(f'original cache invalid: {original}')
    dest = NS / 'point_teacher_archive/lb500' / f's{s}' / f'f{f}' / f'j{j}'
    manifest = dest / 'ARCHIVE_MANIFEST.json'
    if manifest.exists():
        raise RuntimeError(f'refusing existing archive: {manifest}')
    work = NS / 'point_teacher_recovery/lb500' / f's{s}' / f'f{f}' / f'j{j}'
    work.mkdir(parents=True, exist_ok=True)
    cache = work / 'reproduced.npz'
    if not cache.exists():
        cmd = [str(PYTHON), str(REPO/'tools/train_point_teacher.py'), '--budget','500',
               '--seed',str(s),'--fold',str(f),'--j',str(j),'--out',str(cache)]
        with LOG.open('a') as log:
            log.write('RUN '+' '.join(cmd)+'\n')
            log.flush()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            raise RuntimeError(f'trainer rc={rc} for s{s}f{f}j{j}')
    equal, gap = arrays_equal(original,cache)
    if not equal:
        raise RuntimeError(f'reproduced cache differs s{s}f{f}j{j}: {gap}')
    files = []
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in [('base.pth',work/f'base_j{j}.pth'),
                         ('readout.pth',work/f'readout_j{j}.pth')]:
        if not source.is_file() or not checkpoint_ok(source,s,f,j):
            raise RuntimeError(f'bad reproduced checkpoint: {source}')
        target = dest/name
        if target.exists():
            raise RuntimeError(f'refusing existing checkpoint: {target}')
        part = dest/(name+'.part')
        shutil.copy2(source,part)
        if sha(part) != sha(source) or not checkpoint_ok(part,s,f,j):
            raise RuntimeError(f'copy verification failed: {part}')
        part.replace(target)
        files.append({'path':str(target),'bytes':target.stat().st_size,'sha256':sha(target)})
    doc = {'budget':500,'seed':s,'fold':f,'j':j,
           'cache':str(original),'cache_sha256':sha(original),'files':files,
           'recovery':'deterministic_retrain',
           'reproduced_cache':str(cache),'reproduced_cache_sha256':sha(cache),
           'prediction_arrays_exact':True}
    part = dest/'ARCHIVE_MANIFEST.json.part'
    part.write_text(json.dumps(doc,indent=2)+'\n')
    part.replace(manifest)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    pending=[(s,f,j) for s,f,j in MISSING if not (NS/'point_teacher_archive/lb500'/f's{s}'/f'f{f}'/f'j{j}'/'ARCHIVE_MANIFEST.json').exists()]
    print(json.dumps({'pending':pending,'count':len(pending)}),flush=True)
    if not a.execute:
        return 0
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; no recovery training')
    lock_path=ROOT/'locks/gpu0.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state('RUNNING',pending=len(pending))
        try:
            for index,(s,f,j) in enumerate(pending):
                state('RUNNING',current={'seed':s,'fold':f,'j':j},
                      completed=index,pending=len(pending)-index)
                recover(s,f,j)
            state('COMPLETE',completed=len(pending))
        except Exception as exc:
            state('FAILED',error=str(exc))
            raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
