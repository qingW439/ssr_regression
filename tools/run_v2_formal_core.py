#!/usr/bin/env python3
"""Full 250/500/1000 formal core queue (E1-E6), serialized and resumable.

Dry-run lists the matrix without touching the GPU.  --execute requires CUDA and
runs teachers -> fused -> H-U target -> H-S/HDT-M/HDT-D/H-U -> P-CE -> RankUp.
Supplementary experiments (E0, controls, probes, P-Mix) are intentionally not
dispatched here until their V2 entries exist.
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
PY = A / 'envs/rankup/bin/python'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402

BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)
INITS = ('raw', 'uvr_v2')
ARMS = ('hs', 'hdtm', 'hdtd', 'hu')


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        p = subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def status(P, what, **kw):
    cmd = [PY, REPO / 'tools/lb250_status.py', what, '--protocol', 'v2',
           '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
           '--init', P.init_kind, '--quiet']
    for k, v in kw.items():
        cmd += [f'--{k}', str(v)]
    return subprocess.run([str(x) for x in cmd], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--budgets', type=int, nargs='+', default=list(BUDGETS))
    a = ap.parse_args()
    if a.execute:
        if (A / 'm1_v2_final/SUPERVISOR_STOP').exists():
            raise SystemExit('MAINTENANCE: formal queue disabled until explicit release')
        try:
            import torch
        except ImportError:
            raise SystemExit('BLOCKED: torch unavailable')
        if not torch.cuda.is_available():
            raise SystemExit('BLOCKED: torch.cuda unavailable')
    os.environ.setdefault('SSR_ASSETS', str(A))
    os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    units = []
    for b in a.budgets:
        for s in SEEDS:
            for f in FOLDS:
                for init in INITS:
                    P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                    units.append((P, init))
    if not a.execute:
        print(f'dry-run units={len(units)} model_runs={len(units) * (len(ARMS) + 2)} '
              f'teacher_runs={len(units) * 4} pce_runs={len(units) * 2} rankup_runs={len(units)}')
        return
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    failures = A / 'm1_v2_final/formal/failures'
    failures.mkdir(parents=True, exist_ok=True)
    for i, (P, init) in enumerate(units, 1):
        tag = f'lb{P.budget}_s{P.seed}_f{P.fold}_{init}'
        log = A / 'm1_v2_final/formal/logs' / f'{tag}.log'
        print(f'[{i}/{len(units)}] {tag}', flush=True)
        for j in range(4):
            if status(P, 'teacher', j=j):
                continue
            out = P.teacher_path(j)
            out.parent.mkdir(parents=True, exist_ok=True)
            rc = run([PY, REPO / 'src/hdtm/train_teacher_hist.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold, '--j', j,
                      '--init', init, '--target', 'gauss', '--out', out], log)
            if rc or not status(P, 'teacher', j=j):
                (failures / f'{tag}_teacher{j}.txt').write_text(f'rc={rc}\n{out}\n')
                raise SystemExit(f'failed teacher {tag} j{j}')
        if not status(P, 'fused'):
            rc = run([PY, REPO / 'src/hdtm/make_fused_fold.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                      '--init', init, '--target', 'gauss'], log)
            if rc or not status(P, 'fused'):
                raise SystemExit(f'failed fused {tag}')
        if not status(P, 'hu_target'):
            if P.hu_target_path.exists():
                raise SystemExit(f'invalid H-U target {tag}: isolate existing artifact before retry')
            rc = run([PY, REPO / 'tools/make_hu_targets.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                      '--init', init], log)
            if rc or not status(P, 'hu_target'):
                raise SystemExit(f'failed H-U target {tag}')
        for arm in ARMS:
            if status(P, 'run', arm=arm):
                continue
            out = P.student_dir(arm)
            cmd = [PY, REPO / ('src/hdtm/train_hdt.py' if arm in ('hdtm', 'hdtd') else 'src/baselines/train_hist.py'),
                   '--protocol', 'v2', '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                   '--arm', arm, '--init', init, '--out-dir', out]
            if arm in ('hdtm', 'hdtd'):
                cmd += ['--fused', P.fused_path()]
            if arm == 'hu':
                cmd += ['--targets', P.hu_target_path]
            rc = run(cmd, log)
            if rc or not status(P, 'run', arm=arm):
                (failures / f'{tag}_{arm}.txt').write_text(f'rc={rc}\n{out}\n')
                raise SystemExit(f'failed {arm} {tag}')
        ck = P.pretrain_path('pce')
        if not status(P, 'pce'):
            rc = run([PY, REPO / 'src/hdtm/pretrain_vad_repr.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                      '--mode', 'pce', '--init', init, '--out', ck], log)
            if rc or not status(P, 'pce'):
                raise SystemExit(f'failed P-CE pretrain {tag}')
        if not status(P, 'run', arm='pce'):
            out = P.student_dir('pce')
            rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                      '--arm', 'hdtm', '--init', init, '--fused', P.fused_path(),
                      '--encoder-init', ck, '--out-dir', out], log)
            if rc or not status(P, 'run', arm='pce'):
                raise SystemExit(f'failed P-CE student {tag}')
        if not status(P, 'run', arm='rankup3d'):
            out = P.student_dir('rankup3d')
            rc = run([PY, REPO / 'scripts/vad_research/train_rankup3d_oof.py', '--protocol', 'v2',
                      '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                      '--init', init, '--out', out], log)
            if rc or not status(P, 'run', arm='rankup3d'):
                raise SystemExit(f'failed RankUp {tag}')
    print('FORMAL_CORE_DONE')


if __name__ == '__main__':
    main()
