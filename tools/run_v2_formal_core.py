#!/usr/bin/env python3
"""Full 500/250/1000 formal core queue (E1-E6), serialized and resumable.

Dry-run lists the matrix without touching the GPU.  --execute requires CUDA and
runs teachers -> fused -> H-U target -> H-S/HDT-M/HDT-D/H-U -> P-CE -> RankUp.
Supplementary experiments (E0, controls, probes, P-Mix) are intentionally not
dispatched here until their V2 entries exist.

Each budget has an independent run-state file and batch log.  The frozen
execution order is 500 -> 250 -> 1000 regardless of argument order.
"""
import argparse
import fcntl
import json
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
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from v2_stage_recovery import ensure_clean  # noqa: E402

CANONICAL_BUDGETS = (500, 250, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)
INITS = ('raw', 'uvr_v2')
ARMS = ('hs', 'hdtm', 'hdtd', 'hu')
STAGES_PER_UNIT = 4 + 1 + 1 + 1 + 6  # 13


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def meta_root() -> Path:
    ns = Path(os.environ.get('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal')))
    return ns.parent


def state_path(budget: int) -> Path:
    return meta_root() / 'run_state' / f'budget_{budget}.json'


def batch_log_path(budget: int) -> Path:
    return meta_root() / 'logs' / f'budget_{budget}.log'


def save_state(budget: int, state: dict) -> None:
    p = state_path(budget)
    p.parent.mkdir(parents=True, exist_ok=True)
    state['updated'] = time.strftime('%F %T')
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(p)


def append_log(budget: int, msg: str) -> None:
    p = batch_log_path(budget)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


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


def unit_all_valid(P) -> bool:
    checks = [status(P, 'teacher', j=j) for j in range(4)]
    checks += [status(P, 'fused'), status(P, 'hu_target'), status(P, 'pce')]
    checks += [status(P, 'run', arm=arm) for arm in ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')]
    return all(checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    a = ap.parse_args()
    budgets = canonical_budgets(a.budgets)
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
    for b in budgets:
        for s in SEEDS:
            for f in FOLDS:
                for init in INITS:
                    P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                    units.append((P, init))
    if not a.execute:
        print(f'dry-run budgets={budgets} units={len(units)} '
              f'model_runs={len(units) * (len(ARMS) + 2)} '
              f'teacher_runs={len(units) * 4} pce_runs={len(units) * 2} rankup_runs={len(units)}')
        return
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    failures = A / 'm1_v2_final/formal/failures'
    failures.mkdir(parents=True, exist_ok=True)
    for b in budgets:
        sp = state_path(b)
        st = json.loads(sp.read_text()) if sp.is_file() else {}
        st.setdefault('started', time.strftime('%F %T'))
        st.update({'budget': b, 'status': 'RUNNING', 'units_total': 30,
                   'stages_total': 30 * STAGES_PER_UNIT,
                   'completed_units': st.get('completed_units', 0)})
        save_state(b, st)
        append_log(b, f'CORE START budgets={budgets} units={sum(1 for x in units if x[0].budget == b)}')
    budget_units = {b: [x for x in units if x[0].budget == b] for b in budgets}
    for b in budgets:
        for i, (P, init) in enumerate(budget_units[b], 1):
            tag = f'lb{P.budget}_s{P.seed}_f{P.fold}_{init}'
            log = A / 'm1_v2_final/formal/logs' / f'{tag}.log'
            st = json.loads(state_path(b).read_text())
            st.update({'unit_index': i, 'current_unit': tag, 'current_stage': 'start',
                       'status': 'RUNNING'})
            save_state(b, st)
            print(f'[{b} {i}/30] {tag}', flush=True)
            append_log(b, f'UNIT {i}/30 START {tag}')
            try:
                for j in range(4):
                    out = P.teacher_path(j)
                    st['current_stage'] = f'teacher{j}'
                    save_state(b, st)
                    reuse, _ = ensure_clean(out, tag, f'teacher{j}', lambda j=j: status(P, 'teacher', j=j))
                    if reuse:
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    rc = run([PY, REPO / 'src/hdtm/train_teacher_hist.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold, '--j', j,
                              '--init', init, '--target', 'gauss', '--out', out], log)
                    if rc or not status(P, 'teacher', j=j):
                        (failures / f'{tag}_teacher{j}.txt').write_text(f'rc={rc}\n{out}\n')
                        raise SystemExit(f'failed teacher {tag} j{j}')
                fused = P.fused_path()
                st['current_stage'] = 'fused'
                save_state(b, st)
                reuse, _ = ensure_clean(fused, tag, 'fused', lambda: status(P, 'fused'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/make_fused_fold.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                              '--init', init, '--target', 'gauss'], log)
                    if rc or not status(P, 'fused'):
                        raise SystemExit(f'failed fused {tag}')
                hu = P.hu_target_path
                st['current_stage'] = 'hu_target'
                save_state(b, st)
                reuse, _ = ensure_clean(hu, tag, 'hu_target', lambda: status(P, 'hu_target'))
                if not reuse:
                    rc = run([PY, REPO / 'tools/make_hu_targets.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                              '--init', init], log)
                    if rc or not status(P, 'hu_target'):
                        raise SystemExit(f'failed H-U target {tag}')
                for arm in ARMS:
                    out = P.student_dir(arm)
                    st['current_stage'] = arm
                    save_state(b, st)
                    reuse, _ = ensure_clean(out, tag, arm, lambda arm=arm: status(P, 'run', arm=arm))
                    if reuse:
                        continue
                    cmd = [PY, REPO / ('src/hdtm/train_hdt.py' if arm in ('hdtm', 'hdtd') else 'src/baselines/train_hist.py'),
                           '--protocol', 'v2', '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                           '--arm', arm, '--init', init, '--out-dir', out]
                    if arm in ('hdtm', 'hdtd'):
                        cmd += ['--fused', fused]
                    if arm == 'hu':
                        cmd += ['--targets', hu]
                    rc = run(cmd, log)
                    if rc or not status(P, 'run', arm=arm):
                        (failures / f'{tag}_{arm}.txt').write_text(f'rc={rc}\n{out}\n')
                        raise SystemExit(f'failed {arm} {tag}')
                ck = P.pretrain_path('pce')
                st['current_stage'] = 'pce_pretrain'
                save_state(b, st)
                reuse, _ = ensure_clean(ck, tag, 'pce_pretrain', lambda: status(P, 'pce'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/pretrain_vad_repr.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                              '--mode', 'pce', '--init', init, '--out', ck], log)
                    if rc or not status(P, 'pce'):
                        raise SystemExit(f'failed P-CE pretrain {tag}')
                out = P.student_dir('pce')
                st['current_stage'] = 'pce_student'
                save_state(b, st)
                reuse, _ = ensure_clean(out, tag, 'pce_student', lambda: status(P, 'run', arm='pce'))
                if not reuse:
                    rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                              '--arm', 'hdtm', '--init', init, '--fused', fused,
                              '--encoder-init', ck, '--out-dir', out], log)
                    if rc or not status(P, 'run', arm='pce'):
                        raise SystemExit(f'failed P-CE student {tag}')
                out = P.student_dir('rankup3d')
                st['current_stage'] = 'rankup3d'
                save_state(b, st)
                reuse, _ = ensure_clean(out, tag, 'rankup3d', lambda: status(P, 'run', arm='rankup3d'))
                if not reuse:
                    rc = run([PY, REPO / 'scripts/vad_research/train_rankup3d_oof.py', '--protocol', 'v2',
                              '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
                              '--init', init, '--out', out], log)
                    if rc or not status(P, 'run', arm='rankup3d'):
                        raise SystemExit(f'failed RankUp {tag}')
                st = json.loads(state_path(b).read_text())
                st['completed_units'] = i
                st['current_stage'] = 'unit_complete'
                save_state(b, st)
                append_log(b, f'UNIT {i}/30 DONE {tag}')
            except BaseException as exc:
                st = json.loads(state_path(b).read_text())
                st.update({'status': 'FAILED', 'last_error': f'{type(exc).__name__}: {exc}'})
                save_state(b, st)
                append_log(b, f'CORE FAILED budget={b} unit={tag} error={exc}')
                raise
        st = json.loads(state_path(b).read_text())
        st.update({'status': 'CORE_DONE', 'completed_units': 30, 'finished': time.strftime('%F %T')})
        save_state(b, st)
        append_log(b, 'CORE DONE')
    print('FORMAL_CORE_DONE')


if __name__ == '__main__':
    main()
