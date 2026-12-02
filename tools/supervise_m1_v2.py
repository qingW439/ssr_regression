#!/usr/bin/env python3
"""Persistent supervisor for the budget-gated M1 V2 queue.

It monitors (does not duplicate) the runner, snapshots failures, detects
model/acceptance-code drift, and restarts a dead runner with exactly the same
budget list.  It never edits model/loss/training code and never changes the
experiment protocol.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
PY = A / 'envs/rankup/bin/python'
RUNNER = REPO / 'tools/run_m1_v2_all.py'
RUN_SH = REPO / 'tools/run_m1_v2_all.sh'
STATE = A / 'm1_v2_final/SUPERVISOR_STATE.json'
LOG = A / 'm1_v2_final/SUPERVISOR.log'
AUTO_STATE = A / 'm1_v2_final/AUTONOMOUS_RUN_STATE.json'
AUTO_LOG = A / 'm1_v2_final/AUTONOMOUS_RUN.log'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
LOCK = A / 'locks/supervisor.lock'
RUN_STATE = A / 'm1_v2_final/run_state'
BATCH_LOG = A / 'm1_v2_final/logs'
CANONICAL_BUDGETS = (500, 250, 1000)
MODEL_FILES = [
    'src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py',
    'src/baselines/train_hist.py', 'src/hdtm/pretrain_vad_repr.py',
    'src/hdtm/dataset_protocol_v2.py', 'src/hdtm/budget_protocol.py',
    'src/hdtm/initialization.py', 'src/hdtm/artifact_meta.py',
    'src/hdtm/hist_loss.py', 'scripts/vad_research/train_rankup3d_oof.py',
    'tools/make_hu_targets.py', 'tools/run_v2_formal_core.py',
    'tools/run_m1_v2_all.py', 'tools/lb250_status.py',
]


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {msg}"
    with open(LOG, 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


def batch_state(b):
    p = RUN_STATE / f'budget_{b}.json'
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def batch_summary(budgets):
    return {str(b): batch_state(b).get('status', 'NOT_STARTED') for b in budgets}


def current_budget(budgets):
    for b in budgets:
        if batch_state(b).get('status') != 'ACCEPTED':
            return b
    return budgets[-1]


def save_auto(budgets, state):
    AUTO_STATE.parent.mkdir(parents=True, exist_ok=True)
    data = {'budgets': budgets, 'per_budget': batch_summary(budgets),
            'current_budget': current_budget(budgets),
            'current_unit': state.get('current_unit'),
            'runner': state.get('runner'), 'updated': time.strftime('%F %T'),
            'runner_pid': state.get('managed_pid'), 'status': state.get('status')}
    tmp = AUTO_STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(AUTO_STATE)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model_hash():
    return {str(p.relative_to(REPO)): sha(p) for p in map(lambda x: REPO / x, MODEL_FILES) if p.is_file()}


def find_runner():
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except Exception:
            continue
        if 'run_m1_v2_all.py' in cmd and '--execute' in cmd:
            st = (d / 'stat').read_text().split()[21]
            return {'pid': int(d.name), 'start': st, 'cmd': cmd.strip(), 'alive': True}
    return None


def lock_free():
    try:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        f = open(A / 'locks/gpu0.lock', 'w')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return True
        finally:
            f.close()
    except OSError:
        return False


def gpu():
    try:
        import torch
        if not torch.cuda.is_available():
            return {'cuda': False}
        free, total = torch.cuda.mem_get_info()
        return {'cuda': True, 'device': torch.cuda.get_device_name(0),
                'free_gib': round(free / 1024 ** 3, 2), 'total_gib': round(total / 1024 ** 3, 2)}
    except Exception as exc:
        return {'cuda': False, 'error': str(exc)}


def snapshot(reason, info, budget):
    stamp = time.strftime('%Y%m%dT%H%M%S')
    d = A / 'm1_v2_final/failures' / f'{stamp}_{reason}'
    d.mkdir(parents=True, exist_ok=True)
    logp = BATCH_LOG / f'budget_{budget}.log'
    tail = logp.read_text(errors='replace').splitlines()[-4000:] if logp.exists() else []
    (d / 'autonomous_tail.log').write_text('\n'.join(tail))
    (d / 'meta.json').write_text(json.dumps(info, indent=2) + '\n')
    (d / 'git.txt').write_text(subprocess.check_output(['git', '-C', str(REPO), 'status', '--short'], text=True)
                               + subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True))
    (d / 'gpu.json').write_text(json.dumps(gpu(), indent=2) + '\n')
    tb = [i for i, l in enumerate(tail) if 'Traceback' in l]
    if tb:
        (d / 'traceback.txt').write_text('\n'.join(tail[tb[-1]:]))
    return d


def start_runner(budgets):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = open(AUTO_LOG, 'a')
    cmd = ['bash', str(RUN_SH), '--execute', '--resume', '--no-prompt',
           '--preflight', 'skip', '--budgets', *[str(b) for b in budgets]]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True, env=dict(os.environ, SSR_ASSETS=str(A)))
    out.close()
    log(f'spawned runner pid={p.pid} budgets={budgets}')
    return p.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--interval', type=int, default=30)
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    ap.add_argument('--reset-state', action='store_true',
                    help='back up supervisor state and start a fresh run with the requested budgets')
    a = ap.parse_args()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK, 'w')
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another supervisor is active')
    if a.reset_state and STATE.exists():
        backup = STATE.with_name(f"SUPERVISOR_STATE.pre_budget_{time.strftime('%Y%m%dT%H%M%S')}.json")
        STATE.replace(backup)
        log(f'state reset requested; old state backed up to {backup}')
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    persisted = canonical_budgets(state.get('budgets')) if state.get('budgets') else None
    budgets = canonical_budgets(a.budgets) if a.budgets else (persisted or list(CANONICAL_BUDGETS))
    if persisted and budgets != persisted and not a.reset_state:
        raise SystemExit(f'budget set changed {persisted} -> {budgets}; use --reset-state after review')
    state['budgets'] = budgets
    state.setdefault('started', time.strftime('%F %T'))
    state.setdefault('restarts', 0)
    state.setdefault('retry_limit', 5)
    state.setdefault('started_once', False)
    state.setdefault('last_progress_unit', None)
    state.setdefault('managed_pid', None)
    state['supervisor_pid'] = os.getpid()
    state['budget_status'] = batch_summary(budgets)
    current_hash = model_hash()
    if state.get('model_hash') and current_hash != state['model_hash']:
        state['code_drift'] = True
        log('MODEL/ACCEPTANCE CODE DRIFT detected; automatic restart disabled until reviewed')
    else:
        state['code_drift'] = False
    state['model_hash'] = current_hash
    save(state)
    while True:
        if STOP.exists():
            log('stop flag found; supervisor exits without touching training')
            state['status'] = 'STOPPED_BY_FLAG'
            save(state)
            break
        existing = find_runner()
        state['budget_status'] = batch_summary(budgets)
        cur = current_budget(budgets)
        state['current_budget'] = cur
        if existing:
            state['managed_pid'] = existing['pid']
            state['managed_start'] = existing['start']
            state['runner'] = 'RUNNING'
            state['started_once'] = True
        else:
            state['runner'] = 'STOPPED'
        logp = BATCH_LOG / f'budget_{cur}.log'
        if logp.exists():
            state['log_mtime'] = time.strftime('%F %T', time.localtime(logp.stat().st_mtime))
            lines = logp.read_text(errors='replace').splitlines()
            cur_lines = [l for l in lines if 'UNIT ' in l and '/30 START ' in l]
            state['current_unit'] = cur_lines[-1].split('START ', 1)[-1].strip() if cur_lines else None
            state['log_age_sec'] = int(time.time() - logp.stat().st_mtime)
        else:
            state['current_unit'] = None
            state['log_age_sec'] = 0
        if state.get('current_unit') and state['current_unit'] != state.get('last_progress_unit'):
            state['last_progress_unit'] = state['current_unit']
            state['restarts'] = 0
        all_done = all(batch_state(b).get('status') == 'ACCEPTED' for b in budgets)
        state['gpu'] = gpu()
        state['gpu_lock_free'] = lock_free()
        state['last_check'] = time.strftime('%F %T')
        state['core_phase'] = batch_state(cur).get('status')
        if not existing:
            if all_done:
                state['status'] = 'CORE_COMPLETE'
                save(state)
                save_auto(budgets, state)
                log('all budgets ACCEPTED; supervisor idle')
                break
            if a.no_restart:
                state['status'] = 'STOPPED_NO_RESTART'
            elif state.get('code_drift'):
                state['status'] = 'BLOCKED_CODE_DRIFT'
            elif not state.get('started_once'):
                pid = start_runner(budgets)
                state['managed_pid'] = pid
                state['started_once'] = True
                state['status'] = 'STARTED'
                log(f'initial runner started pid={pid} budgets={budgets}')
            elif state['restarts'] >= state.get('retry_limit', 5):
                state['status'] = 'BLOCKED_RETRY_LIMIT'
                log('retry limit reached')
            else:
                snapshot('runner_exit', {'state': state, 'budget': cur}, cur)
                state['restarts'] += 1
                pid = start_runner(budgets)
                state['managed_pid'] = pid
                state['status'] = 'RESTARTED'
                log(f'runner exited; restarted pid={pid} attempt={state["restarts"]} budgets={budgets}')
        else:
            state['status'] = 'STALL_WARNING' if state.get('log_age_sec', 0) > 5400 else 'MONITORING'
        save(state)
        save_auto(budgets, state)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
