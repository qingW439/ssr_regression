#!/usr/bin/env python3
"""Persistent model-major supervisor: HDT-M then P-CE, STOP priority, resume."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
PY = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
RUNNER = REPO / 'tools/run_modelwise.py'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
MAINT = A / 'm1_v2_final/MAINTENANCE'
STATE = NS / 'MODELWISE_SUPERVISOR_STATE.json'
LOG = NS / 'logs/modelwise_supervisor.log'
LOCK = A / 'locks/modelwise_supervisor.lock'


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def find_runner():
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except Exception:
            continue
        if 'run_modelwise.py' in cmd and '--execute' in cmd:
            return int(d.name), cmd.strip()
    return None, None


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


def model_log(model, budget):
    return NS / 'logs' / f'{model}_{budget}_modelwise.log'


def done(model, budget):
    p = model_log(model, budget)
    return p.is_file() and 'MODEL DONE' in p.read_text(errors='replace')


def progress(model, budget):
    p = model_log(model, budget)
    if not p.is_file():
        return 0
    return p.read_text(errors='replace').count('UNIT DONE')


def start(model, budget):
    out = open(model_log(model, budget), 'a')
    p = subprocess.Popen([PY, RUNNER, '--model', model, '--budget', str(budget), '--execute'],
                         cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True, env=dict(os.environ, SSR_ASSETS=str(A)))
    out.close()
    return p.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['hdtm', 'pce'])
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--interval', type=int, default=30)
    a = ap.parse_args()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK, 'w')
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another modelwise supervisor is active')
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        'started': time.strftime('%F %T'), 'restarts': 0, 'model_index': 0,
        'models': a.models, 'budget': a.budget}
    state.setdefault('progress', 0)
    save(state)
    while True:
        if STOP.exists() or MAINT.exists():
            state['status'] = 'STOP_PRIORITY'
            save(state)
            log('STOP/MAINTENANCE present; modelwise supervisor exits')
            break
        idx = state['model_index']
        if idx >= len(state['models']):
            state['status'] = 'ALL_MODELS_DONE'
            save(state)
            log('all modelwise models done')
            break
        model = state['models'][idx]
        if done(model, a.budget):
            log(f'{model} already done; advance')
            state['model_index'] += 1
            state['restarts'] = 0
            state['progress'] = 0
            save(state)
            continue
        pm = progress(model, a.budget)
        if pm > state.get('progress', 0):
            state['progress'] = pm
            state['restarts'] = 0
            log(f'{model} progress={pm}; retry counter reset')
        pid, cmd = find_runner()
        if pid:
            state['status'] = 'RUNNING'
            state['runner_pid'] = pid
            state['last_check'] = time.strftime('%F %T')
        else:
            if state['restarts'] >= 5:
                state['status'] = 'BLOCKED_RETRY_LIMIT'
                save(state)
                log(f'{model} retry limit reached')
                break
            pid = start(model, a.budget)
            state['restarts'] += 1
            state['runner_pid'] = pid
            state['status'] = 'RESTARTED'
            log(f'started {model} runner pid={pid} attempt={state["restarts"]}')
        save(state)
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
