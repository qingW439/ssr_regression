#!/usr/bin/env python3
"""Minimal clean-core supervisor: serial runner, STOP priority, max 5 retries."""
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
RUNNER = REPO / 'tools/run_clean_core.py'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
MAINT = A / 'm1_v2_final/MAINTENANCE'
STATE = NS / 'CLEAN_SUPERVISOR_STATE.json'
LOG = NS / 'logs/clean_supervisor.log'
LOCK = A / 'locks/clean_supervisor.lock'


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
        if 'run_clean_core.py' in cmd and '--execute' in cmd:
            return int(d.name), cmd.strip()
    return None, None


def progress_marker():
    return len(list(NS.glob('formal/lb*/init-*/target-gauss/CLEAN_META*.json')))


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


def start(budgets, models):
    out = open(NS / 'logs/runner.log', 'a')
    cmd = [PY, RUNNER, '--execute', '--budgets', *[str(b) for b in budgets],
           '--models', *models]
    p = subprocess.Popen([str(x) for x in cmd], cwd=str(REPO), stdout=out,
                         stderr=subprocess.STDOUT, start_new_session=True,
                         env=dict(os.environ, SSR_ASSETS=str(A)))
    out.close()
    return p.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=[500])
    ap.add_argument('--models', nargs='+', default=['hs', 'hdtm', 'pce'])
    ap.add_argument('--interval', type=int, default=30)
    a = ap.parse_args()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK, 'w')
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another clean supervisor is active')
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        'started': time.strftime('%F %T'), 'restarts': 0, 'budgets': a.budgets,
        'models': a.models}
    state['supervisor_pid'] = os.getpid()
    state.setdefault('progress_marker', progress_marker())
    save(state)
    while True:
        if STOP.exists() or MAINT.exists():
            state['status'] = 'STOP_PRIORITY'
            save(state)
            log('STOP/MAINTENANCE present; clean supervisor exits')
            break
        pm = progress_marker()
        if pm > state.get('progress_marker', 0):
            state['progress_marker'] = pm
            state['restarts'] = 0
            log(f'progress detected ({pm} metadata bindings); retry counter reset')
        pid, cmd = find_runner()
        if pid:
            state['runner_pid'] = pid
            state['status'] = 'RUNNING'
            state['last_check'] = time.strftime('%F %T')
        else:
            # If the runner finished cleanly, its log ends with CLEAN_CORE_DONE.
            logp = NS / 'logs/clean_core.log'
            if logp.exists() and 'CLEAN_CORE_DONE' in logp.read_text(errors='replace'):
                state['status'] = 'CLEAN_CORE_DONE'
                save(state)
                log('clean core done')
                break
            if state['restarts'] >= 5:
                state['status'] = 'BLOCKED_RETRY_LIMIT'
                save(state)
                log('retry limit reached')
                break
            pid = start(a.budgets, a.models)
            state['restarts'] += 1
            state['runner_pid'] = pid
            state['status'] = 'RESTARTED'
            log(f'started clean runner pid={pid} attempt={state["restarts"]}')
        save(state)
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
