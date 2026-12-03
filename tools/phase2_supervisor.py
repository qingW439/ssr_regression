#!/usr/bin/env python3
"""Wait for P-CE 500, then run phase-2 comparison models one at a time."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
PY = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
MAINT = A / 'm1_v2_final/MAINTENANCE'
STATE = NS / 'PHASE2_SUPERVISOR_STATE.json'
LOG = NS / 'logs/phase2_supervisor.log'
MODELS = ('hu', 'ths', 'hdtd', 'rankup', 'aan', 'sup6', 'uul6', 'hpl', 'rcus')
PCE_LOG = NS / 'logs/pce_500_modelwise.log'
RELEASE = NS / 'PHASE2_USER_RELEASE.json'


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


def model_log(m):
    return NS / 'logs' / f'{m}_500_phase2.log'


def model_done(m):
    p = model_log(m)
    return p.is_file() and 'MODEL DONE' in p.read_text(errors='replace')


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def release_valid(model, index):
    if not RELEASE.is_file():
        return False, 'missing release record'
    try:
        r = json.loads(RELEASE.read_text())
        previous = MODELS[index - 1] if index else 'pce'
        if (r.get('approved') is not True or r.get('model') != model
                or r.get('budget') != 500 or r.get('previous_model') != previous):
            return False, 'release identity mismatch'
        gate = NS / 'model_gates'
        records = (
            (gate / f'{previous}_500_AUDIT.json', 'previous_audit_sha256', previous),
            (gate / f'{model}_500_PREFLIGHT.json', 'next_preflight_sha256', model),
        )
        for path, key, expected_model in records:
            if not path.is_file() or sha_file(path) != r.get(key):
                return False, f'missing or changed {path.name}'
            doc = json.loads(path.read_text())
            if (doc.get('PASS') is not True or doc.get('model') != expected_model
                    or doc.get('budget') != 500):
                return False, f'invalid {path.name}'
            if key == 'previous_audit_sha256' and doc.get('n_units') != 15:
                return False, f'incomplete {path.name}'
        return True, 'PASS'
    except Exception as exc:
        return False, f'release check error: {exc}'


def start(m):
    p = model_log(m)
    out = open(p, 'a')
    proc = subprocess.Popen([PY, REPO / 'tools/run_phase2.py', '--model', m,
                             '--budget', '500', '--execute'],
                            cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True, env=dict(os.environ, SSR_ASSETS=str(A)))
    out.close()
    return proc.pid


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        'models': list(MODELS), 'index': 0, 'restarts': 0, 'status': 'WAIT_PCE'}
    save(state)
    while True:
        if STOP.exists() or MAINT.exists():
            state['status'] = 'STOP_PRIORITY'
            save(state)
            log('STOP/MAINTENANCE present; phase2 supervisor exits')
            return
        if state['index'] >= len(MODELS):
            state['status'] = 'PHASE2_COMPLETE'
            save(state)
            log('phase2 complete')
            return
        if not (PCE_LOG.is_file() and 'MODEL DONE' in PCE_LOG.read_text(errors='replace')):
            state['status'] = 'WAIT_PCE'
            state['last_check'] = time.strftime('%F %T')
            save(state)
            time.sleep(60)
            continue
        m = MODELS[state['index']]
        if model_done(m):
            log(f'{m} done; next')
            state['index'] += 1
            state['restarts'] = 0
            save(state)
            continue
        valid, reason = release_valid(m, state['index'])
        if not valid:
            state['status'] = f'WAIT_USER_{m}'
            save(state)
            log(f'{m} awaits previous-model audit, next-model preflight and user release: {reason}')
            return
        if state['restarts'] >= 3:
            state['status'] = f'BLOCKED_{m}'
            save(state)
            log(f'{m} blocked after 3 attempts; awaiting user instruction')
            return
        pid = start(m)
        state['restarts'] += 1
        state['runner_pid'] = pid
        state['status'] = f'RUNNING_{m}'
        save(state)
        log(f'started {m} pid={pid} attempt={state["restarts"]}')
        # Wait for this model's runner or its MODEL DONE marker.
        while True:
            if STOP.exists() or MAINT.exists():
                state['status'] = 'STOP_PRIORITY'
                save(state)
                return
            if model_done(m):
                break
            try:
                cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
            except Exception:
                cmd = ''
            if 'run_phase2.py' not in cmd:
                break
            time.sleep(30)
        if model_done(m):
            log(f'{m} completed; awaiting audit and next user release')
            state['index'] += 1
            state['restarts'] = 0
            state['status'] = f'WAIT_USER_AFTER_{m}'
            save(state)
            return
        else:
            log(f'{m} runner exited without MODEL DONE; retry')


if __name__ == '__main__':
    main()
