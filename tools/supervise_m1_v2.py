#!/usr/bin/env python3
"""Persistent supervisor for the M1 V2 autonomous queue.

It monitors (does not duplicate) the runner, snapshots failures, detects model-code
drift, and restarts a dead runner with --resume up to a fixed retry limit.
It never edits model/loss/training code and never changes the experiment protocol.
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
MODEL_FILES = [
    'src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py',
    'src/baselines/train_hist.py', 'src/hdtm/pretrain_vad_repr.py',
    'src/hdtm/dataset_protocol_v2.py', 'src/hdtm/budget_protocol.py',
    'src/hdtm/initialization.py', 'src/hdtm/artifact_meta.py',
    'src/hdtm/hist_loss.py', 'scripts/vad_research/train_rankup3d_oof.py',
    'tools/make_hu_targets.py', 'tools/run_v2_formal_core.py', 'tools/run_m1_v2_all.py',
]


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


def save_auto(auto):
    AUTO_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = AUTO_STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(auto, indent=2) + '\n')
    tmp.replace(AUTO_STATE)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model_hash():
    return {str(p.relative_to(REPO)): sha(p) for p in map(lambda x: REPO / x, MODEL_FILES) if p.is_file()}


def proc(pid):
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
        stat = Path(f'/proc/{pid}/stat').read_text().split()
        start = stat[21]
        return {'pid': pid, 'cmd': cmd, 'start': start, 'alive': True}
    except Exception:
        return {'pid': pid, 'alive': False}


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


def snapshot(reason, info):
    stamp = time.strftime('%Y%m%dT%H%M%S')
    d = A / 'm1_v2_final/failures' / f'{stamp}_{reason}'
    d.mkdir(parents=True, exist_ok=True)
    tail = AUTO_LOG.read_text(errors='replace').splitlines()[-4000:] if AUTO_LOG.exists() else []
    (d / 'autonomous_tail.log').write_text('\n'.join(tail))
    (d / 'meta.json').write_text(json.dumps(info, indent=2) + '\n')
    (d / 'git.txt').write_text(subprocess.check_output(['git', '-C', str(REPO), 'status', '--short'], text=True)
                               + subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True))
    (d / 'gpu.json').write_text(json.dumps(gpu(), indent=2) + '\n')
    tb = [i for i, l in enumerate(tail) if 'Traceback' in l]
    if tb:
        (d / 'traceback.txt').write_text('\n'.join(tail[tb[-1]:]))
    return d


def start_runner():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = open(AUTO_LOG, 'a')
    p = subprocess.Popen(['bash', str(RUN_SH), '--execute', '--resume', '--no-prompt'],
                         cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True, env=dict(os.environ, SSR_ASSETS=str(A)))
    out.close()
    return p.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--interval', type=int, default=30)
    a = ap.parse_args()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK, 'w')
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another supervisor is active')
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state.setdefault('started', time.strftime('%F %T'))
    state.setdefault('restarts', 0)
    state.setdefault('managed_pid', None)
    state.setdefault('model_hash', model_hash())
    state['supervisor_pid'] = os.getpid()
    drift = model_hash() != state['model_hash']
    if drift:
        state['code_drift'] = True
        log('MODEL CODE DRIFT detected; automatic restart disabled until reviewed')
    save(state)
    while True:
        if STOP.exists():
            log('stop flag found; supervisor exits without touching training')
            break
        existing = find_runner()
        if existing:
            state['managed_pid'] = existing['pid']
            state['managed_start'] = existing['start']
            state['runner'] = 'RUNNING'
        else:
            state['runner'] = 'STOPPED'
        auto = json.loads(AUTO_STATE.read_text()) if AUTO_STATE.exists() else {}
        state['core_phase'] = auto.get('phases', {}).get('core')
        if AUTO_LOG.exists():
            state['log_mtime'] = time.strftime('%F %T', time.localtime(AUTO_LOG.stat().st_mtime))
            lines = AUTO_LOG.read_text(errors='replace').splitlines()
            cur = [l for l in lines if l.startswith('[') and '/90]' in l]
            state['current_unit'] = cur[-1] if cur else None
            state['log_age_sec'] = int(time.time() - AUTO_LOG.stat().st_mtime)
        if existing:
            auto.setdefault('phases', {})['core'] = 'RUNNING'
            auto['current_unit'] = state.get('current_unit')
            auto['updated'] = time.strftime('%F %T')
            auto['runner_pid'] = existing['pid']
            save_auto(auto)
        state['gpu'] = gpu()
        state['gpu_lock_free'] = lock_free()
        state['last_check'] = time.strftime('%F %T')
        if not existing:
            if auto.get('phases', {}).get('core') == 'SUCCESS':
                state['status'] = 'CORE_COMPLETE'
                save(state)
                log('core phase SUCCESS; supervisor idle')
                break
            if a.no_restart:
                state['status'] = 'STOPPED_NO_RESTART'
            elif state.get('code_drift'):
                state['status'] = 'BLOCKED_CODE_DRIFT'
            elif state['restarts'] >= 3:
                state['status'] = 'BLOCKED_RETRY_LIMIT'
                log('retry limit reached')
            else:
                snapshot('runner_exit', {'state': state, 'auto': auto})
                state['restarts'] += 1
                pid = start_runner()
                state['managed_pid'] = pid
                state['status'] = 'RESTARTED'
                log(f'runner exited; restarted pid={pid} attempt={state["restarts"]}')
        else:
            if state.get('log_age_sec', 0) > 5400:
                state['status'] = 'STALL_WARNING'
            else:
                state['status'] = 'MONITORING'
        save(state)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
