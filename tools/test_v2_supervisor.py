#!/usr/bin/env python3
"""Supervisor safety tests; never removes STOP or starts formal training."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'ssr_regression'
PY = A / 'envs/rankup/bin/python'
LOG = A / 'm1_v2_final/SUPERVISOR.log'


def run_once():
    return subprocess.run([PY, R / 'tools/supervise_m1_v2.py', '--once', '--no-restart'],
                          capture_output=True, text=True, timeout=60)


def main():
    results = []
    assert (A / 'm1_v2_final/SUPERVISOR_STOP').exists(), 'STOP must exist before tests'
    r = run_once()
    results.append({'case': 'stop_flag', 'rc': r.returncode,
                    'stopped': 'stop flag' in (r.stdout + r.stderr)})
    # duplicate lock: hold the lock, then launch a second supervisor
    lock = open(A / 'locks/supervisor.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r2 = subprocess.run([PY, R / 'tools/supervise_m1_v2.py', '--once', '--no-restart'],
                        capture_output=True, text=True, timeout=60)
    lock.close()
    results.append({'case': 'duplicate_supervisor', 'rc': r2.returncode,
                    'rejected': 'another supervisor is active' in (r2.stdout + r2.stderr)})
    # STOP must still exist; no runner should have been launched
    assert (A / 'm1_v2_final/SUPERVISOR_STOP').exists()
    procs = subprocess.check_output(['bash', '-lc',
                                     "ps -eo cmd | grep -E 'run_m1_v2_all.py --execute|run_v2_formal_core.py --execute' | grep -v grep || true"],
                                    text=True).strip()
    results.append({'case': 'no_runner_started', 'clear': procs == ''})
    assert all(all(v for k, v in x.items() if k not in ('case', 'rc')) for x in results)
    out = {'status': 'PASS', 'tests': results, 'test_only': True}
    (A / 'm1_v2_final/SUPERVISOR_TEST_RESULTS.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
