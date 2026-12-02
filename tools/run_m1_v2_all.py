#!/usr/bin/env python3
"""Autonomous M1 V2 runner: checks, core matrix, audit/report hooks."""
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
STATE = A / 'm1_v2_final/AUTONOMOUS_RUN_STATE.json'
LOG = A / 'm1_v2_final/AUTONOMOUS_RUN.log'


def append(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-prompt', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not a.execute and not a.dry_run:
        raise SystemExit('use --execute --resume --no-prompt')
    state = json.loads(STATE.read_text()) if STATE.exists() else {'phases': {}}
    state['updated'] = time.strftime('%F %T')
    state['git_head'] = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if a.dry_run:
        print('dry-run: core matrix 90 units; supplements not implemented')
        return
    if (A / 'm1_v2_final/SUPERVISOR_STOP').exists():
        raise SystemExit('MAINTENANCE: formal queue disabled until explicit release')
    append('AUTONOMOUS START')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('BLOCKED: torch.cuda unavailable')
    os.environ.setdefault('SSR_ASSETS', str(A))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MALLOC_ARENA_MAX='1')
    state['phases']['env'] = 'SUCCESS'; save(state)
    # UVR and smoke are prerequisites; reuse verified assets.
    if not (A / 'pretrained/roberta-base-uvr-v2/INIT_MANIFEST.json').is_file():
        append('training UVR-v2')
        rc = subprocess.run([PY, REPO / 'tools/train_uvr_v2.py'], env=env).returncode
        if rc:
            state['phases']['uvr'] = 'FAILED'; save(state); return 1
    state['phases']['uvr'] = 'SUCCESS'; save(state)
    smoke_log = A / 'm1_v2_final/_smoke/smoke.log'
    if not smoke_log.is_file() or 'smoke DONE' not in smoke_log.read_text():
        append('running smoke')
        rc = subprocess.run(['bash', REPO / 'tools/run_v2_smoke.sh'], env=env).returncode
        if rc:
            state['phases']['smoke'] = 'FAILED'; save(state); return 1
    state['phases']['smoke'] = 'SUCCESS'; save(state)
    append('starting core matrix (90 units)')
    rc = subprocess.run([PY, REPO / 'tools/run_v2_formal_core.py', '--execute'], env=env).returncode
    state['phases']['core'] = 'SUCCESS' if rc == 0 else 'FAILED'
    save(state)
    if rc:
        append(f'core failed rc={rc}')
        return rc
    append('core matrix complete')
    state['phases']['supplements'] = 'NOT_IMPLEMENTED'
    state['status'] = 'M1_V2_PARTIAL'
    save(state)
    append('AUTONOMOUS DONE (core only; supplements NOT_IMPLEMENTED)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
