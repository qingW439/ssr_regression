#!/usr/bin/env python3
"""Real training-interruption / quarantine / retrain / status drill.

Runs in an isolated namespace under m1_v2_final/recovery_drill (never in the
formal namespace), kills a real H-S training process after it has written
base.pth but before result.json, quarantines the real partial output, retrains
the same unit to completion, and verifies it with the real status checker.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
PY = A / 'envs/rankup/bin/python'
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
import v2_stage_recovery as recovery  # noqa: E402

MODEL_FILES = [
    'src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py',
    'src/baselines/train_hist.py', 'src/hdtm/pretrain_vad_repr.py',
    'src/hdtm/dataset_protocol_v2.py', 'src/hdtm/budget_protocol.py',
    'src/hdtm/initialization.py', 'src/hdtm/artifact_meta.py',
    'src/hdtm/hist_loss.py', 'scripts/vad_research/train_rankup3d_oof.py',
    'tools/make_hu_targets.py', 'tools/run_v2_formal_core.py',
    'tools/run_m1_v2_all.py', 'tools/lb250_status.py',
]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def model_hash():
    return {rel: sha_file(REPO / rel) for rel in MODEL_FILES if (REPO / rel).is_file()}


def status(P, arm):
    cmd = [PY, REPO / 'tools/lb250_status.py', 'run', '--protocol', 'v2',
           '--budget', P.budget, '--seed', P.seed, '--fold', P.fold,
           '--init', P.init_kind, '--arm', arm, '--quiet']
    return subprocess.run([str(x) for x in cmd], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def launch(P, out: Path, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, 'a')
    f.write(f"\n[{time.strftime('%F %T')}] DRILL launch arm=hs out={out}\n")
    f.flush()
    cmd = [PY, REPO / 'src/baselines/train_hist.py', '--protocol', 'v2',
           '--budget', P.budget, '--seed', P.seed, '--fold', P.fold, '--arm', 'hs',
           '--init', P.init_kind, '--out-dir', out]
    p = subprocess.Popen([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT,
                         start_new_session=True, cwd=str(REPO))
    return p, f


def kill_tree(p):
    if p.poll() is not None:
        return False
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        p.kill()
    try:
        p.wait(timeout=20)
    except Exception:
        pass
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attempts', type=int, default=2)
    a = ap.parse_args()
    stamp = time.strftime('%Y%m%dT%H%M%S')
    drill = A / 'm1_v2_final/recovery_drill' / stamp
    namespace = drill / 'formal'
    drill.mkdir(parents=True, exist_ok=True)
    os.environ['SSR_ASSETS'] = str(A)
    os.environ['SSR_V2_NAMESPACE'] = str(namespace)
    lock = open(A / 'locks/gpu0.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('GPU lock is held; drill must run alone')
    P = BudgetProtocol(250, 0, 0, protocol='v2', init='raw', target='gauss')
    out = P.student_dir('hs')
    log = drill / 'drill.log'
    formal = A / 'm1_v2_final/formal'
    marker = drill / 'formal.marker'
    marker.write_text(time.strftime('%F %T') + '\n')
    records = []
    interrupted = False
    proc = None
    fh = None
    for attempt in range(1, a.attempts + 1):
        if out.exists():
            # Each attempt is independent and isolated.
            shutil.rmtree(out)
        proc, fh = launch(P, out, log)
        started = time.time()
        saw_base = False
        while time.time() - started < 360:
            if (out / 'base.pth').is_file():
                saw_base = True
                break
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        killed = kill_tree(proc) if proc.poll() is None else False
        fh.close()
        valid_after_kill = status(P, 'hs')
        partial = [str(p.relative_to(drill)) for p in out.rglob('*') if p.is_file()] if out.exists() else []
        rec = {'attempt': attempt, 'saw_base_pth': saw_base, 'killed': killed,
               'exited_rc': proc.returncode, 'status_after_kill_valid': valid_after_kill,
               'partial_files': partial, 'elapsed_sec': round(time.time() - started, 1)}
        records.append(rec)
        if saw_base and killed and not valid_after_kill and (out / 'base.pth').is_file():
            interrupted = True
            break
        # If we missed the readout window, retry with a fresh directory.
    report = {'PASS': False, 'started': stamp, 'drill_dir': str(drill),
              'namespace': str(namespace), 'formal_namespace': str(formal),
              'model_sha': model_hash(), 'attempts': records}
    if not interrupted:
        report['error'] = 'could not catch a real partial H-S artifact'
        (A / 'm1_v2_final/RECOVERY_DRILL.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return 1
    # Real quarantine of the real partial directory.
    recovery.QUARANTINE = drill / 'quarantine'
    dest = recovery.quarantine(out, 'drill', 'hs', 'real training interruption drill')
    qmeta = None
    if dest:
        qm = (dest / '_quarantine.json') if dest.is_dir() else dest.with_name(dest.name + '.quarantine.json')
        qmeta = json.loads(qm.read_text()) if qm.is_file() else None
    report['quarantine'] = {'dest': str(dest), 'manifest': qmeta}
    # Retrain from a clean path.
    fh = open(log, 'a')
    fh.write(f"\n[{time.strftime('%F %T')}] DRILL retrain after quarantine\n")
    fh.flush()
    cmd = [PY, REPO / 'src/baselines/train_hist.py', '--protocol', 'v2',
           '--budget', P.budget, '--seed', P.seed, '--fold', P.fold, '--arm', 'hs',
           '--init', P.init_kind, '--out-dir', out]
    rc = subprocess.run([str(x) for x in cmd], stdout=fh, stderr=subprocess.STDOUT).returncode
    fh.close()
    valid = status(P, 'hs')
    report['retrain'] = {'rc': rc, 'status_valid': valid, 'out': str(out)}
    # No formal file may be newer than the marker.
    touched = [str(p) for p in formal.rglob('*') if p.is_file() and p.stat().st_mtime > marker.stat().st_mtime]
    report['formal_touched_files'] = touched[:20]
    report['formal_untouched'] = not touched
    report['rerun_valid'] = bool(valid)
    report['PASS'] = bool(dest and qmeta and valid and not touched and rc == 0)
    (A / 'm1_v2_final/RECOVERY_DRILL.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('PASS', 'drill_dir', 'quarantine', 'retrain',
                                             'formal_untouched', 'attempts')}, indent=2))
    return 0 if report['PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
