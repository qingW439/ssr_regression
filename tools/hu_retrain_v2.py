#!/usr/bin/env python3
"""Recover the two quarantined old H-U f0 units with the frozen V2 target path.

The quarantine directory keeps the original result.json, so the exact
budget/seed/fold/init are read from that artifact (not guessed).  The old
directory is never deleted; the new formal unit is written only to the V2
per-unit target path and then validated by the real status checker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
PY = A / 'envs/rankup/bin/python'
os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
from lb250_status import check_hu_target, check_run  # noqa: E402
import v2_stage_recovery as recovery  # noqa: E402

OLD_ROOT = A / 'm1_v2_final/formal/quarantine/old_hu_path/lb250'


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    lock = open(A / 'locks/gpu0.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('GPU lock is held; H-U recovery must run alone')
    log = A / 'm1_v2_final/logs/hu_recovery.log'
    records = []
    issues = []
    for init in ('raw', 'uvr_v2'):
        old_result = OLD_ROOT / f'init-{init}/target-gauss/students/hu_s0_f0/result.json'
        rec = {'init': init, 'old_path': str(old_result), 'old_exists': old_result.is_file()}
        if not old_result.is_file():
            issues.append(f'{init}: old quarantine result missing')
            records.append(rec)
            continue
        old = json.loads(old_result.read_text())
        meta = old.get('meta', {})
        identity = {'budget': meta.get('budget'), 'seed': meta.get('seed'),
                    'fold': meta.get('fold'), 'init_kind': meta.get('init_kind'),
                    'target': meta.get('target')}
        rec['old_identity'] = identity
        rec['old_targets'] = old.get('config', {}).get('targets')
        rec['old_result_sha256'] = sha_file(old_result)
        if (identity.get('budget'), identity.get('seed'), identity.get('fold'),
                identity.get('init_kind')) != (250, 0, 0, init):
            issues.append(f'{init}: quarantine identity mismatch {identity}')
            records.append(rec)
            continue
        P = BudgetProtocol(250, 0, 0, protocol='v2', init=init, target='gauss')
        rec['new_target'] = str(P.hu_target_path)
        rec['new_student'] = str(P.student_dir('hu'))
        target_issues = check_hu_target(P)
        if target_issues:
            rec['target_rebuild'] = True
            recovery.ensure_clean(P.hu_target_path, 'lb250_s0_f0_' + init, 'hu_target',
                                  lambda: not target_issues)
            rc = run([PY, REPO / 'tools/make_hu_targets.py', '--protocol', 'v2', '--budget', 250,
                      '--seed', 0, '--fold', 0, '--init', init], log)
            if rc:
                issues.append(f'{init}: target rebuild failed rc={rc}')
                records.append(rec)
                continue
            target_issues = check_hu_target(P)
        rec['target_issues'] = target_issues
        if target_issues:
            issues.append(f'{init}: new V2 target invalid')
            records.append(rec)
            continue
        existing = check_run(P, 'hu')
        if existing:
            old_path = P.student_dir('hu')
            rec['quarantined_invalid_new'] = str(recovery.quarantine(
                old_path, 'lb250_s0_f0_' + init, 'hu', 'invalid pre-recovery H-U output'))
            rc = run([PY, REPO / 'src/baselines/train_hist.py', '--protocol', 'v2',
                      '--budget', 250, '--seed', 0, '--fold', 0, '--arm', 'hu',
                      '--init', init, '--targets', P.hu_target_path,
                      '--out-dir', P.student_dir('hu')], log)
            rec['train_rc'] = rc
        else:
            rec['reused'] = True
            rc = 0
        final_issues = check_run(P, 'hu')
        rec['final_issues'] = final_issues
        if rc or final_issues:
            issues.append(f'{init}: recovered H-U invalid')
        else:
            rep = json.loads((P.student_dir('hu') / 'result.json').read_text())
            rec['new_targets'] = rep.get('config', {}).get('targets')
            rec['new_result_sha256'] = sha_file(P.student_dir('hu') / 'result.json')
            rec['new_oof_sha256'] = sha_file(P.student_dir('hu') / 'oof_predictions.parquet')
            rec['valid'] = True
        records.append(rec)
    report = {'PASS': not issues, 'issues': issues, 'units': records,
              'identified_from': str(OLD_ROOT), 'finished': time.strftime('%F %T')}
    out = A / 'm1_v2_final/HU_RECOVERY_RETRAIN.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'PASS': report['PASS'], 'issues': issues,
                      'units': [{k: r.get(k) for k in ('init', 'old_identity', 'new_target',
                                                       'reused', 'train_rc', 'valid')}
                                for r in records]}, indent=2))
    return 0 if report['PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
