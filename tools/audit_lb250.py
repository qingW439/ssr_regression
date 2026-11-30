#!/usr/bin/env python3
"""Audit LB250 assets (default: all 15 formal units).

Checks the unlabeled pool, then every protocol, teacher cache, fused cache,
P-CE checkpoint and student run with the same strict validators used by the
formal queue (tools/lb250_status.py).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from lb250_status import check_teacher, check_fused, check_pce, check_run  # noqa: E402

DIMS = ('V', 'A', 'D')
UNITS = [(s, f) for s in range(3) for f in range(5)]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def audit_pool():
    pool = json.loads((A / 'm1_v2_assets/lb250_protocol/UNLABELED_POOL.json').read_text())
    u_ids = [str(x) for x in np.load(A / 'm1_v2_assets/lb250_protocol/u_ids.npy', allow_pickle=True)]
    same_as_500 = u_ids == [str(x) for x in np.load(A / 'm1_v2_assets/u_ids.npy', allow_pickle=True)]
    out = {'n': len(u_ids), 'same_as_500_order': same_as_500,
           'declared_sha': pool['u_ids_sha256'], 'file_sha': sha_file(A / 'm1_v2_assets/lb250_protocol/u_ids.npy'),
           'per_seed': {}, 'ok': True}
    for s in range(3):
        lb = pd.read_parquet(A / f'data/emobank_processed/lb250_s{s}/train_lb.parquet')
        ul = pd.read_parquet(A / f'data/emobank_processed/lb250_s{s}/train_ulb.parquet').set_index('id')
        present = sum(1 for i in u_ids if i in ul.index)
        rec = {'present': present, 'labels': len(lb), 'unlabeled': len(ul),
               'label_overlap': len(set(u_ids) & set(lb['id']))}
        rec['ok'] = present == len(u_ids) and rec['label_overlap'] == 0
        out['per_seed'][str(s)] = rec
        out['ok'] &= rec['ok']
    out['ok'] &= same_as_500
    return out


def audit_protocol():
    out = {'units': [], 'ok': True}
    for s, f in UNITS:
        r = BudgetProtocol(250, s, f).validate()
        exp = {'n_labels': 250, 'n_outer': 50, 'n_student_train': 200, 'n_student_holdout': 50,
               'n_teacher_train': 150, 'n_teacher_holdout': 50, 'n_unlabeled': 6657, 'pce_steps_bs16': 417}
        ok = all(r[k] == v for k, v in exp.items())
        out['units'].append({'unit': f's{s}f{f}', 'ok': ok})
        out['ok'] &= ok
    return out


def audit_caches():
    out = {'units': [], 'ok': True}
    for s, f in UNITS:
        P = BudgetProtocol(250, s, f)
        issues = check_fused(P)
        fused = np.load(P.fused_path(), allow_pickle=True)
        teacher_ok = [check_teacher(P, j) == [] for j in range(4)]
        rec = {'unit': f's{s}f{f}', 'issues': issues, 'fusion_ok': not issues,
               'fused_sha256': sha_file(P.fused_path()),
               'teachers_ok': all(teacher_ok),
               'u_std': [round(float(x), 4) for x in fused['u_value'].std(0)],
               'u_min': [round(float(x), 4) for x in fused['u_value'].min(0)],
               'u_max': [round(float(x), 4) for x in fused['u_value'].max(0)]}
        rec['ok'] = not issues and all(teacher_ok)
        out['units'].append(rec)
        out['ok'] &= rec['ok']
    return out


def audit_pce():
    out = {'units': [], 'ok': True}
    for s, f in UNITS:
        P = BudgetProtocol(250, s, f)
        issues = check_pce(P)
        rec = {'unit': f's{s}f{f}', 'ok': not issues, 'issues': issues}
        out['units'].append(rec)
        out['ok'] &= rec['ok']
    return out


def audit_runs():
    out = {'units': [], 'ok': True}
    for arm in ('hs', 'hdtm', 'pce', 'rankup3d'):
        for s, f in UNITS:
            P = BudgetProtocol(250, s, f)
            issues = check_run(P, arm)
            rec = {'model': arm, 'unit': f's{s}f{f}', 'issues': issues, 'ok': not issues}
            if not issues:
                rep = json.loads((P.student_dir(arm) / 'result.json').read_text())
                rec.update({'mae': round(float(rep['metrics']['mae']), 6),
                            'ccc': round(float(rep['metrics']['ccc']), 6)})
            out['units'].append(rec)
            out['ok'] &= not issues
    return out


def main():
    global UNITS
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPO / 'experiments/LB250_AUDIT.json')
    ap.add_argument('--units', default='all', help='"all", "dev", or "0:1 1:2 ..."')
    a = ap.parse_args()
    if a.units == 'all':
        UNITS = [(s, f) for s in range(3) for f in range(5)]
    elif a.units == 'dev':
        UNITS = [(0, 1), (1, 2), (2, 3)]
    else:
        UNITS = [tuple(int(x) for x in u.split(':')) for u in a.units.split()]
    report = {'units': [f's{s}f{f}' for s, f in UNITS],
              'pool': audit_pool(), 'protocol': audit_protocol(), 'caches': audit_caches(),
              'pce': audit_pce(), 'runs': audit_runs()}
    report['ok'] = all(v['ok'] for v in report.values() if isinstance(v, dict) and 'ok' in v)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    summary = {
        'ok': report['ok'], 'n_units': len(UNITS),
        'teachers_valid': sum(1 for c in report['caches']['units'] if c.get('teachers_ok')),
        'fused_valid': sum(1 for c in report['caches']['units'] if c.get('fusion_ok')),
        'pce_valid': sum(1 for c in report['pce']['units'] if c.get('ok')),
        'runs_valid': sum(1 for c in report['runs']['units'] if c.get('ok')),
        'runs_total': len(report['runs']['units']),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
