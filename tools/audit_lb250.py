#!/usr/bin/env python3
"""Audit LB250 assets: unlabeled pool, protocol, teacher/fused caches, P-CE and runs."""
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
from check_status import check_teacher  # noqa: E402

DIMS = ('V', 'A', 'D')
UNITS = [(0, 1), (1, 2), (2, 3)]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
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
        out['units'].append({'unit': f's{s}f{f}', **{k: r[k] for k in exp}, 'ok': ok})
        out['ok'] &= ok
    return out


def audit_caches():
    out = {'units': [], 'ok': True}
    for s, f in UNITS:
        P = BudgetProtocol(250, s, f)
        issues = check_teacher(s, f, fused=True, budget=250)
        fused = np.load(P.fused_path(), allow_pickle=True)
        u_ids = P.load_u_ids()
        fused_ok = (list(fused['u_ids']) == u_ids
                    and fused['u_probs'].shape == (len(u_ids), 3, 20)
                    and fused['u_value'].shape == (len(u_ids), 3)
                    and np.isfinite(fused['u_probs']).all() and np.isfinite(fused['u_value']).all()
                    and np.allclose(fused['u_probs'].sum(-1), 1, atol=1e-3))
        teacher_ok = [check_teacher(s, f, fused=False, teacher=j, budget=250) == [] for j in range(4)]
        rec = {'unit': f's{s}f{f}', 'issues': issues, 'fusion_ok': bool(fused_ok),
               'fused_sha256': sha_file(P.fused_path()),
               'teachers_ok': all(teacher_ok), 'u_std': [round(float(x), 4) for x in fused['u_value'].std(0)],
               'u_min': [round(float(x), 4) for x in fused['u_value'].min(0)], 'u_max': [round(float(x), 4) for x in fused['u_value'].max(0)]}
        rec['ok'] = bool(fused_ok and all(teacher_ok) and not issues)
        out['units'].append(rec)
        out['ok'] &= rec['ok']
    return out


def audit_pce():
    out = {'units': [], 'ok': True}
    for s, f in UNITS:
        P = BudgetProtocol(250, s, f)
        p = P.pretrain_path('pce')
        if not p.is_file():
            out['units'].append({'unit': f's{s}f{f}', 'ok': False, 'error': 'missing'})
            out['ok'] = False
            continue
        ck = __import__('torch').load(p, map_location='cpu', weights_only=False)
        rec = {'unit': f's{s}f{f}', 'total_steps': ck.get('total_steps'), 'budget': ck.get('budget'),
               'sha_fused_matches': ck.get('sha_fused') == sha_file(P.fused_path()),
               'sha_uids_matches': ck.get('sha_uids') == sha_file(P.u_ids_path),
               'finite_encoder': ck.get('finite_encoder')}
        rec['ok'] = (rec['total_steps'] == 417 and rec['budget'] == 250 and rec['sha_fused_matches']
                     and rec['sha_uids_matches'] and bool(rec['finite_encoder']))
        out['units'].append(rec)
        out['ok'] &= rec['ok']
    return out


def audit_runs():
    out = {'units': [], 'ok': True}
    for arm in ('hs', 'hdtm', 'pce', 'rankup3d'):
        for s, f in UNITS:
            d = A / f'm1_lb250/students/{arm}_s{s}_f{f}'
            issues = []
            rec = {'model': arm, 'unit': f's{s}f{f}', 'issues': issues}
            if not (d / 'result.json').is_file():
                rec['ok'] = False
                rec['issues'].append('missing result.json')
                out['units'].append(rec)
                out['ok'] = False
                continue
            rep = json.loads((d / 'result.json').read_text())
            df = pd.read_parquet(d / 'oof_predictions.parquet')
            P = BudgetProtocol(250, s, f)
            hold = set(P.outer_hold_ids())
            if len(df) != 50 or set(df['id']) != hold:
                issues.append(f'oof ids rows={len(df)}')
            Y = df[[f'y_{x}' for x in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{x}' for x in DIMS]].to_numpy(float)
            mae = float(np.mean([np.abs(Pm[:, i] - Y[:, i]).mean() * 4 for i in range(3)]))
            if abs(mae - rep['metrics']['mae']) > 1e-5:
                issues.append(f"mae {mae} vs {rep['metrics']['mae']}")
            if int(rep['config'].get('budget', -1)) != 250:
                issues.append('config budget != 250')
            if arm in ('hdtm', 'pce') and Path(str(rep['config'].get('fused', ''))) != P.fused_path():
                issues.append('fused path mismatch')
            if not np.isfinite(Y).all() or not np.isfinite(Pm).all():
                issues.append('nonfinite')
            rec.update({'mae': round(mae, 6), 'ccc': round(float(rep['metrics']['ccc']), 6),
                        'n_params': rep.get('n_params')})
            rec['ok'] = not issues
            out['units'].append(rec)
            out['ok'] &= rec['ok']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPO / 'experiments/LB250_AUDIT.json')
    a = ap.parse_args()
    report = {'pool': audit_pool(), 'protocol': audit_protocol(), 'caches': audit_caches(),
              'pce': audit_pce(), 'runs': audit_runs()}
    report['ok'] = all(v['ok'] for v in report.values() if isinstance(v, dict) and 'ok' in v)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
