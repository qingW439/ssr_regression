#!/usr/bin/env python3
"""Pre-flight audit for the 90-unit V2 core matrix.

Checks path uniqueness, H-U per-unit targets, existing artifacts, entry dispatch,
and metadata rejection. Writes INTERFACE_AUDIT.json and EXECUTION_MANIFEST.json.
"""
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from artifact_meta import parse_meta, validate_meta  # noqa: E402
from initialization import resolve_init  # noqa: E402


def main():
    units = []
    paths = Counter()
    issues = []
    for b in (250, 500, 1000):
        for s in range(3):
            for f in range(5):
                for init in ('raw', 'uvr_v2'):
                    P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                    tag = f'lb{b}_s{s}_f{f}_{init}'
                    upaths = [P.teacher_path(j) for j in range(4)] + [P.fused_path(), P.hu_target_path,
                              P.pretrain_path('pce')] + [P.student_dir(a) for a in ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')]
                    for p in upaths:
                        paths[str(p)] += 1
                    units.append({'tag': tag, 'budget': b, 'seed': s, 'fold': f, 'init': init,
                                  'teacher': [str(P.teacher_path(j)) for j in range(4)],
                                  'fused': str(P.fused_path()), 'hu_target': str(P.hu_target_path),
                                  'pce': str(P.pretrain_path('pce')),
                                  'students': {a: str(P.student_dir(a)) for a in ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')}})
    dup = {p: n for p, n in paths.items() if n > 1}
    if dup:
        issues.append({'severity': 'P0', 'issue': 'duplicate artifact paths', 'detail': dict(list(dup.items())[:10])})
    if len(units) != 90:
        issues.append({'severity': 'P0', 'issue': f'unit count {len(units)} != 90'})
    # H-U target must encode seed+fold and current existing results must point at it.
    old_hu = []
    for u in units:
        if not u['hu_target'].endswith(f"hu_targets_s{u['seed']}_f{u['fold']}.npz"):
            issues.append({'severity': 'P0', 'issue': 'H-U target path missing seed/fold', 'unit': u['tag']})
        p = Path(u['students']['hu']) / 'result.json'
        if p.is_file():
            cfg = json.loads(p.read_text()).get('config', {})
            if not str(cfg.get('targets', '')).endswith(f"hu_targets_s{u['seed']}_f{u['fold']}.npz"):
                old_hu.append({'unit': u['tag'], 'targets': cfg.get('targets')})
    if old_hu:
        issues.append({'severity': 'P1', 'issue': 'H-U result used old/colliding target path; rerun',
                       'detail': old_hu})
    # Existing H-U targets: metadata identity.
    for u in units:
        p = Path(u['hu_target'])
        if p.is_file():
            z = np.load(p, allow_pickle=True)
            m = parse_meta(str(z['meta']))
            for k, v in (('budget', u['budget']), ('seed', u['seed']), ('fold', u['fold']), ('init_kind', u['init'])):
                if m.get(k) != v:
                    issues.append({'severity': 'P0', 'issue': f'H-U target metadata {k} mismatch', 'unit': u['tag']})
    # Entry dispatch table from the actual runner source.
    src = (REPO / 'tools/run_v2_formal_core.py').read_text()
    if "if arm in ('hdtm', 'hdtd') else 'src/baselines/train_hist.py'" not in src:
        issues.append({'severity': 'P0', 'issue': 'H-U/H-S dispatch to train_hist not found'})
    if "--targets" not in src or "P.hu_target_path" not in src:
        issues.append({'severity': 'P0', 'issue': 'H-U target argument missing in runner'})
    # Fault injection for H-U identity checks (real files, tampered copies).
    import shutil, tempfile
    fault = []
    testP = BudgetProtocol(250, 0, 1, protocol='v2', init='raw', target='gauss')
    src = testP.hu_target_path
    if src.is_file():
        z = np.load(src, allow_pickle=True)
        base = parse_meta(str(z['meta']))
        uids = list(z['u_ids'])
        def rejected(label, meta, uid_list=None, arr=None):
            with tempfile.TemporaryDirectory(prefix='hu_fault_') as td:
                path = Path(td) / 't.npz'
                np.savez(path, u_ids=np.array(uid_list if uid_list is not None else uids, dtype=object),
                         target_raw=np.asarray(arr if arr is not None else z['target_raw'], dtype=np.float32),
                         fused_sha256=z['fused_sha256'], teacher_sha256=z['teacher_sha256'],
                         init_sha256=z['init_sha256'], meta=np.array(json.dumps(meta)))
                from lb250_status import check_hu_target
                fault.append({'case': label, 'rejected': bool(check_hu_target(testP, path))})
        for k, v in (('fold', 0), ('seed', 1), ('budget', 500), ('init_kind', 'uvr_v2')):
            m = dict(base); m[k] = v; rejected(f'wrong_{k}', m)
        m = dict(base); m['fused_sha256'] = '0' * 64; rejected('wrong_fused_sha', m)
        rejected('uids_reversed', base, uid_list=list(reversed(uids)))
        rejected('target_nan', base, arr=np.full(np.asarray(z['target_raw']).shape, np.nan, dtype=np.float32))
        rejected('target_shape', base, arr=np.zeros((10, 3), dtype=np.float32))
        if not all(x['rejected'] for x in fault):
            issues.append({'severity': 'P0', 'issue': 'H-U fault injection not rejected', 'detail': fault})
    out = {'units': len(units), 'unique_paths': len(paths), 'duplicate_paths': len(dup),
           'issues': issues, 'hu_fault_injection': fault,
           'PASS': not issues}
    (A / 'm1_v2_final/INTERFACE_AUDIT.json').write_text(json.dumps(out, indent=2) + '\n')
    (A / 'm1_v2_final/EXECUTION_MANIFEST.json').write_text(json.dumps(units, indent=2) + '\n')
    for b in (500, 250, 1000):
        sub = [u for u in units if u['budget'] == b]
        (A / f'm1_v2_final/EXECUTION_MANIFEST_budget_{b}.json').write_text(json.dumps(sub, indent=2) + '\n')
    (A / 'm1_v2_final/INTERFACE_TEST_RESULTS.json').write_text(json.dumps({'fault_injection': fault}, indent=2) + '\n')
    print(json.dumps({'units': len(units), 'unique_paths': len(paths), 'duplicates': len(dup),
                      'issues': issues, 'PASS': out['PASS']}, indent=2))


if __name__ == '__main__':
    main()
