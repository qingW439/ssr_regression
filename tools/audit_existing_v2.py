#!/usr/bin/env python3
"""Validate every existing formal V2 artifact against its frozen unit identity."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
os.environ['SSR_V2_NAMESPACE'] = str(A / 'm1_v2_final/formal')
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
from lb250_status import check_run, check_pce, check_teacher, check_fused, check_hu_target  # noqa: E402

ARMS = ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')
OUT = A / 'm1_v2_final/EXISTING_ARTIFACTS_AUDIT.json'

def main():
    records = {'valid': [], 'invalid': [], 'missing': [], 'quarantined': []}
    for b in (250, 500, 1000):
        for s in range(3):
            for f in range(5):
                for init in ('raw', 'uvr_v2'):
                    P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                    tag = f'lb{b}_s{s}_f{f}_{init}'
                    stages = [(f'teacher{j}', P.teacher_path(j), lambda j=j: check_teacher(P, j))
                              for j in range(4)]
                    stages += [('fused', P.fused_path(), lambda: check_fused(P)),
                               ('hu_target', P.hu_target_path, lambda: check_hu_target(P)),
                               ('pce_pretrain', P.pretrain_path('pce'), lambda: check_pce(P))]
                    stages += [(arm, P.student_dir(arm) / 'result.json',
                                lambda arm=arm: check_run(P, arm)) for arm in ARMS]
                    for stage, path, check in stages:
                        rec = {'unit': tag, 'stage': stage, 'path': str(path)}
                        if not path.is_file():
                            records['missing'].append(rec)
                            continue
                        try:
                            issues = check()
                        except BaseException as exc:
                            issues = [f'{type(exc).__name__}: {exc}']
                        rec['issues'] = issues
                        records['invalid' if issues else 'valid'].append(rec)
    quarantine = A / 'm1_v2_final/formal/quarantine'
    if quarantine.exists():
        for p in sorted(quarantine.rglob('result.json')):
            records['quarantined'].append({'path': str(p), 'status': 'REQUIRES_RERUN'})
    summary = {k: len(v) for k, v in records.items()}
    summary['expected'] = 90 * (4 + 1 + 1 + 1 + 6)
    summary['by_valid_stage'] = dict(Counter(x['stage'] for x in records['valid']))
    summary['by_invalid_stage'] = dict(Counter(x['stage'] for x in records['invalid']))
    summary['reusable_runs'] = [x['unit'] + '/' + x['stage'] for x in records['valid'] if x['stage'] in ARMS]
    out = {'summary': summary, **records}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({**{k: summary[k] for k in ('expected','valid','invalid','missing','quarantined')},
                      'by_valid_stage': summary['by_valid_stage'],
                      'invalid_detail': records['invalid'][:8]}, indent=2))
    if summary['invalid']:
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
