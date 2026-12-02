#!/usr/bin/env python3
"""Audit already-produced formal artifacts; never deletes anything."""
import json
import sys
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from lb250_status import check_run, check_pce, check_teacher, check_fused  # noqa: E402


def main():
    arms = ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')
    out = {'valid': [], 'invalid': [], 'missing': []}
    for b in (250, 500, 1000):
        for s in range(3):
            for f in range(5):
                for init in ('raw', 'uvr_v2'):
                    P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                    tag = f'lb{b}_s{s}_f{f}_{init}'
                    for arm in arms:
                        d = P.student_dir(arm)
                        if not (d / 'result.json').is_file():
                            out['missing'].append({'unit': tag, 'arm': arm})
                            continue
                        issues = check_run(P, arm, run_dir=d)
                        rec = {'unit': tag, 'arm': arm, 'issues': issues}
                        (out['valid'] if not issues else out['invalid']).append(rec)
    path = A / 'm1_v2_final/EXISTING_ARTIFACTS_AUDIT.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'valid': len(out['valid']), 'invalid': len(out['invalid']),
                      'missing': len(out['missing']),
                      'invalid_detail': out['invalid'][:5]}, indent=2))


if __name__ == '__main__':
    main()
