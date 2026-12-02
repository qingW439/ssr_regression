#!/usr/bin/env python3
"""1170-stage partial-artifact isolation test (TEST_ONLY, no formal artifacts)."""
import json
import os
import sys
import tempfile
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'ssr_regression'
sys.path[:0] = [str(R), str(R / 'src/hdtm'), str(R / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
import v2_stage_recovery as rec  # noqa: E402


def main():
    with tempfile.TemporaryDirectory(prefix='v2_recovery_') as td:
        tdp = Path(td)
        os.environ['SSR_V2_NAMESPACE'] = str(tdp / 'runs')
        rec.QUARANTINE = tdp / 'quarantine'
        stages = []
        for b in (250, 500, 1000):
            for s in range(3):
                for f in range(5):
                    for init in ('raw', 'uvr_v2'):
                        P = BudgetProtocol(b, s, f, protocol='v2', init=init, target='gauss')
                        tag = f'lb{b}_s{s}_f{f}_{init}'
                        items = [('teacher0', P.teacher_path(0)), ('teacher1', P.teacher_path(1)),
                                 ('teacher2', P.teacher_path(2)), ('teacher3', P.teacher_path(3)),
                                 ('fused', P.fused_path()), ('hu_target', P.hu_target_path),
                                 ('hs', P.student_dir('hs')), ('hdtm', P.student_dir('hdtm')),
                                 ('hdtd', P.student_dir('hdtd')), ('hu', P.student_dir('hu')),
                                 ('pce_pretrain', P.pretrain_path('pce')), ('pce_student', P.student_dir('pce')),
                                 ('rankup3d', P.student_dir('rankup3d'))]
                        for stage, path in items:
                            stages.append((tag, stage, path))
        counts = {}
        for tag, stage, path in stages:
            path.parent.mkdir(parents=True, exist_ok=True)
            if stage in ('hs', 'hdtm', 'hdtd', 'hu', 'pce_student', 'rankup3d'):
                path.mkdir(parents=True, exist_ok=True)
                (path / 'partial.bin').write_bytes(b'partial')
            else:
                path.write_bytes(b'partial')
            dest = rec.quarantine(path, tag, stage, 'injected partial artifact')
            assert dest is not None and dest.exists(), (tag, stage)
            assert not path.exists(), (tag, stage)
            assert list(dest.rglob('_quarantine.json')) or list(dest.parent.glob(dest.name + '.quarantine.json'))
            counts[stage] = counts.get(stage, 0) + 1
        # valid artifact must be reused, not quarantined
        p = tdp / 'valid' / 'fused.npz'
        p.parent.mkdir(parents=True)
        p.write_bytes(b'valid')
        reuse, dest = rec.ensure_clean(p, 'valid', 'fused', lambda: True)
        assert reuse and dest is None and p.exists()
        expected = {'teacher0': 90, 'teacher1': 90, 'teacher2': 90, 'teacher3': 90,
                    'fused': 90, 'hu_target': 90, 'hs': 90, 'hdtm': 90, 'hdtd': 90,
                    'hu': 90, 'pce_pretrain': 90, 'pce_student': 90, 'rankup3d': 90}
        assert counts == expected, (counts, expected)
        out = {'status': 'PASS', 'units': 90, 'stages': len(stages),
               'isolated': sum(counts.values()), 'counts': counts, 'test_only': True}
        (A / 'm1_v2_final/RECOVERY_TEST_RESULTS.json').write_text(json.dumps(out, indent=2) + '\n')
        print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
