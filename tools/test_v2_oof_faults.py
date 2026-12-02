#!/usr/bin/env python3
"""Reject corrupted OOF in each existing validated formal student run; originals stay untouched."""
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
os.environ['SSR_V2_NAMESPACE'] = str(A / 'm1_v2_final/formal')
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm')]
from budget_protocol import BudgetProtocol  # noqa: E402
from tools.lb250_status import check_run  # noqa: E402

ARMS = {'hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d'}

def main():
    audit = json.loads((A / 'm1_v2_final/EXISTING_ARTIFACTS_AUDIT.json').read_text())
    records = [r for r in audit['valid'] if r['stage'] in ARMS]
    passed = Counter()
    for record in records:
        budget, seed, fold, *init = record['unit'].split('_')
        arm = record['stage']
        P = BudgetProtocol(int(budget[2:]), int(seed[1:]), int(fold[1:]),
                           protocol='v2', init='_'.join(init), target='gauss')
        original = P.student_dir(arm)
        with tempfile.TemporaryDirectory(prefix='_fault_oof_', dir=A / 'm1_v2_final') as td:
            dst = Path(td)
            (dst / 'result.json').write_bytes((original / 'result.json').read_bytes())
            for name in ('base.pth', 'readout.pth', 'checkpoint.pth'):
                src = original / name
                if src.is_file():
                    os.link(src, dst / name)
            df = pd.read_parquet(original / 'oof_predictions.parquet')
            df.loc[df.index[0], 'raw_V'] = np.float32(df.loc[df.index[0], 'raw_V'] + 0.1)
            df.to_parquet(dst / 'oof_predictions.parquet', index=False)
            issues = check_run(P, arm, run_dir=dst)
            assert any('oof' in issue.lower() for issue in issues), (record['unit'], arm, issues)
            passed[arm] += 1
    assert sum(passed.values()) == len(records)
    print(json.dumps({'status': 'PASS', 'corrupt_oof_rejected': len(records),
                      'by_arm': dict(passed), 'test_only': True}, sort_keys=True))

if __name__ == '__main__':
    main()
