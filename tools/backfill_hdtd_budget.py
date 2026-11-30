#!/usr/bin/env python3
"""Add budget=500 to legacy HDT-D result configs (metadata only; no metric change)."""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from budget_protocol import BudgetProtocol  # noqa: E402


def main():
    n = 0
    for p in sorted((A / 'm1_hdt_runs').glob('hdtd_s*_f*/result.json')):
        rep = json.loads(p.read_text())
        if 'budget' in rep.get('config', {}):
            continue
        stem = p.parent.name  # hdtd_s0_f1
        _, s, f = stem.split('_')
        s, f = int(s[1:]), int(f[1:])
        P = BudgetProtocol(500, s, f)
        assert Path(str(rep['config']['fused'])) == P.fused_path(), p
        df = pd.read_parquet(p.parent / 'oof_predictions.parquet')
        assert len(df) == 100 and set(df['id'].astype(str)) == set(P.outer_hold_ids()), p
        assert int(rep['config']['steps']) == 3200 and int(rep['config']['readout_steps']) == 96
        rep['config']['budget'] = 500
        p.write_text(json.dumps(rep, indent=2) + '\n')
        n += 1
        print('backfilled', p.parent.name)
    print('done', n)


if __name__ == '__main__':
    main()
