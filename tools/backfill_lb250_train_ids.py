#!/usr/bin/env python3
"""Backfill train_ids into already-computed LB250 teacher caches (deterministic)."""
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402


def main():
    n = 0
    for p in sorted((A / 'm1_lb250/teachers').glob('B_s*_f*_j*.npz')):
        if '.tmp.' in p.name:
            p.unlink()
            continue
        if time.time() - p.stat().st_mtime < 120:
            print('SKIP fresh', p.name)
            continue
        z = np.load(p, allow_pickle=True)
        data = {k: z[k] for k in z.files}
        z.close()
        if 'train_ids' in data:
            continue
        stem = p.stem  # B_s0_f1_j0
        _, s, f, j = stem.split('_')
        s, f, j = int(s[1:]), int(f[1:]), int(j[1:])
        P = BudgetProtocol(250, s, f)
        tr, ho, _ = P.teacher_unit(j)
        assert list(data['hold_ids']) == list(ho['id']), p
        data['train_ids'] = np.array(tr['id'].tolist(), dtype=object)
        tmp = p.with_name(p.name + '.tmp.npz')
        np.savez(tmp, **data)
        os.replace(tmp, p)
        n += 1
        print('backfilled', p.name, len(data['train_ids']))
    print('done', n)


if __name__ == '__main__':
    main()
