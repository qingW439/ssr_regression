#!/usr/bin/env python3
"""Build a clean pseudo-label target from 4 point teachers or HDT fused values."""
import argparse
import sys
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(A / 'ssr_clean'))
sys.path.insert(0, str(A / 'ssr_clean/src/hdtm'))
from budget_protocol import BudgetProtocol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--type', choices=('point', 'hist'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    u_ids = P.load_u_ids()
    if a.type == 'point':
        vals = []
        for j in range(4):
            p = A / 'm1_clean_final/point_teachers' / f'lb{a.budget}' / f'B_s{a.seed}_f{a.fold}_j{j}.npz'
            if not p.is_file():
                raise SystemExit(f'missing point teacher {p}')
            z = np.load(p, allow_pickle=True)
            if list(z['u_ids']) != u_ids:
                raise SystemExit(f'point teacher {j} u_ids mismatch')
            vals.append(np.asarray(z['u_pred'], dtype=np.float32))
        raw = np.clip(np.stack(vals).mean(0), 0, 1)
    else:
        p = P.fused_path()
        if not p.is_file():
            raise SystemExit(f'missing fused {p}')
        z = np.load(p, allow_pickle=True)
        if list(z['u_ids']) != u_ids:
            raise SystemExit('fused u_ids mismatch')
        raw = np.clip(np.asarray(z['u_value_mean'], dtype=np.float32), 0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise SystemExit(f'refusing to overwrite {a.out}')
    np.savez(a.out, u_ids=np.array(u_ids, dtype=object), target_raw=raw,
             seed=a.seed, fold=a.fold, source=a.type)
    print({'out': str(a.out), 'n': len(u_ids), 'type': a.type,
           'mean': raw.mean(0).tolist(), 'sd': raw.std(0).tolist()})


if __name__ == '__main__':
    main()
