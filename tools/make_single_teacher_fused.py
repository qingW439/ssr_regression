#!/usr/bin/env python3
"""Build a single-teacher fused cache for the multi- vs single-teacher ablation."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from hist_loss import decode_corrected  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--j', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    z = np.load(P.teacher_path(a.j), allow_pickle=True)
    u_ids = P.load_u_ids()
    assert list(z['u_ids']) == u_ids
    q = torch.tensor(z['u_probs'], dtype=torch.float32)
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
    value = decode_corrected(torch.log(q.clamp_min(1e-12)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, u_ids=np.array(u_ids, dtype=object),
             u_probs=q.numpy().astype(np.float32), u_value=value.numpy().astype(np.float32),
             budget=np.int64(a.budget), source=f'teacher_j{a.j}')
    print('wrote', a.out, 'n', len(u_ids), 'std', value.std(0).numpy().round(4))


if __name__ == '__main__':
    main()
