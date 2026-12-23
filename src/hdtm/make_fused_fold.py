"""Fuse the four distribution teachers for one fold (formal pipeline).

Every teacher cache must carry exactly the protocol's unlabeled IDs in the
protocol's frozen order; the fused cache uses the same order.  This prevents a
silent ID/value misalignment between teacher predictions and texts.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('SSR_ASSETS', './assets'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from hist_loss import decode_corrected  # noqa: E402
from budget_protocol import BudgetProtocol, ProtocolError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000),
                    help='human-label budget; 500 reproduces the historical protocol')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', type=Path, default=None,
                    help='TEST_ONLY override; formal default is P.fused_path()')
    ap.add_argument('--teacher-dir', type=Path, default=None,
                    help='TEST_ONLY override; formal default is P.teacher_dir')
    a = ap.parse_args()

    P = BudgetProtocol(a.budget, a.seed, a.fold)
    u_ids = P.load_u_ids()
    probs, vals = [], []
    teacher_dir = (a.teacher_dir or P.teacher_dir)
    for j in range(4):
        path = teacher_dir / f'B_s{P.seed}_f{P.fold}_j{j}.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        z = np.load(path, allow_pickle=True)
        if list(z['u_ids']) != u_ids:
            raise ProtocolError(f'teacher {j} u_ids/order differ from protocol: {path}')
        prob = np.asarray(z['u_probs'], dtype=np.float32)
        val = prob @ ((np.arange(20,dtype=np.float32)+0.5)/20)
        if prob.shape != (len(u_ids), 3, 20) or val.shape != (len(u_ids), 3):
            raise ProtocolError(f'teacher {j} bad shapes {prob.shape} {val.shape}')
        if not (np.isfinite(prob).all() and np.isfinite(val).all()):
            raise ProtocolError(f'teacher {j} nonfinite outputs')
        if (prob < 0).any() or not np.allclose(prob.sum(-1), 1.0, atol=1e-3):
            raise ProtocolError(f'teacher {j} probabilities not normalised')
        probs.append(torch.tensor(prob, dtype=torch.float32))
        vals.append(torch.tensor(val, dtype=torch.float32))

    Q = torch.stack(probs).mean(0)
    Q = Q / Q.sum(-1, keepdim=True).clamp_min(1e-12)
    q_value = decode_corrected(torch.log(Q.clamp_min(1e-12)))
    mean_value = torch.stack(vals).mean(0)
    gap = float(((q_value - mean_value).abs() * 4).mean())
    out = (a.out or P.fused_path()).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    np.savez(out,
             u_ids=np.array(u_ids, dtype=object),
             u_probs=Q.numpy().astype(np.float32), u_value=q_value.numpy().astype(np.float32),
             u_value_mean=mean_value.numpy().astype(np.float32),
             budget=np.int64(a.budget), u_ids_sha256=np.array(P.u_ids_sha256()))
    stats = {
        'budget': a.budget, 'seed': a.seed, 'fold': a.fold, 'n': len(u_ids),
        'order_gap': gap,
        'std': [round(float(x), 4) for x in q_value.std(0)],
        'value_min': [round(float(x), 4) for x in q_value.min(0).values],
        'value_max': [round(float(x), 4) for x in q_value.max(0).values],
        'prob_sum_dev': float((Q.sum(-1) - 1).abs().max()),
    }
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
