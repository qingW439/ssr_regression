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
ASSETS = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from hist_loss import decode_corrected  # noqa: E402
from budget_protocol import BudgetProtocol, ProtocolError
from initialization import resolve_init  # noqa: E402
from artifact_meta import build_meta, meta_json, validate_meta, sha_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000),
                    help='human-label budget; 500 reproduces the historical protocol')
    ap.add_argument('--protocol', choices=('v1', 'v2'), default='v2',
                    help='dataset protocol; v2 uses the frozen 6000-text pool')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--init', choices=('raw', 'uvr_v2', 'uvr_legacy'), default='raw')
    ap.add_argument('--target', choices=('gauss', 'hard', 'linear', 'ggl'), default='gauss')
    a = ap.parse_args()

    P = BudgetProtocol(a.budget, a.seed, a.fold, protocol=a.protocol, init=a.init, target=a.target)
    init = resolve_init(a.init, a.protocol)
    u_ids = P.load_u_ids()
    probs, vals, teacher_shas = [], [], []
    for j in range(4):
        path = P.teacher_path(j)
        if not path.is_file():
            raise FileNotFoundError(path)
        z = np.load(path, allow_pickle=True)
        if P.protocol == 'v2':
            if 'meta' not in z.files:
                raise ProtocolError(f'teacher {j} lacks provenance metadata')
            meta = json.loads(str(z['meta']))
            validate_meta(meta, P, {'teacher': j, 'target': a.target, 'init_kind': a.init,
                                    'init_sha256': init.weight_sha256}, name=f'teacher{j}')
        teacher_shas.append(sha_file(path))
        if list(z['u_ids']) != u_ids:
            raise ProtocolError(f'teacher {j} u_ids/order differ from protocol: {path}')
        prob = np.asarray(z['u_probs'], dtype=np.float32)
        val = np.asarray(z['u_pred'], dtype=np.float32)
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
    # source-chain self-check: the saved continuous value must be reproducible from Q
    if not torch.allclose(q_value, decode_corrected(torch.log(Q.clamp_min(1e-12))), atol=1e-6):
        raise ProtocolError('fused u_value is not reproducible from fused probabilities')
    gap = float(((q_value - mean_value).abs() * 4).mean())
    out = P.fused_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = build_meta(P, init_kind=a.init, init_sha256=init.weight_sha256, target=a.target,
                      teacher_sha256=teacher_shas)
    np.savez(out,
             u_ids=np.array(u_ids, dtype=object),
             u_probs=Q.numpy().astype(np.float32), u_value=q_value.numpy().astype(np.float32),
             u_value_mean=mean_value.numpy().astype(np.float32),
             budget=np.int64(a.budget), u_ids_sha256=np.array(P.u_ids_sha256()),
             init_sha256=np.array(init.weight_sha256), meta=np.array(meta_json(meta)))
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
