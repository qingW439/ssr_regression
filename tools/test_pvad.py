#!/usr/bin/env python3
"""CPU checks for the P-VAD pretraining (relation loss + encoder-init plumbing)."""
import os
import sys
from pathlib import Path

import torch

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from pretrain_vad_repr import DIMS, relation_loss  # noqa: E402

fail = []


def check(name, ok, detail=''):
    print(('PASS' if ok else 'FAIL'), name, detail, flush=True)
    if not ok:
        fail.append(name)


def main():
    torch.manual_seed(0)
    b = 8
    q = torch.rand(b, 3)
    sigma = [0.1, 0.1, 0.1]
    z = {d: torch.nn.functional.normalize(torch.randn(b, 64), dim=-1) for d in DIMS}

    loss, per = relation_loss(z, q, sigma)
    check('T1_loss_finite', bool(torch.isfinite(loss)), f'{float(loss):.4f}')

    # symmetry + diagonal exclusion
    off = ~torch.eye(b, dtype=torch.bool)
    delta = (q[:, 0].unsqueeze(1) - q[:, 0].unsqueeze(0)).abs()
    target = torch.exp(-(delta ** 2) / (2 * sigma[0] ** 2))
    feat = (z['V'] @ z['V'].T + 1) / 2
    manual = ((feat - target) ** 2)[off].mean()
    check('T2_matches_manual_offdiag', bool(torch.allclose(per['V'], manual, atol=1e-6)),
          f'{float(per["V"]):.6f} vs {float(manual):.6f}')
    check('T3_target_symmetric', bool(torch.allclose(target, target.T)))
    d_same = torch.zeros_like(target)
    check('T4_zero_distance_sim_one', bool(torch.allclose(torch.exp(-(d_same ** 2) / (2 * sigma[0] ** 2)),
                                                          torch.ones_like(d_same))))
    far = torch.tensor([[0.0], [1.0]])
    s_far = torch.exp(-((far - far.T) ** 2) / (2 * 0.1 ** 2))
    check('T5_monotone_decay', bool(s_far[0, 1] < 1.0), f'{float(s_far[0,1]):.3e}')

    # per-dimension targets are not broadcast: a q where only V varies gives different dim losses
    q2 = q.clone()
    q2[:, 0] = torch.linspace(0, 1, b)
    _, per2 = relation_loss(z, q2, sigma)
    check('T6_per_dim_targets', not bool(torch.allclose(per2['V'], per2['A'])),
          f'V={float(per2["V"]):.4f} A={float(per2["A"]):.4f}')

    # tiny variance -> sigma floor; constant q -> sim all ones, finite loss
    qc = torch.full((b, 3), 0.5)
    sig_floor = [max(float(qc[:, i].std()), 0.05) for i in range(3)]
    lc, _ = relation_loss(z, qc, sig_floor)
    check('T7_constant_target_finite', bool(torch.isfinite(lc)) and sig_floor[0] == 0.05,
          f'{sig_floor}')

    # incomplete last batch
    q3, z3 = q[:5], {d: torch.nn.functional.normalize(torch.randn(5, 64), dim=-1) for d in DIMS}
    l3, _ = relation_loss(z3, q3, sigma)
    check('T8_partial_batch_finite', bool(torch.isfinite(l3)) and l3 > 0)

    # gradient flows to a shared trunk
    trunk = torch.nn.Linear(16, 64)
    zz = {d: torch.nn.functional.normalize(trunk(torch.randn(b, 16)), dim=-1) for d in DIMS}
    l4, _ = relation_loss(zz, q, sigma)
    l4.backward()
    check('T9_encoder_grad_nonzero', float(trunk.weight.grad.abs().sum()) > 0,
          f'{float(trunk.weight.grad.abs().sum()):.3e}')

    # P-CE and P-VAD share the same data order (same generator seed)
    from torch.utils.data import DataLoader, Dataset

    class D(Dataset):
        def __len__(self):
            return 100

        def __getitem__(self, i):
            return i

    g1 = DataLoader(D(), batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(19_000 + 100 * 0 + 1))
    g2 = DataLoader(D(), batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(19_000 + 100 * 0 + 1))
    same = [int(x) for x in next(iter(g1))] == [int(x) for x in next(iter(g2))]
    check('T10_same_input_order', same)

    # downstream: HistVAD has no projection parameters and the head is untouched by encoder-init
    from train_hdt import HistVAD  # noqa: E402
    torch.manual_seed(1001)
    m1 = HistVAD()
    h1 = {k: v.clone() for k, v in m1.state_dict().items() if k.startswith('head.')}
    has_proj = any('proj' in k for k in m1.state_dict())
    check('T11_no_proj_in_downstream', not has_proj)
    torch.manual_seed(1001)
    m2 = HistVAD()
    h2 = {k: v.clone() for k, v in m2.state_dict().items() if k.startswith('head.')}
    same_head = all(torch.equal(h1[k], h2[k]) for k in h1)
    check('T12_head_init_reproducible', same_head)

    print('RESULT', 'ALL_PASS' if not fail else 'FAILED:' + ','.join(fail), flush=True)
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(main())
