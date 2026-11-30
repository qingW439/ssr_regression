#!/usr/bin/env python3
"""GGL single-variable tests (V/A gaussian, D linear)."""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from hist_loss import gaussian_target, hist_loss  # noqa: E402
from train_teacher_hist import ce_with_target, target_distribution  # noqa: E402

fail = []


def check(name, ok, detail=''):
    print(('PASS' if ok else 'FAIL'), name, detail, flush=True)
    if not ok:
        fail.append(name)


def main():
    torch.manual_seed(0)
    y = torch.rand(64, 3)
    k = 20

    qg = gaussian_target(y)
    ql = target_distribution(y, 'linear')
    qggl = target_distribution(y, 'ggl')
    qhard = target_distribution(y, 'hard')

    # 1. gauss path: hist_loss == ce_with_target(gaussian_target)
    logits = torch.randn(64, 3, k) * 2
    check('T1_histloss_equals_ce_gauss', bool(torch.allclose(hist_loss(logits, y), ce_with_target(logits, qg), atol=1e-6)))

    # 2/3. GGL component-wise identity
    check('T2_ggl_VA_equals_gauss', bool(torch.equal(qggl[:, 0:2], qg[:, 0:2])))
    check('T3_ggl_D_equals_linear', bool(torch.equal(qggl[:, 2], ql[:, 2])))
    check('T3b_ggl_D_not_gauss', not bool(torch.equal(qggl[:, 2], qg[:, 2])))

    # 4. normalisation / non-negativity
    for nm, q in (('gauss', qg), ('linear', ql), ('ggl', qggl), ('hard', qhard)):
        check(f'T4_{nm}_nonneg_sum1', bool((q >= 0).all()) and bool(torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-5)),
              f'max dev {float((q.sum(-1)-1).abs().max()):.2e}')

    # 5. centre / boundary behaviour of the linear component
    centers = (torch.arange(k, dtype=torch.float32) + 0.5) / k
    probe = torch.tensor([[0.025, 0.025, 0.025], [0.075, 0.075, 0.075], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    qp = target_distribution(probe, 'linear')
    e = (qp * centers).sum(-1)
    check('T5_linear_centre_exact', bool(torch.allclose(e[0], probe[0], atol=1e-6)), f'{e[0].tolist()}')
    check('T5b_linear_interp_exact', bool(torch.allclose(e[1], probe[1], atol=1e-6)), f'{e[1].tolist()} vs {probe[1].tolist()}')
    check('T5c_linear_clamped_ends', bool(torch.allclose(e[2], torch.full_like(e[2], 0.025), atol=1e-6)) and
          bool(torch.allclose(e[3], torch.full_like(e[3], 0.975), atol=1e-6)), f'{e[2].tolist()} {e[3].tolist()}')

    # 6. same logits: V/A loss and gradients identical between GGG and GGL
    lg = torch.randn(16, 3, k, requires_grad=True)
    y16 = torch.rand(16, 3)
    l_ggg = ce_with_target(lg, gaussian_target(y16))
    g_ggg = torch.autograd.grad(l_ggg, lg, retain_graph=True)[0]
    lg2 = lg.detach().clone().requires_grad_(True)
    l_ggl = ce_with_target(lg2, target_distribution(y16, 'ggl'))
    g_ggl = torch.autograd.grad(l_ggl, lg2)[0]
    check('T6_VA_grad_identical', bool(torch.allclose(g_ggg[:, 0:2], g_ggl[:, 0:2], atol=1e-6)),
          f'max {(g_ggg[:,0:2]-g_ggl[:,0:2]).abs().max():.2e}')
    check('T6b_D_grad_differs_from_gauss', not bool(torch.allclose(g_ggg[:, 2], g_ggl[:, 2], atol=1e-6)))

    # 7. identical parameter shape / init behaviour (structure unchanged)
    check('T7_target_shape', qggl.shape == (64, 3, k))

    print('RESULT', 'ALL_PASS' if not fail else 'FAILED:' + ','.join(fail), flush=True)
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(main())
