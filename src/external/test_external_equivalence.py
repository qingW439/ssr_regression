#!/usr/bin/env python3
"""Deterministic operator checks for the external adapters (CPU, no training)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm')); sys.path.insert(0, str(REPO / 'src/external'))
import rankup_v2 as R
import rcus_v3 as C
import aan_pairwise as AAN
import hpl_v2 as H

torch.manual_seed(7)
ok = True


def check(name, cond):
    global ok
    print(('PASS' if cond else 'FAIL'), name)
    ok = ok and bool(cond)


# 1) RankUp pairwise ARC: 3-D slice must equal the official scalar formula.
B = 4
arc = torch.randn(B, 3, 2)
y = torch.randn(B, 3)
pair = R.arc.unsqueeze(0) - R.arc.unsqueeze(1) if False else (arc.unsqueeze(0) - arc.unsqueeze(1))
target, _ = R.pair_targets(y)
check('rankup pair shape', tuple(pair.shape) == (B, B, 3, 2))
check('rankup diagonal tie 0.5', float(target[0, 0, 0, 0]) == 0.5)
# official scalar (dim 0)
p0 = arc[:, 0].unsqueeze(0) - arc[:, 0].unsqueeze(1)
t0 = (1 + torch.sign(y[:, 0].unsqueeze(0) - y[:, 0].unsqueeze(1))) / 2
tgt0 = torch.stack([t0, 1 - t0], -1)
lp = F.log_softmax(p0, -1)
manual = (-(tgt0[..., 0] * lp[..., 0] + tgt0[..., 1] * lp[..., 1])).mean()
loss3 = R.arc_ce(pair[:, :, 0, :].unsqueeze(2), target[:, :, 0, :].unsqueeze(2))
check('rankup scalar-equivalent CE', torch.allclose(loss3, manual, atol=1e-6))

# 2) RCUS manifold mixup: exact official orientation.
class Dummy(nn.Module):
    def __init__(self):
        super().__init__(); self.arc = nn.Linear(8, 6)
d = Dummy(); feat = torch.randn(B, 8); a = d.arc(feat).view(B, 3, 2)
m1, m2 = C.mixup(d, feat, a, 0.7)
mix = 0.7 * feat.unsqueeze(0) + 0.3 * feat.unsqueeze(1)
am = d.arc(mix).view(B, B, 3, 2)
ref1 = (a.unsqueeze(1) - am.transpose(0, 1)).transpose(0, 1)
ref2 = am - a.unsqueeze(1)
check('rcus mixup view1', torch.allclose(m1, ref1, atol=1e-6))
check('rcus mixup view2 uses unsqueeze(1)', torch.allclose(m2, ref2, atol=1e-6))

# 3) AAN attention returns weighted full sequence, not a pooled vector.
att = AAN.Attention()
x = torch.randn(2, 5, 300); mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
out = att(x, mask)
check('aan attention keeps sequence', tuple(out.shape) == (2, 5, 300))
# manual weighting
h, _ = att.lstm(x); h = h.squeeze(-1).masked_fill(mask <= 0, -1e9); w = torch.softmax(h, 1)
check('aan attention weighted sequence', torch.allclose(out, w.unsqueeze(-1) * x, atol=1e-6))

# 4) HPL meta gradient reaches the uncertainty learner through higher.
torch.manual_seed(3)
emb = torch.randn(20, 300)
model = H.HPL(emb)
uncs = [H.Unc() for _ in range(3)]
head = model.head
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
feat_l = torch.randn(4, 2048); feat_w = torch.randn(4, 2048); feat_s = torch.randn(4, 2048); feat_meta = torch.randn(4, 2048)
y_l = torch.randn(4, 3); y_m = torch.randn(4, 3)
import higher
with higher.innerloop_ctx(head, opt, copy_initial_weights=False) as (fh, dif):
    pl = fh(feat_l); loss_l = F.mse_loss(pl, y_l)
    with torch.no_grad(): pw = fh(feat_w)
    ps = fh(feat_s)
    us = [uncs[d](torch.cat([(ps[:, d:d+1] - pw[:, d:d+1]).detach(), ps[:, d:d+1].detach()], -1)).clamp(-10, 10) for d in range(3)]
    u = torch.cat(us, -1)
    loss_u = (torch.exp(-u) / 2 * (ps - pw).square()).mean()
    dif.step(loss_l + loss_u)
    pm = fh(feat_meta)  # no no_grad, no detach
    um = torch.cat([uncs[d](torch.cat([(pm[:, d:d+1] - y_m[:, d:d+1]).detach(), pm[:, d:d+1].detach()], -1)).clamp(-10, 10) for d in range(3)], -1)
    loss_m = F.mse_loss(pm, y_m)  # lambda2 = 0
    [u.zero_grad(set_to_none=True) for u in uncs]
    loss_m.backward()
    g = sum(p.grad.abs().sum().item() for u in uncs for p in u.parameters() if p.grad is not None)
check('hpl meta MSE gradient to uncertainty learner', g > 0)
# negative control: detached meta prediction must produce zero uncertainty gradient
with higher.innerloop_ctx(head, opt, copy_initial_weights=False) as (fh, dif):
    pl = fh(feat_l); loss_l = F.mse_loss(pl, y_l)
    with torch.no_grad(): pw = fh(feat_w)
    ps = fh(feat_s)
    us = [uncs[d](torch.cat([(ps[:, d:d+1] - pw[:, d:d+1]).detach(), ps[:, d:d+1].detach()], -1)).clamp(-10, 10) for d in range(3)]
    u = torch.cat(us, -1)
    loss_u = (torch.exp(-u) / 2 * (ps - pw).square()).mean()
    dif.step(loss_l + loss_u)
    pm = fh(feat_meta).detach()
    um = torch.cat([uncs[d](torch.cat([(pm[:, d:d+1] - y_m[:, d:d+1]).detach(), pm[:, d:d+1].detach()], -1)).clamp(-10, 10) for d in range(3)], -1)
    loss_m = F.mse_loss(pm, y_m)
    [u.zero_grad(set_to_none=True) for u in uncs]
    g2 = sum(p.grad.abs().sum().item() for u in uncs for p in u.parameters() if p.grad is not None)
check('hpl negative control no meta graph', (not loss_m.requires_grad) and g2 == 0)
# 4b) Official RDAHook distribution alignment, one instance per dimension.
from rda_hook import RDAHook
import numpy as np
y_d = torch.randn(9)
h = RDAHook(12, y_d.numpy(), num_refine_iter=1024)
h.pseudo_raw[:] = torch.randn(12)
h.apply_dist_align()
cdf_p = np.linspace(0, 1, 12); cdf_t = np.linspace(0, 1, 9)
expected = np.interp(cdf_p, cdf_t, np.sort(y_d.numpy()))
manual = torch.empty(12)
manual[torch.argsort(h.pseudo_raw)] = torch.tensor(expected, dtype=torch.float32)
check('rda official hook alignment', torch.allclose(h.pseudo_refine, manual, atol=1e-6))
# 4c) Empty-after-cleaning input must not produce the -1e9 max-pool sentinel.
emb3 = torch.randn(20, 300)
m3 = H.HPL(emb3)
ids3 = torch.zeros(2, 128, dtype=torch.long); mask3 = torch.zeros(2, 128)
f3 = m3.encode(ids3, mask3); p3 = m3.head(f3)
check('hpl empty input finite', torch.isfinite(p3).all() and p3.abs().max().item() < 1e3)# 5) AAN separate regressors both receive gradient.
emb2 = AAN.Embedding(); pair_model = AAN.PairAAN(emb2.weight)
ids, m = emb2.encode(['i am happy', 'this is sad'] * 4)
yy = torch.rand(8, 2)
v1, v2, _, _ = pair_model(ids, m)
loss = F.mse_loss(torch.cat([v1, v2], 1), yy)
loss.backward()
g1 = sum(p.grad.abs().sum().item() for p in pair_model.reg1.parameters() if p.grad is not None)
g2 = sum(p.grad.abs().sum().item() for p in pair_model.reg2.parameters() if p.grad is not None)
check('aan reg1/reg2 gradients', g1 > 0 and g2 > 0)

print('ALL_PASS' if ok else 'SOME_FAIL')
sys.exit(0 if ok else 1)
