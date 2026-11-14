import json

import torch

from train_phase7_urcr import unlabeled_feature_rank_loss

torch.manual_seed(0)
feat_w = torch.randn(8, 32)
feat_s = feat_w + 0.05 * torch.randn(8, 32)
pred_w = torch.randn(8, 3)
feat_s.requires_grad_(True)
loss, cov, n, active, nz = unlabeled_feature_rank_loss(feat_s, feat_w, pred_w)
loss.backward()
out = {"loss": float(loss), "coverage": cov, "elements": n, "active": active,
       "nearzero": nz, "finite": bool(torch.isfinite(loss)),
       "grad_norm": float(feat_s.grad.norm()),
       "target_grad": 0.0}
# no-pair / all-identical predictions should still be finite
p0 = torch.zeros(8, 3)
l0, *_ = unlabeled_feature_rank_loss(feat_s.detach(), feat_w, p0)
out["identical_pred_loss"] = float(l0)
print(json.dumps(out, indent=2))
