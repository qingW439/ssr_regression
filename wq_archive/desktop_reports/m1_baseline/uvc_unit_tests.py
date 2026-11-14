import json

import torch

from train_phase7_uvc import unlabeled_vad_consistency

out = {}
weak = torch.tensor([[0.2, 0.4, 0.6], [0.8, 0.3, 0.5]])
strong_same = weak.clone()
strong_diff = weak + torch.tensor([[0.1, -0.2, 0.0], [0.0, 0.2, -0.1]])
l0, cov0, n0, a0, z0 = unlabeled_vad_consistency(strong_same, weak)
l1, cov1, n1, a1, z1 = unlabeled_vad_consistency(strong_diff, weak)
out["same"] = {"loss": float(l0), "coverage": cov0, "elements": n0, "active": a0, "nearzero": z0}
out["different"] = {"loss": float(l1), "coverage": cov1, "elements": n1, "active": a1, "nearzero": z1}
weak.requires_grad_(True)
strong = (weak + 0.1).detach().requires_grad_(True)
loss, _, _, _, _ = unlabeled_vad_consistency(strong, weak)
loss.backward()
out["target_grad"] = float(weak.grad.norm()) if weak.grad is not None else 0.0
out["strong_grad"] = float(strong.grad.norm())
out["swap"] = float(unlabeled_vad_consistency(strong.flip(0), weak.flip(0))[0])
print(json.dumps(out, indent=2))
