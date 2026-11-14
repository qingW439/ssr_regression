import json

import torch

from train_output_rank_pilot import unlabeled_output_rank_loss

# B=3, descending targets; weak logits give class0 for i>j.
y = torch.tensor([[0.9, 0.8, 0.7], [0.5, 0.4, 0.3], [0.1, 0.0, 0.2]])
weak = torch.zeros(3, 3, 2)
for i in range(3):
    for d in range(3):
        weak[i, d, 0] = y[i, d] * 2
        weak[i, d, 1] = -y[i, d] * 2

out = {}
# Correct regression outputs: y order; loss should be 0 and active 0.
pred_ok = y.clone()
l, cov, n, active, nz = unlabeled_output_rank_loss(pred_ok, weak)
out["correct"] = {"loss": float(l), "coverage": cov, "pairs": n,
                  "active": active, "nearzero": nz}
# Reversed outputs: loss > 0 and active 1.
pred_bad = -y.clone()
l2, cov2, n2, active2, nz2 = unlabeled_output_rank_loss(pred_bad, weak)
out["reversed"] = {"loss": float(l2), "coverage": cov2, "pairs": n2,
                   "active": active2, "nearzero": nz2}
# Swap i/j consistently: loss should be invariant.
perm = torch.tensor([2, 1, 0])
l3, _, _, _, _ = unlabeled_output_rank_loss(pred_bad[perm], weak[perm])
out["swap_loss"] = float(l3)
out["swap_invariant"] = abs(out["reversed"]["loss"] - out["swap_loss"]) < 1e-6
# No valid pairs: weak logits all zero -> confidence 0.5 < .95.
l4, cov4, n4, active4, nz4 = unlabeled_output_rank_loss(pred_bad, torch.zeros_like(weak))
out["no_pairs"] = {"loss": float(l4), "coverage": cov4, "pairs": n4,
                   "active": active4, "nearzero": nz4}
# Gradient direction: reversed predictions should move toward correct order.
pred = pred_bad.clone().requires_grad_(True)
loss, _, _, _, _ = unlabeled_output_rank_loss(pred, weak)
loss.backward()
out["grad_norm"] = float(pred.grad.norm())
out["grad_example"] = pred.grad.tolist()
# Target side must not require grad / get gradient.
out["target_requires_grad"] = bool(weak.requires_grad)
out["nearzero_definition"] = "abs(delta pred) < 1e-6 among valid pairs"
print(json.dumps(out, indent=2))
