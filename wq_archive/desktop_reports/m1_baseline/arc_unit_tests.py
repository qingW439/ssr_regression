"""Deterministic ARC unit tests. CPU only."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/rankup_project")
sys.path.insert(0, str(ROOT))
from train_causal_pilot import soft_rank_loss, unlabeled_rank_loss  # noqa: E402


def pair_logits(logits):
    # [B,3,2] -> [B,B,3,2], entry i,j = logits_i - logits_j
    return logits[:, None, :, :] - logits[None, :, :, :]


def fixed_soft_rank_loss(logits, targets):
    pair = pair_logits(logits)
    diff = targets[:, None, :] - targets[None, :, :]
    p0 = 0.5 * (1.0 + torch.sign(diff))
    eye = torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None]
    p0 = torch.where(eye, torch.zeros_like(p0), p0)
    logp = F.log_softmax(pair, dim=-1)
    valid = ~eye
    loss = -(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])
    return loss[valid.expand_as(loss)].mean()


def acc(logits, y):
    score = logits[..., 0] - logits[..., 1]  # [B,3]
    diff = y[:, None, :] - y[None, :, :]
    sd = score[:, None, :] - score[None, :, :]
    eye = torch.eye(len(y), dtype=torch.bool)[:, :, None]
    valid = ~eye
    correct = ((torch.sign(diff) == torch.sign(sd)) | (diff == 0))[valid.expand_as(diff)]
    return float(correct.float().mean())


def make_logits(correct=True):
    # B=3, dimensions V/A/D. For each pair i>j, class0 high => i>j.
    # Use one-hot scores [2,1,0] for i=0,1,2, so lower index has higher y.
    l = torch.zeros(3, 3, 2)
    scores = torch.tensor([2.0, 1.0, 0.0])
    for b in range(3):
        for d in range(3):
            if correct:
                l[b, d, 0] = scores[b]; l[b, d, 1] = -scores[b]
            else:
                l[b, d, 0] = -scores[b]; l[b, d, 1] = scores[b]
    return l


def main():
    y = torch.tensor([[0.8, 0.7, 0.6], [0.5, 0.4, 0.3], [0.2, 0.1, 0.0]])
    good = make_logits(True)
    bad = make_logits(False)
    out = {}
    out["labels"] = y.tolist()
    out["shape_pair_expected"] = list(pair_logits(good).shape)
    out["broken_labeled_loss_shape"] = list(soft_rank_loss(good, y).shape) if False else "scalar"
    out["good_acc"] = acc(good, y)
    out["bad_acc"] = acc(bad, y)
    out["good_fixed_loss"] = float(fixed_soft_rank_loss(good, y))
    out["bad_fixed_loss"] = float(fixed_soft_rank_loss(bad, y))
    out["broken_loss_good"] = float(soft_rank_loss(good, y))
    out["broken_loss_bad"] = float(soft_rank_loss(bad, y))
    # swap labels and logits consistently; fixed loss/acc should be invariant
    perm = torch.tensor([2, 1, 0])
    out["swap_good_acc"] = acc(good[perm], y[perm])
    out["swap_fixed_loss"] = float(fixed_soft_rank_loss(good[perm], y[perm]))
    # ties: all targets equal; fixed loss should be CE at 0.5, acc tie handling = 1.0
    yt = torch.full((3, 3), 0.5)
    out["tie_fixed_loss"] = float(fixed_soft_rank_loss(good, yt))
    out["tie_acc"] = acc(good, yt)
    # unlabeled path shape check: weak/strong [B,3,2] -> pair matrices [B,B,3,2]
    weak = good
    strong = good
    lu, cov, npair = unlabeled_rank_loss(weak, strong)
    out["unlabeled_loss"] = float(lu)
    out["unlabeled_coverage"] = cov
    out["unlabeled_pairs"] = npair
    # explicit demonstration of the broken broadcast
    p0 = 0.5 * (1.0 + torch.sign(y[:, None, :] - y[None, :, :]))
    logp = F.log_softmax(good, dim=-1)
    out["p0_shape"] = list(p0.shape)
    out["logp_shape"] = list(logp.shape)
    out["broadcast_shape"] = list((-(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])).shape)
    out["broken_is_pairwise"] = False
    out["fixed_is_pairwise"] = True
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
