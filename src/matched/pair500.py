"""Matched VAD ARC adapters. RCUS shares one folded Beta draw across both losses."""
import numpy as np
import torch
import torch.nn.functional as F
from src.matched.train_rcus_uvr import mixup, ce_masked, pair_targets
from src.matched.consistency500 import strong


def arc_forward(model, batch):
    return model(batch['input_ids'], batch['attention_mask'])


def pair_terms(model, labeled, y, unlabeled, tok, idx, step, cache, info):
    p, h, a = arc_forward(model, labeled)
    target, _ = pair_targets(y)
    out = {'l1': (F.l1_loss(p, y), 1.)}
    if cache is None:
        beta = float(np.random.beta(.5, .5))
        lam = max(beta, 1 - beta)
        info['mix'] = lam
        out['arc'] = (sum(ce_masked(x, target) for x in mixup(model, h, a, lam)), .05)
    else:
        out['arc'] = (ce_masked(a[None] - a[:, None], target), .2)
    augmented = strong(unlabeled, tok)
    with torch.set_grad_enabled(cache is not None):
        weak, _, aw = arc_forward(model, unlabeled)
    _, hs, ax = arc_forward(model, augmented)
    conf, pred = (aw.detach()[None] - aw.detach()[:, None]).softmax(-1).max(-1)
    mask = conf >= .95
    info['accepted'] = mask.sum((0, 1)).tolist()
    info['pairs'] = len(idx) * (len(idx) - 1)
    if cache is None:
        labels = F.one_hot(pred, 2).float()
        loss = sum(ce_masked(x, labels, mask) for x in mixup(model, hs, ax, lam))
        out['unlabeled_arc'] = (loss, 1.)
    else:
        logits = ax[None] - ax[:, None]
        ce = F.cross_entropy(logits.reshape(-1, 2), pred.reshape(-1), reduction='none')
        out['unlabeled_arc'] = ((ce.view_as(conf) * mask).mean(), .2)
        aligned = cache.update(step, idx, weak)
        info.update(coverage=int(cache.valid.sum()), refresh=cache.last_refresh)
        if aligned is not None:
            out['rda'] = (F.mse_loss(weak, aligned), min(step / 1280, 1.))
    return out
