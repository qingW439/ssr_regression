"""Scalar CLSS, preserving the reference row-sum reduction and TrueRanker."""
import importlib.util
from pathlib import Path
import torch
import torch.nn.functional as F


def _module(name):
    path = Path(__file__).resolve().parents[2] / 'semilearn' / 'algorithms' / 'clss' / (name + '.py')
    spec = importlib.util.spec_from_file_location('scalar_' + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ranking = _module('ulb_rank')
ordinal = _module('ordinal_entropy')


def ordinal_safe(x, y, info):
    if x.ndim != 2 or y.shape != (len(x),) or not len(x):
        raise ValueError('scalar labels required')
    values, inv, n = torch.unique(y, return_inverse=True, return_counts=True)
    center = x.new_zeros(len(values), x.size(1)).index_add(0, inv, x) / n[:, None]
    center = F.normalize(center, dim=1)
    dist = ordinal.flatten_upper_triangular(ordinal.euclidean_dist(center, center))
    w = ordinal.flatten_upper_triangular(ordinal.euclidean_dist(values[:, None], values[:, None]))
    tight = (F.normalize(x, dim=1) - center[inv]).square().sum(1)
    good = tight[tight > 0]
    info.update(empty_pairs=not bool(len(w)), empty_tightness=not bool(len(good)))
    spread = (dist * ((w - w.min()) / w.max())).mean() if len(w) else x.sum() * 0
    return (good.mean() if len(good) else x.sum() * 0) - spread


def terms(pred, feat, target, upred, ufeat, info):
    if pred.shape != (len(feat), 1) or upred.shape != (len(ufeat), 1) or target.shape != pred.shape:
        raise ValueError('one scalar student per run')
    if len(ufeat) < 2:
        raise ValueError('spectral ordering requires two or more inputs')
    if torch.is_autocast_enabled() or any(t.dtype != torch.float32 or not torch.isfinite(t).all()
                                          for t in (pred, feat, target, upred, ufeat)):
        raise ValueError('FP32 finite inputs required')
    reg = F.l1_loss(pred, target)
    sup = ordinal_safe(feat, target[:, 0], info)
    unsup, rank = ranking.ulb_rank(ufeat, 2.)
    order = ranking.ulb_rank_prdlb(upred, 2., rank)
    return dict(l1=(reg, 1.), ordinal=(sup, 1.), feature=(unsup, .05), prediction=(order, .01))
