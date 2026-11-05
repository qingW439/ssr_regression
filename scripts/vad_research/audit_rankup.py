#!/usr/bin/env python3
"""Audit RankUp-3D ARC implementation and gradient interaction on one EmoBank fold."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/vad_research"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from train_rankup_base import forward_arc, soft_rank_loss  # noqa: E402
from train_acvr import mask_tokens  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
OUT = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"


def grad_norm_cos(losses, params):
    gs = []
    for loss in losses:
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs.append(torch.cat([x.flatten() for x in g if x is not None]))
    out = {}
    names = ["reg", "arc_sup", "arc_unsup"]
    for i, name in enumerate(names):
        out[name] = {"norm": float(gs[i].norm())}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = gs[i], gs[j]
            out[f"cos_{names[i]}_{names[j]}"] = float(
                (a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))
    return out


def main():
    set_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"]["0"])
    lb_tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    arc = torch.nn.Linear(768, 6).to(dev)
    model.train(); arc.train()
    b, y, _ = next(iter(torch.utils.data.DataLoader(
        GoldData(lb_tr), batch_size=64, shuffle=False, collate_fn=TextCollator(tok, 128))))
    b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
    pred, arc_logits = forward_arc(model, arc, b, model.dropout)
    reg = torch.nn.functional.l1_loss(pred, y)
    arc_sup = soft_rank_loss(arc_logits, y)

    texts = []
    for s in (0, 1, 2):
        u = __import__("pandas").read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        texts.extend(u["text"].tolist())
    ub = tok(texts[:64], padding=True, truncation=True, max_length=128, return_tensors="pt")
    ub = {k: v.to(dev) for k, v in ub.items()}
    _, weak = forward_arc(model, arc, ub, model.dropout)
    _, strong_drop = forward_arc(model, arc, ub, model.dropout)
    masked = mask_tokens(ub, tok, 0.15)
    _, strong_mask = forward_arc(model, arc, masked, model.dropout)

    def unsup(strong):
        wp = weak.unsqueeze(1) - weak.unsqueeze(0)
        sp = strong.unsqueeze(1) - strong.unsqueeze(0)
        with torch.no_grad():
            prob = wp.softmax(-1); conf = prob.max(-1).values
            pseudo = (wp / 0.5).softmax(-1).argmax(-1)
            eye = torch.eye(len(weak), dtype=torch.bool, device=weak.device)[:, :, None]
            mask = (conf >= 0.95) & ~eye.expand(-1, -1, 3)
        loss = torch.nn.functional.cross_entropy(sp[mask.expand(-1, -1, 3)],
                                                 pseudo[mask.expand(-1, -1, 3)]) if mask.any() else sp.sum() * 0
        return loss, float(mask.float().mean()), mask.sum().item()

    loss_drop, cov_drop, n_drop = unsup(strong_drop)
    loss_mask, cov_mask, n_mask = unsup(strong_mask)
    params = list(model.encoder.parameters())
    rep = {
        "pair_direction": "class 0 = first item larger; pair logits = arc_i - arc_j; equal target [0.5,0.5]",
        "feature_shape": list(arc_logits.shape),
        "regression": float(reg), "arc_sup": float(arc_sup),
        "pseudo_coverage_dropout": cov_drop, "pseudo_pairs_dropout": n_drop,
        "pseudo_coverage_mask": cov_mask, "pseudo_pairs_mask": n_mask,
        "arc_unsup_dropout": float(loss_drop), "arc_unsup_mask": float(loss_mask),
        "pseudo_requires_grad": bool(weak.requires_grad),
        "grads": grad_norm_cos([reg, arc_sup, loss_drop], params),
        "grads_mask": grad_norm_cos([reg, arc_sup, loss_mask], params),
    }
    (OUT / "rankup_audit.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
