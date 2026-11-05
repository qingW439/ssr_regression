#!/usr/bin/env python3
"""Instrumented RankUp-3D B3 run: pseudo coverage and gradient relation over training."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/vad_research"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from train_rankup_official import forward_arc, soft_rank_loss, unlabeled_rank_loss  # noqa: E402
from train_acvr import mask_tokens  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
OUT = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def grads(losses, params):
    gs = []
    for loss in losses:
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs.append(torch.cat([x.flatten() for x in g if x is not None]))
    return gs


def main():
    set_seed(0)
    dev = torch.device("cuda")
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    lb_tr = lb[~lb["id"].isin(set(man["fold_ids"]["0"]))].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    arc = torch.nn.Linear(768, 6).to(dev)
    params = list(model.parameters()) + list(arc.parameters())
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=5e-4)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=16, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000))
    ulb_dl = DataLoader(Texts(corpus), batch_size=16, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)
    rep = {"steps": {}, "pseudo_coverage": []}
    for step in range(1600):
        model.train(); arc.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        try: ub = next(ulb_it)
        except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        ub = {k: v.to(dev) for k, v in ub.items()}
        pred, logits = forward_arc(model, arc, b, model.dropout)
        loss_reg = F.l1_loss(pred, y)
        loss_sup = soft_rank_loss(logits, y)
        pred_w, weak = forward_arc(model, arc, ub, model.dropout)
        strong_tok = mask_tokens(ub, tok, 0.15)
        pred_s, strong = forward_arc(model, arc, strong_tok, model.dropout)
        loss_u, cov = unlabeled_rank_loss(weak, strong)
        loss = loss_reg + 0.2 * (loss_sup + loss_u)
        if step in (0, 320, 800, 1599):
            gs = grads([loss_reg, loss_sup, loss_u], list(model.encoder.parameters()))
            def cos(a, b):
                return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))
            rep["pseudo_coverage"].append({"step": step, "coverage": cov,
                                           "reg": float(loss_reg), "arc_sup": float(loss_sup),
                                           "arc_u": float(loss_u)})
            rep["steps"][str(step)] = {
                "grad_norm": [float(x.norm()) for x in gs],
                "cos_reg_sup": cos(gs[0], gs[1]), "cos_reg_u": cos(gs[0], gs[2]),
                "cos_sup_u": cos(gs[1], gs[2])}
            print(step, rep["pseudo_coverage"][-1], rep["steps"][str(step)], flush=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    (OUT / "arc_dynamics.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "arc_dynamics.json")


if __name__ == "__main__":
    main()
