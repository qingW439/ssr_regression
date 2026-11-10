#!/usr/bin/env python3
"""Quantile Pseudo-label Alignment (QPA).

Teacher B2 predicts the unlabeled pool.  Per VAD dimension, teacher predictions
are rank-mapped onto the labeled TRAIN label quantiles, so the pseudo-VAD marginal
matches the labeled marginal rather than inheriting the teacher's variance
compression.  A student (initialised from B2) is trained on labeled L1 + labeled
ARC and tail-weighted calibrated pseudo-L1.  Strong recipe: 1600 + 96.
"""
import argparse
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
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from scripts.vad_research.train_rankup_official import forward_arc, soft_rank_loss  # noqa: E402
from scripts.vad_research.train_acvr import mask_tokens  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


class ULB(Dataset):
    def __init__(self, texts, tcal): self.texts, self.tcal = texts, tcal
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i], self.tcal[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--tail-alpha", type=float, default=2.0)
    ap.add_argument("--arc-weight", type=float, default=0.2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not a.smoke:
        assert (a.steps, a.batch_size, a.lr) == (1600, 64, 1e-4), "Strong recipe guard failed"
    set_seed(1000 + a.fold)
    dev = torch.device("cuda")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text()); hold = set(man["fold_ids"][str(a.fold)])
    tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    student = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    ck = torch.load(B2 / f"seed0_fold{a.fold}/base.pth", map_location="cpu", weights_only=False)
    teacher.load_state_dict(ck["model"]); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student.load_state_dict(ck["model"])
    arc = torch.nn.Linear(768, 6).to(dev)
    opt = torch.optim.AdamW(list(student.parameters()) + list(arc.parameters()), lr=a.lr, weight_decay=0.01)
    # teacher pseudo labels on the whole unlabeled pool
    tp = []
    with torch.inference_mode():
        for i in range(0, len(ulb), 64):
            b = tok(ulb["text"].iloc[i:i + 64].tolist(), padding=True, truncation=True,
                    max_length=128, return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            tp.append(teacher(**b).float().cpu().numpy())
    tp = np.concatenate(tp)
    Ytr = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
    tcal = np.zeros_like(tp)
    for d in range(3):
        order = np.argsort(tp[:, d])
        # rank-map teacher predictions to the empirical train-label quantiles
        ranks = np.empty(len(order), dtype=float); ranks[order] = np.arange(len(order)) / max(1, len(order) - 1)
        tcal[order, d] = np.quantile(Ytr[:, d], ranks)
    ds = ULB(ulb["text"].tolist(), tcal.tolist())
    dl_ulb = DataLoader(ds, batch_size=a.ulb_batch_size, shuffle=True,
                        collate_fn=lambda z: (tok([x[0] for x in z], padding=True, truncation=True,
                                                  max_length=128, return_tensors="pt"),
                                              torch.tensor([x[1] for x in z], dtype=torch.float)),
                        generator=torch.Generator().manual_seed(19_000 + a.fold))
    dl_lb = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + a.fold))
    lb_it, ulb_it = iter(dl_lb), iter(dl_ulb)
    for step in range(a.steps):
        student.train(); arc.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(dl_lb); b, y, _ = next(lb_it)
        try: ub, yt = next(ulb_it)
        except StopIteration: ulb_it = iter(dl_ulb); ub, yt = next(ulb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        ub = {k: v.to(dev) for k, v in ub.items()}; yt = yt.to(dev)
        pred, logits = forward_arc(student, arc, b, student.dropout)
        loss = F.l1_loss(pred, y) + a.arc_weight * soft_rank_loss(logits, y)
        strong = mask_tokens(ub, tok, 0.15)
        sp = student(**strong)
        w = 1 + a.tail_alpha * (yt - 0.5).abs()
        loss = loss + a.pseudo_weight * (w * (sp - yt).abs()).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(arc.parameters()), 1.0)
        opt.step()
        if (step + 1) % 320 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.5f}", flush=True)
    student.eval()
    dl = DataLoader(GoldData(ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(student(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]}).to_parquet(
        out / "sup_predictions.parquet", index=False)
    torch.save({"model": student.state_dict(), "steps": a.steps, "lr": a.lr,
                "batch_size": a.batch_size, "fold": a.fold}, out / "base.pth")
    print(f"BASE qpa fold={a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
