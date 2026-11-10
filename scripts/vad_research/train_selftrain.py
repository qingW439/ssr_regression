#!/usr/bin/env python3
"""Noisy-student regression on RankUp: labelled L1 + labelled ARC + unlabeled
teacher pseudo-label regression.  Teacher and student are both the strong B2
UVR model; the student sees a token-masked unlabeled view.  This tests whether a
simple noisy-student form of unlabeled information can improve the matched B2
base before adding more structure.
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
sys.path.insert(0, str(REPO / "scripts/vad_research"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from train_rankup_official import forward_arc, soft_rank_loss  # noqa: E402
from train_acvr import mask_tokens  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--arc-weight", type=float, default=0.2)
    ap.add_argument("--corr-weight", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not a.smoke:
        assert (a.steps, a.batch_size, a.lr) == (1600, 64, 1e-4), "Strong recipe guard failed"
    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device("cuda")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text()); hold = set(man["fold_ids"][str(a.fold)])
    tr = [i for i in lb["id"] if i not in hold]
    lb_tr = lb[lb["id"].isin(tr)].reset_index(drop=True)
    lb_ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    student = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    tck = torch.load(B2 / f"seed0_fold{a.fold}/base.pth", map_location="cpu", weights_only=False)
    teacher.load_state_dict(tck["model"]); teacher.eval()
    student.load_state_dict(tck["model"])
    for p in teacher.parameters(): p.requires_grad_(False)
    arc = torch.nn.Linear(768, 6).to(dev)
    opt = torch.optim.AdamW(list(student.parameters()) + list(arc.parameters()),
                            lr=a.lr, weight_decay=0.01)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=a.ulb_batch_size, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)
    for step in range(a.steps):
        student.train(); arc.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        try: ub = next(ulb_it)
        except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        ub = {k: v.to(dev) for k, v in ub.items()}
        pred, logits = forward_arc(student, arc, b, student.dropout)
        loss = F.l1_loss(pred, y) + a.arc_weight * soft_rank_loss(logits, y)
        if a.corr_weight > 0:
            pc = pred - pred.mean(0, keepdim=True); yc = y - y.mean(0, keepdim=True)
            corr = (pc * yc).sum(0) / (pc.norm(dim=0) * yc.norm(dim=0)).clamp_min(1e-8)
            loss = loss + a.corr_weight * (1 - corr.mean())
        with torch.no_grad():
            tpred = teacher(**ub)
        strong = mask_tokens(ub, tok, 0.15)
        spred = student(**strong)
        loss = loss + a.pseudo_weight * F.l1_loss(spred, tpred)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(arc.parameters()), 1.0)
        opt.step()
        if (step + 1) % 320 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.5f}", flush=True)
    student.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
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
    print(f"BASE selftrain fold={a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
