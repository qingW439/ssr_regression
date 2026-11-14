#!/usr/bin/env python3
"""Relative Geometry Distillation (RGD).

UVR improves VAD mainly through representation/ranking structure.  During
supervised fine-tuning on 500 labels, preserve the *relative* geometry of the
frozen UVR encoder on unlabeled texts: pairwise cosine similarities in the
student encoder should match the teacher's.  This is not absolute feature
distillation and not SimCSE: no augmented positive pair is constructed, and the
loss is on the pairwise similarity matrix.

Strong recipe: 1600 + 96, lr 1e-4, bs 64.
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

ROOT = Path("/hy-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(s, m):
    m = m.unsqueeze(-1).to(s.dtype)
    return (s * m).sum(1) / m.sum(1).clamp_min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--geo-weight", type=float, default=0.1)
    ap.add_argument("--geometry", action="store_true")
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
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    student = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + a.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=a.ulb_batch_size, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + a.fold))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)
    for step in range(a.steps):
        student.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        try: ub = next(ulb_it)
        except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
        b = {k: v.to(dev) for k, v in b.items()}; ub = {k: v.to(dev) for k, v in ub.items()}; y = y.to(dev)
        loss = F.l1_loss(student(**b), y)
        if a.geometry:
            hs = pool(student.encoder(**ub, return_dict=True).last_hidden_state, ub["attention_mask"])
            with torch.no_grad():
                ht = pool(teacher.encoder(**ub, return_dict=True).last_hidden_state, ub["attention_mask"])
            hs = F.normalize(hs, dim=-1); ht = F.normalize(ht, dim=-1)
            loss = loss + a.geo_weight * F.mse_loss(hs @ hs.t(), ht @ ht.t())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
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
    print(f"BASE rgd fold={a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
