#!/usr/bin/env python3
"""Unlabeled Feature Anchoring (UFA): trajectory trust-region from the frozen UVR encoder.

During supervised fine-tuning, keep unlabeled sentence representations close to their
frozen UVR initialisation via a cosine anchor.  This constrains representation drift
without preserving specific compressed directions and uses no labels/pseudo-labels.
"""
import argparse
import copy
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

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--anchor-weight", type=float, default=0.1)
    ap.add_argument("--sup-steps", type=int, default=96)
    ap.add_argument("--sup-lr", type=float, default=5e-6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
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
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    teacher = copy.deepcopy(model).eval(); teacher.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=a.batch_size, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)
    for step in range(a.steps):
        model.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss_sup = F.l1_loss(model(**b), y)
        try: ub = next(ulb_it)
        except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
        ub = {k: v.to(dev) for k, v in ub.items()}
        zs = pool(model.encoder(**ub, return_dict=True).last_hidden_state, ub["attention_mask"])
        with torch.no_grad():
            zt = pool(teacher.encoder(**ub, return_dict=True).last_hidden_state, ub["attention_mask"])
        anchor = (1.0 - (zs * zt).sum(1)).mean()
        loss = loss_sup + a.anchor_weight * anchor
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 128 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.6f} anchor={float(anchor):.6f}", flush=True)
    set_seed(a.fold)
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.sup_lr, weight_decay=0.01)
    dl = DataLoader(GoldData(lb_tr), batch_size=16, shuffle=True, collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    for step in range(a.sup_steps):
        try: b, y, _ = next(it)
        except StopIteration: it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt2.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt2.step()
    model.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "raw_V": P[:, 0], "raw_A": P[:, 1], "raw_D": P[:, 2]}).to_parquet(
        out / "oof_predictions.parquet", index=False)
    (out / "run_config.json").write_text(json.dumps({**vars(a), "out_dir": str(out)}, indent=2, default=str) + "\n")
    print(f"FOLD {a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
