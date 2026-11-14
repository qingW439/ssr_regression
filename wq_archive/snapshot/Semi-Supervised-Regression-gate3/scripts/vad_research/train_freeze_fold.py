#!/usr/bin/env python3
"""Layer-freezing comparison for the trajectory/selective-adaptation class."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")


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
    ap.add_argument("--sup-steps", type=int, default=96)
    ap.add_argument("--sup-lr", type=float, default=5e-6)
    ap.add_argument("--freeze-until", type=int, default=0, help="freeze encoder layers [0,N)")
    ap.add_argument("--freeze-embeddings", action="store_true")
    ap.add_argument("--bottom-layers", type=int, default=6)
    ap.add_argument("--bottom-lr-scale", type=float, default=1.0,
                    help="LR multiplier for embeddings + encoder layers [0,bottom-layers)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr = [i for i in lb["id"] if i not in hold]
    lb_tr = lb[lb["id"].isin(tr)].reset_index(drop=True)
    lb_ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    if a.freeze_until > 0:
        for layer in model.encoder.encoder.layer[:a.freeze_until]:
            layer.requires_grad_(False)
    if a.freeze_embeddings:
        model.encoder.embeddings.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"freeze_until={a.freeze_until} trainable={n_train} bottom_lr_scale={a.bottom_lr_scale}", flush=True)
    def param_groups(base_lr):
        if a.bottom_lr_scale == 1.0:
            return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr}]
        bottom = list(model.encoder.embeddings.parameters())
        for layer in model.encoder.encoder.layer[:a.bottom_layers]:
            bottom += list(layer.parameters())
        bset = {id(p) for p in bottom}
        top = [p for p in model.parameters() if p.requires_grad and id(p) not in bset]
        bottom = [p for p in bottom if p.requires_grad]
        return [{"params": bottom, "lr": base_lr * a.bottom_lr_scale},
                {"params": top, "lr": base_lr}]
    opt = torch.optim.AdamW(param_groups(a.lr), lr=a.lr, weight_decay=0.01)
    dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    it = iter(dl)
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step + 1) % 256 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.6f}", flush=True)
    set_seed(a.fold)
    opt2 = torch.optim.AdamW(param_groups(a.sup_lr), lr=a.sup_lr, weight_decay=0.01)
    dl = DataLoader(GoldData(lb_tr), batch_size=16, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    for step in range(a.sup_steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt2.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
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
