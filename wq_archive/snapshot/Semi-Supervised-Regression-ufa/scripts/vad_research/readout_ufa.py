#!/usr/bin/env python3
"""Minimal 96-step pure-supervision readout for one UFA arm.

Equivalent to train_oof_fold.py with --p1-epochs 0 --jacf-steps 96 --lambda-u 0.
Trains on the 400 original fold-train labels from the arm's 1600-step base
checkpoint, then writes Student Raw (raw_*) and Student Final (vrr_*) on the 100
held-out rows.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator, read_gold,
)
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed,
)
from scripts.vad_research.train_acvr import encode, knn_calibrate, predict_texts  # noqa: E402

DIMS = ("V", "A", "D")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "ufa", "shuf"), required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--knn-k", type=int, default=20)
    ap.add_argument("--knn-tau", type=float, default=0.1)
    ap.add_argument("--knn-alpha", type=float, default=0.4)
    ap.add_argument("--knn-c0", type=float, default=0.3)
    ap.add_argument("--eval-scale", type=float, default=1.2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.fold)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold_ids = man["fold_ids"][str(a.fold)]
    hold_set = set(hold_ids)
    train_ids = [i for i in lb["id"] if i not in hold_set]
    if len(train_ids) != 400 or len(hold_ids) != 100:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb.id.isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb.id.isin(hold_ids)].reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    pk = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(pk["model"], strict=True)
    print(f"[init] {a.init_ckpt} steps={pk.get('steps')} arm={pk.get('arm')}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    losses = []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0:
            print(f"readout step {step+1}/{a.steps} loss={losses[-1]:.6f}", flush=True)

    model.eval()
    hold_dl = DataLoader(GoldData(lb_hold), batch_size=32, shuffle=False,
                         collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in hold_dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy())
            ys.append(y.numpy())
            ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    l_feat = encode(model.encoder, lb_train["text"].tolist(), tok, dev).to(dev)
    hold_feat = encode(model.encoder, lb_hold["text"].tolist(), tok, dev).to(dev)
    ulb = pd.read_parquet(a.data_root / f"lb500_s{a.data_seed}" / "train_ulb.parquet")
    raw_ulb = predict_texts(model, ulb["text"].tolist(), tok, dev, bs=64)
    mu = raw_ulb.mean(0).to(dev)
    sigma = raw_ulb.std(0, unbiased=False).to(dev)
    l_y = torch.tensor(lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32), device=dev)
    q = knn_calibrate(torch.tensor(P, device=dev), hold_feat, l_feat, l_y,
                      a.knn_k, a.knn_tau, a.knn_alpha, a.knn_c0)
    q = mu + (q - mu) * a.eval_scale
    V = q.cpu().numpy()

    df = pd.DataFrame({"id": ids, "fold": a.fold})
    for j, d in enumerate(DIMS):
        df[f"y_{d}"] = Y[:, j]
        df[f"raw_{d}"] = P[:, j]
        df[f"vrr_{d}"] = V[:, j]
    df.to_parquet(out / "oof_predictions.parquet", index=False)
    (out / "centering_stats.json").write_text(json.dumps({
        "mu_ulb_norm": mu.cpu().tolist(), "sigma_ulb_norm": sigma.cpu().tolist(),
        "mu_ulb_original": (mu.cpu() * 4 + 1).tolist(),
        "sigma_ulb_original": (sigma.cpu() * 4).tolist(), "n_ulb": len(ulb)}, indent=2) + "\n")
    (out / "label_isolation.json").write_text(json.dumps({
        "fold": a.fold, "train_n": len(lb_train), "holdout_n": len(lb_hold),
        "holdout_labels_used_in_training": False, "holdout_labels_used_for_metrics_only": True,
        "dev_read": False, "test_read": False}, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps({
        **vars(a), "out_dir": str(out), "device": str(dev),
        "readout_loss_first": losses[0], "readout_loss_last": losses[-1]}, indent=2,
        default=str) + "\n")
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
