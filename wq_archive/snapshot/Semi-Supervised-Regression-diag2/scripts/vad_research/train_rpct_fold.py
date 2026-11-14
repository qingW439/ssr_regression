#!/usr/bin/env python3
"""Rank/conditioning-preserving co-training pilot (RPCT).

Diagnostic B showed that UVR-SimCSE's gain is not a better frozen linear VAD
representation: frozen UVR is worse than raw for ridge, better only for kNN, and
fine-tuning collapses the effective rank.  This pilot keeps the UVR initialisation
and adds a calibrated unlabeled SimCSE term during supervised fine-tuning, so the
unlabeled objective has an independent contribution and can counteract premature
rank collapse.  No labels beyond the fold's 400 training labels are used.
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
from semilearn.datasets.nlp_datasets.emobank import GoldData, NORM_COLUMNS, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402

DIMS = ("V", "A", "D")
DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")


class Texts(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


def encode_pool(model, batch):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    return pool(states, batch["attention_mask"])


def collate_text(tok, max_len=128):
    def f(batch):
        return tok(list(batch), padding=True, truncation=True, max_length=max_len,
                   return_tensors="pt")
    return f


def simcse_loss(model, batch, temp=0.05):
    z1 = encode_pool(model, batch)
    z2 = encode_pool(model, batch)
    logits = z1 @ z2.t() / temp
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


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
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--aux-mode", choices=("none", "simcse", "shuffled"), default="simcse")
    ap.add_argument("--rho", type=float, default=0.1, help="target aux/sup gradient-norm ratio at step 0")
    ap.add_argument("--aux-temp", type=float, default=0.05)
    ap.add_argument("--sup-steps", type=int, default=96)
    ap.add_argument("--sup-lr", type=float, default=5e-6)
    ap.add_argument("--sup-batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)

    lb = read_gold(DATA / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = man["fold_ids"][str(a.fold)]
    tr = [i for i in lb["id"] if i not in set(hold)]
    if len(hold) != 100 or len(tr) != 400:
        raise ValueError("bad fold")
    lb_tr = lb[lb["id"].isin(tr)].reset_index(drop=True)
    lb_ho = lb[lb["id"].isin(hold)].reset_index(drop=True)

    # Fixed intersection corpus used by UVR-SimCSE pretraining; id/text only.
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    assert not (set(lb["id"]) & set(corpus))

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=a.batch_size, shuffle=True,
                        collate_fn=collate_text(tok),
                        generator=torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold))
    lb_it = iter(lb_dl); ulb_it = iter(ulb_dl)
    lam = 0.0
    diag = []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        pred = model(**b)
        loss_sup = F.l1_loss(pred, y)
        if a.aux_mode != "none":
            try:
                ub = next(ulb_it)
            except StopIteration:
                ulb_it = iter(ulb_dl); ub = next(ulb_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            if a.aux_mode == "shuffled":
                perm = torch.randperm(len(ub["input_ids"]), device=dev)
                ub = {k: v[perm] for k, v in ub.items()}
            loss_aux = simcse_loss(model, ub, a.aux_temp)
            if step == 0:
                params = [p for p in model.parameters() if p.requires_grad]
                gs = torch.autograd.grad(loss_sup, params, retain_graph=True, allow_unused=True)
                ga = torch.autograd.grad(loss_aux, params, retain_graph=True, allow_unused=True)
                ns = torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None))
                na = torch.sqrt(sum((g.float() ** 2).sum() for g in ga if g is not None))
                lam = float(a.rho * ns / na.clamp_min(1e-8))
                lam = float(np.clip(lam, 0.0, 100.0))
                diag.append({"step": 0, "grad_sup": float(ns), "grad_aux": float(na),
                             "aux_loss": float(loss_aux), "lambda": lam})
                print(f"[step0] |g_sup|={float(ns):.4f} |g_aux|={float(na):.4f} "
                      f"aux_loss={float(loss_aux):.4f} lambda={lam:.4f}", flush=True)
            loss = loss_sup + lam * loss_aux
        else:
            loss = loss_sup
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        if (step + 1) % 128 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.6f}", flush=True)

    # Matched 96-step pure supervised readout.
    set_seed(a.fold)
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.sup_lr, weight_decay=a.weight_decay)
    sup_dl = DataLoader(GoldData(lb_tr), batch_size=a.sup_batch_size, shuffle=True,
                        collate_fn=TextCollator(tok, 128),
                        generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(sup_dl)
    for step in range(a.sup_steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(sup_dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        pred = model(**b); loss = F.l1_loss(pred, y)
        opt2.zero_grad(set_to_none=True); loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt2.step()
        if (step + 1) % 32 == 0:
            print(f"sup step {step+1}/{a.sup_steps} loss={float(loss):.6f}", flush=True)

    model.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False,
                    collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    df = pd.DataFrame({"id": ids, "fold": a.fold,
                       "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                       "raw_V": P[:, 0], "raw_A": P[:, 1], "raw_D": P[:, 2]})
    df.to_parquet(out / "oof_predictions.parquet", index=False)
    mae = float(np.abs(P - Y).mean() * 4)
    (out / "run_config.json").write_text(json.dumps({
        **vars(a), "out_dir": str(out), "lambda": lam, "diag": diag,
        "mae": mae, "n_corpus": len(corpus)}, indent=2, default=str) + "\n")
    print(f"FOLD {a.fold} seed{a.data_seed} MAE={mae:.6f} lambda={lam:.4f}", flush=True)


if __name__ == "__main__":
    main()
