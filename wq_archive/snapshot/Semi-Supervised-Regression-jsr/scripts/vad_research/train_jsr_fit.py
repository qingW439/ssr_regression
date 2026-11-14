#!/usr/bin/env python3
"""JSR arm: 1600-step supervised VAD fit with an optional label-free SimCSE rehearsal term.

Exact copy of the E0* supervised 1600-step recipe (audit_sup_recipe_fold.py) plus, when
--arm is jsr/shuf, an InfoNCE term between two dropout views of the same unlabeled batch:

    L = L1(head(enc(x_lb)), y_lb) + lambda_c * InfoNCE(z1, z2)

  ctrl : lambda_c = 0, no unlabeled forward at all (matched pure-supervision control).
  jsr  : z1, z2 = two dropout views of the SAME unlabeled sentences.
  shuf : negative control, identical loss/compute but z2 is deranged by a fixed per-step
         permutation, so the "positive" is a dropout view of a DIFFERENT sentence.

Writes base.pth (same schema as audit_sup_recipe_fold.py, loadable by train_oof_fold.py
--init-ckpt), sup_predictions.parquet (base-stage holdout predictions) and run_config.json.
No DEV, no TEST, no unlabeled labels, no pseudo-labels, no teacher.
"""
from __future__ import annotations

import argparse
import hashlib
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
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, TextCollator, read_gold,
)
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, git_commit, set_seed, sha256_file,
)

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/"
                "outputs/p0/fold_manifest.json")


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def pooled(encoder, batch):
    st = encoder(**batch, return_dict=True).last_hidden_state
    m = batch["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
    return (st * m).sum(1) / m.sum(1).clamp_min(1)


def simcse_loss(z1, z2, tau):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "jsr", "shuf"), required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--pretrain-path", type=Path, default=SIMCSE)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--contrast-weight", type=float, default=0.0,
                    help="lambda_c; must be 0 for ctrl and the frozen Gate-0 value otherwise")
    ap.add_argument("--contrast-tau", type=float, default=0.05)
    ap.add_argument("--shuffle-seed", type=int, default=20261106)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()

    if a.arm == "ctrl":
        if a.contrast_weight != 0.0:
            raise ValueError("ctrl must use --contrast-weight 0")
    else:
        if a.contrast_weight <= 0.0:
            raise ValueError(f"{a.arm} requires a positive --contrast-weight")

    set_seed(1000 * a.data_seed + a.fold)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device)
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold_ids = man["fold_ids"][str(a.fold)]
    hold = set(hold_ids)
    train_ids = [i for i in lb["id"] if i not in hold]
    if len(hold_ids) != 100 or len(train_ids) != 400 or set(train_ids) & hold:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb["id"].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb["id"].isin(hold_ids)].reset_index(drop=True)

    corpus_ids, corpus_texts = build_corpus()
    if len(corpus_ids) != 6657:
        raise ValueError(f"unexpected corpus size {len(corpus_ids)}")
    print(f"[corpus] n={len(corpus_ids)} ids_sha256="
          f"{hashlib.sha256(chr(10).join(corpus_ids).encode()).hexdigest()}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    lb_dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(
                           31_000 + 100 * a.data_seed + a.fold))
    lb_iter = iter(lb_dl)
    ulb_iter = None
    if a.arm != "ctrl":
        ulb_dl = DataLoader(corpus_texts, batch_size=a.ulb_batch_size, shuffle=True,
                            collate_fn=lambda bt: tok(bt, padding=True, truncation=True,
                                                      max_length=128, return_tensors="pt"),
                            generator=torch.Generator().manual_seed(
                                41_000 + 100 * a.data_seed + a.fold))
        ulb_iter = iter(ulb_dl)
    rng_shuf = np.random.RandomState(a.shuffle_seed + a.fold)

    losses, sup_losses, aux_losses = [], [], []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lb_iter)
        except StopIteration:
            lb_iter = iter(lb_dl)
            b, y, _ = next(lb_iter)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        loss_sup = F.l1_loss(pred, y)
        if a.arm != "ctrl":
            try:
                ub = next(ulb_iter)
            except StopIteration:
                ulb_iter = iter(ulb_dl)
                ub = next(ulb_iter)
            ub = {k: v.to(dev) for k, v in ub.items()}
            z1 = pooled(model.encoder, ub)
            z2 = pooled(model.encoder, ub)
            if a.arm == "shuf":
                perm = torch.as_tensor(rng_shuf.permutation(len(z2)), device=dev)
                z2 = z2[perm]
            loss_aux = simcse_loss(z1, z2, a.contrast_tau)
            loss = loss_sup + a.contrast_weight * loss_aux
        else:
            loss_aux = torch.zeros((), device=dev)
            loss = loss_sup
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        sup_losses.append(float(loss_sup.detach()))
        aux_losses.append(float(loss_aux.detach()))
        if (step + 1) % 128 == 0 or step == 0:
            print(f"[{a.arm}] step {step + 1}/{a.steps} loss={losses[-1]:.6f} "
                  f"sup={sup_losses[-1]:.6f} aux={aux_losses[-1]:.6f}", flush=True)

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
    df = pd.DataFrame({"id": ids, "fold": a.fold,
                       "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                       "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]})
    df.to_parquet(out / "sup_predictions.parquet", index=False)
    if a.save_ckpt:
        torch.save({"model": model.state_dict(), "steps": a.steps, "lr": a.lr,
                    "batch_size": a.batch_size, "fold": a.fold,
                    "data_seed": a.data_seed, "arm": a.arm,
                    "contrast_weight": a.contrast_weight},
                   out / "base.pth")
    mae = float(np.abs(P - Y).mean() * 4)
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "out_dir": str(out), "device": str(dev), "git_commit": git_commit(),
         "corpus_n": len(corpus_ids),
         "corpus_ids_sha256": hashlib.sha256("\n".join(corpus_ids).encode()).hexdigest(),
         "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
         "holdout_ids_sha256": hashlib.sha256("\n".join(hold_ids).encode()).hexdigest(),
         "train_l1_last": sup_losses[-1] if sup_losses else None,
         "aux_last": aux_losses[-1] if aux_losses else None,
         "loss_first": losses[0] if losses else None},
        indent=2, default=str) + "\n", encoding="utf-8")
    (out / "label_isolation.json").write_text(json.dumps({
        "fold": a.fold, "train_n": len(lb_train), "holdout_n": len(lb_hold),
        "train_holdout_overlap": len(set(train_ids) & hold),
        "holdout_labels_used_in_training": False, "dev_read": False, "test_read": False,
        "unlabeled_targets_used": False, "pseudo_labels_used": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[{a.arm}] BASE holdout MAE(1-5)={mae:.5f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
