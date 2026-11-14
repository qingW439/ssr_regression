#!/usr/bin/env python3
"""Train one UFA arm's 1600-step supervised base on seed0/fold0.

Arms:
  ctrl : SimCSE init, L1 only, no unlabeled forward (matched pure supervision, lambda=0)
  ufa  : + lambda * mean(1 - cos(z_u, z0_u)) on the 6657 unlabeled sentences
  shuf : same lambda/loss/compute, z0 permuted across sentences (negative control)

Only the 400 fold-train labels are used for supervision.  No DEV/TEST, no holdout
labels, no pseudo-labels, no teacher.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")


class UTexts(Dataset):
    def __init__(self, texts, idxs):
        self.texts, self.idxs = texts, idxs

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.idxs[i]


def ucollate(tok, max_len=128):
    def f(rows):
        texts, idxs = zip(*rows)
        toks = tok(list(texts), padding=True, truncation=True, max_length=max_len,
                   return_tensors="pt")
        return toks, torch.tensor(idxs, dtype=torch.long)
    return f


def pooled_from(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "ufa", "shuf"), required=True)
    ap.add_argument("--z0-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pretrain-path", type=Path, default=SIMCSE)
    ap.add_argument("--lambda-anchor", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if a.arm != "ctrl" and a.lambda_anchor <= 0:
        raise ValueError("lambda must be positive for ufa/shuf")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(1000 * a.data_seed + a.fold)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr_ids = [i for i in lb["id"] if i not in hold]
    if len(tr_ids) != 400 or len(hold) != 100:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb.id.isin(tr_ids)].reset_index(drop=True)

    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(a.data_root / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    uids = sorted(set.intersection(*sets))
    corpus = [texts[i] for i in uids]

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    litdl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    lit = iter(litdl)
    z0 = perm = None
    uit = udl = None
    if a.arm != "ctrl":
        z0 = torch.from_numpy(np.load(a.z0_dir / "z0.npy")).float().to(dev)
        perm = torch.from_numpy(np.load(a.z0_dir / "perm.npy")).long().to(dev)
        udl = DataLoader(UTexts(corpus, list(range(len(corpus)))), batch_size=a.ulb_batch_size,
                         shuffle=True, collate_fn=ucollate(tok, 128),
                         generator=torch.Generator().manual_seed(51_000))
        uit = iter(udl)

    losses, anchors = [], []
    for step in range(a.steps):
        try:
            b, y, _ = next(lit)
        except StopIteration:
            lit = iter(litdl)
            b, y, _ = next(lit)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        al = None
        if a.arm != "ctrl":
            try:
                ub, uid = next(uit)
            except StopIteration:
                uit = iter(udl)
                ub, uid = next(uit)
            ub = {k: v.to(dev) for k, v in ub.items()}
            was = model.training
            model.eval()
            st = model.encoder(**ub, return_dict=True).last_hidden_state
            z = pooled_from(st, ub["attention_mask"])
            model.train(was)
            ref = z0[perm[uid.to(dev)]] if a.arm == "shuf" else z0[uid.to(dev)]
            al = (1.0 - F.cosine_similarity(z, ref, dim=-1)).mean()
            loss = loss + a.lambda_anchor * al
            anchors.append(float(al.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 256 == 0:
            msg = f"[{a.arm}] step {step+1}/{a.steps} loss={losses[-1]:.6f}"
            if al is not None:
                msg += f" anchor={anchors[-1]:.6f}"
            print(msg, flush=True)

    model.eval()
    torch.save({"model": model.state_dict(), "steps": a.steps, "lr": a.lr,
                "batch_size": a.batch_size, "fold": a.fold, "data_seed": a.data_seed,
                "arm": a.arm, "lambda_anchor": a.lambda_anchor}, out / "base.pth")

    probe = corpus[:512]
    with torch.inference_mode():
        pz = []
        for i in range(0, len(probe), 32):
            pb = tok(probe[i:i + 32], padding=True, truncation=True, max_length=128,
                     return_tensors="pt")
            pb = {k: v.to(dev) for k, v in pb.items()}
            st = model.encoder(**pb, return_dict=True).last_hidden_state
            pz.append(pooled_from(st, pb["attention_mask"]).cpu())
        PZ = torch.cat(pz)
    drift_cos = F.cosine_similarity(PZ, z0[:len(probe)].cpu(), dim=-1) if a.arm != "ctrl" else None
    stats = {"arm": a.arm, "lambda_anchor": a.lambda_anchor,
             "loss_first": losses[0], "loss_last": losses[-1],
             "loss_mean_last_16": float(np.mean(losses[-16:])),
             "anchor_first": anchors[0] if anchors else None,
             "anchor_last": anchors[-1] if anchors else None,
             "anchor_mean_last_16": float(np.mean(anchors[-16:])) if anchors else None,
             "final_cos_to_reference_512_mean": float(drift_cos.mean()) if drift_cos is not None else None,
             "final_cos_to_reference_512_min": float(drift_cos.min()) if drift_cos is not None else None}
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "out_dir": str(out), "device": str(dev), "git_commit": git_commit(),
         "base_sha256": sha256_file(out / "base.pth"),
         "train_ids_sha256": hashlib.sha256("\n".join(tr_ids).encode()).hexdigest(),
         "unlabeled_ids_sha256": hashlib.sha256("\n".join(uids).encode()).hexdigest()},
        indent=2, default=str) + "\n")
    print(f"[{a.arm}] DONE base={out/'base.pth'} stats={json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
