#!/usr/bin/env python3
"""UFA stage 1: precompute the frozen SimCSE pooled reference z0 on the 6657
intersection unlabeled sentences, plus the fixed derangement used by the shuf
negative control.  No labels, no DEV/TEST.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = "/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        if set(u.columns) != {"id", "text"}:
            raise ValueError("unlabeled parquet must contain only id,text")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    corpus = [texts[i] for i in ids]
    corpus_sha = hashlib.sha256("\n".join(corpus).encode("utf-8")).hexdigest()
    ids_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    print(f"corpus={len(corpus)} corpus_sha256={corpus_sha[:16]} ids_sha256={ids_sha[:16]}", flush=True)

    tok = AutoTokenizer.from_pretrained(SIMCSE, local_files_only=True, use_fast=True)
    enc = AutoModel.from_pretrained(SIMCSE, local_files_only=True).to(dev).eval()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(corpus), a.batch_size):
            b = tok(corpus[i:i + a.batch_size], padding=True, truncation=True,
                    max_length=a.max_len, return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            st = enc(**b, return_dict=True).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
            z = (st * m).sum(1) / m.sum(1).clamp_min(1)
            feats.append(z.float().cpu())
    Z = torch.cat(feats)
    if Z.shape != (len(ids), 768) or not torch.isfinite(Z).all():
        raise RuntimeError(f"bad z0 {tuple(Z.shape)}")

    # fixed derangement for the negative control
    rng = np.random.default_rng(777)
    perm = rng.permutation(len(ids))
    n_fixed = int((perm == np.arange(len(ids))).sum())
    tries = 0
    while n_fixed:
        perm = rng.permutation(len(ids))
        n_fixed = int((perm == np.arange(len(ids))).sum())
        tries += 1
        if tries > 100:
            raise RuntimeError("could not build derangement")

    # reference geometry (subset for pairwise cosine)
    m = min(2000, len(ids))
    zz = F.normalize(Z[:m], dim=-1)
    pair = (zz @ zz.t())
    pair_mean = float((pair.sum() - m) / (m * (m - 1)))

    np.save(out / "z0.npy", Z.numpy().astype(np.float32))
    np.save(out / "perm.npy", perm.astype(np.int64))
    (out / "ids.json").write_text(json.dumps(ids) + "\n")
    stats = {"n": len(ids), "dim": int(Z.shape[1]), "corpus_sha256": corpus_sha,
             "ids_sha256": ids_sha, "source": SIMCSE,
             "pooling": "attention-mask mean, eval mode, no normalization",
             "norm_mean": float(Z.norm(dim=-1).mean()), "norm_min": float(Z.norm(dim=-1).min()),
             "norm_max": float(Z.norm(dim=-1).max()),
             "mean_pairwise_cosine_2000": pair_mean,
             "perm_seed": 777, "perm_fixed_points": 0,
             "dev_read": False, "test_read": False, "labels_used": False}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
