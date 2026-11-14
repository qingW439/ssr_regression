#!/usr/bin/env python3
"""Component-1 candidate 2: SimCSE-style contrastive adaptation on the same 6657 unlabeled texts.

Unsupervised SimCSE: the same sentence twice with different dropout masks is the positive pair;
other in-batch sentences are negatives. This optimises sentence-level isotropy/discriminability,
which is the level VAD regression reads out, unlike token-level MLM.
No labels, no dev, no test. Writes to a NEW directory.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
BASE = "/root/autodl-tmp/rankup_project/pretrained/roberta-base"
OUT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    v = (states * m).sum(1) / m.sum(1).clamp_min(1)
    return F.normalize(v, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda" or a.device == "cpu"

    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(BASE, local_files_only=True).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def collate(b):
        return tok(b, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")

    dl = DataLoader(corpus, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(20261105))
    losses = []
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            z1 = pool(model(**batch, return_dict=True).last_hidden_state, batch["attention_mask"])
            z2 = pool(model(**batch, return_dict=True).last_hidden_state, batch["attention_mask"])
            logits = (z1 @ z2.t()) / a.temp
            labels = torch.arange(len(z1), device=dev)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); n += 1
            if (i + 1) % 25 == 0:
                print(f"ep{ep+1} step{i+1}/{len(dl)} loss={float(loss):.4f}", flush=True)
        losses.append(tot / max(1, n))
        print(f"EPOCH {ep+1} mean_loss={losses[-1]:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    stats = {"corpus": len(corpus), "epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size,
             "temp": a.temp, "loss_per_epoch": losses}
    lg = Path("outputs/auto_search/logs/simcse.json"); lg.parent.mkdir(parents=True, exist_ok=True)
    lg.write_text(json.dumps(stats, indent=2) + "\n")
    print("WROTE", OUT, lg)


if __name__ == "__main__":
    main()
