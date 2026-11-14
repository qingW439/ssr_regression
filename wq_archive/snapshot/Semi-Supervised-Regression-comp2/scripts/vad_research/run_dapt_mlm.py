#!/usr/bin/env python3
"""Component-1 candidate 1: E-DAPT (domain-adaptive MLM pretraining on the unlabeled pool).

Protocol safety (pre-registered here, before running):
  * the MLM corpus is the INTERSECTION of the three seeds' unlabeled pools, so no text that
    is ever used as a labelled or held-out sample enters self-supervised pretraining;
  * no labels, no dev, no test are read anywhere in this script;
  * the adapted encoder is written to a NEW directory; the original roberta-base is untouched.

Outputs: pretrained/roberta-base-dapt/{config.json,pytorch_model.bin,tokenizer files}
         outputs/auto_search/logs/dapt.json (corpus stats, hashes, loss curve)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, DataCollatorForLanguageModeling, RobertaConfig,
                          RobertaForMaskedLM)

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc")
DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
OUT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda" or a.device == "cpu"

    # ---- corpus: intersection of the three unlabeled pools (texts only)
    sets = []
    texts = {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    inter = sorted(set.intersection(*sets))
    corpus = [texts[i] for i in inter]
    h = hashlib.sha256("\n".join(corpus).encode("utf-8")).hexdigest()
    print(f"pool sizes: {[len(s) for s in sets]}  intersection: {len(inter)}  sha256={h[:16]}",
          flush=True)
    stats = {"pool_sizes": [len(s) for s in sets], "intersection": len(inter),
             "corpus_sha256": h, "epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size,
             "mlm_prob": a.mlm_prob, "max_len": a.max_len}

    tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/rankup_project/pretrained/roberta-base",
                                        local_files_only=True, use_fast=True)

    class DS(torch.utils.data.Dataset):
        def __init__(self, ts):
            self.ts = ts

        def __len__(self):
            return len(self.ts)

        def __getitem__(self, i):
            return self.ts[i]

    def collate(batch):
        return tok(batch, padding=True, truncation=True, max_length=a.max_len,
                   return_tensors="pt")

    model = RobertaForMaskedLM.from_pretrained(
        "/root/autodl-tmp/rankup_project/pretrained/roberta-base", local_files_only=True).to(dev)
    coll = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=a.mlm_prob)
    dl = DataLoader(DS(corpus), batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(20261104))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    losses = []
    model.train()
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            batch = coll([{k: v[j] for k, v in batch.items()} for j in range(len(batch["input_ids"]))])
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); n += 1
            if (i + 1) % 50 == 0:
                print(f"ep{ep+1} step{i+1}/{len(dl)} loss={float(loss):.4f}", flush=True)
        losses.append(tot / max(1, n))
        print(f"EPOCH {ep+1} mean_loss={losses[-1]:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    model.roberta.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    stats["loss_per_epoch"] = losses
    lg = Path("outputs/auto_search/logs/dapt.json"); lg.parent.mkdir(parents=True, exist_ok=True)
    lg.write_text(json.dumps(stats, indent=2) + "\n")
    print("WROTE", OUT, "and", lg)


if __name__ == "__main__":
    sys.exit(main())
