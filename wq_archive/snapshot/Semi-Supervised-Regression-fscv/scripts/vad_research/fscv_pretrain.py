#!/usr/bin/env python3
"""FSCV: frequency-structured contrastive views on the 6657 unlabeled texts.

Arm `fw`: positive view masks only the top-50 most frequent word types of the
unlabeled corpus (function words).  Arm `cw`: positive view masks only
non-top-50 word types (content words), with the same per-sentence mask count.
Both start from pretrained/roberta-base and use the SimCSE recipe unchanged:
1 epoch, lr 3e-5, bs 64, tau 0.05, AdamW wd 0.01, clip 1.0, seed 20261105.

No VAD labels, no pseudo-labels, no teacher, no external lexicon, no DEV/TEST.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
BASE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
WORD_RE = re.compile(r"[A-Za-z']+")


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    v = (states * m).sum(1) / m.sum(1).clamp_min(1)
    return F.normalize(v, dim=-1)


def load_corpus(data_root: Path):
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def top_words(corpus, k=50):
    counts = {}
    for t in corpus:
        for w in WORD_RE.findall(t.lower()):
            counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:k]], counts


def mask_text(text, function_words, mode, rng, rate=0.10, min_words=8):
    """Return (masked_text, n_words, n_eligible, n_masked)."""
    matches = list(WORD_RE.finditer(text))
    n = len(matches)
    if n < min_words:
        return text, n, 0, 0
    if mode == "fw":
        eligible = [m for m in matches if m.group(0).lower() in function_words]
    elif mode == "cw":
        eligible = [m for m in matches if m.group(0).lower() not in function_words]
    else:
        raise ValueError(mode)
    k = max(0, int(round(rate * n)))
    if k == 0:
        return text, n, len(eligible), 0
    chosen = eligible if len(eligible) <= k else rng.sample(eligible, k)
    out = text
    for m in sorted(chosen, key=lambda x: x.start(), reverse=True):
        out = out[:m.start()] + "<mask>" + out[m.end():]
    return out, n, len(eligible), len(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("fw", "cw"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--mask-rate", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(a.out_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    ids, corpus = load_corpus(a.data_root)
    fw, counts = top_words(corpus, 50)
    coverage = sum(counts[w] for w in fw) / max(1, sum(counts.values()))
    if len(ids) != 6657:
        raise ValueError(f"expected 6657 corpus ids, got {len(ids)}")
    ids_sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()

    tok = AutoTokenizer.from_pretrained(str(a.base), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(a.base), local_files_only=True).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    rng = random.Random(a.seed + (0 if a.arm == "fw" else 1))
    masked = []
    n_words = n_elig = n_mask = 0
    changed = 0
    for t in corpus:
        mt, nw, ne, nm = mask_text(t, set(fw), a.arm, rng, a.mask_rate)
        masked.append(mt)
        n_words += nw
        n_elig += ne
        n_mask += nm
        changed += int(nm > 0)

    def collate(b):
        return tok(b, padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")

    dl = DataLoader(list(range(len(corpus))), batch_size=a.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(a.seed))
    losses = []
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for step, idx in enumerate(dl):
            full = [corpus[i] for i in idx.tolist()]
            msk = [masked[i] for i in idx.tolist()]
            bf = {k: v.to(dev) for k, v in collate(full).items()}
            bm = {k: v.to(dev) for k, v in collate(msk).items()}
            z1 = pool(model(**bf, return_dict=True).last_hidden_state, bf["attention_mask"])
            z2 = pool(model(**bm, return_dict=True).last_hidden_state, bm["attention_mask"])
            logits = (z1 @ z2.t()) / a.temp
            labels = torch.arange(len(z1), device=dev)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            n += 1
            if (step + 1) % 25 == 0:
                print(f"[{a.arm}] ep{ep+1} step{step+1}/{len(dl)} loss={float(loss):.4f}", flush=True)
        losses.append(tot / max(1, n))
        print(f"[{a.arm}] EPOCH {ep+1} mean_loss={losses[-1]:.4f}", flush=True)

    model.save_pretrained(a.out_dir)
    tok.save_pretrained(a.out_dir)
    stats = {
        "arm": a.arm,
        "corpus_n": len(corpus),
        "ids_sha256": ids_sha,
        "top50": fw,
        "function_token_coverage": coverage,
        "epochs": a.epochs,
        "lr": a.lr,
        "batch_size": a.batch_size,
        "temp": a.temp,
        "mask_rate": a.mask_rate,
        "seed": a.seed,
        "loss_per_epoch": losses,
        "mean_masked_fraction": n_mask / max(1, n_words),
        "mean_masked_count": n_mask / max(1, len(corpus)),
        "n_sentences_changed": changed,
        "mean_eligible_function_words": n_elig / max(1, len(corpus)),
        "examples": [
            {"full": corpus[i][:300], "masked": masked[i][:300]}
            for i in range(0, len(corpus), max(1, len(corpus) // 8))
        ][:8],
    }
    (a.out_dir / "fscv_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (a.out_dir / "top50.json").write_text(json.dumps({"top50": fw, "coverage": coverage}, indent=2) + "\n")
    print("WROTE", a.out_dir, json.dumps({k: stats[k] for k in
          ("arm", "corpus_n", "function_token_coverage", "mean_masked_fraction",
           "n_sentences_changed", "loss_per_epoch")}, indent=2))


if __name__ == "__main__":
    main()
