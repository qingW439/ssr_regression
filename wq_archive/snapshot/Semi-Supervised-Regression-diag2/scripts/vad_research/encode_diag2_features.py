#!/usr/bin/env python3
"""Extract aligned label-free features for round-2 diagnostics.

Only the 500 labelled TRAIN items of each seed are encoded.  No unlabeled VAD
labels exist or are read.  Features are mean-pooled and L2-normalised, exactly
as in the UVR-SimCSE downstream recipe.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-diag2/outputs/diag2")
MODELS = {
    "raw": ROOT / "pretrained/roberta-base",
    "uvr": ROOT / "pretrained/roberta-base-simcse",
    "dapt": ROOT / "pretrained/roberta-base-dapt",
}
DIMS = ("V", "A", "D")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


@torch.inference_mode()
def encode(texts, model_dir, device, max_len=128, bs=64):
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items()}
        out.append(pool(model(**b, return_dict=True).last_hidden_state,
                        b["attention_mask"]).float().cpu().numpy())
    return np.concatenate(out, 0)


def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids, texts = [], {}
    per_seed = {}
    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{s}/train_lb.parquet")
        per_seed[f"seed{s}"] = lb["id"].tolist()
        for i, t in zip(lb["id"], lb["text"]):
            if i not in texts:
                ids.append(i); texts[i] = t
    print(f"unique labelled ids={len(ids)}", flush=True)
    feats = {}
    meta = {"ids": ids, "per_seed": per_seed, "models": {}}
    for name, mdir in MODELS.items():
        print(f"encoding {name} from {mdir}", flush=True)
        feats[name] = encode([texts[i] for i in ids], mdir, DEVICE)
        mf = mdir / "model.safetensors"
        meta["models"][name] = {
            "path": str(mdir),
            "model_sha256": sha256(mf) if mf.exists() else None,
            "features_sha256": hashlib.sha256(feats[name].tobytes()).hexdigest(),
        }
        print(name, feats[name].shape, meta["models"][name]["features_sha256"][:16], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features_1405.npz", ids=np.array(ids, dtype=object),
                        **{k: v for k, v in feats.items()})
    (OUT / "features_1405_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("WROTE", OUT / "features_1405.npz", flush=True)


if __name__ == "__main__":
    main()
