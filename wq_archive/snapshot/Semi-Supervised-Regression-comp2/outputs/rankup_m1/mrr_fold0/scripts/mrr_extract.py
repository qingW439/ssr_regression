#!/usr/bin/env python3
"""MRR feature extraction: B2 hidden states per fold + frozen UVR embeddings.

Outputs (in --out):
  z_hold_f{f}.npy, p_hold_f{f}.npy     (100 x 768, 100 x 3)
  z_ulb_f{f}.npy,  p_ulb_f{f}.npy      (7562 x 768, 7562 x 3)
  uvr_lb.npy, uvr_ulb.npy              (500 x 768, 7562 x 768), L2-normalised
  lb_ids.json, ulb_ids.json, hold_ids_f{f}.json
  feature_meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
PRE = ROOT / "pretrained/roberta-base-simcse"
import sys
sys.path.insert(0, str(COMP2))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def encode_uvr(texts, tok, enc, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        states = enc(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(pooled.float().cpu().numpy())
        if i % (bs * 20) == 0:
            print(f"  uvr {i}/{len(texts)}", flush=True)
    x = np.concatenate(out, 0)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


@torch.inference_mode()
def encode_b2(texts, tok, model, bs=64):
    zs, ps = [], []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        states = model.encoder(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        z = F.gelu(model.head[0](pooled))
        p = model.head[2](z)
        zs.append(z.float().cpu().numpy())
        ps.append(p.float().cpu().numpy())
        if i % (bs * 20) == 0:
            print(f"  b2 {i}/{len(texts)}", flush=True)
    return np.concatenate(zs, 0), np.concatenate(ps, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=COMP2 / "outputs/rankup_m1/mrr_fold0/features")
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    lb["id"] = lb["id"].astype(str)
    ulb["id"] = ulb["id"].astype(str)
    lb_ids = lb["id"].tolist()
    ulb_ids = ulb["id"].tolist()
    assert len(lb_ids) == 500 and len(ulb_ids) == 7562
    assert not (set(lb_ids) & set(ulb_ids))
    text_by_id = dict(zip(lb_ids, lb["text"].astype(str)))
    (a.out / "lb_ids.json").write_text(json.dumps(lb_ids))
    (a.out / "ulb_ids.json").write_text(json.dumps(ulb_ids))

    torch.manual_seed(0)
    np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(str(PRE), local_files_only=True, use_fast=True)

    # frozen UVR embeddings: exactly the representation used for the graph
    if (a.out / "uvr_lb.npy").exists() and (a.out / "uvr_ulb.npy").exists():
        xl = np.load(a.out / "uvr_lb.npy")
        xu = np.load(a.out / "uvr_ulb.npy")
        print("loaded cached UVR embeddings", xl.shape, xu.shape, flush=True)
    else:
        enc = AutoModel.from_pretrained(str(PRE), local_files_only=True).cuda().eval()
        print("encoding UVR labeled", flush=True)
        xl = encode_uvr(lb["text"].astype(str).tolist(), tok, enc, a.bs)
        print("encoding UVR unlabeled", flush=True)
        xu = encode_uvr(ulb["text"].astype(str).tolist(), tok, enc, a.bs)
        np.save(a.out / "uvr_lb.npy", xl.astype(np.float32))
        np.save(a.out / "uvr_ulb.npy", xu.astype(np.float32))
        del enc
        torch.cuda.empty_cache()

    meta = {"lb_ids_sha256": hashlib.sha256("\n".join(lb_ids).encode()).hexdigest(),
            "ulb_ids_sha256": hashlib.sha256("\n".join(ulb_ids).encode()).hexdigest(),
            "uvr_lb_shape": list(xl.shape), "uvr_ulb_shape": list(xu.shape),
            "uvr_lb_norm_mean": float(np.linalg.norm(xl, axis=1).mean()),
            "uvr_ulb_norm_mean": float(np.linalg.norm(xu, axis=1).mean()),
            "folds": {}}

    for f in range(5):
        sup_p = COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet"
        d = pd.read_parquet(sup_p)
        d["id"] = d["id"].astype(str)
        hold_ids = d["id"].tolist()
        assert len(hold_ids) == 100 and len(set(hold_ids)) == 100
        assert set(hold_ids) <= set(lb_ids)
        (a.out / f"hold_ids_f{f}.json").write_text(json.dumps(hold_ids))

        sd = torch.load(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/base.pth",
                        map_location="cpu", weights_only=False)
        model = RobertaVADRegressor(str(PRE), dropout=0.1, offline=True)
        model.load_state_dict(sd["model"], strict=True)
        model.cuda().eval()

        print(f"fold {f}: encoding holdout", flush=True)
        z_h, p_h = encode_b2([text_by_id[i] for i in hold_ids], tok, model, a.bs)
        print(f"fold {f}: encoding unlabeled", flush=True)
        z_u, p_u = encode_b2(ulb["text"].astype(str).tolist(), tok, model, a.bs)

        # sanity: holdout p must match the cached sup predictions
        cached = d[["p_V", "p_A", "p_D"]].to_numpy(np.float64)
        maxdiff = float(np.abs(p_h.astype(np.float64) - cached).max())
        if maxdiff > 1e-5:
            raise RuntimeError(f"fold {f} base p mismatch vs sup_predictions: {maxdiff}")

        np.save(a.out / f"z_hold_f{f}.npy", z_h.astype(np.float32))
        np.save(a.out / f"p_hold_f{f}.npy", p_h.astype(np.float32))
        np.save(a.out / f"z_ulb_f{f}.npy", z_u.astype(np.float32))
        np.save(a.out / f"p_ulb_f{f}.npy", p_u.astype(np.float32))
        meta["folds"][str(f)] = {
            "holdout_n": len(hold_ids), "unlabeled_n": len(ulb_ids),
            "max_abs_p_vs_sup_predictions": maxdiff,
            "z_hold_mean_abs": float(np.abs(z_h).mean()),
            "z_hold_std_mean": float(z_h.std(0).mean()),
            "p_hold_mean": p_h.mean(0).tolist(),
            "p_hold_std": p_h.std(0).tolist(),
        }
        print(f"fold {f} done maxdiff={maxdiff:.2e}", flush=True)
        del model
        torch.cuda.empty_cache()

    (a.out / "feature_meta.json").write_text(json.dumps(meta, indent=2))
    print("FEATURES_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
