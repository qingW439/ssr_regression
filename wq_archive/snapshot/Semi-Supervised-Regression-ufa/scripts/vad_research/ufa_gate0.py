#!/usr/bin/env python3
"""UFA Gate 0: offline integrity + gradient-budget + negative-control match.

No optimizer step.  Reads the 400 fold-train labels only for the supervised
gradient reference (G0.2).  Never reads the 100 holdout labels, DEV or TEST.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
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
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = "/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
LAMBDA = 0.05
R_MIN, R_MAX = 0.05, 0.50
CTRL_MATCH_MAX = 0.05


def sha_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pooled(enc, tok, texts, dev, bs=32,max_len=128):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            st = enc(**b, return_dict=True).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((st * m).sum(1) / m.sum(1).clamp_min(1)).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z0-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # corpus in the exact precompute order
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    corpus = [texts[i] for i in ids]
    corpus_sha = hashlib.sha256("\n".join(corpus).encode()).hexdigest()
    ids_sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()

    z0 = torch.from_numpy(np.load(a.z0_dir / "z0.npy")).float()
    perm = torch.from_numpy(np.load(a.z0_dir / "perm.npy")).long()
    saved_ids = json.loads((a.z0_dir / "ids.json").read_text())
    z_stats = json.loads((a.z0_dir / "stats.json").read_text())

    checks = {}
    checks["G0_1_reference_integrity"] = bool(
        saved_ids == ids and z0.shape == (len(ids), 768) and torch.isfinite(z0).all()
        and z_stats["corpus_sha256"] == corpus_sha and z_stats["ids_sha256"] == ids_sha
        and z_stats["n"] == len(ids))
    n_fixed = int((perm == torch.arange(len(ids))).sum())
    checks["G0_3_permutation_derangement"] = bool(n_fixed == 0 and perm.numel() == len(ids))

    # G0.2 gradient budget at the historical supervised endpoint
    tok = AutoTokenizer.from_pretrained(SIMCSE, local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(SIMCSE, dropout=0.1, offline=True).to(dev)
    pk = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(pk["model"], strict=True)
    model.eval()

    ub = tok(corpus[:64], padding=True, truncation=True, max_length=128, return_tensors="pt")
    ub = {k: v.to(dev) for k, v in ub.items()}
    st = model.encoder(**ub, return_dict=True).last_hidden_state
    m = ub["attention_mask"].unsqueeze(-1).float()
    z = (st * m).sum(1) / m.sum(1).clamp_min(1)
    z0b = z0[:64].to(dev)
    z0s = z0[perm[:64]].to(dev)
    loss_ufa = (1.0 - F.cosine_similarity(z, z0b, dim=-1)).mean()
    loss_shuf = (1.0 - F.cosine_similarity(z, z0s, dim=-1)).mean()
    g_anchor = torch.autograd.grad(loss_ufa, list(model.encoder.parameters()), allow_unused=True)
    n_anchor = torch.sqrt(sum((g ** 2).sum() for g in g_anchor if g is not None))

    lb = read_gold(DATA / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(MANIFEST.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr = lb[~lb.id.isin(hold)].reset_index(drop=True)
    bb, y, _ = next(iter(DataLoader(GoldData(tr.iloc[:64]), batch_size=64,
                                    collate_fn=TextCollator(tok, 128))))
    bb = {k: v.to(dev) for k, v in bb.items()}
    pred = model(**bb)
    loss_sup = F.l1_loss(pred, y.to(dev))
    g_sup = torch.autograd.grad(loss_sup, list(model.encoder.parameters()), allow_unused=True)
    n_sup = torch.sqrt(sum((g ** 2).sum() for g in g_sup if g is not None))
    ratio = float(LAMBDA * n_anchor / n_sup.clamp_min(1e-12))
    checks["G0_2_gradient_budget"] = bool(R_MIN <= ratio <= R_MAX)
    ctrl_match = float(abs(loss_shuf - loss_ufa) / loss_ufa.clamp_min(1e-12))
    checks["G0_3_control_match"] = bool(checks["G0_3_permutation_derangement"]
                                        and ctrl_match <= CTRL_MATCH_MAX)

    # motivation diagnostic: drift between the historical base and the reference
    probe = corpus[:2000]
    Zb = pooled(model.encoder, tok, probe, dev)
    cos = F.cosine_similarity(Zb, z0[:len(probe)], dim=-1)
    drift = {"n": len(probe), "cos_mean": float(cos.mean()), "cos_median": float(cos.median()),
             "cos_min": float(cos.min()), "cos_max": float(cos.max()),
             "base_norm_mean": float(Zb.norm(dim=-1).mean()),
             "ref_norm_mean": float(z0[:len(probe)].norm(dim=-1).mean())}

    decision = "PASS" if all(checks.values()) else "NO-GO"
    payload = {
        "level": "offline_gate", "decision": decision, "checks": checks,
        "thresholds": {"lambda": LAMBDA, "ratio_min": R_MIN, "ratio_max": R_MAX,
                       "control_match_max": CTRL_MATCH_MAX},
        "stats": {
            "corpus_n": len(ids), "corpus_sha256": corpus_sha, "ids_sha256": ids_sha,
            "z0_sha256": sha_file(a.z0_dir / "z0.npy"),
            "perm_sha256": sha_file(a.z0_dir / "perm.npy"),
            "base_ckpt": str(a.base_ckpt), "base_ckpt_sha256": sha_file(a.base_ckpt),
            "anchor_loss_ufa": float(loss_ufa), "anchor_loss_shuf": float(loss_shuf),
            "control_match_rel": ctrl_match,
            "n_anchor_enc_grad": float(n_anchor), "n_sup_enc_grad": float(n_sup),
            "ratio_lambda_anchor_over_sup": ratio,
            "lambda_for_10pct_budget": float(0.10 * n_sup / n_anchor.clamp_min(1e-12)),
        },
        "motivation_drift": drift,
        "label_isolation": {"fold": a.fold, "data_seed": a.data_seed,
                            "train_labels_used_for_gradient_reference": 64,
                            "holdout_labels_used": False, "dev_read": False, "test_read": False,
                            "z0_uses_labels": False},
    }
    (out / "gate0.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "lambda": LAMBDA, "out_dir": str(out), "device": str(dev)}, indent=2,
        default=str) + "\n")
    print(json.dumps(payload, indent=2), flush=True)
    print("GATE0", decision, flush=True)


if __name__ == "__main__":
    main()
