#!/usr/bin/env python3
"""JSR Gate 0: label-free drift screen + gradient budget / conflict audit.

Candidate: JSR (Joint SimCSE Rehearsal).  During the 1600-step supervised VAD fit on the
fold-train 400 sentences, keep the label-free SimCSE InfoNCE term on the 6657 unlabeled
sentences (same encoder init, same corpus as component-1 SimCSE).

Gate 0 uses NO optimizer step and NO held-out labels:
  G0.1  room: the supervised fit must have moved the SimCSE sentence geometry
        (NN-overlap@10 <= 0.85 AND linear CKA <= 0.95 on 2000 unlabeled sentences).
        If the geometry is essentially unchanged, rehearsal has no room -> NO-GO.
  G0.2  gradient budget: ||g_aux,enc|| / ||g_sup,enc|| at lambda=1 in [0.01, 10].
  G0.3  no strong conflict: cos(g_sup,enc, g_aux,enc) >= -0.30.

Reads only train_lb (500; 400 fit / 100 holdout) and train_ulb (id/text) from lb500_s0,
plus the three train_ulb sets for the 6657 corpus intersection.  No DEV, no TEST.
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
BASE_CKPT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
                 "outputs/simcse_e0/seed0_fold0/base.pth")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/"
                "outputs/p0/fold_manifest.json")


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        if set(u.columns) != {"id", "text"}:
            raise ValueError("train_ulb must be id/text only")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


@torch.inference_mode()
def embed(encoder, texts, tok, device, bs=64):
    encoder.eval()
    vecs = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items()}
        st = encoder(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        v = (st * m).sum(1) / m.sum(1).clamp_min(1)
        vecs.append(F.normalize(v, dim=-1).float().cpu())
    return torch.cat(vecs)


def nn_overlap(E1, E2, k=10):
    S1 = (E1 @ E1.t()).numpy()
    S2 = (E2 @ E2.t()).numpy()
    np.fill_diagonal(S1, -1e9)
    np.fill_diagonal(S2, -1e9)
    k1 = np.argsort(-S1, axis=1)[:, :k]
    k2 = np.argsort(-S2, axis=1)[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(k1, k2)]))


def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = float(np.linalg.norm(Y.T @ X) ** 2)
    den = float(np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))
    return num / max(den, 1e-12)


def simcse_loss(z1, z2, tau):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def pooled(encoder, tok_batch):
    st = encoder(**tok_batch, return_dict=True).last_hidden_state
    m = tok_batch["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
    return (st * m).sum(1) / m.sum(1).clamp_min(1)


def encoder_grad(model):
    parts = []
    for p in model.encoder.parameters():
        if p.grad is not None:
            parts.append(p.grad.detach().reshape(-1))
    return torch.cat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--pretrain-path", type=Path, default=SIMCSE)
    ap.add_argument("--base-ckpt", type=Path, default=BASE_CKPT)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--contrast-tau", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261106)
    a = ap.parse_args()

    set_seed(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device)
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)

    lb = read_gold(a.data_root / "lb500_s0" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"]["0"])
    train_ids = [i for i in lb["id"] if i not in hold]
    if len(train_ids) != 400 or len(hold) != 100 or set(train_ids) & hold:
        raise ValueError("bad fold0 split")
    lb_train = lb[lb["id"].isin(train_ids)].reset_index(drop=True)
    if len(lb_train) != 400:
        raise ValueError("bad train split")

    corpus_ids, corpus_texts = build_corpus()
    print(f"[corpus] n={len(corpus_ids)}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)

    model_sim = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    pk = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    model_base = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True)
    model_base.load_state_dict(pk["model"], strict=True)
    model_base = model_base.to(dev)

    probe_texts = corpus_texts[:2000]
    E_sim = embed(model_sim.encoder, probe_texts, tok, dev)
    E_base = embed(model_base.encoder, probe_texts, tok, dev)
    overlap = nn_overlap(E_sim, E_base, k=10)
    cka = linear_cka(E_sim.numpy(), E_base.numpy())
    print(f"[drift] nn_overlap@10={overlap:.4f} cka={cka:.4f}", flush=True)

    # descriptive: dropout-view alignment on 256 unlabeled sentences
    align = {}
    for name, m in (("simcse", model_sim), ("base", model_base)):
        m.train()
        b = tok(probe_texts[:256], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            z1 = F.normalize(pooled(m.encoder, b), dim=-1)
            z2 = F.normalize(pooled(m.encoder, b), dim=-1)
        align[name] = float((z1 * z2).sum(-1).mean().item())
        m.eval()
    print(f"[align] {align}", flush=True)

    # gradient budget at lambda=1, measured on the first training batches
    model = model_sim
    model.train()
    dl_lb = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000))
    dl_ulb = DataLoader(corpus_texts, batch_size=a.batch_size, shuffle=True,
                        collate_fn=lambda bt: tok(bt, padding=True, truncation=True,
                                                  max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(41_000))
    lb_batch = next(iter(dl_lb))
    b, y, _ = lb_batch
    b = {k: v.to(dev) for k, v in b.items()}
    y = y.to(dev)
    pred = model(**b)
    l_sup = F.l1_loss(pred, y)
    model.zero_grad(set_to_none=True)
    l_sup.backward()
    g_sup = encoder_grad(model).clone()
    n_sup = float(g_sup.norm())

    ub = next(iter(dl_ulb))
    ub = {k: v.to(dev) for k, v in ub.items()}
    model.zero_grad(set_to_none=True)
    z1 = pooled(model.encoder, ub)
    z2 = pooled(model.encoder, ub)
    l_aux = simcse_loss(z1, z2, a.contrast_tau)
    l_aux.backward()
    g_aux = encoder_grad(model).clone()
    n_aux = float(g_aux.norm())
    ratio = n_aux / max(n_sup, 1e-12)
    cos = float(torch.nn.functional.cosine_similarity(
        g_sup.unsqueeze(0), g_aux.unsqueeze(0)).item())
    print(f"[grad] n_sup={n_sup:.6f} n_aux={n_aux:.6f} ratio={ratio:.6f} cos={cos:.4f} "
          f"l_sup={float(l_sup):.6f} l_aux={float(l_aux):.6f}", flush=True)

    g1 = bool(overlap <= 0.85 and cka <= 0.95)
    g2 = bool(0.01 <= ratio <= 10.0)
    g3 = bool(cos >= -0.30)
    ok = g1 and g2 and g3
    lambda_c = (0.05 / ratio) if g2 else None
    result = {
        "decision": "PASS" if ok else "NO-GO",
        "checks": {"G0_1_drift_room": g1, "G0_2_gradient_budget": g2,
                   "G0_3_no_conflict": g3},
        "drift": {"n_sentences": len(probe_texts), "nn_overlap_at10": overlap,
                  "linear_cka": cka, "thresholds": {"nn_overlap_max": 0.85,
                                                    "cka_max": 0.95},
                  "dropout_view_alignment": align},
        "gradient": {"n_sup_enc": n_sup, "n_aux_enc": n_aux, "ratio_aux_over_sup": ratio,
                     "cos_sup_aux": cos, "loss_sup": float(l_sup),
                     "loss_aux": float(l_aux),
                     "thresholds": {"ratio_min": 0.01, "ratio_max": 10.0,
                                    "cos_min": -0.30},
                     "lambda_c_5pct_budget": lambda_c},
        "corpus": {"n": len(corpus_ids),
                   "ids_sha256": hashlib.sha256("\n".join(corpus_ids).encode()).hexdigest()},
        "hashes": {"prereg_sha256": sha256_file(Path(__file__).resolve().parents[2] /
                                                "docs/M1_JSR_PREREG_20261106.md")
                   if (Path(__file__).resolve().parents[2] /
                       "docs/M1_JSR_PREREG_20261106.md").is_file() else None,
                   "script_sha256": sha256_file(Path(__file__)),
                   "base_ckpt_sha256": sha256_file(a.base_ckpt),
                   "train_lb_sha256": sha256_file(a.data_root / "lb500_s0" / "train_lb.parquet"),
                   "train_ulb_sha256": sha256_file(a.data_root / "lb500_s0" / "train_ulb.parquet")},
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "device": str(dev),
    }
    (out / "gate0.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "out_dir": str(out), "device": str(dev), "git_commit": git_commit()},
        indent=2, default=str) + "\n", encoding="utf-8")
    print("GATE0", result["decision"], json.dumps(result["checks"]), flush=True)
    print("GATE0_JSON", out / "gate0.json", flush=True)


if __name__ == "__main__":
    main()
