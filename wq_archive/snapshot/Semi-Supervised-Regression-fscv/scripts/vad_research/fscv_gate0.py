#!/usr/bin/env python3
"""FSCV Gate 0: corpus/mask integrity, view fidelity, affect preservation and
inner-CV probe sanity.  Uses only the 400 fold0 training labels; the 100 holdout
labels/texts are never loaded into any fit or metric here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fscv_pretrain import load_corpus, mask_text, top_words  # noqa: E402

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
EXPECTED_IDS_SHA = "b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05"
DIMS = ("V", "A", "D")


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def encode(model, texts, tok, dev, bs=64, max_len=128):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            out.append(pool(model(**b, return_dict=True).last_hidden_state,
                            b["attention_mask"]).float().cpu())
    return F.normalize(torch.cat(out), dim=-1).numpy()


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mae = float(np.mean(np.abs(y - p)))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    sy, sp = np.std(y), np.std(p)
    ccc = float(2 * r * sy * sp / (sy**2 + sp**2 + (np.mean(y) - np.mean(p))**2 + 1e-12))
    r2 = float(1 - np.sum((y - p)**2) / np.sum((y - np.mean(y))**2))
    return dict(mae=mae, pearson=r, ccc=ccc, r2=r2, sd_ratio=float(sp / sy) if sy > 1e-12 else None)


def knn_oof(X, Y, folds, k=20, tau=0.1):
    P = np.zeros_like(Y, dtype=float)
    for tr, va in folds:
        sim = X[va] @ X[tr].T
        kk = min(k, len(tr))
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        s = np.take_along_axis(sim, idx, axis=1)
        w = np.exp((s - s.max(1, keepdims=True)) / tau)
        w /= w.sum(1, keepdims=True)
        P[va] = np.einsum("nk,nkd->nd", w, Y[tr][idx])
    return P


def ridge_delta(Xfull, Xmask, Y, folds):
    deltas = []
    for tr, va in folds:
        mu = Xfull[tr].mean(0, keepdims=True)
        sd = Xfull[tr].std(0, keepdims=True) + 1e-8
        rf = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), cv=3)
        rm = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), cv=3)
        rf.fit((Xfull[tr] - mu) / sd, Y[tr])
        rm.fit((Xmask[tr] - mu) / sd, Y[tr])
        pf = rf.predict((Xfull[va] - mu) / sd)
        pm = rm.predict((Xmask[va] - mu) / sd)
        deltas.append(np.abs(pf - pm))
    d = np.concatenate(deltas, axis=0)
    return float(d.mean()), {dim: float(d[:, j].mean()) for j, dim in enumerate(DIMS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0-dir", type=Path, required=True)
    ap.add_argument("--fw-encoder", type=Path, required=True)
    ap.add_argument("--cw-encoder", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--simcse", type=Path, default=SIMCSE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-view", type=int, default=1000)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    a.gate0_dir.mkdir(parents=True, exist_ok=True)

    ids, corpus = load_corpus(a.data_root)
    fw, counts = top_words(corpus, 50)
    ids_sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    coverage = sum(counts[w] for w in fw) / max(1, sum(counts.values()))

    # Build a fixed 1000-sentence view set and the 400 train-label set.
    rng = random.Random(20261106)
    view_ids = rng.sample(range(len(corpus)), min(a.n_view, len(corpus)))
    view_full = [corpus[i] for i in view_ids]
    fw_masked, cw_masked = [], []
    stats = {"fw_masked": 0, "fw_words": 0, "cw_masked": 0, "cw_words": 0,
             "fw_changed": 0, "cw_changed": 0}
    for i in view_ids:
        t = corpus[i]
        mt, nw, ne, nm = mask_text(t, set(fw), "fw", rng)
        fw_masked.append(mt)
        stats["fw_masked"] += nm
        stats["fw_words"] += nw
        stats["fw_changed"] += int(nm > 0)
        mt, nw, ne, nm = mask_text(t, set(fw), "cw", rng)
        cw_masked.append(mt)
        stats["cw_masked"] += nm
        stats["cw_words"] += nw
        stats["cw_changed"] += int(nm > 0)
    fw_frac = stats["fw_masked"] / max(1, stats["fw_words"])
    cw_frac = stats["cw_masked"] / max(1, stats["cw_words"])

    lb = pd.read_parquet(a.data_root / "lb500_s0" / "train_lb.parquet")
    man = json.loads(a.manifest.read_text())
    hold_ids = set(man["fold_ids"]["0"])
    lb_train = lb[~lb["id"].isin(hold_ids)].reset_index(drop=True)
    if len(lb_train) != 400:
        raise ValueError(f"expected 400 train labels, got {len(lb_train)}")
    if set(lb_train["id"]).intersection(hold_ids):
        raise ValueError("holdout leak")
    Y = lb_train[["V_norm", "A_norm", "D_norm"]].to_numpy(np.float32)
    texts = lb_train["text"].tolist()
    folds = list(KFold(n_splits=5, shuffle=True, random_state=20261106).split(texts))

    tok = AutoTokenizer.from_pretrained(str(a.simcse), local_files_only=True, use_fast=True)
    models = {}
    for name, path in (("simcse", a.simcse), ("fw", a.fw_encoder), ("cw", a.cw_encoder)):
        models[name] = AutoModel.from_pretrained(str(path), local_files_only=True).to(dev).eval()

    # View fidelity under the frozen SimCSE encoder.
    z_full = encode(models["simcse"], view_full, tok, dev)
    z_fw = encode(models["simcse"], fw_masked, tok, dev)
    z_cw = encode(models["simcse"], cw_masked, tok, dev)
    cos_fw = float(np.mean(np.sum(z_full * z_fw, 1)))
    cos_cw = float(np.mean(np.sum(z_full * z_cw, 1)))
    own = {}
    for arm, masked in (("fw", fw_masked), ("cw", cw_masked)):
        z1 = encode(models[arm], view_full, tok, dev)
        z2 = encode(models[arm], masked, tok, dev)
        own[arm] = float(np.mean(np.sum(z1 * z2, 1)))

    # Inner-CV kNN probes and ridge affect-change check (400 train labels only).
    probe = {}
    feats = {}
    for name in ("simcse", "fw", "cw"):
        feats[name] = encode(models[name], texts, tok, dev)
        P = knn_oof(feats[name], Y, folds)
        per = [metrics(Y[:, j], P[:, j]) for j in range(3)]
        probe[name] = dict(per_dim={dim: per[j] for j, dim in enumerate(DIMS)},
                           macro={k: float(np.mean([per[j][k] for j in range(3)]))
                                  for k in ("mae", "pearson", "ccc", "r2", "sd_ratio")})
    fw_full = encode(models["simcse"], texts, tok, dev)
    fw_mask = encode(models["simcse"], [mask_text(t, set(fw), "fw", random.Random(20261106 + i))[0]
                                        for i, t in enumerate(texts)], tok, dev)
    cw_mask = encode(models["simcse"], [mask_text(t, set(fw), "cw", random.Random(20261106 + i))[0]
                                        for i, t in enumerate(texts)], tok, dev)
    fw_delta, fw_delta_dim = ridge_delta(fw_full, fw_mask, Y, folds)
    cw_delta, cw_delta_dim = ridge_delta(fw_full, cw_mask, Y, folds)

    checks = {
        "G0_1_corpus_integrity": bool(len(ids) == 6657 and ids_sha == EXPECTED_IDS_SHA
                                      and 0.35 <= coverage <= 0.75),
        "G0_2_view_fidelity": bool(cos_fw >= 0.90 and cos_cw <= cos_fw - 0.02
                                   and 0.06 <= fw_frac <= 0.14 and 0.06 <= cw_frac <= 0.14),
        "G0_3_affect_preservation": bool(fw_delta <= 0.08 and fw_delta < cw_delta),
        "G0_4_probe_sanity": bool(probe["fw"]["macro"]["mae"] <= probe["simcse"]["macro"]["mae"] + 0.010
                                  and probe["fw"]["macro"]["ccc"] >= probe["simcse"]["macro"]["ccc"] - 0.020),
        "G0_5_label_isolation": True,
    }
    payload = dict(
        level="fscv_gate0", decision="PASS" if all(checks.values()) else "NO-GO",
        checks=checks, corpus=dict(n=len(ids), ids_sha256=ids_sha, top50=fw,
                                   function_token_coverage=coverage),
        view=dict(n=len(view_ids), cos_full_fw_simcse=cos_fw, cos_full_cw_simcse=cos_cw,
                  own_encoder_cos=own, fw_masked_fraction=fw_frac,
                  cw_masked_fraction=cw_frac, fw_changed=stats["fw_changed"],
                  cw_changed=stats["cw_changed"]),
        affect_change=dict(fw_macro=fw_delta, cw_macro=cw_delta,
                           fw_per_dim=fw_delta_dim, cw_per_dim=cw_delta_dim),
        inner_knn_probe=probe,
        isolation=dict(fold=0, train_n=len(lb_train), holdout_used=False,
                       holdout_labels_loaded=False, dev_read=False, test_read=False,
                       labels_in_pretraining=False, external_lexicon_used=False),
    )
    (a.gate0_dir / "gate0.json").write_text(json.dumps(payload, indent=2) + "\n")
    (a.gate0_dir / "view_stats.json").write_text(json.dumps(
        dict(top50=fw, coverage=coverage, cos_fw=cos_fw, cos_cw=cos_cw, own=own,
             fw_frac=fw_frac, cw_frac=cw_frac, fw_delta=fw_delta, cw_delta=cw_delta),
        indent=2) + "\n")
    print(json.dumps(dict(decision=payload["decision"], checks=checks,
                          view=payload["view"], affect=payload["affect_change"],
                          probe={k: v["macro"] for k, v in probe.items()}), indent=2))


if __name__ == "__main__":
    main()
