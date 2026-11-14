#!/usr/bin/env python3
"""ACC Gate-0 diagnostic (TRAIN-only, no fold0 holdout labels).

Question: is B2's conditional-mean compression modulated by text atypicality
estimated from the *unlabeled* corpus in frozen UVR-SimCSE space?

Only folds 1-4 OOF predictions are used for fitting/diagnostics. Fold-0 labels
are never loaded into the diagnostic arrays.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
PRE = ROOT / "pretrained/roberta-base-simcse"
OUT = Path("/tmp/acc_gate0")
OUT.mkdir(parents=True, exist_ok=True)

DIMS = ["V", "A", "D"]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


@torch.inference_mode()
def encode(texts, tok, model, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.cuda() for k, v in b.items()}
        h = model(**b, return_dict=True).last_hidden_state
        out.append(pool(h, b["attention_mask"]).float().cpu().numpy())
        if i % (bs * 20) == 0:
            print(f"encoded {i}/{len(texts)}", flush=True)
    return np.concatenate(out, 0)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    # All 5 B2 base OOF prediction files; only folds 1-4 enter diagnostics.
    dfs = []
    for f in range(5):
        p = COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet"
        d = pd.read_parquet(p)
        d["fold"] = f
        dfs.append(d)
    pred = pd.concat(dfs, ignore_index=True)
    assert pred["id"].is_unique and len(pred) == 500, (len(pred), pred["id"].is_unique)

    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    print("lb", lb.shape, "ulb", ulb.shape, flush=True)
    print("label/ulb id overlap", len(set(lb["id"]) & set(ulb["id"])), flush=True)

    # Keep fold0 texts only for density computation; labels are excluded below.
    text_by_id = dict(zip(lb["id"].astype(str), lb["text"].astype(str)))
    pred["id"] = pred["id"].astype(str)
    assert set(pred["id"]) <= set(text_by_id)
    pred["text"] = pred["id"].map(text_by_id)

    tok = AutoTokenizer.from_pretrained(str(PRE), local_files_only=True, use_fast=True)
    enc = AutoModel.from_pretrained(str(PRE), local_files_only=True).cuda().eval()
    if (OUT / "X_labeled.npy").exists() and (OUT / "X_unlabeled.npy").exists():
        Xl = np.load(OUT / "X_labeled.npy")
        Xu = np.load(OUT / "X_unlabeled.npy")
        print("loaded cached embeddings", Xl.shape, Xu.shape, flush=True)
    else:
        Xl = encode(pred["text"].tolist(), tok, enc)
        Xu = encode(ulb["text"].astype(str).tolist(), tok, enc)
        np.save(OUT / "X_labeled.npy", Xl.astype(np.float32))
        np.save(OUT / "X_unlabeled.npy", Xu.astype(np.float32))
    Xl = Xl / np.linalg.norm(Xl, axis=1, keepdims=True).clip(min=1e-8)
    Xu = Xu / np.linalg.norm(Xu, axis=1, keepdims=True).clip(min=1e-8)

    # Density: mean cosine distance to k nearest UNLABELED texts. Distance 0 = typical.
    sim = Xl @ Xu.T
    k = 50
    part = np.partition(sim, -k, axis=1)[:, -k:]
    dens = (1.0 - part).mean(1)
    pred["density"] = dens
    pred["dens_z"] = (dens - dens.mean()) / dens.std(ddof=0)

    train = pred[pred["fold"] != 0].reset_index(drop=True).copy()
    hold = pred[pred["fold"] == 0].reset_index(drop=True).copy()
    assert len(train) == 400 and len(hold) == 100

    report = {
        "scope": "TRAIN folds 1-4 only; fold0 labels excluded",
        "n_train": len(train),
        "density": {
            "mean": float(dens.mean()), "std": float(dens.std()),
            "min": float(dens.min()), "max": float(dens.max()),
            "q05": float(np.quantile(dens, .05)), "q50": float(np.quantile(dens, .5)),
            "q95": float(np.quantile(dens, .95)),
        },
        "per_dim": {},
        "baseline_train_mae": float(np.abs(train[[f"y_{d}" for d in DIMS]].values -
                                           train[[f"p_{d}" for d in DIMS]].values).mean() * 4),
    }

    for d in DIMS:
        y = train[f"y_{d}"].values
        p = train[f"p_{d}"].values
        z = train["dens_z"].values
        dens_t = train["density"].values
        # (1) raw compression slope
        lr0 = LinearRegression().fit(p[:, None], y)
        slope0 = float(lr0.coef_[0])
        # (2) interaction model y = a + b p + c z + e p*z
        X = np.column_stack([p, z, p * z])
        lr1 = LinearRegression().fit(X, y)
        pred1 = lr1.predict(X)
        r2_int = 1 - ((y - pred1) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        # (3) residual vs density correlation
        resid = y - p
        corr_resid_dens = float(np.corrcoef(resid, z)[0, 1])
        # (4) slope and bias by density tercile
        q1, q2 = np.quantile(z, [1/3, 2/3])
        terc = np.digitize(z, [q1, q2])
        terc_stats = []
        for t in range(3):
            m = terc == t
            lrt = LinearRegression().fit(p[m, None], y[m])
            terc_stats.append({
                "tercile": t, "n": int(m.sum()),
                "density_mean": float(dens_t[m].mean()),
                "slope": float(lrt.coef_[0]),
                "intercept": float(lrt.intercept_),
                "bias": float((p[m] - y[m]).mean()),
                "mae": float(np.abs(p[m] - y[m]).mean() * 4),
                "resid_dens_corr": float(np.corrcoef(resid[m], z[m])[0, 1]) if m.sum() > 2 else None,
            })
        report["per_dim"][d] = {
            "raw_slope": slope0,
            "interaction_coef_pz": float(lr1.coef_[2]),
            "interaction_coef_z": float(lr1.coef_[1]),
            "interaction_r2": float(r2_int),
            "resid_dens_corr": corr_resid_dens,
            "terciles": terc_stats,
        }

    # Save density table (no fold0 labels in the CSV except already-public OOF y/p;
    # this file is a diagnostic artifact, not a selection input).
    pred[["id", "fold", "density", "dens_z"]].to_csv(OUT / "density.csv", index=False)
    with open(OUT / "gate0.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
