#!/usr/bin/env python3
"""Diagnostic A: exact audit of the top-10 VAD-neighbour / false-negative statistic.

All VAD labels used here belong to the 500 labelled TRAIN items.  The 6657
unlabeled texts have no VAD labels and are not touched.  The primary fold-safe
statistic uses only each fold's 400 training labels; the 500-item retrospective
is reported separately so the earlier 18.5%/19.9% claim can be traced.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-diag2/outputs/diag2")
MAN = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
DIMS = ("V", "A", "D")
EPS = 0.10
TOPK = 10


def near_mask(y, eps):
    d = np.abs(y[:, None, :] - y[None, :, :]).mean(-1)
    return d <= eps


def pairs_from_neighbors(sim, k=TOPK):
    """Return (directed_pairs, unique_undirected_pairs), excluding self."""
    n = len(sim)
    directed = []
    for i in range(n):
        j = np.argsort(-sim[i])
        j = j[j != i][:k]
        for v in j:
            directed.append((i, int(v)))
    directed = np.array(directed)
    und = np.array(sorted({(min(i, j), max(i, j)) for i, j in directed}))
    return directed, und


def stats(F, y, eps=EPS, k=TOPK):
    F = F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-8, None)
    sim = F @ F.T
    near = near_mask(y, eps)
    directed, und = pairs_from_neighbors(sim, k)
    d_near = near[directed[:, 0], directed[:, 1]]
    u_near = near[und[:, 0], und[:, 1]]
    iu = np.triu_indices(len(y), 1)
    base = near[iu]
    return {
        "n_items": int(len(y)),
        "n_directed_pairs": int(len(directed)),
        "n_unique_pairs": int(len(und)),
        "near_rate_directed": float(d_near.mean()),
        "near_rate_unique": float(u_near.mean()),
        "false_negative_rate_directed": float(1 - d_near.mean()),
        "false_negative_rate_unique": float(1 - u_near.mean()),
        "random_base_rate": float(base.mean()),
        "random_n_pairs": int(len(base)),
        "eps": float(eps),
        "topk": int(k),
        "per_dim_near_unique": {
            d: float((np.abs(y[und[:, 0], i] - y[und[:, 1], i]) <= eps).mean())
            for i, d in enumerate(DIMS)},
    }


def main():
    z = np.load(OUT / "features_1405.npz", allow_pickle=True)
    ids = list(z["ids"]); id2 = {k: i for i, k in enumerate(ids)}
    feats = {k: z[k] for k in ("raw", "uvr", "dapt")}
    meta = json.loads((OUT / "features_1405_meta.json").read_text())
    rep = {"definitions": {
        "data": "EmoBank lb500_s{seed}/train_lb.parquet, labelled TRAIN only",
        "labels": "V/A/D normalized to [0,1] via (raw-1)/4",
        "distance": "mean over V,A,D of absolute difference; near if <= eps",
        "eps": EPS, "topk": TOPK,
        "denominator": "unique undirected neighbour pairs after deduplication; directed count also reported",
        "unlabeled_labels_read": False,
    }, "features": meta, "all500": {}, "fold_safe": {}, "eps_sensitivity": {}}

    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{s}/train_lb.parquet")
        y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
        F = {k: feats[k][[id2[i] for i in lb["id"]]] for k in feats}
        rep["all500"][f"seed{s}"] = {
            "data_sha256": hashlib.sha256((DATA / f"lb500_s{s}/train_lb.parquet").read_bytes()).hexdigest(),
            "ids_sha256": hashlib.sha256("\n".join(lb["id"]).encode()).hexdigest(),
            **{k: stats(F[k], y) for k in F},
        }
        man = json.loads((MAN / ("p0" if s == 0 else f"p0_s{s}") / "fold_manifest.json").read_text())
        fs = {}
        for f in range(5):
            hold = set(man["fold_ids"][str(f)])
            tr = ~lb["id"].isin(hold)
            ytr = y[tr.to_numpy()]
            fs[f"fold{f}"] = {"n_train": int(tr.sum()),
                              **{k: stats(F[k][tr.to_numpy()], ytr) for k in F}}
            hold_idx = (~tr).to_numpy()
            fs[f"fold{f}"]["holdout_eval_only"] = {
                k: stats(F[k][hold_idx], y[hold_idx]) for k in F}
        rep["fold_safe"][f"seed{s}"] = fs

    # eps sensitivity on seed0 all-500
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
    for eps in (0.05, 0.10, 0.15):
        rep["eps_sensitivity"][f"eps{eps}"] = {
            k: stats(feats[k][[id2[i] for i in lb["id"]]], y, eps=eps) for k in feats}

    (OUT / "diag_a.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep["all500"]["seed0"], indent=2), flush=True)
    print("WROTE", OUT / "diag_a.json", flush=True)


if __name__ == "__main__":
    main()
