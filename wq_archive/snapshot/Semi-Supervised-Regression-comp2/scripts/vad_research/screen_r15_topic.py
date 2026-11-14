#!/usr/bin/env python3
"""Exploratory screen: do corpus-level topic features from the 6657 unlabeled
sentences add VAD signal on top of a label-free SimCSE sentence embedding?
Only the 400 fold-train labels are used for internal CV; the 100 holdout labels
are not loaded.  Candidate screening, not the pre-registered Gate 0.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/r15_screen")


@torch.inference_mode()
def embed(enc, texts, tok, dev, bs=128):
    enc.eval(); out = []
    for k in range(0, len(texts), bs):
        b = tok(texts[k:k+bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {x: y.to(dev) for x, y in b.items()}
        st = enc(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        v = (st * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(F.normalize(v, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    mae = float(np.mean(np.abs(y - p)))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    sy, sp = np.std(y), np.std(p)
    ccc = float(2 * r * sy * sp / (sy**2 + sp**2 + (np.mean(y) - np.mean(p))**2 + 1e-12))
    r2 = float(1 - np.sum((y - p)**2) / np.sum((y - np.mean(y))**2))
    return dict(mae=mae, pearson=r, ccc=ccc, r2=r2, pred_std=float(sp), true_std=float(sy))


def ridge_fit(X, y, alpha):
    X = np.asarray(X, np.float64); y = np.asarray(y, np.float64)
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    A = Z.T @ Z + alpha * np.eye(Z.shape[1]); A[-1, -1] -= alpha
    return mu, sd, np.linalg.solve(A, Z.T @ y)


def ridge_pred(model, X):
    mu, sd, w = model
    Z = (np.asarray(X, np.float64) - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    return Z @ w


def outer_cv(X, Y, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), folds=5, seed=0):
    rng = np.random.default_rng(seed); n = len(X); idx = rng.permutation(n)
    chunks = np.array_split(idx, folds); pred = np.zeros_like(Y, dtype=float); chosen = []
    for k in range(folds):
        va = chunks[k]; tr = np.concatenate([chunks[j] for j in range(folds) if j != k])
        Xtr, Ytr = X[tr], Y[tr]
        inner = np.array_split(rng.permutation(len(tr)), 4); scores = {}
        for a in alphas:
            ps = np.zeros((len(tr), Y.shape[1]))
            for j in range(4):
                iv = inner[j]; it = np.concatenate([inner[q] for q in range(4) if q != j])
                m = ridge_fit(Xtr[it], Ytr[it], a)
                ps[iv] = ridge_pred(m, Xtr[iv])
            scores[a] = float(np.mean(np.abs(ps - Ytr)))
        a = min(scores, key=scores.get); chosen.append(a)
        m = ridge_fit(Xtr, Ytr, a); pred[va] = ridge_pred(m, X[va])
    return pred, chosen


def main():
    set_seed(20261106)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    lb = pd.read_parquet(DATA / "train_lb.parquet")
    ulb = pd.read_parquet(DATA / "train_ulb.parquet")
    man = json.loads(MANIFEST.read_text()); hold = set(man["fold_ids"]["0"])
    tr_ids = [i for i in lb["id"] if i not in hold]
    order = [k for k, i in enumerate(lb["id"]) if i in set(tr_ids)]
    assert len(order) == 400
    Y = np.stack([lb.loc[k, ["V", "A", "D"]].values.astype(float) for k in order])

    cache = OUT / "simcse_emb_500_6657.npz"
    if cache.is_file():
        z = np.load(cache); E_lb, E_ulb = z["E_lb"], z["E_ulb"]
        print("[cache] loaded", cache, flush=True)
    else:
        tok = AutoTokenizer.from_pretrained(str(SIMCSE), local_files_only=True, use_fast=True)
        enc = RobertaVADRegressor(str(SIMCSE), dropout=0.1, offline=True).to(dev).encoder
        print("[embed lb]", len(lb), flush=True); E_lb = embed(enc, lb.text.tolist(), tok, dev)
        print("[embed ulb]", len(ulb), flush=True); E_ulb = embed(enc, ulb.text.tolist(), tok, dev)
        np.savez(cache, E_lb=E_lb, E_ulb=E_ulb)
        print("[cache] wrote", cache, flush=True)

    # topic models fit ONLY on the 6657 unlabeled texts
    tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                         max_features=50000, sublinear_tf=True, stop_words="english")
    Xc = tf.fit_transform(ulb.text.tolist())
    print("[tfidf]", Xc.shape, flush=True)
    topics = {}
    for k in (8, 16, 32):
        nmf = NMF(n_components=k, init="nndsvda", random_state=20261106, max_iter=300)
        Wc = nmf.fit_transform(Xc)
        Wlb = nmf.transform(tf.transform(lb.text.tolist()))
        # normalize each row to sum 1 for interpretability; keep raw scale too
        topics[k] = (Wc, Wlb)
        print("[nmf]", k, "recon", float(nmf.reconstruction_err_), flush=True)

    base = E_lb
    rng = np.random.default_rng(20261106)
    res = {}
    for k in (8, 16, 32):
        Wc, Wlb = topics[k]
        T = Wlb.astype(np.float32)
        Ts = T[rng.permutation(len(T))]
        feats = {
            f"topic{k}_only": T,
            f"cur_topic{k}": np.hstack([base, T]),
            f"cur_topic{k}_shuf": np.hstack([base, Ts]),
        }
        for name, X in feats.items():
            Xtr = X[order]
            pred, chosen = outer_cv(Xtr, Y, seed=20261106)
            m = [metrics(Y[:, j], pred[:, j]) for j in range(3)]
            res[name] = dict(per_dim=m,
                             macro={kk: float(np.mean([m[j][kk] for j in range(3)]))
                                    for kk in ("mae", "pearson", "ccc", "r2", "pred_std")},
                             alpha=chosen)
            print(name, json.dumps(res[name]["macro"]), flush=True)
    # base alone for reference
    pred, chosen = outer_cv(base[order], Y, seed=20261106)
    m = [metrics(Y[:, j], pred[:, j]) for j in range(3)]
    res["cur_only"] = dict(per_dim=m, macro={kk: float(np.mean([m[j][kk] for j in range(3)]))
                                              for kk in ("mae", "pearson", "ccc", "r2", "pred_std")},
                           alpha=chosen)
    print("cur_only", json.dumps(res["cur_only"]["macro"]), flush=True)
    payload = dict(n_train=400, n_holdout_labels_used=0, corpus_n=len(ulb),
                   topic_components=[8, 16, 32], results=res,
                   note="exploratory screening on 400 train labels only; holdout labels not loaded")
    (OUT / "screen_topic.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", OUT / "screen_topic.json", flush=True)


if __name__ == "__main__":
    main()
