#!/usr/bin/env python3
"""Exploratory screen: do document-neighbour sentence embeddings add VAD signal
on top of a label-free SimCSE sentence embedding?  Uses only the 400 fold-train
labels for internal CV; the 100 fold-holdout labels are never loaded into the
model or metrics.  This is candidate screening, not the pre-registered Gate 0.
"""
from __future__ import annotations
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
    RobertaVADRegressor, set_seed, sha256_file,
)

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/r15_screen")


def parse_id(i):
    m = re.match(r"^(.*)_(\d+)_(\d+)$", i)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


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
    w = np.linalg.solve(A, Z.T @ y)
    return mu, sd, w


def ridge_pred(model, X):
    mu, sd, w = model
    Z = (np.asarray(X, np.float64) - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    return Z @ w


def outer_cv(X, Y, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), folds=5, seed=0):
    rng = np.random.default_rng(seed); n = len(X); idx = rng.permutation(n)
    chunks = np.array_split(idx, folds)
    pred = np.zeros_like(Y, dtype=float)
    chosen = []
    for k in range(folds):
        va = chunks[k]; tr = np.concatenate([chunks[j] for j in range(folds) if j != k])
        Xtr, Ytr = X[tr], Y[tr]
        # inner CV on tr to pick alpha (per dim, same alpha for all dims for simplicity)
        inner = np.array_split(rng.permutation(len(tr)), 4)
        scores = {}
        for a in alphas:
            ps = np.zeros((len(tr), Y.shape[1]))
            for j in range(4):
                iv = inner[j]; it = np.concatenate([inner[q] for q in range(4) if q != j])
                m = ridge_fit(Xtr[it], Ytr[it], a)
                ps[iv] = ridge_pred(m, Xtr[iv])
            scores[a] = float(np.mean(np.abs(ps - Ytr)))
        a = min(scores, key=scores.get); chosen.append(a)
        m = ridge_fit(X[tr], Y[tr], a)
        pred[va] = ridge_pred(m, X[va])
    return pred, chosen


def main():
    set_seed(20261106)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    lb = pd.read_parquet(DATA / "train_lb.parquet")
    ulb = pd.read_parquet(DATA / "train_ulb.parquet")
    man = json.loads(MANIFEST.read_text())
    hold = set(man["fold_ids"]["0"])
    tr_ids = [i for i in lb["id"] if i not in hold]
    assert len(tr_ids) == 400 and len(hold) == 100
    tr = lb[lb.id.isin(tr_ids)].reset_index(drop=True)
    # allowed context text = 6657 unlabeled + 400 train sentences (NOT the 100 holdout text)
    allowed = {}
    for src, df in (("ulb", ulb[["id", "text"]]), ("lbtr", tr[["id", "text"]])):
        for i, t in zip(df.id, df.text):
            allowed[i] = (t, src)
    # doc list over allowed only
    docs = defaultdict(list)
    for i, (t, src) in allowed.items():
        p = parse_id(i)
        if p: docs[p[0]].append((p[1], p[2], i, t))
    for d in docs: docs[d].sort()

    def neighbours(i, gap_max=200):
        p = parse_id(i)
        if not p: return None, None
        doc, st, en = p
        arr = docs.get(doc, [])
        pos = [k for k, x in enumerate(arr) if x[2] == i]
        if not pos: return None, None
        k = pos[0]
        prev = arr[k-1] if k > 0 and st - arr[k-1][1] <= gap_max else None
        nxt = arr[k+1] if k+1 < len(arr) and arr[k+1][1] - en <= gap_max else None
        return prev, nxt

    # unique text pool: all 500 + allowed (ulb + 400)
    texts = {}
    for i, t in zip(lb.id, lb.text): texts[i] = t
    for i, (t, _) in allowed.items(): texts[i] = t
    ids = sorted(texts)
    tok = AutoTokenizer.from_pretrained(str(SIMCSE), local_files_only=True, use_fast=True)
    enc = RobertaVADRegressor(str(SIMCSE), dropout=0.1, offline=True).to(dev).encoder
    print(f"[embed] n={len(ids)}", flush=True)
    E = embed(enc, [texts[i] for i in ids], tok, dev)
    ix = {i: k for k, i in enumerate(ids)}

    def get(i):
        return E[ix[i]] if i is not None else np.zeros(E.shape[1], np.float32)

    rows = []
    cov = dict(prev=0, next=0, either=0, both=0, gap_ok=0)
    for i in lb.id:
        p, n = neighbours(i)
        cov["prev"] += p is not None; cov["next"] += n is not None
        cov["either"] += (p is not None or n is not None)
        cov["both"] += (p is not None and n is not None)
        cp = get(p[2]) if p else np.zeros(E.shape[1], np.float32)
        cn = get(n[2]) if n else np.zeros(E.shape[1], np.float32)
        rows.append(dict(id=i, cur=E[ix[i]], prev=cp, next=cn,
                         cm=(cp + cn) / 2.0, cd=cp - cn))
    n = len(lb)
    cov = {k: v / n for k, v in cov.items()}
    print("[coverage]", cov, flush=True)

    # Build matrices for the 400 train rows
    tr_mask = lb.id.isin(tr_ids).values
    names = ["cur", "ctx_only", "cur_ctx", "cur_prev_next", "cur_diff", "cur_doc",
             "cur_ctx_shuf", "cur_ctx_neg"]
    # doc mean over allowed doc sentences other than self, for the 400
    doc_mean = {}
    for i in lb.id[tr_mask]:
        p = parse_id(i)
        if not p: continue
        vecs = [E[ix[j]] for (_, _, j, _) in docs.get(p[0], []) if j != i and j in ix]
        doc_mean[i] = np.mean(vecs, 0) if vecs else np.zeros(E.shape[1], np.float32)

    rng = np.random.default_rng(20261106)
    perm = rng.permutation(n)
    # shuffled context: permute cm rows globally; for train rows take cm of a random other row
    cm_all = np.stack([r["cm"] for r in rows])
    cm_shuf = cm_all[perm]
    # negative: use context of a random different-document sentence
    doc_of = {i: parse_id(i)[0] if parse_id(i) else None for i in lb.id}
    neg_idx = []
    for k, i in enumerate(lb.id):
        cand = [j for j in range(n) if doc_of[lb.id[j]] != doc_of[i]]
        neg_idx.append(int(rng.choice(cand)))
    cm_neg = cm_all[neg_idx]

    Y = tr[["V", "A", "D"]].values.astype(float)
    tr_rows = [k for k, i in enumerate(lb.id) if i in set(tr_ids)]
    # align tr order with lb order
    order = [k for k, i in enumerate(lb.id) if i in set(tr_ids)]
    Y = np.stack([lb.loc[k, ["V", "A", "D"]].values.astype(float) for k in order])

    feats = {
        "cur": lambda k: rows[k]["cur"],
        "ctx_only": lambda k: rows[k]["cm"],
        "cur_ctx": lambda k: np.concatenate([rows[k]["cur"], rows[k]["cm"]]),
        "cur_prev_next": lambda k: np.concatenate([rows[k]["cur"], rows[k]["prev"], rows[k]["next"]]),
        "cur_diff": lambda k: np.concatenate([rows[k]["cur"], rows[k]["cd"]]),
        "cur_doc": lambda k: np.concatenate([rows[k]["cur"], doc_mean.get(lb.id[k], np.zeros(E.shape[1], np.float32))]),
        "cur_ctx_shuf": lambda k: np.concatenate([rows[k]["cur"], cm_shuf[k]]),
        "cur_ctx_neg": lambda k: np.concatenate([rows[k]["cur"], cm_neg[k]]),
    }
    res = {}
    for name, fn in feats.items():
        X = np.stack([fn(k) for k in order])
        pred, chosen = outer_cv(X, Y, seed=20261106)
        m = [metrics(Y[:, j], pred[:, j]) for j in range(3)]
        res[name] = dict(per_dim=m, macro={k: float(np.mean([m[j][k] for j in range(3)]))
                                           for k in ("mae", "pearson", "ccc", "r2", "pred_std")},
                         alpha=chosen)
        print(name, json.dumps(res[name]["macro"]), flush=True)
    payload = dict(coverage=cov, n_train=400, n_holdout_labels_used=0,
                   corpus_n=len(ulb), feature_dims={k: int(len(feats[k](order[0]))) for k in feats},
                   results=res, note="exploratory screening on 400 train labels only; holdout labels not loaded")
    (OUT / "screen_context.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", OUT / "screen_context.json", flush=True)


if __name__ == "__main__":
    main()
