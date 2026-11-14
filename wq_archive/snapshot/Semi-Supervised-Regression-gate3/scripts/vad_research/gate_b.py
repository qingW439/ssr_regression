#!/usr/bin/env python3
"""Gate B: do compressed/lost representation directions carry generalisable VAD information?

Strict TRAIN-internal protocol: PCA, linear maps, subspaces and ridge alpha are fitted
on the 400 training items of each fold; the 100 holdout items are only evaluated.
Controls: equal-dimensional random subspaces, fixed top PCs, bottom PCs, task-sensitive
ridge directions, and concatenation with the retained top subspace.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
OUT = ROOT / "Semi-Supervised-Regression-gate3/outputs/gate3"
DIMS = ("V", "A", "D")
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
KS = (8, 16, 32, 64)
RANDOM_DRAWS = 20


def ridge_fit(X, y, a):
    mu = X.mean(0); ym = y.mean(); Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return lambda Z: (Z - mu) @ w + ym


def ridge_select(X, y):
    kf = KFold(5, shuffle=True, random_state=0)
    best, ba = 1e9, ALPHAS[0]
    for a in ALPHAS:
        e = []
        for tr, te in kf.split(X):
            e.append(np.mean((ridge_fit(X[tr], y[tr], a)(X[te]) - y[te]) ** 2))
        m = np.mean(e)
        if m < best: best, ba = m, a
    return ba


def probe(Xtr, Ytr, Xho):
    P = np.zeros((len(Xho), 3))
    for d in range(3):
        a = ridge_select(Xtr, Ytr[:, d])
        P[:, d] = ridge_fit(Xtr, Ytr[:, d], a)(Xho)
    return P


def metrics(P, Y):
    out = {}
    for i, d in enumerate(DIMS):
        p, y = P[:, i], Y[:, i]
        r = float(np.corrcoef(p, y)[0, 1])
        out[d] = {"mae": float(np.abs(p - y).mean() * 4), "pearson": r,
                  "ccc": float(2 * r * p.std() * y.std() /
                               (p.var() + y.var() + (p.mean() - y.mean()) ** 2)),
                  "r2": float(1 - ((p - y) ** 2).mean() / y.var())}
    out["macro"] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ("mae", "pearson", "ccc", "r2")}
    return out


def pca(X):
    mu = X.mean(0, keepdims=True); Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt.T, S


def main():
    z = np.load(OUT / "gate_a_features.npz")
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    rng = np.random.default_rng(20261105)
    rep = {"protocol": {"train": 400, "holdout": 100, "seeds": "seed0", "ks": list(KS),
                        "random_draws": RANDOM_DRAWS, "dev_or_test_read": False,
                        "note": "all bases and alphas fitted on 400 training labels only"},
           "folds": {}, "aggregate": {}}
    # collect per-space per-fold metrics
    acc = {}
    for f in range(5):
        hold = set(man["fold_ids"][str(f)])
        tr_ids = [i for i in lb["id"] if i not in hold]
        ho_ids = [i for i in lb["id"] if i in hold]
        Ytr = lb.set_index("id").loc[tr_ids, ["V_norm", "A_norm", "D_norm"]].to_numpy(float)
        Yho = lb.set_index("id").loc[ho_ids, ["V_norm", "A_norm", "D_norm"]].to_numpy(float)
        fold = {}
        for tag in ("uvr", "raw"):
            Xtr = z[f"{tag}_seed0_fold{f}_init_train"].astype(float)
            Xho = z[f"{tag}_seed0_fold{f}_init_hold"].astype(float)
            Btr = z[f"{tag}_seed0_fold{f}_base_train"].astype(float)
            Bho = z[f"{tag}_seed0_fold{f}_base_hold"].astype(float)
            for k in KS:
                # base PCA spaces
                mu, V, S = pca(Btr)
                btr = (Btr - mu) @ V; bho = (Bho - mu) @ V
                spaces = {
                    "base_top": V[:, :k],
                    "base_band": V[:, k:2 * k],
                    "base_bottom": V[:, -k:],
                }
                for name, Vsel in spaces.items():
                    P = probe(btr[:, :len(Vsel)] if name == "base_top" else
                              (btr[:, k:2 * k] if name == "base_band" else btr[:, -k:]),
                              Ytr, bho[:, :len(Vsel)] if name == "base_top" else
                              (bho[:, k:2 * k] if name == "base_band" else bho[:, -k:]))
                    fold.setdefault(f"{tag}_k{k}", {})[name] = metrics(P, Yho)
                # random base subspaces
                rms = []
                for _ in range(RANDOM_DRAWS):
                    R = np.linalg.qr(rng.standard_normal((Btr.shape[1], k)))[0]
                    P = probe(Btr @ R, Ytr, Bho @ R)
                    rms.append(metrics(P, Yho)["macro"]["mae"])
                fold.setdefault(f"{tag}_k{k}", {})["base_random"] = {
                    "mae_mean": float(np.mean(rms)), "mae_sd": float(np.std(rms)),
                    "mae_min": float(np.min(rms)), "mae_max": float(np.max(rms))}
                # task directions (3D)
                Wtask = []
                for d in range(3):
                    a = ridge_select(Btr, Ytr[:, d])
                    mu2 = Btr.mean(0); yc = Ytr[:, d] - Ytr[:, d].mean()
                    Wtask.append(np.linalg.solve((Btr - mu2).T @ (Btr - mu2) + a * np.eye(Btr.shape[1]),
                                                 (Btr - mu2).T @ yc))
                Q, _ = np.linalg.qr(np.stack(Wtask, 1))
                P = probe(Btr @ Q, Ytr, Bho @ Q)
                fold[f"{tag}_k{k}"]["base_task3"] = metrics(P, Yho)
                # concat top+band
                P = probe(np.hstack([btr[:, :k], btr[:, k:2 * k]]), Ytr,
                          np.hstack([bho[:, :k], bho[:, k:2 * k]]))
                fold[f"{tag}_k{k}"]["base_top_plus_band"] = metrics(P, Yho)

            # init -> base compression map
            muX = Xtr.mean(0); Xc = Xtr - muX
            muB = Btr.mean(0); Bc = Btr - muB
            alpha_map = 1.0
            W = np.linalg.solve(Xc.T @ Xc + alpha_map * np.eye(Xc.shape[1]), Xc.T @ Bc)
            muI, VI, SI = pca(Xtr)
            mapped = W @ VI
            mapped_var = (mapped ** 2).sum(0)
            init_var = (SI ** 2) / max(len(Xtr) - 1, 1)
            score = mapped_var / np.clip(init_var, 1e-12, None)
            order = np.argsort(score)
            for k in KS:
                for name, sel in (("init_compressed", order[:k]),
                                  ("init_retained", order[-k:]),):
                    Vsel = VI[:, sel]
                    Xtr_s = (Xtr - muI) @ Vsel; Xho_s = (Xho - muI) @ Vsel
                    P = probe(Xtr_s, Ytr, Xho_s)
                    fold.setdefault(f"{tag}_k{k}", {})[name] = metrics(P, Yho)
                    # mapped base projection
                    Msel = W @ Vsel
                    Msel = Msel / np.clip(np.linalg.norm(Msel, axis=0, keepdims=True), 1e-8, None)
                    P = probe((Btr - muB) @ Msel, Ytr, (Bho - muB) @ Msel)
                    fold.setdefault(f"{tag}_k{k}", {})[f"mapped_{name.split('_')[1]}"] = metrics(P, Yho)
        rep["folds"][f"fold{f}"] = fold
        for tag in ("uvr", "raw"):
            for k in KS:
                for name, m in fold[f"{tag}_k{k}"].items():
                    if "mae_mean" in m:
                        acc.setdefault(f"{tag}_k{k}_{name}", []).append(m["mae_mean"])
                    else:
                        acc.setdefault(f"{tag}_k{k}_{name}", []).append(m["macro"]["mae"])
        print(f"fold{f} done", flush=True)
    for key, vals in acc.items():
        rep["aggregate"][key] = {"mae_mean": float(np.mean(vals)), "mae_sd": float(np.std(vals))}
    (OUT / "gate_b.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "gate_b.json", flush=True)


if __name__ == "__main__":
    main()
