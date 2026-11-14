#!/usr/bin/env python3
"""Frozen-feature gate for 3D adaptive-margin contrastive regression (3D-AMCR).

Cheap probe: can a label-margin contrastive projection of the frozen UVR-SimCSE
representation improve the closed-form VAD readout out of fold? No encoder training,
no dev, no test. This decides whether a full fine-tuning pilot is worth GPU time.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-vcc")
COMP2 = REPO.parent / "Semi-Supervised-Regression-comp2"
DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
DIMS = ("V", "A", "D")
torch.set_num_threads(8)


def ecdf_margin(y):
    n = len(y)
    iu = torch.triu_indices(n, n, offset=1)
    d = torch.cdist(y, y)[iu[0], iu[1]]
    order = torch.argsort(torch.argsort(d))
    rank = order.float() / max(len(d) - 1, 1)
    M = torch.zeros(n, n)
    M[iu[0], iu[1]] = 2.0 * rank
    return M + M.t()


def pareto_margin(y):
    n = len(y)
    d = (y[:, None, :] - y[None, :, :]).abs().max(-1).values
    iu = torch.triu_indices(n, n, offset=1)
    vals = d[iu[0], iu[1]]
    order = torch.argsort(torch.argsort(vals))
    rank = order.float() / max(len(vals) - 1, 1)
    M = torch.zeros(n, n)
    M[iu[0], iu[1]] = 2.0 * rank
    return M + M.t()


class Proj(nn.Module):
    def __init__(self, d_in=768, d_out=64):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, 256), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(256, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def margin(kind, y):
    if kind == "none":
        return torch.zeros(len(y), len(y))
    if kind == "euclid":
        return ecdf_margin(y)
    if kind == "pareto":
        return pareto_margin(y)
    if kind == "random":
        M = ecdf_margin(y)
        perm = torch.randperm(len(y))
        return M[perm][:, perm]
    raise ValueError(kind)


def fit_proj(X, y, kind, steps=250, seed=0):
    torch.manual_seed(seed)
    g = Proj(X.shape[1])
    opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-4)
    M = margin(kind, y)
    n = len(y); lab = torch.arange(n)
    for _ in range(steps):
        z1 = g(X); z2 = g(X)
        logits = z1 @ z2.t() / 0.1 + M
        loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    g.eval()
    return g


def ridge_fit(X, y, lam=0.1):
    mu = X.mean(0); ym = y.mean(); Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return lambda Z: (Z - mu) @ w + ym


def met(P, Y):
    out = {}
    for i, d in enumerate(DIMS):
        p, y = P[:, i], Y[:, i]
        r = np.corrcoef(p, y)[0, 1]
        out[d] = dict(mae=float(np.abs(p - y).mean() * 4), r=float(r),
                      ccc=float(2 * r * p.std() * y.std() /
                                (p.var() + y.var() + (p.mean() - y.mean()) ** 2)),
                      r2=float(1 - ((p - y) ** 2).mean() / y.var()))
    out["macro"] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ("mae", "r", "ccc", "r2")}
    return out


def main():
    lb = pd.read_parquet(DATA / "lb500_s0" / "train_lb.parquet")
    man = json.loads((COMP2.parent / "Semi-Supervised-Regression-avrrc" /
                      "outputs/p0/fold_manifest.json").read_text())
    out = {}
    for kind in ("none", "euclid", "pareto", "random"):
        arms = {"ridge": [[], []], "proj": [[], []], "both": [[], []]}
        for f in range(5):
            d = COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup96"
            X = np.load(d / "features_labeled.npy").astype(np.float32)
            H = np.load(d / "features_holdout.npy").astype(np.float32)
            t = pd.read_parquet(d / "oof_predictions.parquet")
            Y = t[["y_V", "y_A", "y_D"]].to_numpy(float)
            hold = set(man["fold_ids"][str(f)])
            tr = lb[~lb["id"].isin(hold)]
            Ytr = tr[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
            Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
            Hn = H / np.clip(np.linalg.norm(H, axis=1, keepdims=True), 1e-8, None)
            g = fit_proj(torch.tensor(Xn), torch.tensor(Ytr), kind, seed=f)
            with torch.no_grad():
                Z = g(torch.tensor(Xn)).numpy(); Zh = g(torch.tensor(Hn)).numpy()
            for name, A, B in (("ridge", X, H), ("proj", Z, Zh), ("both", np.hstack([X, Z]), np.hstack([H, Zh]))):
                P = np.column_stack([ridge_fit(A, Ytr[:, i])(B) for i in range(3)])
                arms[name][0].append(P); arms[name][1].append(Y)
        out[kind] = {name: met(np.vstack(p), np.vstack(y)) for name, (p, y) in arms.items()}
        print(kind, json.dumps(out[kind], indent=2), flush=True)
    (REPO / "outputs/audit_e0/amcr_probe.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", REPO / "outputs/audit_e0/amcr_probe.json")


if __name__ == "__main__":
    main()
