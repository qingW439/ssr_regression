#!/usr/bin/env python3
"""Audit the local-geometry claim with holdout queries and TRAIN-only neighbours."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/hy-tmp/rankup_project")
C = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"
DATA = ROOT / "data/emobank_processed"
DIMS = ("V", "A", "D")


def load_fold(f):
    base = C / f"seed0_fold{f}/sup96"
    Xl = np.load(base / "features_labeled.npy")
    Xh = np.load(base / "features_holdout.npy")
    d = pd.read_parquet(base / "oof_predictions.parquet")
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
    hold = set(man["fold_ids"][str(f)])
    tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    assert len(tr) == 400 and len(ho) == 100
    assert len(set(tr["id"]) & set(ho["id"])) == 0
    return (Xl / np.linalg.norm(Xl, axis=1, keepdims=True),
            Xh / np.linalg.norm(Xh, axis=1, keepdims=True),
            tr[["V_norm", "A_norm", "D_norm"]].to_numpy(),
            ho[["V_norm", "A_norm", "D_norm"]].to_numpy(),
            d[["raw_V", "raw_A", "raw_D"]].to_numpy(),
            tr["id"].tolist(), ho["id"].tolist())


def main():
    rep = {"folds": {}, "checks": {}}
    pooled_corr = []
    pooled_nn = []
    for f in range(5):
        Xl, Xh, Yl, Yh, P2, tr_ids, ho_ids = load_fold(f)
        assert len(set(tr_ids) & set(ho_ids)) == 0
        # pairwise distances holdout x train
        F = 1 - Xh @ Xl.T
        V = np.sqrt(((Yh[:, None, :] - Yl[None, :, :]) ** 2).sum(-1))
        # per-query Spearman between feature distance and VAD distance
        rhos = [spearmanr(F[i], V[i]).statistic for i in range(len(Xh))]
        # 1-NN
        nn = F.argmin(1)
        nn_d = V[np.arange(len(Xh)), nn]
        # random neighbour control: permute train labels per query 100 times
        rng = np.random.default_rng(0)
        rand = []
        for _ in range(100):
            perm = rng.permutation(len(Yl))
            rand.append(np.sqrt(((Yh - Yl[perm[:len(Yh)]]) ** 2).sum(-1)).mean())
        # kNN k=50 prediction and residual correlation
        k = 50
        idx = np.argsort(F, 1)[:, :k]
        dist = np.take_along_axis(F, idx, 1)
        w = 1 / (dist + 1e-3); w /= w.sum(1, keepdims=True)
        K = (Yl[idx] * w[..., None]).sum(1)
        res_corr = [np.corrcoef(K[:, i] - P2[:, i], Yh[:, i] - P2[:, i])[0, 1] for i in range(3)]
        mae_knn = np.abs(K - Yh).mean() * 4
        mae_b2 = np.abs(P2 - Yh).mean() * 4
        rep["folds"][str(f)] = {
            "n_query": len(Xh), "n_train": len(Yl),
            "spearman_query_mean": float(np.mean(rhos)),
            "spearman_query_ci": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
            "nn_vad_distance_mean": float(nn_d.mean()),
            "random_vad_distance_mean": float(np.mean(rand)),
            "knn_mae": float(mae_knn), "b2_mae": float(mae_b2),
            "knn_minus_b2_mae": float(mae_knn - mae_b2),
            "residual_corr": [float(x) for x in res_corr],
            "duplicate_ids": len(set(ho_ids)) != len(ho_ids),
        }
        pooled_corr.extend(rhos); pooled_nn.extend(nn_d.tolist())
    rep["pooled"] = {"spearman_query_mean": float(np.mean(pooled_corr)),
                     "spearman_query_ci": [float(np.percentile(pooled_corr, 2.5)),
                                           float(np.percentile(pooled_corr, 97.5))],
                     "nn_vad_distance_mean": float(np.mean(pooled_nn))}
    # fold-level bootstrap over folds for MAE delta
    deltas = [rep["folds"][str(f)]["knn_minus_b2_mae"] for f in range(5)]
    rep["knn_minus_b2_fold_deltas"] = deltas
    rep["knn_minus_b2_mean"] = float(np.mean(deltas))
    (ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1/local_geometry_audit.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
