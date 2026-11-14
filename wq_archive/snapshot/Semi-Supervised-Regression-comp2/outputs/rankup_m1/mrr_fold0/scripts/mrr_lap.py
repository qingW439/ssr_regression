#!/usr/bin/env python3
"""MRR pilot, amendment 1: exact L2 Laplacian-regularised readout.

Closed-form solution per output dimension:
  A = Zl'Zl + alpha I + (400*lam/n) Za' L Za
  b = Zl'r - (400*lam/n) Za' L p_all
  w = A^-1 b
Arms C0/C1/C2/C3/C4 are identical to the pre-registration except the solver.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
OUT = COMP2 / "outputs/rankup_m1/mrr_fold0"
FEAT = OUT / "features"
DIMS = ["V", "A", "D"]
SEED = 20261111
K = 10
LAM = 0.1
ALPHA = 0.1


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mae = np.abs(p - y).mean() * 4
    pear = np.corrcoef(p, y)[0, 1]
    cov = ((p - p.mean()) * (y - y.mean())).mean()
    ccc = 2 * cov / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sd_ratio = p.std(ddof=0) / (y.std(ddof=0) + 1e-12)
    bias = (p - y).mean() * 4
    return dict(mae=float(mae), pearson=float(pear), ccc=float(ccc),
                r2=float(r2), sd_ratio=float(sd_ratio), bias=float(bias))


def eval_arm(y, p):
    per = {d: metrics(y[:, j], p[:, j]) for j, d in enumerate(DIMS)}
    macro = {k: float(np.mean([per[d][k] for d in DIMS]))
             for k in ("mae", "pearson", "ccc", "r2", "sd_ratio", "bias")}
    return {"macro": macro, "per_dim": per}


def paired_boot(y, pa, pb, n_boot=10000):
    rng = np.random.default_rng(SEED)
    ea = np.abs(pa - y).mean(1) * 4
    eb = np.abs(pb - y).mean(1) * 4
    diff = ea - eb
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(1)
    n_imp = int((diff < 0).sum())
    n_wor = int((diff > 0).sum())
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
        "p_boot_two_sided": float(2 * min((boots >= 0).mean(), (boots <= 0).mean())),
        "improved": n_imp, "worsened": n_wor,
        "sign_p": float(binomtest(n_imp, n_imp + n_wor, 0.5).pvalue) if n_imp + n_wor else None,
    }


def build_graph(X, k=K):
    n = len(X)
    Xt = np.asarray(X, np.float64)
    sim = Xt @ Xt.T
    # top-k+1 neighbours per row; exclude self
    idx = np.argpartition(-sim, kth=k, axis=1)[:, :k + 1]
    rows, cols = [], []
    for i in range(n):
        nb = idx[i]
        nb = nb[nb != i][:k]
        rows.extend([i] * len(nb))
        cols.extend(nb.tolist())
    W = sparse.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                          shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    W.setdiag(0)
    W.eliminate_zeros()
    W.data[:] = 1.0
    d = np.asarray(W.sum(axis=1)).ravel()
    d_inv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S = sparse.diags(d_inv) @ W @ sparse.diags(d_inv)
    return W, S.tocsr(), d


def solve_readout(Z_lab, P_lab, Y_lab, Z_all, P_all, S, lam):
    n = Z_all.shape[0]
    # Z_lab / Z_all already carry the trailing bias column.
    Zl = Z_lab.astype(np.float64)
    Za = Z_all.astype(np.float64)
    R = (Y_lab - P_lab).astype(np.float64)
    A = Zl.T @ Zl + ALPHA * np.eye(Zl.shape[1])
    B = Zl.T @ R
    if lam > 0:
        gamma = 400.0 * lam / n
        LZa = Za - S @ Za
        LP = P_all - S @ P_all
        A = A + gamma * (Za.T @ LZa)
        B = B - gamma * (Za.T @ LP.astype(np.float64))
    A = A + 1e-9 * np.eye(A.shape[0])
    try:
        W = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        W, *_ = np.linalg.lstsq(A, B, rcond=None)
    return W  # (769, 3)


def apply_readout(W, Z_hold, P_hold):
    Zh = np.concatenate([Z_hold, np.ones((Z_hold.shape[0], 1))], axis=1).astype(np.float64)
    return np.clip(P_hold + Zh @ W, 0.0, 1.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # keep the failed Adam run as evidence
    for src, dst in [("MRR_metrics.json", "MRR_metrics_adam_failed.json"),
                     ("MRR_run_config.json", "MRR_run_config_adam_failed.json"),
                     ("logs/pilot.log", "logs/pilot_adam_failed.log")]:
        s, d = OUT / src, OUT / dst
        if s.exists() and not d.exists():
            shutil.copy2(s, d)

    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    lb["id"] = lb["id"].astype(str)
    ulb["id"] = ulb["id"].astype(str)
    lb_ids = json.loads((FEAT / "lb_ids.json").read_text())
    ulb_ids = json.loads((FEAT / "ulb_ids.json").read_text())
    assert lb_ids == lb["id"].tolist()
    assert ulb_ids == ulb["id"].tolist()
    id_to_lb = {i: k for k, i in enumerate(lb_ids)}
    y_by_id = {r["id"]: np.array([r["V_norm"], r["A_norm"], r["D_norm"]], np.float32)
               for _, r in lb.iterrows()}

    hold_ids = [json.loads((FEAT / f"hold_ids_f{f}.json").read_text()) for f in range(5)]
    z_hold = [np.load(FEAT / f"z_hold_f{f}.npy").astype(np.float32) for f in range(5)]
    p_hold = [np.load(FEAT / f"p_hold_f{f}.npy").astype(np.float32) for f in range(5)]
    z_ulb = [np.load(FEAT / f"z_ulb_f{f}.npy").astype(np.float32) for f in range(5)]
    p_ulb = [np.load(FEAT / f"p_ulb_f{f}.npy").astype(np.float32) for f in range(5)]
    uvr_lb = np.load(FEAT / "uvr_lb.npy").astype(np.float32)
    uvr_ulb = np.load(FEAT / "uvr_ulb.npy").astype(np.float32)
    assert uvr_lb.shape[0] == 500 and uvr_ulb.shape[0] == 7562

    for f in range(5):
        mu = z_ulb[f].mean(0, keepdims=True)
        sd = z_ulb[f].std(0, keepdims=True) + 1e-6
        z_hold[f] = (z_hold[f] - mu) / sd
        z_ulb[f] = (z_ulb[f] - mu) / sd

    hold0 = set(hold_ids[0])
    train_ids = [i for i in lb_ids if i not in hold0]
    assert len(train_ids) == 400
    id_to_fold = {}
    for f in range(1, 5):
        for r, i in enumerate(hold_ids[f]):
            id_to_fold[i] = (f, r)
    assert set(train_ids) == set(id_to_fold)

    z_lab = np.stack([z_hold[id_to_fold[i][0]][id_to_fold[i][1]] for i in train_ids])
    p_lab = np.stack([p_hold[id_to_fold[i][0]][id_to_fold[i][1]] for i in train_ids])
    y_lab = np.stack([y_by_id[i] for i in train_ids])
    cached_y = {}
    for f in range(5):
        d = pd.read_parquet(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet")
        for _, r in d.iterrows():
            cached_y[str(r["id"])] = np.array([r["y_V"], r["y_A"], r["y_D"]], np.float32)
    assert all(np.abs(cached_y[i] - y_by_id[i]).max() < 1e-6 for i in train_ids)
    y_hold0 = np.stack([cached_y[i] for i in hold_ids[0]])

    z_ulb0 = z_ulb[0]
    p_ulb0 = p_ulb[0]
    Z_lab = np.concatenate([z_lab, np.ones((400, 1))], axis=1).astype(np.float32)
    Z_all = np.concatenate([z_lab, z_ulb0], axis=0)
    Z_all = np.concatenate([Z_all, np.ones((Z_all.shape[0], 1))], axis=1).astype(np.float32)
    P_lab = p_lab
    P_all = np.concatenate([p_lab, p_ulb0], axis=0).astype(np.float32)
    Z_hold = np.concatenate([z_hold[0], np.ones((100, 1))], axis=1).astype(np.float32)
    P_hold = p_hold[0]

    X_train = uvr_lb[[id_to_lb[i] for i in train_ids]]
    W_full, S_full, d_full = build_graph(np.concatenate([X_train, uvr_ulb], 0), K)
    W_lab, S_lab, d_lab = build_graph(X_train, K)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(P_all))
    S_rand = S_full[perm][:, perm].tocsr()
    S_rand = 0.5 * (S_rand + S_rand.T)

    graph_diag = {
        "k": K, "nodes_full": int(S_full.shape[0]),
        "nodes_labeled_only": int(S_lab.shape[0]),
        "edges_full_undirected": int(W_full.nnz / 2),
        "edges_labeled_only_undirected": int(W_lab.nnz / 2),
        "degree_full": {"mean": float(d_full.mean()), "min": int(d_full.min()),
                        "max": int(d_full.max()), "isolated": int((d_full == 0).sum())},
        "degree_labeled_only": {"mean": float(d_lab.mean()), "min": int(d_lab.min()),
                               "max": int(d_lab.max()), "isolated": int((d_lab == 0).sum())},
        "permutation_seed": SEED,
    }

    inp = {"data/train_lb": sha256_file(DATA / "lb500_s0/train_lb.parquet"),
           "data/train_ulb": sha256_file(DATA / "lb500_s0/train_ulb.parquet")}
    for p in sorted(FEAT.glob("*.npy")):
        inp[p.name] = sha256_file(p)
    cfg = {
        "task_id": "RESEARCH_0022", "candidate": "MRR",
        "amendment": "MRR amendment 1: exact L2 Laplacian-regularised least squares",
        "scope": "seed0_fold0_bounded_pilot",
        "representation": "B2 base hidden GELU(head[0](meanpool(encoder))) per fold; z-scored with that fold's unlabeled stats",
        "graph": {"k": K, "metric": "cosine", "weights": "binary",
                  "laplacian": "symmetric_normalized", "nodes": "400 train + 7562 unlabeled",
                  "fold0_holdout_in_graph": False},
        "readout": {"params": "W 769x3 incl bias", "init": "closed form",
                    "solver": "exact_l2_laprlS", "alpha": ALPHA, "lambda": LAM,
                    "objective": "||Zl w - r||^2 + (400*lambda/n)*(p+Za w)'L(p+Za w) + alpha||w||^2",
                    "clip": [0.0, 1.0]},
        "control": {"lambda": 0.0},
        "negative_control": {"random_graph_permutation_seed": SEED},
        "unlabeled_ablation": {"graph_nodes": "400 train only"},
        "data": {"train_n": 400, "holdout_n": 100, "unlabeled_n": 7562,
                 "dev_read": False, "test_read": False,
                 "holdout_labels_used_in_fit": False},
        "input_sha256": inp,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (OUT / "MRR_run_config.json").write_text(
        json.dumps({"config": cfg, "config_hash": f"sha256:{cfg_hash}"}, indent=2))
    print("config_hash", cfg_hash, flush=True)

    W1 = solve_readout(Z_lab, P_lab, y_lab, Z_all, P_all, S_full, 0.0)
    W2 = solve_readout(Z_lab, P_lab, y_lab, Z_all, P_all, S_full, LAM)
    W3 = solve_readout(Z_lab, P_lab, y_lab, Z_all, P_all, S_rand, LAM)
    W4 = solve_readout(Z_lab, P_lab, y_lab, Z_lab, P_lab, S_lab, LAM)
    arms_W = {"C1": W1, "C2": W2, "C3": W3, "C4": W4}
    preds = {"C0": P_hold}
    for k, W in arms_W.items():
        preds[k] = apply_readout(W, Z_hold[:, :-1], P_hold)
    evals = {k: eval_arm(y_hold0, v) for k, v in preds.items()}

    def delta(a, b):
        return {
            "delta_macro_mae": evals[a]["macro"]["mae"] - evals[b]["macro"]["mae"],
            "delta_macro_pearson": evals[a]["macro"]["pearson"] - evals[b]["macro"]["pearson"],
            "delta_macro_ccc": evals[a]["macro"]["ccc"] - evals[b]["macro"]["ccc"],
            "delta_macro_r2": evals[a]["macro"]["r2"] - evals[b]["macro"]["r2"],
            "per_dim_delta_mae": {d: evals[a]["per_dim"][d]["mae"] - evals[b]["per_dim"][d]["mae"]
                                  for d in DIMS},
            "per_dim_delta_pearson": {d: evals[a]["per_dim"][d]["pearson"] - evals[b]["per_dim"][d]["pearson"]
                                      for d in DIMS},
        }

    d21, d20, d31, d41 = delta("C2", "C1"), delta("C2", "C0"), delta("C3", "C1"), delta("C4", "C1")
    boot21 = paired_boot(y_hold0, preds["C2"], preds["C1"])
    boot20 = paired_boot(y_hold0, preds["C2"], preds["C0"])
    boot31 = paired_boot(y_hold0, preds["C3"], preds["C1"])
    boot41 = paired_boot(y_hold0, preds["C4"], preds["C1"])

    min_r2 = float(min(evals["C2"]["per_dim"][d]["r2"] for d in DIMS))
    checks = {
        "delta_mae_leq_-0.0020": bool(d21["delta_macro_mae"] <= -0.0020),
        "delta_pearson_geq_+0.0050": bool(d21["delta_macro_pearson"] >= 0.0050),
        "min_per_dim_r2_geq_-0.10": bool(min_r2 >= -0.10),
        "guard_C2_not_worse_than_C0_plus_0.0020": bool(
            evals["C2"]["macro"]["mae"] <= evals["C0"]["macro"]["mae"] + 0.0020),
    }
    checks["primary_pass"] = bool(
        (checks["delta_mae_leq_-0.0020"] or
         (checks["delta_pearson_geq_+0.0050"] and checks["min_per_dim_r2_geq_-0.10"]))
        and checks["guard_C2_not_worse_than_C0_plus_0.0020"])
    status = "GO_CANDIDATE" if checks["primary_pass"] else "NO-GO"

    def wstats(W):
        corr = Z_hold[:, :-1] @ W[:768] + W[768]
        return {"W_fro": float(np.linalg.norm(W[:768])), "bias": [float(x) for x in W[768]],
                "W_row_norm": [float(x) for x in np.linalg.norm(W[:768], axis=0)],
                "corr_mean": [float(x) for x in corr.mean(0)],
                "corr_std": [float(x) for x in corr.std(0)],
                "corr_min": [float(x) for x in corr.min(0)],
                "corr_max": [float(x) for x in corr.max(0)]}

    res = {
        "task_id": "RESEARCH_0022", "candidate": "MRR (Manifold-Regularized Readout)",
        "status": status, "scope": "seed0 fold0 bounded pilot", "n": {"train": 400, "holdout": 100},
        "amendment": "exact L2 LapRLS; original Adam/L1 run diverged and is retained only as MRR_metrics_adam_failed.json",
        "config_hash": f"sha256:{cfg_hash}",
        "arms": evals,
        "delta_C2_vs_C1": d21, "delta_C2_vs_C0": d20,
        "delta_C3_vs_C1": d31, "delta_C4_vs_C1": d41,
        "paired_bootstrap_C2_vs_C1": boot21,
        "paired_bootstrap_C2_vs_C0": boot20,
        "paired_bootstrap_C3_vs_C1": boot31,
        "paired_bootstrap_C4_vs_C1": boot41,
        "checks": {**checks, "min_per_dim_r2_C2": min_r2},
        "graph": graph_diag,
        "readout_stats": {k: wstats(W) for k, W in arms_W.items()},
        "caveat": "Readout trained on folds 1-4 OOF features/predictions from the five B2 fold "
                  "checkpoints. Each checkpoint excludes its own fold but not fold0; the primary "
                  "C2-vs-C1 comparison is paired and uses the same rows, but absolute C2-vs-C0 "
                  "numbers are not a strictly nested estimate.",
    }
    (OUT / "MRR_metrics.json").write_text(json.dumps(res, indent=2))

    out = pd.DataFrame({"id": hold_ids[0], "fold": 0})
    for j, d in enumerate(DIMS):
        out[f"y_{d}"] = y_hold0[:, j]
    for arm, v in preds.items():
        for j, d in enumerate(DIMS):
            out[f"{arm}_{d}"] = v[:, j]
    out.to_parquet(OUT / "MRR_predictions.parquet", index=False)

    print(json.dumps({k: res[k] for k in ("status", "arms", "delta_C2_vs_C1",
                                          "delta_C2_vs_C0", "checks")}, indent=2), flush=True)
    print("MRR_DONE", status, flush=True)


if __name__ == "__main__":
    main()
