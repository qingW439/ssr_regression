#!/usr/bin/env python3
"""RESEARCH_0022_FIX1: MRR transductive holdout graph.

Single factor changed vs the research run: the 100 fold0 holdout *texts* are added
to the UVR kNN graph as unlabeled nodes (7,962 -> 8,062 nodes).  No fold0 labels
enter the graph, the residual targets, A, or b.  Everything else (frozen B2 z/p,
UVR embeddings, k=10 binary cosine graph, symmetric-normalised Laplacian,
alpha=0.1, lambda=0.1, 769-d bias-augmented readout, closed-form L2 LapRLS,
clip[0,1], seed0/fold0) is held fixed.

Arms:
  C0    B2 base predictions (control, same fold0 checkpoint)
  C1    lambda=0 inductive readout (same as research)
  C2    lambda=0.1 inductive graph, 400+7562 nodes (research reproduction)
  C2T   lambda=0.1 transductive graph, 400+7562+100 nodes (FIX1 candidate)
  C3T   lambda=0.1 transductive random graph (negative control, same seed)

This is CPU-only; no GPU command and no GPU flock (Supervisor holds it).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
RESEARCH_OUT = COMP2 / "outputs/rankup_m1/mrr_fold0"
FEAT = RESEARCH_OUT / "features"
OUT = COMP2 / "outputs/rankup_m1/mrr_fix1_fold0"
DIMS = ["V", "A", "D"]
SEED = 20261111
K = 10
LAM = 0.1
ALPHA = 0.1

sys.path.insert(0, str(OUT / "scripts"))


def log(*a):
    print(*a, flush=True)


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
    return W


def apply_readout(W, Z_hold, P_hold):
    Zh = np.concatenate([Z_hold, np.ones((Z_hold.shape[0], 1))], axis=1).astype(np.float64)
    return np.clip(P_hold + Zh @ W, 0.0, 1.0)


def wstats(W, Z_hold):
    corr = Z_hold @ W[:768] + W[768]
    return {"W_fro": float(np.linalg.norm(W[:768])),
            "bias": [float(x) for x in W[768]],
            "W_row_norm": [float(x) for x in np.linalg.norm(W[:768], axis=0)],
            "corr_mean": [float(x) for x in corr.mean(0)],
            "corr_std": [float(x) for x in corr.std(0)]}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    log("FIX1 start", OUT)

    # ---- frozen input verification (same features as the research run) ----
    run_cfg = json.loads((RESEARCH_OUT / "MRR_run_config.json").read_text())
    declared = run_cfg["config"]["input_sha256"]
    input_sha = {}
    for name, want in declared.items():
        if name.startswith("data/"):
            p = DATA / "lb500_s0" / ("train_lb.parquet" if name.endswith("train_lb") else "train_ulb.parquet")
        else:
            p = FEAT / name
        got = sha256_file(p)
        if got != want:
            raise RuntimeError(f"input hash mismatch {name}: {got} != {want}")
        input_sha[name] = got
    log("verified", len(input_sha), "frozen input hashes")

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
    assert uvr_lb.shape == (500, 768) and uvr_ulb.shape == (7562, 768)

    # Same per-fold z-scoring as mrr_lap.py (uses unlabeled stats only).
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

    z_ulb0 = z_ulb[0]
    p_ulb0 = p_ulb[0]
    z_h0 = z_hold[0]
    p_h0 = p_hold[0]
    X_train = uvr_lb[[id_to_lb[i] for i in train_ids]]
    X_hold0 = uvr_lb[[id_to_lb[i] for i in hold_ids[0]]]

    Z_lab = np.concatenate([z_lab, np.ones((400, 1))], axis=1).astype(np.float64)
    Z_hold = np.concatenate([z_h0, np.ones((100, 1))], axis=1).astype(np.float64)

    # Research (inductive) graph: 400 train + 7562 unlabeled.
    t = time.time()
    W_ind, S_ind, d_ind = build_graph(np.concatenate([X_train, uvr_ulb], 0), K)
    log(f"inductive graph {S_ind.shape[0]} nodes {W_ind.nnz/2:.0f} edges in {time.time()-t:.1f}s")
    Z_all_ind = np.concatenate([np.concatenate([z_lab, z_ulb0], 0),
                                np.ones((7962, 1))], axis=1).astype(np.float64)
    P_all_ind = np.concatenate([p_lab, p_ulb0], 0).astype(np.float64)

    # FIX1 transductive graph: + the 100 fold0 texts, no labels.
    t = time.time()
    X_all_t = np.concatenate([X_train, uvr_ulb, X_hold0], 0)
    W_t, S_t, d_t = build_graph(X_all_t, K)
    log(f"transductive graph {S_t.shape[0]} nodes {W_t.nnz/2:.0f} edges in {time.time()-t:.1f}s")
    Z_all_t = np.concatenate([np.concatenate([z_lab, z_ulb0, z_h0], 0),
                              np.ones((8062, 1))], axis=1).astype(np.float64)
    P_all_t = np.concatenate([p_lab, p_ulb0, p_h0], 0).astype(np.float64)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(8062)
    S_rand = S_t[perm][:, perm].tocsr()
    S_rand = 0.5 * (S_rand + S_rand.T)

    # ---- fit: no fold0 labels are read before all W are frozen ----
    t = time.time()
    W1 = solve_readout(Z_lab, p_lab, y_lab, Z_all_ind, P_all_ind, S_ind, 0.0)
    W2 = solve_readout(Z_lab, p_lab, y_lab, Z_all_ind, P_all_ind, S_ind, LAM)
    W2T = solve_readout(Z_lab, p_lab, y_lab, Z_all_t, P_all_t, S_t, LAM)
    W3T = solve_readout(Z_lab, p_lab, y_lab, Z_all_t, P_all_t, S_rand, LAM)
    log(f"four closed-form readouts solved in {time.time()-t:.1f}s")

    preds = {"C0": p_h0.astype(np.float64),
             "C1": apply_readout(W1, z_h0, p_h0),
             "C2": apply_readout(W2, z_h0, p_h0),
             "C2T": apply_readout(W2T, z_h0, p_h0),
             "C3T": apply_readout(W3T, z_h0, p_h0)}

    np.savez(OUT / "FIX1_readout_weights.npz",
             W_C1=W1, W_C2_inductive=W2, W_C2T_transductive=W2T,
             W_C3T_random=W3T, perm=perm)

    # ---- fold0 labels are used only from here on (evaluation) ----
    cached_y = {}
    for f in range(5):
        d = pd.read_parquet(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet")
        for _, r in d.iterrows():
            cached_y[str(r["id"])] = np.array([r["y_V"], r["y_A"], r["y_D"]], np.float32)
    assert all(np.abs(cached_y[i] - y_by_id[i]).max() < 1e-6 for i in train_ids)
    y_hold0 = np.stack([cached_y[i] for i in hold_ids[0]])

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

    d_C2T_C0 = delta("C2T", "C0")
    d_C2T_C1 = delta("C2T", "C1")
    d_C2T_C2 = delta("C2T", "C2")
    d_C3T_C1 = delta("C3T", "C1")
    d_C3T_C2T = delta("C3T", "C2T")
    d_C2_C0 = delta("C2", "C0")
    d_C1_C0 = delta("C1", "C0")

    boot = {
        "C2T_vs_C0": paired_boot(y_hold0, preds["C2T"], preds["C0"]),
        "C2T_vs_C1": paired_boot(y_hold0, preds["C2T"], preds["C1"]),
        "C2T_vs_C2": paired_boot(y_hold0, preds["C2T"], preds["C2"]),
        "C3T_vs_C2T": paired_boot(y_hold0, preds["C3T"], preds["C2T"]),
        "C3T_vs_C1": paired_boot(y_hold0, preds["C3T"], preds["C1"]),
    }

    control_mae = evals["C0"]["macro"]["mae"]
    cand_mae = evals["C2T"]["macro"]["mae"]
    delta_mae = cand_mae - control_mae
    delta_pearson = evals["C2T"]["macro"]["pearson"] - evals["C0"]["macro"]["pearson"]
    min_r2 = float(min(evals["C2T"]["per_dim"][d]["r2"] for d in DIMS))

    checks = {
        "delta_mae_leq_-0.0020": bool(delta_mae <= -0.0020),
        "delta_pearson_geq_+0.0050": bool(delta_pearson >= 0.0050),
        "min_per_dim_r2_geq_-0.10": bool(min_r2 >= -0.10),
        "guard_candidate_not_worse_than_control_plus_0.0020": bool(cand_mae <= control_mae + 0.0020),
    }
    checks["literal_pass"] = bool(
        checks["delta_mae_leq_-0.0020"] or
        (checks["delta_pearson_geq_+0.0050"] and checks["min_per_dim_r2_geq_-0.10"]))
    checks["primary_pass"] = bool(checks["literal_pass"] and
                                  checks["guard_candidate_not_worse_than_control_plus_0.0020"])
    status = "FIXED" if checks["primary_pass"] else "FAILED"

    # mechanism stats: correction size and relation to the B2 residual
    y01 = y_hold0.astype(np.float64)
    resid = y01 - preds["C0"]
    mech = {}
    for arm in ("C1", "C2", "C2T", "C3T"):
        c = preds[arm] - preds["C0"]
        mech[arm] = {d: {
            "corr_sd": float(c[:, j].std()),
            "resid_sd": float(resid[:, j].std()),
            "corr_with_resid": float(np.corrcoef(c[:, j], resid[:, j])[0, 1]),
            "ratio_corr_sd_over_resid_sd": float(c[:, j].std() / (resid[:, j].std() + 1e-12)),
        } for j, d in enumerate(DIMS)}

    cfg = {
        "task_id": "RESEARCH_0022_FIX1",
        "candidate": "MRR (Manifold-Regularized Readout)",
        "stage": "fix1",
        "scope": "seed0_fold0_bounded_pilot",
        "single_factor": "graph nodes 400 train + 7562 unlabeled -> +100 fold0 holdout texts (unlabeled); inductive -> transductive",
        "representation": "frozen B2 base hidden GELU(head[0](meanpool(encoder))) per fold; z-scored with that fold's unlabeled stats",
        "graph": {"k": K, "metric": "cosine", "weights": "binary",
                  "laplacian": "symmetric_normalized",
                  "nodes_inductive": "400 train + 7562 unlabeled",
                  "nodes_transductive": "400 train + 7562 unlabeled + 100 fold0 texts",
                  "fold0_holdout_in_graph": True,
                  "fold0_holdout_labels_in_fit": False},
        "readout": {"params": "W 769x3 incl bias", "init": "closed form",
                    "solver": "exact_l2_laprlS", "alpha": ALPHA, "lambda": LAM,
                    "objective": "||Zl w - r||^2 + (400*lambda/n)*(p+Za w)'L(p+Za w) + alpha||w||^2",
                    "clip": [0.0, 1.0],
                    "n_inductive": 7962, "n_transductive": 8062},
        "control": {"C0": "B2 base fold0 checkpoint (seed0); same script/fold",
                    "C1": "lambda=0 inductive readout"},
        "negative_control": {"C3T": "node-permuted transductive graph", "permutation_seed": SEED},
        "data": {"train_n": 400, "holdout_n": 100, "unlabeled_n": 7562,
                 "dev_read": False, "test_read": False,
                 "holdout_labels_used_in_fit": False},
        "input_sha256": input_sha,
        "code_sha256": sha256_file(Path(__file__)),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec_before_write": round(time.time() - t0, 1),
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cfg["config_hash"] = f"sha256:{cfg_hash}"

    res = {
        "task_id": "RESEARCH_0022_FIX1",
        "candidate_name": "MRR (Manifold-Regularized Readout)",
        "stage": "fix1",
        "status": status,
        "scope": "seed0 fold0 bounded pilot; CPU closed-form; no GPU training",
        "n": {"train": 400, "holdout": 100, "unlabeled": 7562, "graph_nodes_fix1": 8062},
        "single_factor": cfg["single_factor"],
        "config_hash": cfg["config_hash"],
        "control": "C0 B2 base (same fold0 B2 checkpoint, seed0)",
        "candidate": "C2T (lambda=0.1 transductive graph with 100 fold0 texts, no labels)",
        # required fields for FIX1 gate (candidate vs B2 control)
        "control_mae": float(control_mae),
        "candidate_mae": float(cand_mae),
        "delta_mae": float(delta_mae),
        "delta_pearson": float(delta_pearson),
        "min_per_dim_r2": float(min_r2),
        "checks": checks,
        "arms": evals,
        "delta_C2T_vs_C0": d_C2T_C0,
        "delta_C2T_vs_C1": d_C2T_C1,
        "delta_C2T_vs_C2_inductive": d_C2T_C2,
        "delta_C3T_vs_C1": d_C3T_C1,
        "delta_C3T_vs_C2T": d_C3T_C2T,
        "delta_C2_inductive_vs_C0": d_C2_C0,
        "delta_C1_vs_C0": d_C1_C0,
        "paired_bootstrap": boot,
        "mechanism": mech,
        "graph": {
            "inductive": {"nodes": 7962, "edges_undirected": int(W_ind.nnz / 2),
                          "degree_mean": float(d_ind.mean()), "degree_min": int(d_ind.min()),
                          "degree_max": int(d_ind.max()), "isolated": int((d_ind == 0).sum())},
            "transductive": {"nodes": 8062, "edges_undirected": int(W_t.nnz / 2),
                             "degree_mean": float(d_t.mean()), "degree_min": int(d_t.min()),
                             "degree_max": int(d_t.max()), "isolated": int((d_t == 0).sum())},
            "holdout_nodes": 100,
            "holdout_node_degree": {
                "mean": float(d_t[-100:].mean()), "min": int(d_t[-100:].min()),
                "max": int(d_t[-100:].max())},
        },
        "readout_stats": {"C1": wstats(W1, z_h0), "C2": wstats(W2, z_h0),
                          "C2T": wstats(W2T, z_h0), "C3T": wstats(W3T, z_h0)},
        "reproduction": {
            "C1_matches_research": bool(abs(evals["C1"]["macro"]["mae"] - 0.3877887932820608) < 1e-6),
            "C2_inductive_matches_research": bool(abs(evals["C2"]["macro"]["mae"] - 0.26837912434579114) < 1e-6),
            "C0_matches_research": bool(abs(evals["C0"]["macro"]["mae"] - 0.15186463912328083) < 1e-6),
        },
        "interpretation_guard": "C2T is compared to C0 (B2) for the strict FIX1 gate; "
                                "C2T-vs-C1 and C2T-vs-C2 are also reported for mechanism. "
                                "A pass vs C1 alone is not a pass vs B2.",
        "caveat": "Readout is trained on folds1-4 OOF z/p from five B2 checkpoints; each excludes "
                  "its own fold but not fold0, so absolute C2T-vs-C0 is not a strictly nested "
                  "estimate. The paired candidate/control comparison uses the same rows.",
    }
    (OUT / "RESEARCH_0022_FIX1_metrics.json").write_text(json.dumps(res, indent=2))
    (OUT / "FIX1_run_config.json").write_text(json.dumps(cfg, indent=2))

    out = pd.DataFrame({"id": hold_ids[0], "fold": 0})
    for j, d in enumerate(DIMS):
        out[f"y_{d}"] = y_hold0[:, j]
    for arm, v in preds.items():
        for j, d in enumerate(DIMS):
            out[f"{arm}_{d}"] = v[:, j]
    out.to_parquet(OUT / "FIX1_predictions.parquet", index=False)
    (OUT / "RUN_DONE").write_text(f"RESEARCH_0022_FIX1 {status} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")

    log(json.dumps({
        "status": status, "control_mae": control_mae, "candidate_mae": cand_mae,
        "delta_mae": delta_mae, "delta_pearson": delta_pearson,
        "min_per_dim_r2": min_r2, "checks": checks,
        "C1_mae": evals["C1"]["macro"]["mae"], "C2_mae": evals["C2"]["macro"]["mae"],
        "C3T_mae": evals["C3T"]["macro"]["mae"],
        "reproduction": res["reproduction"],
    }, indent=2))
    log("FIX1_DONE", status, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
