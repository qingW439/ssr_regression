#!/usr/bin/env python3
"""RESEARCH_0022_FIX2: MRR residual-only graph penalty.

Single factor changed vs the research run: the graph penalty targets the learned
residual correction ``Za w`` instead of the absolute prediction ``p_all + Za w``.
This removes exactly one term from the closed-form normal equations, the cross
term ``-gamma * Za' L p_all``.  The graph (400 train + 7,562 unlabeled = 7,962
nodes, k=10 binary cosine, symmetric-normalised Laplacian), frozen B2 z/p, UVR
features, alpha=0.1, lambda=0.1, 769-d bias-augmented readout, clip[0,1] and
seed0/fold0 are all held fixed.  No fold0 text or label enters the graph or fit.

Arms:
  C0   B2 base predictions (control, same fold0 checkpoint)
  C1   lambda=0 inductive readout (same as research)
  C2P  lambda=0.1 prediction-target graph (research C2 reproduction)
  C2R  lambda=0.1 residual-target graph (FIX2 candidate)
  C3R  lambda=0.1 residual-target random graph (negative control, same seed)

CPU-only; no GPU command and no GPU flock (Supervisor holds it).
"""
from __future__ import annotations

import hashlib
import json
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
OUT = COMP2 / "outputs/rankup_m1/mrr_fix2_fold0"
DIMS = ["V", "A", "D"]
SEED = 20261111
K = 10
LAM = 0.1
ALPHA = 0.1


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


def solve_readout(Z_lab, P_lab, Y_lab, Z_all, P_all, S, lam, target):
    """target='pred' reproduces research; target='resid' is FIX2."""
    n = Z_all.shape[0]
    Zl = Z_lab.astype(np.float64)
    Za = Z_all.astype(np.float64)
    R = (Y_lab - P_lab).astype(np.float64)
    A = Zl.T @ Zl + ALPHA * np.eye(Zl.shape[1])
    B = Zl.T @ R
    if lam > 0:
        gamma = 400.0 * lam / n
        LZa = Za - S @ Za
        A = A + gamma * (Za.T @ LZa)
        if target == "pred":
            LP = P_all - S @ P_all
            B = B - gamma * (Za.T @ LP.astype(np.float64))
        elif target != "resid":
            raise ValueError(target)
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


def graph_terms(W, Z_all, P_all, S):
    """Mean graph energy of the prediction field and of the residual field."""
    res = Z_all @ W                       # n x 3
    Lres = res - S @ res
    Lpred = (P_all + res) - S @ (P_all + res)
    Lp = P_all - S @ P_all
    return {
        "pred_target_energy": float(np.mean(np.sum((P_all + res) * Lpred, axis=0))),
        "resid_target_energy": float(np.mean(np.sum(res * Lres, axis=0))),
        "p_energy": float(np.mean(np.sum(P_all * Lp, axis=0))),
        "cross_term_p_L_res": float(np.mean(np.sum(P_all * Lres, axis=0))),
    }


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    log("FIX2 start", OUT)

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

    # Research (inductive) graph: 400 train + 7562 unlabeled; no fold0 text.
    t = time.time()
    W_ind, S_ind, d_ind = build_graph(np.concatenate([X_train, uvr_ulb], 0), K)
    log(f"inductive graph {S_ind.shape[0]} nodes {W_ind.nnz/2:.0f} edges in {time.time()-t:.1f}s")
    Z_all = np.concatenate([np.concatenate([z_lab, z_ulb0], 0),
                            np.ones((7962, 1))], axis=1).astype(np.float64)
    P_all = np.concatenate([p_lab, p_ulb0], 0).astype(np.float64)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(7962)
    S_rand = S_ind[perm][:, perm].tocsr()
    S_rand = 0.5 * (S_rand + S_rand.T)

    # ---- fit: no fold0 labels are read before all W are frozen ----
    t = time.time()
    W1 = solve_readout(Z_lab, p_lab, y_lab, Z_all, P_all, S_ind, 0.0, "resid")
    W2P = solve_readout(Z_lab, p_lab, y_lab, Z_all, P_all, S_ind, LAM, "pred")
    W2R = solve_readout(Z_lab, p_lab, y_lab, Z_all, P_all, S_ind, LAM, "resid")
    W3R = solve_readout(Z_lab, p_lab, y_lab, Z_all, P_all, S_rand, LAM, "resid")
    log(f"four closed-form readouts solved in {time.time()-t:.1f}s")

    preds = {"C0": p_h0.astype(np.float64),
             "C1": apply_readout(W1, z_h0, p_h0),
             "C2P": apply_readout(W2P, z_h0, p_h0),
             "C2R": apply_readout(W2R, z_h0, p_h0),
             "C3R": apply_readout(W3R, z_h0, p_h0)}

    np.savez(OUT / "FIX2_readout_weights.npz",
             W_C1=W1, W_C2P_pred_target=W2P, W_C2R_resid_target=W2R,
             W_C3R_random_resid_target=W3R, perm=perm)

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

    d_C2R_C0 = delta("C2R", "C0")
    d_C2R_C2P = delta("C2R", "C2P")
    d_C2R_C1 = delta("C2R", "C1")
    d_C3R_C2R = delta("C3R", "C2R")
    d_C2P_C0 = delta("C2P", "C0")
    d_C1_C0 = delta("C1", "C0")

    boot = {
        "C2R_vs_C0": paired_boot(y_hold0, preds["C2R"], preds["C0"]),
        "C2R_vs_C2P": paired_boot(y_hold0, preds["C2R"], preds["C2P"]),
        "C2R_vs_C1": paired_boot(y_hold0, preds["C2R"], preds["C1"]),
        "C3R_vs_C2R": paired_boot(y_hold0, preds["C3R"], preds["C2R"]),
        "C2P_vs_C0": paired_boot(y_hold0, preds["C2P"], preds["C0"]),
    }

    control_mae = evals["C0"]["macro"]["mae"]
    cand_mae = evals["C2R"]["macro"]["mae"]
    delta_mae = cand_mae - control_mae
    delta_pearson = evals["C2R"]["macro"]["pearson"] - evals["C0"]["macro"]["pearson"]
    min_r2 = float(min(evals["C2R"]["per_dim"][d]["r2"] for d in DIMS))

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
    for arm in ("C1", "C2P", "C2R", "C3R"):
        c = preds[arm] - preds["C0"]
        mech[arm] = {d: {
            "corr_mean": float(c[:, j].mean() * 4),
            "corr_sd": float(c[:, j].std()),
            "resid_sd": float(resid[:, j].std()),
            "corr_with_resid": float(np.corrcoef(c[:, j], resid[:, j])[0, 1]),
            "ratio_corr_sd_over_resid_sd": float(c[:, j].std() / (resid[:, j].std() + 1e-12)),
        } for j, d in enumerate(DIMS)}

    gterms = {
        "C2P": graph_terms(W2P, Z_all, P_all, S_ind),
        "C2R": graph_terms(W2R, Z_all, P_all, S_ind),
        "C3R": graph_terms(W3R, Z_all, P_all, S_rand),
    }

    cfg = {
        "task_id": "RESEARCH_0022_FIX2",
        "candidate": "MRR (Manifold-Regularized Readout)",
        "stage": "fix2",
        "scope": "seed0_fold0_bounded_pilot",
        "single_factor": "graph penalty target: absolute prediction (p_all + Za w) -> residual correction (Za w); remove -gamma*Za'L p_all cross term only",
        "representation": "frozen B2 base hidden GELU(head[0](meanpool(encoder))) per fold; z-scored with that fold's unlabeled stats",
        "graph": {"k": K, "metric": "cosine", "weights": "binary",
                  "laplacian": "symmetric_normalized",
                  "nodes": "400 train + 7562 unlabeled (no fold0 text)",
                  "n": 7962,
                  "fold0_holdout_in_graph": False,
                  "fold0_holdout_labels_in_fit": False},
        "readout": {"params": "W 769x3 incl bias", "init": "closed form",
                    "solver": "exact_l2_laprlS", "alpha": ALPHA, "lambda": LAM,
                    "objective_pred_target": "||Zl w - r||^2 + gamma*(p_all+Za w)'L(p_all+Za w) + alpha*||w||^2",
                    "objective_resid_target": "||Zl w - r||^2 + gamma*(Za w)'L(Za w) + alpha*||w||^2",
                    "gamma": 400.0 * LAM / 7962,
                    "clip": [0.0, 1.0]},
        "control": {"C0": "B2 base fold0 checkpoint (seed0); same script/fold",
                    "C1": "lambda=0 inductive readout",
                    "C2P": "lambda=0.1 prediction-target graph (research reproduction)"},
        "negative_control": {"C3R": "node-permuted graph with residual target",
                             "permutation_seed": SEED},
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
        "task_id": "RESEARCH_0022_FIX2",
        "candidate_name": "MRR (Manifold-Regularized Readout)",
        "stage": "fix2",
        "status": status,
        "scope": "seed0 fold0 bounded pilot; CPU closed-form; no GPU training; no hyperparameter sweep",
        "n": {"train": 400, "holdout": 100, "unlabeled": 7562, "graph_nodes": 7962},
        "single_factor": cfg["single_factor"],
        "config_hash": cfg["config_hash"],
        "control": "C0 B2 base (same fold0 B2 checkpoint, seed0)",
        "candidate": "C2R (lambda=0.1 residual-target graph, 7962 inductive nodes)",
        # required fields for FIX2 gate (candidate vs B2 control)
        "control_mae": float(control_mae),
        "candidate_mae": float(cand_mae),
        "delta_mae": float(delta_mae),
        "delta_pearson": float(delta_pearson),
        "min_per_dim_r2": float(min_r2),
        "checks": checks,
        "arms": evals,
        "delta_C2R_vs_C0": d_C2R_C0,
        "delta_C2R_vs_C2P": d_C2R_C2P,
        "delta_C2R_vs_C1": d_C2R_C1,
        "delta_C3R_vs_C2R": d_C3R_C2R,
        "delta_C2P_vs_C0": d_C2P_C0,
        "delta_C1_vs_C0": d_C1_C0,
        "paired_bootstrap": boot,
        "mechanism": mech,
        "graph_energy": gterms,
        "graph": {
            "nodes": 7962, "edges_undirected": int(W_ind.nnz / 2),
            "degree_mean": float(d_ind.mean()), "degree_min": int(d_ind.min()),
            "degree_max": int(d_ind.max()), "isolated": int((d_ind == 0).sum()),
            "fold0_holdout_in_graph": False,
            "permutation_seed": SEED,
        },
        "readout_stats": {"C1": wstats(W1, z_h0), "C2P": wstats(W2P, z_h0),
                          "C2R": wstats(W2R, z_h0), "C3R": wstats(W3R, z_h0)},
        "reproduction": {
            "C1_matches_research": bool(abs(evals["C1"]["macro"]["mae"] - 0.3877887932820608) < 1e-6),
            "C2P_matches_research": bool(abs(evals["C2P"]["macro"]["mae"] - 0.26837912434579114) < 1e-6),
            "C0_matches_research": bool(abs(evals["C0"]["macro"]["mae"] - 0.15186463912328083) < 1e-6),
        },
        "interpretation_guard": "C2R is compared to C0 (B2) for the strict FIX2 gate; "
                                "C2R-vs-C2P isolates the removed cross term; "
                                "C2R-vs-C1 and C3R-vs-C2R are mechanism controls. "
                                "A pass vs C1 alone is not a pass vs B2.",
        "caveat": "Readout is trained on folds1-4 OOF z/p from five B2 checkpoints; each excludes "
                  "its own fold but not fold0, so absolute C2R-vs-C0 is not a strictly nested "
                  "estimate. This is unchanged from the research/FIX1 design; the paired "
                  "candidate/control comparison uses the same rows.",
    }
    (OUT / "RESEARCH_0022_FIX2_metrics.json").write_text(json.dumps(res, indent=2))
    (OUT / "FIX2_run_config.json").write_text(json.dumps(cfg, indent=2))

    out = pd.DataFrame({"id": hold_ids[0], "fold": 0})
    for j, d in enumerate(DIMS):
        out[f"y_{d}"] = y_hold0[:, j]
    for arm, v in preds.items():
        for j, d in enumerate(DIMS):
            out[f"{arm}_{d}"] = v[:, j]
    out.to_parquet(OUT / "FIX2_predictions.parquet", index=False)
    (OUT / "RUN_DONE").write_text(f"RESEARCH_0022_FIX2 {status} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")

    log(json.dumps({
        "status": status, "control_mae": control_mae, "candidate_mae": cand_mae,
        "delta_mae": delta_mae, "delta_pearson": delta_pearson,
        "min_per_dim_r2": min_r2, "checks": checks,
        "C1_mae": evals["C1"]["macro"]["mae"], "C2P_mae": evals["C2P"]["macro"]["mae"],
        "C2R_mae": evals["C2R"]["macro"]["mae"], "C3R_mae": evals["C3R"]["macro"]["mae"],
        "reproduction": res["reproduction"],
    }, indent=2))
    log("FIX2_DONE", status, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
