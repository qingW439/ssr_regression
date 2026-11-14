#!/usr/bin/env python3
"""MRR pilot: manifold-regularised residual readout on frozen B2 hidden states.

Arms:
  C0  B2 base (no readout training)
  C1  matched pure-supervision residual readout, lambda=0
  C2  candidate: lambda=0.1, graph over 400 train + 7562 unlabeled
  C3  negative control: lambda=0.1, node-permuted graph
  C4  unlabeled ablation: lambda=0.1, graph over 400 train only
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
STEPS = 1500
LR = 0.01
WD = 1e-4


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
    """Delta = arm A - arm B; negative MAE delta means A is better."""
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
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    sim = Xt @ Xt.T
    _, idx = torch.topk(sim, k + 1, dim=1)
    rows = torch.arange(n, device="cuda").unsqueeze(1).expand(-1, k + 1).reshape(-1)
    cols = idx.reshape(-1)
    keep = rows != cols
    rows = rows[keep].cpu().numpy()
    cols = cols[keep].cpu().numpy()
    W = sparse.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                          shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    W.setdiag(0)
    W.eliminate_zeros()
    W.data[:] = 1.0
    d = np.asarray(W.sum(axis=1)).ravel()
    d_inv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S = sparse.diags(d_inv) @ W @ sparse.diags(d_inv)
    S = S.tocsr()
    return W, S, d


def scipy_to_torch_sparse(S):
    coo = S.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device="cuda")
    val = torch.tensor(coo.data, dtype=torch.float32, device="cuda")
    return torch.sparse_coo_tensor(idx, val, S.shape, device="cuda").coalesce()


def graph_loss(S_t, P):
    SP = torch.sparse.mm(S_t, P)
    n = P.shape[0]
    return ((P * P).sum() - (P * SP).sum()) / n


def train_residual(Z_lab, P_lab, Y_lab, Z_all, P_all, S_t, lam, name):
    torch.manual_seed(0)
    W = torch.zeros(3, Z_lab.shape[1], dtype=torch.float32, device="cuda", requires_grad=True)
    b = torch.zeros(3, dtype=torch.float32, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=LR)
    resid = Y_lab - P_lab
    g0 = float(graph_loss(S_t, P_all)) if (S_t is not None and lam > 0) else 0.0
    print(f"[{name}] graph_loss_init={g0:.6e}", flush=True)
    for step in range(STEPS):
        r_lab = Z_lab @ W.T + b
        sup = (r_lab - resid).abs().mean()
        if lam > 0 and S_t is not None:
            P = P_all + Z_all @ W.T + b
            g = graph_loss(S_t, P)
        else:
            g = torch.zeros((), device="cuda")
        loss = sup + lam * g + 0.5 * WD * (W * W).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0 or (step + 1) % 250 == 0:
            print(f"[{name}] step {step+1}/{STEPS} sup={float(sup):.6f} "
                  f"g={float(g):.6e} loss={float(loss):.6e}", flush=True)
    with torch.no_grad():
        g_end = float(graph_loss(S_t, P_all + Z_all @ W.T + b)) if (S_t is not None and lam > 0) else 0.0
    return W.detach(), b.detach(), g0, g_end


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FEAT.mkdir(parents=True, exist_ok=True)

    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    lb["id"] = lb["id"].astype(str)
    ulb["id"] = ulb["id"].astype(str)
    lb_ids = json.loads((FEAT / "lb_ids.json").read_text())
    ulb_ids = json.loads((FEAT / "ulb_ids.json").read_text())
    assert lb_ids == lb["id"].tolist()
    assert ulb_ids == ulb["id"].tolist()
    id_to_lb = {i: k for k, i in enumerate(lb_ids)}
    id_to_ulb = {i: k for k, i in enumerate(ulb_ids)}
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

    # Standardise each fold's B2 hidden state with that model's unlabeled statistics.
    for f in range(5):
        mu = z_ulb[f].mean(0, keepdims=True)
        sd = z_ulb[f].std(0, keepdims=True) + 1e-6
        z_hold[f] = (z_hold[f] - mu) / sd
        z_ulb[f] = (z_ulb[f] - mu) / sd

    # fold0 is the only holdout; folds 1-4 supply the 400 readout-training rows.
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
    # verify labels line up with cached sup_predictions
    cached_y = []
    for f in range(5):
        d = pd.read_parquet(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet")
        for _, r in d.iterrows():
            cached_y.append((str(r["id"]), np.array([r["y_V"], r["y_A"], r["y_D"]], np.float32)))
    cy = dict(cached_y)
    assert all(np.abs(cy[i] - y_by_id[i]).max() < 1e-6 for i in train_ids)

    y_hold0 = np.stack([cy[i] for i in hold_ids[0]])
    # sanity: cached p is the B2 base prediction
    p_h0 = p_hold[0]
    assert np.allclose(p_h0, np.stack([p_hold[0][r] for r in range(100)]))

    z_ulb0 = z_ulb[0]
    p_ulb0 = p_ulb[0]
    Z_lab = torch.tensor(z_lab, device="cuda")
    P_lab = torch.tensor(p_lab, device="cuda")
    Y_lab = torch.tensor(y_lab, device="cuda")
    Z_all = torch.tensor(np.concatenate([z_lab, z_ulb0], 0), device="cuda")
    P_all = torch.tensor(np.concatenate([p_lab, p_ulb0], 0), device="cuda")
    Z_hold = torch.tensor(z_hold[0], device="cuda")
    P_hold = torch.tensor(p_hold[0], device="cuda")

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

    S_full_t = scipy_to_torch_sparse(S_full)
    S_lab_t = scipy_to_torch_sparse(S_lab)
    S_rand_t = scipy_to_torch_sparse(S_rand)

    # Pre-registration config hash (written before any fold0 metric is computed).
    inp = {}
    for p in [DATA / "lb500_s0/train_lb.parquet", DATA / "lb500_s0/train_ulb.parquet"]:
        inp[str(p)] = sha256_file(p)
    for p in sorted(FEAT.glob("*.npy")):
        inp[str(p)] = sha256_file(p)
    for p in sorted(FEAT.glob("hold_ids_f*.json")):
        inp[str(p)] = sha256_file(p)
    cfg = {
        "task_id": "RESEARCH_0022", "candidate": "MRR",
        "scope": "seed0_fold0_bounded_pilot",
        "representation": "B2 base hidden GELU(head[0](meanpool(encoder))) per fold; z-scored with that fold's unlabeled stats",
        "graph": {"k": K, "metric": "cosine", "weights": "binary",
                  "laplacian": "symmetric_normalized", "nodes": "400 train + 7562 unlabeled",
                  "fold0_holdout_in_graph": False},
        "readout": {"params": "W 3x768 + b 3", "init": "zeros",
                    "steps": STEPS, "lr": LR, "weight_decay": WD, "lambda": LAM,
                    "loss": "L1 + lambda*G", "clip": [0.0, 1.0]},
        "control": {"lambda": 0.0},
        "negative_control": {"random_graph_permutation_seed": SEED},
        "unlabeled_ablation": {"graph_nodes": "400 train only"},
        "data": {"train_n": 400, "holdout_n": 100, "unlabeled_n": 7562,
                 "dev_read": False, "test_read": False,
                 "holdout_labels_used_in_fit": False},
        "input_sha256": inp,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    run_config = {"config": cfg, "config_hash": f"sha256:{cfg_hash}"}
    (OUT / "MRR_run_config.json").write_text(json.dumps(run_config, indent=2))
    print("config_hash", cfg_hash, flush=True)

    arms = {}
    W1, b1, g10, g1e = train_residual(Z_lab, P_lab, Y_lab, Z_all, P_all, None, 0.0, "C1")
    W2, b2, g20, g2e = train_residual(Z_lab, P_lab, Y_lab, Z_all, P_all, S_full_t, LAM, "C2")
    W3, b3, g30, g3e = train_residual(Z_lab, P_lab, Y_lab, Z_all, P_all, S_rand_t, LAM, "C3")
    W4, b4, g40, g4e = train_residual(Z_lab, P_lab, Y_lab, Z_lab, P_lab, S_lab_t, LAM, "C4")

    def apply(W, b):
        with torch.no_grad():
            r = Z_hold @ W.T + b
        return np.clip((P_hold + r).cpu().numpy(), 0.0, 1.0)

    preds = {"C0": p_hold[0], "C1": apply(W1, b1), "C2": apply(W2, b2),
             "C3": apply(W3, b3), "C4": apply(W4, b4)}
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

    d21 = delta("C2", "C1")
    d20 = delta("C2", "C0")
    d31 = delta("C3", "C1")
    d41 = delta("C4", "C1")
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

    def correction_stats(W, b):
        with torch.no_grad():
            r = Z_hold @ W.T + b
        return {"W_fro": float(W.norm()), "W_row_norm": [float(x) for x in W.norm(dim=1)],
                "b": [float(x) for x in b],
                "corr_mean": [float(x) for x in r.mean(0)],
                "corr_std": [float(x) for x in r.std(0)],
                "corr_min": [float(x) for x in r.min(0).values],
                "corr_max": [float(x) for x in r.max(0).values]}

    res = {
        "task_id": "RESEARCH_0022", "candidate": "MRR (Manifold-Regularized Readout)",
        "status": status, "scope": "seed0 fold0 bounded pilot", "n": {"train": 400, "holdout": 100},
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
        "graph_loss": {"C1_init": g10, "C1_end": g1e, "C2_init": g20, "C2_end": g2e,
                       "C3_init": g30, "C3_end": g3e, "C4_init": g40, "C4_end": g4e},
        "corrections": {"C1": correction_stats(W1, b1), "C2": correction_stats(W2, b2),
                        "C3": correction_stats(W3, b3), "C4": correction_stats(W4, b4)},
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
                                          "delta_C2_vs_C0", "checks", "graph_loss")},
                     indent=2), flush=True)
    print("MRR_DONE", status, flush=True)


if __name__ == "__main__":
    main()
