#!/usr/bin/env python3
"""Diagnostic B: representation attribution for UVR-SimCSE vs raw RoBERTa vs DAPT.

Protocol:
  * fixed 500 labelled TRAIN per seed; 5-fold OOF.
  * probes are fitted on the 400 training labels only; alpha/gamma by inner 5-fold CV.
  * the 100 holdout labels are used for evaluation only.
  * no DEV, no official TEST, no unlabeled VAD labels.
  * features of different encoder states are never mixed; each feature file is
    keyed by encoder name and sample id.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.model_selection import KFold

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
AVRRC = ROOT / "Semi-Supervised-Regression-avrrc"
OUT = ROOT / "Semi-Supervised-Regression-diag2/outputs/diag2"
DIMS = ("V", "A", "D")
ENCODERS = ("raw", "uvr", "dapt")
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
KRR_GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)
KRR_ALPHAS = (0.01, 0.1, 1.0, 10.0)
BOOT = 10000


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def metrics(P, Y):
    out = {}
    for i, d in enumerate(DIMS):
        p, y = P[:, i], Y[:, i]
        r = float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 and y.std() > 0 else 0.0
        ccc = float(2 * r * p.std() * y.std() /
                    (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12))
        out[d] = {"mae": float(np.abs(p - y).mean() * 4), "pearson": r,
                  "ccc": ccc, "r2": float(1 - ((p - y) ** 2).mean() / y.var())}
    out["macro"] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ("mae", "pearson", "ccc", "r2")}
    return out


def ridge_fit(X, y, alpha):
    mu = X.mean(0); ym = float(y.mean()); Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return lambda Z: (Z - mu) @ w + ym


def ridge_select(X, y):
    kf = KFold(5, shuffle=True, random_state=0)
    best, best_a = float("inf"), RIDGE_ALPHAS[0]
    for a in RIDGE_ALPHAS:
        err = []
        for tr, te in kf.split(X):
            pr = ridge_fit(X[tr], y[tr], a)(X[te])
            err.append(float(np.mean((pr - y[te]) ** 2)))
        m = float(np.mean(err))
        if m < best:
            best, best_a = m, a
    return best_a, best


def rbf(X, Z, gamma):
    d2 = ((X[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * d2)


def krr_fit(X, y, gamma, alpha):
    K = rbf(X, X, gamma)
    rm = K.mean(1, keepdims=True); cm = K.mean(0, keepdims=True); gm = float(K.mean())
    Kc = K - rm - cm + gm
    ym = float(y.mean())
    w = np.linalg.solve(Kc + alpha * np.eye(len(K)), y - ym)
    return lambda Z: (rbf(Z, X, gamma) - rbf(Z, X, gamma).mean(1, keepdims=True)
                      - cm + gm) @ w + ym


def knn_fit(X, y, k):
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
    def f(Z):
        Zn = Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8, None)
        sim = Zn @ Xn.T
        idx = np.argsort(-sim, axis=1)[:, :k]
        s = np.take_along_axis(sim, idx, axis=1)
        w = np.exp((s - s.max(1, keepdims=True)) / 0.1)
        return (w * y[idx]).sum(1) / w.sum(1)
    return f


def knn_select(X, y):
    kf = KFold(5, shuffle=True, random_state=0)
    best, best_k = float("inf"), 25
    for k in (10, 25, 50):
        err = []
        for tr, te in kf.split(X):
            pr = knn_fit(X[tr], y[tr], k)(X[te])
            err.append(float(np.mean((pr - y[te]) ** 2)))
        m = float(np.mean(err))
        if m < best:
            best, best_k = m, k
    return best_k, best


def geom(F):
    X = F - F.mean(0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    p = s ** 2 / np.clip((s ** 2).sum(), 1e-12, None)
    erank = float(np.exp(-(p * np.log(np.clip(p, 1e-12, None))).sum()))
    stable = float((s ** 2).sum() / max(s[0] ** 2, 1e-12))
    sim = F @ F.T
    iu = np.triu_indices(len(F), 1)
    anis = float(sim[iu].mean())
    return {"effective_rank": erank, "stable_rank": stable,
            "top1_energy_share": float(p[0]), "mean_pairwise_cosine": anis,
            "uniformity_log_mean_exp_neg2d2": float(np.log(np.mean(np.exp(-2 * pdist(F, "sqeuclidean")))))}


def load_oof(seed, fold, rel, cols):
    p = COMP2 / rel.format(seed=seed, fold=fold)
    d = pd.read_parquet(p)
    if not set(cols).issubset(d.columns):
        raise ValueError(f"{p} missing {cols}")
    return d[["id", "fold", *[f"y_{d}" for d in DIMS], *[f"{c}_{d}" for c in cols for d in DIMS]]]


def align_frames(frames):
    base = frames[0][["id", "fold"] + [f"y_{d}" for d in DIMS]].copy()
    for name, f in frames[1:]:
        assert (f["id"].tolist() == base["id"].tolist())
        assert np.allclose(f[[f"y_{d}" for d in DIMS]].to_numpy(),
                           base[[f"y_{d}" for d in DIMS]].to_numpy())
    return base


def boot_delta(Pa, Pb, Y, rng):
    """Pa - Pb per-sample MAE; negative means Pa better."""
    da = np.abs(Pa - Y).mean(1) * 4
    db = np.abs(Pb - Y).mean(1) * 4
    d = da - db
    idx = rng.integers(0, len(d), (BOOT, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    z = np.load(OUT / "features_1405.npz", allow_pickle=True)
    ids = list(z["ids"]); id2 = {k: i for i, k in enumerate(ids)}
    F = {k: z[k].astype(np.float64) for k in ENCODERS}
    meta = json.loads((OUT / "features_1405_meta.json").read_text())
    rep = {"definitions": {"protocol": "EmoBank lb500, 5-fold OOF, 400 train / 100 holdout",
                           "probe_tuning": "inner 5-fold CV on the 400 training labels only",
                           "dev_or_test_read": False,
                           "unlabeled_vad_labels_read": False},
           "features": meta, "geometry": {}, "probe": {}, "attribution": {},
           "complementarity": {}}

    probes = []
    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{s}/train_lb.parquet")
        y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
        man = json.loads((AVRRC / "outputs" / ("p0" if s == 0 else f"p0_s{s}") /
                          "fold_manifest.json").read_text())
        rep["geometry"][f"seed{s}"] = {k: geom(F[k][[id2[i] for i in lb["id"]]]) for k in ENCODERS}
        probe_preds = {k: {} for k in ENCODERS}
        selected = {k: {} for k in ENCODERS}
        for f in range(5):
            hold = set(man["fold_ids"][str(f)])
            tri = (~lb["id"].isin(hold)).to_numpy(); hoi = ~tri
            ytr = y[tri]
            for enc in ENCODERS:
                X = F[enc][[id2[i] for i in lb["id"]]]
                Xtr, Xho = X[tri], X[hoi]
                for name, fit, select in (("ridge", ridge_fit, ridge_select),
                                          ("knn", knn_fit, knn_select)):
                    pred = np.zeros((int(hoi.sum()), 3))
                    pars = []
                    for d in range(3):
                        if name == "ridge":
                            a, _ = select(Xtr, ytr[:, d]); pr = fit(Xtr, ytr[:, d], a)(Xho); pars.append(a)
                        else:
                            k, _ = select(Xtr, ytr[:, d]); pr = fit(Xtr, ytr[:, d], k)(Xho); pars.append(k)
                        pred[:, d] = pr
                    for j, hid in enumerate(lb["id"][hoi]):
                        probes.append({"seed": s, "fold": f, "encoder": enc, "probe": name,
                                       "id": hid, "y_V": y[hoi][j, 0], "y_A": y[hoi][j, 1],
                                       "y_D": y[hoi][j, 2], "p_V": pred[j, 0],
                                       "p_A": pred[j, 1], "p_D": pred[j, 2]})
                    selected[enc][f"{name}_fold{f}"] = pars
        rep["probe"][f"seed{s}_selected"] = selected

    pdf = pd.DataFrame(probes)
    pdf.to_parquet(OUT / "probe_predictions.parquet", index=False)
    for (s, enc, name), g in pdf.groupby(["seed", "encoder", "probe"]):
        P = g[["p_V", "p_A", "p_D"]].to_numpy(); Y = g[["y_V", "y_A", "y_D"]].to_numpy()
        rep["probe"].setdefault(f"seed{s}", {}).setdefault(enc, {})[name] = metrics(P, Y)
        print(f"probe seed{s} {enc:4s} {name:5s} MAE={metrics(P,Y)['macro']['mae']:.5f} "
              f"CCC={metrics(P,Y)['macro']['ccc']:.4f} R2={metrics(P,Y)['macro']['r2']:.4f}", flush=True)

    # Paired representation contrasts at the probe level, seed-wise.
    rng = np.random.default_rng(0)
    for s in (0, 1, 2):
        for name in ("ridge", "knn"):
            g = {enc: pdf[(pdf.seed == s) & (pdf.probe == name) & (pdf.encoder == enc)]
                 .sort_values(["fold", "id"]) for enc in ENCODERS}
            for hi, lo in (("uvr", "raw"), ("dapt", "raw"), ("uvr", "dapt")):
                Y = g[hi][["y_V", "y_A", "y_D"]].to_numpy()
                d, ci = boot_delta(g[hi][["p_V", "p_A", "p_D"]].to_numpy(),
                                   g[lo][["p_V", "p_A", "p_D"]].to_numpy(), Y, rng)
                rep["attribution"].setdefault(f"seed{s}", {}).setdefault(name, {})[f"{hi}_minus_{lo}"] = {
                    "d_mae": d, "ci95": ci}
                print(f"attr seed{s} {name} {hi}-{lo} dMAE={d:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]", flush=True)

    # Fine-tuned prediction complementarity: matched 1600-step and matched 1600+96.
    for s in (0, 1, 2):
        frames = {}
        for tag, rel, cols in (
                ("raw1600", "outputs/strong_b1600/seed{seed}_fold{fold}/sup_predictions.parquet", ("p",)),
                ("uvr1600", "outputs/simcse_e0/seed{seed}_fold{fold}/sup_predictions.parquet", ("p",)),
                ("raw_sup96", "outputs/strong_b1600/seed{seed}_fold{fold}/sup96/oof_predictions.parquet", ("raw",)),
                ("uvr_sup96", "outputs/simcse_e0/seed{seed}_fold{fold}/sup96/oof_predictions.parquet", ("raw",))):
            ds = [load_oof(s, f, rel, cols) for f in range(5)]
            frames[tag] = pd.concat(ds, ignore_index=True).sort_values(["fold", "id"])
        base = align_frames([(k, v) for k, v in frames.items()])
        Y = base[[f"y_{d}" for d in DIMS]].to_numpy()
        rep["complementarity"][f"seed{s}"] = {}
        for tag, d in frames.items():
            P = d[[f"{'p' if tag.endswith('1600') else 'raw'}_{x}" for x in DIMS]].to_numpy()
            rep["complementarity"][f"seed{s}"][tag] = metrics(P, Y)
        for pair in (("raw1600", "uvr1600"), ("raw_sup96", "uvr_sup96")):
            a, b = pair
            Pa = frames[a][[f"{'p' if a.endswith('1600') else 'raw'}_{x}" for x in DIMS]].to_numpy()
            Pb = frames[b][[f"{'p' if b.endswith('1600') else 'raw'}_{x}" for x in DIMS]].to_numpy()
            d, ci = boot_delta(Pb, Pa, Y, rng)
            # per-dimension error correlation and complementarity
            ea = np.abs(Pa - Y) * 4; eb = np.abs(Pb - Y) * 4
            corr = float(np.corrcoef(ea.mean(1), eb.mean(1))[0, 1])
            better = float((eb.mean(1) < ea.mean(1)).mean())
            avg = 0.5 * (Pa + Pb)
            rep["complementarity"][f"seed{s}"][f"{b}_minus_{a}"] = {
                "d_mae": d, "ci95": ci, "error_corr": corr,
                "uvr_better_fraction": better,
                "average_metrics": metrics(avg, Y),
                "per_dim_error_corr": {x: float(np.corrcoef(ea[:, i], eb[:, i])[0, 1]) for i, x in enumerate(DIMS)},
            }
            print(f"comp seed{s} {b}-{a} dMAE={d:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] "
                  f"err_corr={corr:.3f} uvr_better={better:.3f}", flush=True)

    # Checkpoint hashes for the frozen encoders and every fold base used above.
    ck = {}
    for name in ENCODERS:
        p = Path(meta["models"][name]["path"]) / "model.safetensors"
        ck[name] = {"path": str(p), "sha256": meta["models"][name]["model_sha256"]}
    for s in (0, 1, 2):
        for f in range(5):
            for tag, p in (("uvr_base", COMP2 / f"outputs/simcse_e0/seed{s}_fold{f}/base.pth"),
                           ("raw_base", COMP2 / f"outputs/strong_b1600/seed{s}_fold{f}/base_regen/base.pth")):
                if p.exists():
                    ck[f"{tag}_seed{s}_fold{f}"] = {"path": str(p), "size": p.stat().st_size,
                                                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    rep["checkpoints"] = ck
    (OUT / "diag_b.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "diag_b.json", flush=True)


if __name__ == "__main__":
    main()
