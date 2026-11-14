#!/usr/bin/env python3
"""Finish Diagnostic B from cached probe predictions and matched OOF predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
AVRRC = ROOT / "Semi-Supervised-Regression-avrrc"
OUT = ROOT / "Semi-Supervised-Regression-diag2/outputs/diag2"
DIMS = ("V", "A", "D")
ENCODERS = ("raw", "uvr", "dapt")
BOOT = 10000


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metrics(P, Y):
    out = {}
    for i, d in enumerate(DIMS):
        p, y = P[:, i], Y[:, i]
        r = float(np.corrcoef(p, y)[0, 1])
        out[d] = {"mae": float(np.abs(p - y).mean() * 4), "pearson": r,
                  "ccc": float(2 * r * p.std() * y.std() /
                               (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)),
                  "r2": float(1 - ((p - y) ** 2).mean() / y.var())}
    out["macro"] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ("mae", "pearson", "ccc", "r2")}
    return out


def boot_delta(Pa, Pb, Y, rng):
    da = np.abs(Pa - Y).mean(1) * 4; db = np.abs(Pb - Y).mean(1) * 4
    d = da - db
    idx = rng.integers(0, len(d), (BOOT, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def load_oof(seed, fold, rel, prefix):
    d = pd.read_parquet(COMP2 / rel.format(seed=seed, fold=fold))
    need = [f"{prefix}_{d_}" for d_ in DIMS]
    assert set(need).issubset(d.columns)
    return d[["id", "fold", *[f"y_{d_}" for d_ in DIMS], *need]].sort_values(["fold", "id"])


def main():
    z = np.load(OUT / "features_1405.npz", allow_pickle=True)
    ids = list(z["ids"]); id2 = {k: i for i, k in enumerate(ids)}
    F = {k: z[k].astype(float) for k in ENCODERS}
    meta = json.loads((OUT / "features_1405_meta.json").read_text())
    pdf = pd.read_parquet(OUT / "probe_predictions.parquet")
    rep = {"definitions": {"protocol": "EmoBank lb500, 5-fold OOF, 400 train / 100 holdout",
                           "probe_tuning": "inner 5-fold CV on the 400 training labels only",
                           "dev_or_test_read": False, "unlabeled_vad_labels_read": False},
           "features": meta, "geometry": {}, "probe": {}, "attribution": {},
           "complementarity": {}, "checkpoints": {}}
    rng = np.random.default_rng(0)

    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{s}/train_lb.parquet")
        X = {k: F[k][[id2[i] for i in lb["id"]]] for k in ENCODERS}
        for k in ENCODERS:
            Xc = X[k] - X[k].mean(0, keepdims=True)
            sv = np.linalg.svd(Xc, compute_uv=False); p = sv ** 2 / (sv ** 2).sum()
            sim = X[k] @ X[k].T; iu = np.triu_indices(len(X[k]), 1)
            rep["geometry"].setdefault(f"seed{s}", {})[k] = {
                "effective_rank": float(np.exp(-(p * np.log(np.clip(p, 1e-12, None))).sum())),
                "stable_rank": float((sv ** 2).sum() / sv[0] ** 2),
                "top1_energy_share": float(p[0]),
                "mean_pairwise_cosine": float(sim[iu].mean()),
            }

    for (s, enc, probe), g in pdf.groupby(["seed", "encoder", "probe"]):
        P = g[["p_V", "p_A", "p_D"]].to_numpy(); Y = g[["y_V", "y_A", "y_D"]].to_numpy()
        rep["probe"].setdefault(f"seed{int(s)}", {}).setdefault(enc, {})[probe] = metrics(P, Y)

    for s in (0, 1, 2):
        for probe in ("ridge", "knn"):
            g = {enc: pdf[(pdf.seed == s) & (pdf.probe == probe) & (pdf.encoder == enc)]
                 .sort_values(["fold", "id"]) for enc in ENCODERS}
            for hi, lo in (("uvr", "raw"), ("dapt", "raw"), ("uvr", "dapt")):
                Y = g[hi][["y_V", "y_A", "y_D"]].to_numpy()
                d, ci = boot_delta(g[hi][["p_V", "p_A", "p_D"]].to_numpy(),
                                   g[lo][["p_V", "p_A", "p_D"]].to_numpy(), Y, rng)
                rep["attribution"].setdefault(f"seed{s}", {}).setdefault(probe, {})[f"{hi}_minus_{lo}"] = {
                    "d_mae": d, "ci95": ci}

    for s in (0, 1, 2):
        frames = {}
        for tag, rel, prefix in (
                ("raw1600", "outputs/strong_b1600/seed{seed}_fold{fold}/sup_predictions.parquet", "p"),
                ("uvr1600", "outputs/simcse_e0/seed{seed}_fold{fold}/sup_predictions.parquet", "p"),
                ("raw_sup96", "outputs/strong_b1600/seed{seed}_fold{fold}/sup96/oof_predictions.parquet", "raw"),
                ("uvr_sup96", "outputs/simcse_e0/seed{seed}_fold{fold}/sup96/oof_predictions.parquet", "raw")):
            frames[tag] = pd.concat([load_oof(s, f, rel, prefix) for f in range(5)],
                                    ignore_index=True).sort_values(["fold", "id"])
        Y = frames["raw1600"][[f"y_{d}" for d in DIMS]].to_numpy()
        for tag, d in frames.items():
            pref = "p" if tag.endswith("1600") else "raw"
            P = d[[f"{pref}_{x}" for x in DIMS]].to_numpy()
            rep["complementarity"].setdefault(f"seed{s}", {})[tag] = metrics(P, Y)
        for a, b in (("raw1600", "uvr1600"), ("raw_sup96", "uvr_sup96")):
            pa = "p" if a.endswith("1600") else "raw"; pb = "p" if b.endswith("1600") else "raw"
            Pa = frames[a][[f"{pa}_{x}" for x in DIMS]].to_numpy()
            Pb = frames[b][[f"{pb}_{x}" for x in DIMS]].to_numpy()
            d, ci = boot_delta(Pb, Pa, Y, rng)
            ea = np.abs(Pa - Y) * 4; eb = np.abs(Pb - Y) * 4
            rep["complementarity"][f"seed{s}"][f"{b}_minus_{a}"] = {
                "d_mae": d, "ci95": ci,
                "error_corr": float(np.corrcoef(ea.mean(1), eb.mean(1))[0, 1]),
                "uvr_better_fraction": float((eb.mean(1) < ea.mean(1)).mean()),
                "per_dim_error_corr": {x: float(np.corrcoef(ea[:, i], eb[:, i])[0, 1])
                                       for i, x in enumerate(DIMS)},
                "average_metrics": metrics(0.5 * (Pa + Pb), Y)}
        print(f"complementarity seed{s} done", flush=True)

    rep["checkpoints"]["frozen_models"] = meta["models"]
    for s in (0, 1, 2):
        for f in range(5):
            p = COMP2 / f"outputs/simcse_e0/seed{s}_fold{f}/base.pth"
            if p.exists():
                rep["checkpoints"][f"uvr_base_seed{s}_fold{f}"] = {
                    "path": str(p), "size": p.stat().st_size, "sha256": sha_file(p)}
    for s in (0, 1, 2):
        for f in range(5):
            p = COMP2 / f"outputs/strong_b1600/seed{s}_fold{f}/base_regen/base.pth"
            if p.exists():
                rep["checkpoints"][f"raw_base_seed{s}_fold{f}"] = {
                    "path": str(p), "size": p.stat().st_size, "sha256": sha_file(p)}
    (OUT / "diag_b.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "diag_b.json", flush=True)


if __name__ == "__main__":
    main()
