#!/usr/bin/env python3
"""Gate A: fine-tuning dynamics on seed-0 folds.

States per fold: frozen initialisation, 1600-step supervised base checkpoint,
and the 96-step readout features.  Both UVR-SimCSE and raw RoBERTa are measured
with the same 400/100 split.  No DEV/TEST and no unlabeled VAD labels are read.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from transformers import AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
AVRRC = ROOT / "Semi-Supervised-Regression-avrrc"
OUT = ROOT / "Semi-Supervised-Regression-gate3/outputs/gate3"
REPO = ROOT / "Semi-Supervised-Regression-gate3"
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

DIMS = ("V", "A", "D")
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


@torch.inference_mode()
def encode(model, texts, tok, dev, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(pool(model.encoder(**b, return_dict=True).last_hidden_state,
                        b["attention_mask"]).float().cpu().numpy())
    return np.concatenate(out, 0)


def load_model(init_path, ckpt, dev):
    model = RobertaVADRegressor(str(init_path), dropout=0.1, offline=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(dev).eval()


def spectrum(X):
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = s ** 2 / max((s ** 2).sum(), 1e-12)
    return {"effective_rank": float(np.exp(-(p * np.log(np.clip(p, 1e-12, None))).sum())),
            "stable_rank": float((s ** 2).sum() / max(s[0] ** 2, 1e-12)),
            "top1_energy": float(p[0]),
            "top8_energy": float(p[:8].sum()),
            "top32_energy": float(p[:32].sum()),
            "spectral_entropy": float(-(p * np.log(np.clip(p, 1e-12, None))).sum())}


def cka(X, Y):
    X = X - X.mean(0, keepdims=True); Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / max(den, 1e-12))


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


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(ROOT / "Semi-Supervised-Regression-diag2/outputs/diag2/features_1405.npz",
                allow_pickle=True)
    ids = list(z["ids"]); id2 = {k: i for i, k in enumerate(ids)}
    init = {"uvr": z["uvr"].astype(np.float64), "raw": z["raw"].astype(np.float64)}
    rep = {"protocol": {"seed": 0, "folds": 5, "train": 400, "holdout": 100,
                        "dev_or_test_read": False},
           "checkpoints": {}, "folds": {}, "aggregate": {}}
    arrays = {}
    for f in range(5):
        lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
        man = json.loads((AVRRC / "outputs/p0/fold_manifest.json").read_text())
        hold = man["fold_ids"][str(f)]
        tr_ids = [i for i in lb["id"] if i not in set(hold)]
        hold_ids = [i for i in lb["id"] if i in set(hold)]
        tri = np.array([lb.index[lb["id"] == i][0] for i in tr_ids])
        hoi = np.array([lb.index[lb["id"] == i][0] for i in hold_ids])
        y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
        texts = lb["text"].tolist()
        tok = AutoTokenizer.from_pretrained(str(ROOT / "pretrained/roberta-base-simcse"),
                                            local_files_only=True, use_fast=True)
        states = {}
        for tag, init_name in (("uvr", "uvr"), ("raw", "raw")):
            X0 = init[init_name][[id2[i] for i in lb["id"]]]
            base_ck = (COMP2 / f"outputs/simcse_e0/seed0_fold{f}/base.pth") if tag == "uvr" else \
                     (COMP2 / f"outputs/strong_b1600/seed0_fold{f}/base_regen/base.pth")
            init_path = (ROOT / "pretrained/roberta-base-simcse") if tag == "uvr" else \
                        (ROOT / "pretrained/roberta-base")
            if not base_ck.exists():
                raise FileNotFoundError(base_ck)
            m = load_model(init_path, base_ck, dev)
            Xb = encode(m, texts, tok, dev)
            del m
            torch.cuda.empty_cache()
            d = COMP2 / f"outputs/{'simcse_e0' if tag == 'uvr' else 'strong_b1600'}/seed0_fold{f}/sup96"
            L = np.load(d / "features_labeled.npy").astype(np.float64)
            H = np.load(d / "features_holdout.npy").astype(np.float64)
            Xs = np.empty((500, 768), dtype=np.float64)
            tr_map = {i: j for j, i in enumerate(tr_ids)}
            ho_map = {i: j for j, i in enumerate(hold_ids)}
            for j, i in enumerate(lb["id"]):
                Xs[j] = L[tr_map[i]] if i in tr_map else H[ho_map[i]]
            states[tag] = {"init": X0, "base": Xb, "sup96": Xs}
            rep["checkpoints"][f"{tag}_seed0_fold{f}"] = {
                "path": str(base_ck), "sha256": sha_file(base_ck)}
        Y = y
        fold = {"states": {}, "drift": {}}
        for tag in ("uvr", "raw"):
            fold["states"][tag] = {}
            for st in ("init", "base", "sup96"):
                X = states[tag][st]
                pars = []
                P = np.zeros((100, 3))
                for dd in range(3):
                    a = ridge_select(X[tri], Y[tri, dd])
                    P[:, dd] = ridge_fit(X[tri], Y[tri, dd], a)(X[hoi])
                    pars.append(a)
                fold["states"][tag][st] = {
                    "spectrum": spectrum(X), "probe": metrics(P, Y[hoi]),
                    "ridge_alpha": pars}
                arrays[f"{tag}_seed0_fold{f}_{st}_train"] = X[tri].astype(np.float32)
                arrays[f"{tag}_seed0_fold{f}_{st}_hold"] = X[hoi].astype(np.float32)
            for a, b in (("init", "base"), ("base", "sup96"), ("init", "sup96")):
                fold["drift"][f"{tag}_{a}_to_{b}"] = {
                    "cka": cka(states[tag][a], states[tag][b]),
                    "mean_row_cosine": float(np.mean(np.sum(
                        states[tag][a] / np.linalg.norm(states[tag][a], axis=1, keepdims=True) *
                        states[tag][b] / np.linalg.norm(states[tag][b], axis=1, keepdims=True), 1))),
                }
        # actual 1600/1696 regression predictions
        base_pred = pd.read_parquet(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet")
        sup_pred = pd.read_parquet(COMP2 / f"outputs/simcse_e0/seed0_fold{f}/sup96/oof_predictions.parquet")
        raw_base = pd.read_parquet(COMP2 / f"outputs/strong_b1600/seed0_fold{f}/sup_predictions.parquet")
        raw_sup = pd.read_parquet(COMP2 / f"outputs/strong_b1600/seed0_fold{f}/sup96/oof_predictions.parquet")
        for name, d, pref in (("uvr_base", base_pred, "p"), ("uvr_sup96", sup_pred, "raw"),
                              ("raw_base", raw_base, "p"), ("raw_sup96", raw_sup, "raw")):
            P = d[[f"{pref}_{x}" for x in DIMS]].to_numpy()
            fold.setdefault("regression", {})[name] = metrics(P, d[[f"y_{x}" for x in DIMS]].to_numpy())
        rep["folds"][f"fold{f}"] = fold
        print(f"fold{f} done", flush=True)
    np.savez_compressed(OUT / "gate_a_features.npz", **arrays)
    for tag in ("uvr", "raw"):
        for st in ("init", "base", "sup96"):
            rep["aggregate"][f"{tag}_{st}"] = {
                "effective_rank": float(np.mean([rep["folds"][f"fold{f}"]["states"][tag][st]["spectrum"]["effective_rank"] for f in range(5)])),
                "probe_macro": {k: float(np.mean([rep["folds"][f"fold{f}"]["states"][tag][st]["probe"]["macro"][k] for f in range(5)])) for k in ("mae", "pearson", "ccc", "r2")}}
    (OUT / "gate_a.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", OUT / "gate_a.json", flush=True)


if __name__ == "__main__":
    main()
