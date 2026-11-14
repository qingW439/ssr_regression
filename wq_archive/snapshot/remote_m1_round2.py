#!/usr/bin/env python3
"""CPU audit for M1 round 2: supervised-baseline degradation, UVR features, DSPR gate.

Runs with CUDA_VISIBLE_DEVICES='' only. No GPU command, no TEST access.
"""
import json
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from transformers import AutoTokenizer, AutoModel

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
OUT = ROOT / "m1_round2_results.json"
FEAT = ROOT / "uvr_features_trainpool.npz"
DIMS = ["V", "A", "D"]

torch.set_num_threads(8)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(Y, P, prefix=""):
    out = {}
    mae = float(np.abs(P - Y).mean() * 4)
    pear, ccc, r2, sd = [], [], [], []
    for i in range(3):
        y, x = Y[:, i], P[:, i]
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0
        mx, my = float(x.mean()), float(y.mean())
        vx, vy = float(x.var()), float(y.var())
        cov = float(((x - mx) * (y - my)).mean())
        c = float(2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12))
        rr = float(1 - ((y - x) ** 2).sum() / (((y - my) ** 2).sum() + 1e-12))
        sd.append(float(x.std() / (y.std() + 1e-12)))
        pear.append(r); ccc.append(c); r2.append(rr)
    out[prefix + "mae"] = mae
    out[prefix + "pearson"] = float(np.mean(pear))
    out[prefix + "ccc"] = float(np.mean(ccc))
    out[prefix + "r2"] = float(np.mean(r2))
    out[prefix + "sd_ratio"] = float(np.mean(sd))
    out[prefix + "per_dim"] = {
        d: {"mae": float(np.abs(P[:, i] - Y[:, i]).mean() * 4), "pearson": pear[i],
            "ccc": ccc[i], "r2": r2[i], "sd_ratio": sd[i]}
        for i, d in enumerate(DIMS)}
    return out


def bootstrap_delta(Y, Pa, Pb, n=10000, seed=20261111):
    rng = np.random.default_rng(seed)
    n_rows = len(Y)
    diff = np.abs(Pa - Y).mean(1) - np.abs(Pb - Y).mean(1)
    idx = rng.integers(0, n_rows, size=(n, n_rows))
    boot = diff[idx].mean(1) * 4
    return {"mean": float(diff.mean() * 4),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": float(2 * min((boot <= 0).mean(), (boot >= 0).mean()))}


def load_pool():
    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"]))
        texts.update(dict(zip(u["id"], u["text"])))
    corpus_ids = sorted(set.intersection(*sets))
    corpus = [texts[i] for i in corpus_ids]
    return lb, corpus_ids, corpus


def extract_features(lb, corpus_ids, corpus):
    if FEAT.exists():
        z = np.load(FEAT, allow_pickle=True)
        return z["lb_ids"], z["lb_texts"], z["lb_features"], z["ulb_ids"], z["ulb_texts"], z["ulb_features"]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(UVR), local_files_only=True).eval()

    def encode(texts, bs=64):
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                        return_tensors="pt")
                h = model(**b, return_dict=True).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1)
                out.append(((h * m).sum(1) / m.sum(1).clamp_min(1)).float().numpy())
        return np.concatenate(out)

    t0 = time.time()
    lb_feat = encode(lb["text"].tolist())
    ulb_feat = encode(corpus)
    np.savez_compressed(FEAT, lb_ids=np.array(lb["id"]), lb_texts=np.array(lb["text"]),
                        lb_features=lb_feat, ulb_ids=np.array(corpus_ids),
                        ulb_texts=np.array(corpus), ulb_features=ulb_feat)
    print("extracted features", lb_feat.shape, ulb_feat.shape, "sec", round(time.time() - t0, 1))
    return (np.array(lb["id"]), np.array(lb["text"]), lb_feat,
            np.array(corpus_ids), np.array(corpus), ulb_feat)


def task_a():
    base = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
    arms = {
        "S": [base / f"off_b2_seed0_fold{f}/sup96/oof_predictions.parquet" for f in (0, 1)],
        "R": [base / f"off_b3_seed0_fold{f}/sup96/oof_predictions.parquet" for f in (0, 1)],
        "UVR": [ROOT / f"Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold{f}/sup96/oof_predictions.parquet" for f in (0, 1)],
    }
    out = {"budget": {}, "folds": {}, "paired": {}}
    out["budget"] = {
        "UVR_1600x64_labeled_exposure": 1600 * 64 + 96 * 16,
        "S_3200x16_labeled_exposure": 3200 * 16 + 96 * 16,
        "UVR_labeled_epochs_equivalent": (1600 * 64) / 400,
        "S_labeled_epochs_equivalent": (3200 * 16) / 400,
        "note": "UVR uses 1600x64 lr1e-4 no layer decay; S uses 3200x16 lr1e-5 + layer decay 0.75",
    }
    data = {}
    for arm, paths in arms.items():
        Ys, Ps, ids = [], [], []
        for p in paths:
            d = pd.read_parquet(p)
            Ys.append(d[["y_V", "y_A", "y_D"]].to_numpy())
            Ps.append(d[["raw_V", "raw_A", "raw_D"]].to_numpy())
            ids.extend(d["id"].tolist())
        data[arm] = {"Y": np.concatenate(Ys), "P": np.concatenate(Ps), "ids": ids}
    for f, fold in enumerate((0, 1)):
        out["folds"][f"fold{fold}"] = {
            arm: metrics(data[arm]["Y"][f * 100:(f + 1) * 100],
                         data[arm]["P"][f * 100:(f + 1) * 100], prefix="")
            for arm in arms}
        out["paired"][f"fold{fold}"] = {
            "S_minus_UVR": bootstrap_delta(data["S"]["Y"][f * 100:(f + 1) * 100],
                                           data["S"]["P"][f * 100:(f + 1) * 100],
                                           data["UVR"]["P"][f * 100:(f + 1) * 100]),
            "R_minus_UVR": bootstrap_delta(data["R"]["Y"][f * 100:(f + 1) * 100],
                                           data["R"]["P"][f * 100:(f + 1) * 100],
                                           data["UVR"]["P"][f * 100:(f + 1) * 100]),
            "R_minus_S": bootstrap_delta(data["R"]["Y"][f * 100:(f + 1) * 100],
                                         data["R"]["P"][f * 100:(f + 1) * 100],
                                         data["S"]["P"][f * 100:(f + 1) * 100]),
        }
    out["paired"]["pooled_folds01"] = {}
    for a, b in (("S", "UVR"), ("R", "UVR"), ("R", "S")):
        Y = np.concatenate([data[a]["Y"][:200]])
        out["paired"]["pooled_folds01"][f"{a}_minus_{b}"] = bootstrap_delta(
            Y, data[a]["P"][:200], data[b]["P"][:200])
    for arm in arms:
        out[f"{arm}_fold01_metrics"] = metrics(data[arm]["Y"][:200], data[arm]["P"][:200])
    out["config"] = {
        "UVR_base": "readout run_config: init UVR, p1_epochs=0, jacf_steps=96, lr_jacf=5e-6, lambda_u=0",
        "S_base": "off_b2 config: arm=b2, 3200 steps, batch16, lr1e-5, wd5e-4, layer_decay0.75",
        "readout_same": "both use the frozen 96-step readout; no scheduler/warmup/grad accumulation",
        "encoder_frozen": False,
    }
    return out


def task_b(lb, lb_ids, lb_feat, ulb_ids, ulb_texts):
    # alignment and duplicate audit
    ids_ok = list(lb_ids) == list(lb["id"])
    ulb_unique = len(set(ulb_ids)) == len(ulb_ids)
    ulb_texts = [str(t) for t in ulb_texts]
    lb_texts = [str(t) for t in lb["text"]]
    from collections import Counter
    c = Counter(ulb_texts)
    dup_groups = sum(1 for v in c.values() if v > 1)
    max_repeat = max(c.values()) if c else 0
    norms = np.linalg.norm(lb_feat, axis=1)
    # pairwise distances on 500 labeled
    Y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy()
    def pair_corr(F):
        Df = pairwise_distances(F, metric="euclidean")
        Dy = pairwise_distances(Y, metric="euclidean")
        iu = np.triu_indices(len(F), 1)
        return {"pearson": float(np.corrcoef(Df[iu], Dy[iu])[0, 1]),
                "spearman": float(pd.Series(Df[iu]).corr(pd.Series(Dy[iu]), method="spearman"))}
    raw = pair_corr(lb_feat)
    l2 = pair_corr(lb_feat / np.maximum(norms, 1e-12)[:, None])
    return {"ids_aligned": ids_ok, "lb_n": len(lb_ids), "ulb_n": len(ulb_ids),
            "ulb_ids_unique": ulb_unique, "ulb_unique_texts": len(c),
            "ulb_duplicate_texts": len(ulb_texts) - len(c),
            "ulb_duplicate_groups": dup_groups, "ulb_max_repeat": max_repeat,
            "lb_ulb_id_overlap": len(set(lb_ids) & set(ulb_ids)),
            "lb_ulb_text_overlap": len(set(lb_texts) & set(ulb_texts)),
            "feature_dim": int(lb_feat.shape[1]),
            "feature_norm_mean": float(norms.mean()), "feature_norm_std": float(norms.std()),
            "pairwise_raw": raw, "pairwise_l2": l2,
            "feature_source": "UVR mean-pooled last_hidden_state; no labels used"}


def _split_320_80(ids, y, seed):
    rng = np.random.default_rng(seed)
    # stratify by V quartile for a stable inner split
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates="drop")
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]
        rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * 0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    return np.array(tr), np.array(va)


def _rbf(z, protos, sigma):
    d2 = np.sum((z[:, None, :] - protos[None, :, :]) ** 2, axis=2)
    a = np.exp(-d2 / (2 * sigma ** 2 + 1e-12))
    return a / (a.sum(1, keepdims=True) + 1e-12)


def _fit_base(ztr, ytr, zva, alphas):
    kf = KFold(4, shuffle=True, random_state=20261111)
    best = None
    for a in alphas:
        errs = []
        for tr, va in kf.split(ztr):
            m = Ridge(alpha=a).fit(ztr[tr], ytr[tr])
            errs.append(np.abs(m.predict(ztr[va]) - ytr[va]).mean())
        e = float(np.mean(errs))
        if best is None or e < best[0]:
            best = (e, a)
    m = Ridge(alpha=best[1]).fit(ztr, ytr)
    return m, best[1]


def _fit_res(ztr, rtr, zva, rva, alphas):
    sc = StandardScaler().fit(ztr)
    xtr = sc.transform(ztr)
    xva = sc.transform(zva)
    kf = KFold(4, shuffle=True, random_state=20261112)
    best = None
    for a in alphas:
        errs = []
        for tr, va in kf.split(xtr):
            m = Ridge(alpha=a).fit(xtr[tr], rtr[tr])
            errs.append(np.abs(m.predict(xtr[va]) - rtr[va]).mean())
        e = float(np.mean(errs))
        if best is None or e < best[0]:
            best = (e, a)
    m = Ridge(alpha=best[1]).fit(xtr, rtr)
    return m, best[1], sc


def task_c(lb, lb_feat, ulb_feat, ulb_texts, lb_ids, ulb_ids):
    from sklearn.model_selection import train_test_split
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    K = 32
    y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy()
    # global feature scaler is fit per outer fold on its 320 train; prototypes use that scaler
    all_oof = {k: {"Y": [], "P": [], "ids": []} for k in ["C0", "C1", "C2", "C3", "C4", "C1u"]}
    fold_info = []
    for fold in range(5):
        man = json.loads((ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
        hold = set(man["fold_ids"][str(fold)])
        tr_ids = [i for i in lb["id"] if i not in hold]
        tr_idx = np.array([np.where(lb_ids == i)[0][0] for i in tr_ids])
        itr, iva = _split_320_80(tr_ids, y[tr_idx], 20261111 + fold)
        tr_idx_all = tr_idx
        tr_idx = tr_idx_all[itr]; va_idx = tr_idx_all[iva]
        ytr, yva = y[tr_idx], y[va_idx]
        ztr_raw, zva_raw = lb_feat[tr_idx], lb_feat[va_idx]
        scaler = StandardScaler().fit(ztr_raw)
        ztr, zva = scaler.transform(ztr_raw), scaler.transform(zva_raw)
        zulb = scaler.transform(ulb_feat)
        # C0 base
        base, alpha0 = _fit_base(ztr, ytr, zva, alphas)
        P0 = base.predict(zva)
        # C1 unlabeled prototypes
        km = KMeans(n_clusters=K, n_init=10, random_state=20261111).fit(zulb)
        protos = km.cluster_centers_
        sigma = float(np.median(pairwise_distances(protos)))
        atr, ava = _rbf(ztr, protos, sigma), _rbf(zva, protos, sigma)
        C = {}
        for name, extra_tr, extra_va in (("C1", atr, ava),):
            rtr = ytr - base.predict(ztr)
            rm, ar, sc1 = _fit_res(extra_tr, rtr, extra_va, yva - base.predict(zva), alphas)
            C[name] = base.predict(zva) + rm.predict(sc1.transform(extra_va))
        # C2 labeled prototypes
        km2 = KMeans(n_clusters=K, n_init=10, random_state=20261112).fit(ztr)
        p2 = km2.cluster_centers_; s2 = float(np.median(pairwise_distances(p2)))
        atr2, ava2 = _rbf(ztr, p2, s2), _rbf(zva, p2, s2)
        rm2, _, sc2 = _fit_res(atr2, ytr - base.predict(ztr), ava2, yva - base.predict(zva), alphas)
        C["C2"] = base.predict(zva) + rm2.predict(sc2.transform(ava2))
        # C3 random prototypes from unlabeled (fixed random subset)
        rng = np.random.default_rng(20261113 + fold)
        ridx = rng.choice(len(zulb), K, replace=False)
        p3 = zulb[ridx]; s3 = float(np.median(pairwise_distances(p3)))
        atr3, ava3 = _rbf(ztr, p3, s3), _rbf(zva, p3, s3)
        rm3, _, sc3 = _fit_res(atr3, ytr - base.predict(ztr), ava3, yva - base.predict(zva), alphas)
        C["C3"] = base.predict(zva) + rm3.predict(sc3.transform(ava3))
        # C4 parameter-matched random Fourier features
        rng = np.random.default_rng(20261114 + fold)
        D = pairwise_distances(ztr)
        sig = float(np.median(D[np.triu_indices(len(ztr), 1)]))
        W = rng.normal(0, 1.0 / (sig + 1e-12), size=(ztr.shape[1], K))
        b = rng.uniform(0, 2 * math.pi, size=K)
        ftr = np.cos(ztr @ W + b); fva = np.cos(zva @ W + b)
        rm4, _, sc4 = _fit_res(ftr, ytr - base.predict(ztr), fva, yva - base.predict(zva), alphas)
        C["C4"] = base.predict(zva) + rm4.predict(sc4.transform(fva))
        # C1u: KMeans on unique texts only (dedup impact), same 320 scaler
        uniq_texts = sorted(set(map(str, ulb_texts)))
        text_to_idx = {}
        for i, t in enumerate(ulb_texts):
            text_to_idx.setdefault(str(t), i)
        uniq_rows = np.array([text_to_idx[t] for t in uniq_texts])
        kmu = KMeans(n_clusters=K, n_init=10, random_state=20261115).fit(zulb[uniq_rows])
        pu = kmu.cluster_centers_; su = float(np.median(pairwise_distances(pu)))
        atru, avau = _rbf(ztr, pu, su), _rbf(zva, pu, su)
        rmu, _, scu = _fit_res(atru, ytr - base.predict(ztr), avau, yva - base.predict(zva), alphas)
        C["C1u"] = base.predict(zva) + rmu.predict(scu.transform(avau))
        for name, P in [("C0", P0), *C.items()]:
            all_oof[name]["Y"].append(yva); all_oof[name]["P"].append(P)
            all_oof[name]["ids"].extend([str(lb_ids[i]) for i in va_idx])
        fold_info.append({"fold": fold, "n_train": len(tr_idx), "n_val": len(va_idx),
                          "alpha_base": alpha0, "sigma": sigma,
                          "cluster_max_share": float(np.bincount(km.labels_).max() / len(km.labels_)),
                          "cluster_entropy": float(-(np.bincount(km.labels_) / len(km.labels_) *
                                                     np.log(np.bincount(km.labels_) / len(km.labels_) + 1e-12)).sum())})
    res = {"per_arm": {}, "paired": {}, "folds": fold_info}
    for name, d in all_oof.items():
        Y = np.concatenate(d["Y"]); P = np.concatenate(d["P"])
        res["per_arm"][name] = metrics(Y, P)
    Yall = np.concatenate(all_oof["C0"]["Y"])
    for name in ["C1", "C2", "C3", "C4", "C1u"]:
        res["paired"][f"{name}_minus_C0"] = bootstrap_delta(Yall, np.concatenate(all_oof[name]["P"]),
                                                             np.concatenate(all_oof["C0"]["P"]))
    for name in ["C2", "C3", "C4", "C1u"]:
        res["paired"][f"C1_minus_{name}"] = bootstrap_delta(Yall, np.concatenate(all_oof["C1"]["P"]),
                                                             np.concatenate(all_oof[name]["P"]))
    # tail analysis for C0/C1 on percentile bins of true labels
    res["tails"] = {}
    for name in ["C0", "C1", "C2", "C3", "C4"]:
        P = np.concatenate(all_oof[name]["P"]); Y = np.concatenate(all_oof[name]["Y"])
        res["tails"][name] = {}
        for d, di in zip(DIMS, range(3)):
            q = pd.qcut(Y[:, di], 3, labels=False, duplicates="drop")
            res["tails"][name][d] = [
                {"bin": int(k), "n": int((q == k).sum()),
                 "mae": float(np.abs(P[q == k, di] - Y[q == k, di]).mean() * 4),
                 "bias": float((P[q == k, di] - Y[q == k, di]).mean() * 4)}
                for k in np.unique(q)]
    return res


def b2_finetuned_geometry(lb):
    """The 0.946 claim was computed on the B2 fine-tuned encoder, not frozen UVR."""
    import sys
    sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
    from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).eval()
    ck = torch.load(ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth",
                    map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    texts = [str(t) for t in lb["text"]]
    feats = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=128,
                    return_tensors="pt")
            h = model.encoder(**b, return_dict=True).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            feats.append(((h * m).sum(1) / m.sum(1).clamp_min(1)).float().numpy())
    F = np.concatenate(feats)
    Y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy()
    def pc(X):
        Df = pairwise_distances(X); Dy = pairwise_distances(Y)
        iu = np.triu_indices(len(X), 1)
        return {"pearson": float(np.corrcoef(Df[iu], Dy[iu])[0, 1]),
                "spearman": float(pd.Series(Df[iu]).corr(pd.Series(Dy[iu]), method="spearman"))}
    return {"checkpoint": "comp2/outputs/simcse_e0/seed0_fold0/base.pth",
            "raw": pc(F), "l2": pc(F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)),
            "note": "B2 encoder was fine-tuned on 400 labeled examples; this is not label-free UVR geometry"}


def main():
    t0 = time.time()
    lb, corpus_ids, corpus = load_pool()
    lb_ids, lb_texts, lb_feat, ulb_ids, ulb_texts, ulb_feat = extract_features(lb, corpus_ids, corpus)
    result = {"meta": {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "gpu": False, "uvr_sha256": sha(UVR / "model.safetensors"),
                       "uvr_config_sha256": sha(UVR / "config.json")}}
    result["task_a"] = task_a()
    result["task_b"] = task_b(lb, np.array(lb_ids), np.array(lb_feat), np.array(ulb_ids), np.array(ulb_texts))
    result["task_b"]["lb_text_n"] = len(lb_texts)
    result["task_b"]["ulb_n"] = len(ulb_ids)
    result["task_b"]["ulb_unique_texts"] = len(set(map(str, ulb_texts)))
    result["task_b"]["ulb_duplicate_texts"] = len(ulb_texts) - len(set(map(str, ulb_texts)))
    result["task_b"]["b2_finetuned"] = b2_finetuned_geometry(lb)
    result["task_c"] = task_c(lb, np.array(lb_feat), np.array(ulb_feat), list(ulb_texts), np.array(lb_ids), np.array(ulb_ids))
    result["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("WROTE", OUT, "elapsed", result["elapsed_sec"])


if __name__ == "__main__":
    main()
