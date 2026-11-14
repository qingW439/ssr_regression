#!/usr/bin/env python3
"""Offline gate for VAD-conditioned contrastive negative correction (VCC).

No training, no dev, no test. Encodes the fixed 6657-text unlabeled corpus and the
500 labeled TRAIN items with the frozen UVR-SimCSE encoder, fits a TRAIN-only
Bayesian ridge teacher per OOF fold, and asks three pre-registered questions:

G1 false-negative prevalence: do UVR-SimCSE's hardest in-batch negatives include
   many pairs that are genuinely close in VAD?
G2 reliability: can the TRAIN-only posterior identify those close pairs out of fold?
G3 selectivity: does the resulting weight separate true neighbours from non-neighbours
   strongly enough to reallocate negative mass without suppressing most negatives?

The gate is diagnostic only; no model is trained or selected.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

REPO = Path(os.environ.get("VCC_REPO",
                           str(Path(__file__).resolve().parents[2]))).resolve()
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa: E402

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
RAW_FEATURES = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
                    "outputs/audit_e0/features_raw_pool.npz")
OUT = REPO / "outputs/audit_e0"
DIMS = ("V", "A", "D")
EPS = 0.10  # normalized VAD units; 0.4 on the original 1-5 scale
LAMS = (0.01, 0.1, 1.0, 10.0, 100.0)


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


@torch.inference_mode()
def encode(texts, model_name, device, max_len=128, bs=64):
    tok = AutoTokenizer.from_pretrained(str(model_name), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(model_name), local_files_only=True).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items()}
        out.append(pool(model(**b, return_dict=True).last_hidden_state,
                        b["attention_mask"]).float().cpu().numpy())
    return np.concatenate(out, 0)


def corpus_and_labels():
    texts, sets = {}, []
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"]))
        texts.update(dict(zip(u["id"], u["text"])))
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def load_features(device, force=False):
    cache = OUT / "vcc_gate_features.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    print("loading corpus and labels", flush=True)
    corpus_ids, corpus_texts = corpus_and_labels()
    lbs = [read_gold(DATA / f"lb500_s{s}" / "train_lb.parquet", expected_n=500) for s in (0, 1, 2)]
    all_ids, all_texts, seen = [], [], set()
    for lb in lbs:
        for i, t in zip(lb["id"], lb["text"]):
            if i not in seen:
                seen.add(i); all_ids.append(i); all_texts.append(t)
    print(f"loading raw features for {len(all_ids)} labeled ids from {RAW_FEATURES}", flush=True)
    z = np.load(RAW_FEATURES, allow_pickle=True)
    order = list(z["order"])
    ftr = z["Ftr"]
    print(f"raw feature array shape {ftr.shape}", flush=True)
    order_map = {k: j for j, k in enumerate(order)}
    raw_map = {i: ftr[order_map[i]] for i in all_ids if i in order_map}
    missing = [i for i in all_ids if i not in raw_map]
    if missing:
        raise RuntimeError(f"raw features missing {len(missing)} ids")
    print(f"encoding simcse: {len(corpus_texts)} unlabeled + {len(all_texts)} labeled", flush=True)
    fsim = encode(corpus_texts + all_texts, SIMCSE, device)
    raw = np.stack([raw_map[i] for i in all_ids]).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, corpus_ids=np.array(corpus_ids, dtype=object),
                        corpus_texts=np.array(corpus_texts, dtype=object),
                        corpus_simcse=fsim[:len(corpus_texts)],
                        labeled_ids=np.array(all_ids, dtype=object),
                        labeled_simcse=fsim[len(corpus_texts):],
                        labeled_raw=raw)
    print("WROTE", cache, flush=True)
    return {k: v for k, v in np.load(cache, allow_pickle=True).items()}


def ridge_fit(X, y, lam):
    mu = X.mean(0, keepdims=True); ym = float(y.mean())
    Xc = X - mu
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    inv = np.linalg.inv(A)
    w = inv @ (Xc.T @ (y - ym))
    return {"mu": mu, "ym": ym, "Xc": Xc, "A": A, "inv": inv, "w": w}


def ridge_pred_var(X, p):
    Xc = X - p["mu"]
    pred = Xc @ p["w"] + p["ym"]
    q = np.einsum("ij,jk,ik->i", Xc, p["inv"], Xc, optimize=True)
    return pred, q


def ridge_train_stats(X, y, p):
    pred, _ = ridge_pred_var(X, p)
    r = y - pred
    df = float(np.einsum("ij,jk,ik->", p["Xc"], p["inv"], p["Xc"], optimize=True))
    dof = max(len(y) - df, 5.0)
    sigma2 = float(np.sum(r * r) / dof)
    return sigma2, pred


def kfold(n, k=5, seed=0):
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    return [idx[i::k] for i in range(k)]


def choose_lambda(X, y, seed):
    folds = kfold(len(y), 5, seed)
    best, best_lam = float("inf"), LAMS[0]
    for lam in LAMS:
        err = []
        for f in folds:
            tr = np.setdiff1d(np.arange(len(y)), f)
            p = ridge_fit(X[tr], y[tr], lam)
            pr, _ = ridge_pred_var(X[f], p)
            err.append(float(np.mean((pr - y[f]) ** 2)))
        m = float(np.mean(err))
        if m < best:
            best, best_lam = m, lam
    return best_lam, best


def teacher_fold(Xtr, ytr, Xho, Xul, seed):
    lam, cv = choose_lambda(Xtr, ytr, seed)
    p = ridge_fit(Xtr, ytr, lam)
    sigma2, _ = ridge_train_stats(Xtr, ytr, p)
    folds = kfold(len(ytr), 5, seed)
    cal = {d: [] for d in range(ytr.shape[1])}
    for f in folds:
        tr = np.setdiff1d(np.arange(len(ytr)), f)
        pp = ridge_fit(Xtr[tr], ytr[tr], lam)
        s2, _ = ridge_train_stats(Xtr[tr], ytr[tr], pp)
        pr, q = ridge_pred_var(Xtr[f], pp)
        for d in range(ytr.shape[1]):
            v = s2 * (1.0 + q)
            cal[d].append((ytr[f, d] - pr[:, d]) ** 2 / np.clip(v, 1e-8, None))
    c = np.array([float(np.clip(np.mean(np.concatenate(cal[d])), 0.05, 200.0))
                  for d in range(ytr.shape[1])])
    mu_ho, q_ho = ridge_pred_var(Xho, p)
    mu_ul, q_ul = ridge_pred_var(Xul, p)
    var_ho = c * sigma2 * (1.0 + q_ho)[:, None]
    var_ul = c * sigma2 * (1.0 + q_ul)[:, None]
    return {"lam": float(lam), "cv_mse": float(cv), "sigma2": sigma2, "cal": c.tolist(),
            "mu_ho": mu_ho, "var_ho": var_ho, "mu_ul": mu_ul, "var_ul": var_ul}


def pair_pi(mu, var):
    dmu = np.abs(mu[:, None, :] - mu[None, :, :])
    sv = np.sqrt(np.clip(var[:, None, :] + var[None, :, :], 1e-8, None))
    return norm.cdf((EPS - dmu) / sv)


def geometry(feat, y, name):
    f = feat / np.clip(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8, None)
    sim = f @ f.T
    iu = np.triu_indices(len(y), 1)
    s = sim[iu]
    vd = np.abs(y[iu[0]] - y[iu[1]]).mean(1)
    close = vd <= EPS
    order = np.argsort(-s)
    top1 = order[:max(1, int(0.01 * len(order)))]
    top10_set = set()
    for i in range(len(y)):
        j = np.argsort(-sim[i]); j = j[j != i][:10]
        for k in j:
            top10_set.add((min(i, int(k)), max(i, int(k))))
    top10_idx = np.array(sorted(top10_set))
    top10_close = np.abs(y[top10_idx[:, 0]] - y[top10_idx[:, 1]]).mean(1) <= EPS
    return {
        "name": name,
        "spearman_sim_vs_negdist": float(spearmanr(s, -vd).statistic),
        "base_rate_close": float(close.mean()),
        "top1pct_close_rate": float(close[top1].mean()),
        "top10_close_rate": float(top10_close.mean()),
        "top10_random_expected": float(close.mean()),
        "top1pct_mean_vad_dist": float(vd[top1].mean()),
        "all_mean_vad_dist": float(vd.mean()),
        "n_pairs": int(len(s)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force-encode", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT / "vcc_gate.json")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    z = load_features(dev, a.force_encode)
    corpus_ids = list(z["corpus_ids"]); lab_ids = list(z["labeled_ids"])
    Fsim_c = z["corpus_simcse"].astype(np.float32)
    Fsim_l = z["labeled_simcse"].astype(np.float32)
    Fraw_l = z["labeled_raw"].astype(np.float32)
    id2l = {k: i for i, k in enumerate(lab_ids)}
    report = {"eps": EPS, "n_corpus": len(corpus_ids), "n_labeled": len(lab_ids),
              "seeds": {}, "geometry": {}}
    lb0 = read_gold(DATA / "lb500_s0" / "train_lb.parquet", expected_n=500)
    sel = [id2l[i] for i in lb0["id"]]
    y0 = lb0.loc[:, list(NORM_COLUMNS)].to_numpy(float)
    report["geometry"]["simcse"] = geometry(Fsim_l[sel], y0, "simcse")
    report["geometry"]["roberta"] = geometry(Fraw_l[sel], y0, "roberta")
    print("GEOMETRY simcse:", json.dumps(report["geometry"]["simcse"], indent=2), flush=True)
    print("GEOMETRY roberta:", json.dumps(report["geometry"]["roberta"], indent=2), flush=True)

    for s in [int(x) for x in a.seeds.split(",")]:
        lb = read_gold(DATA / f"lb500_s{s}" / "train_lb.parquet", expected_n=500)
        y = lb.loc[:, list(NORM_COLUMNS)].to_numpy(float)
        man_path = (REPO.parent / "Semi-Supervised-Regression-avrrc" /
                    f"outputs/{'p0' if s == 0 else f'p0_s{s}'}" / "fold_manifest.json")
        man = json.loads(man_path.read_text())
        Xl = Fsim_l[[id2l[i] for i in lb["id"]]]
        Xu = Fsim_c
        fold_info, pair_scores, pair_labels = [], {d: [] for d in DIMS}, {d: [] for d in DIMS}
        pair_dist = {d: [] for d in DIMS}
        for f in range(5):
            hold = man["fold_ids"][str(f)]
            tr = [i for i in lb["id"] if i not in set(hold)]
            tr_idx = np.array([lb.index[lb["id"] == i][0] for i in tr])
            ho_idx = np.array([lb.index[lb["id"] == i][0] for i in hold])
            t = teacher_fold(Xl[tr_idx], y[tr_idx], Xl[ho_idx], Xu, seed=1000 * s + f)
            fold_info.append({"fold": f, "lam": t["lam"], "cv_mse": t["cv_mse"],
                              "sigma2": t["sigma2"], "cal": t["cal"],
                              "mu_ul_mean": t["mu_ul"].mean(0).tolist(),
                              "var_ul_mean": t["var_ul"].mean(0).tolist()})
            np.savez_compressed(OUT / f"vcc_teacher_seed{s}_fold{f}.npz",
                                mu=t["mu_ul"].astype(np.float32),
                                var=t["var_ul"].astype(np.float32),
                                lam=np.array(t["lam"]), seed=np.array(s), fold=np.array(f))
            pi = pair_pi(t["mu_ho"], t["var_ho"])
            iu = np.triu_indices(len(hold), 1)
            yh = y[ho_idx]
            for d, name in enumerate(DIMS):
                pair_scores[name].append(pi[iu[0], iu[1], d])
                pair_dist[name].append(-np.abs(t["mu_ho"][iu[0], d] - t["mu_ho"][iu[1], d]))
                pair_labels[name].append(
                    (np.abs(yh[iu[0], d] - yh[iu[1], d]) <= EPS).astype(int))
        pair_report = {}
        for d, name in enumerate(DIMS):
            sc = np.concatenate(pair_scores[name]); t = np.concatenate(pair_labels[name])
            ds = np.concatenate(pair_dist[name])
            pair_report[name] = {
                "n_pos": int(t.sum()), "n_pairs": int(len(t)),
                "auroc": float(roc_auc_score(t, sc)) if 0 < t.sum() < len(t) else None,
                "auprc": float(average_precision_score(t, sc)) if 0 < t.sum() < len(t) else None,
                "auroc_dist": float(roc_auc_score(t, ds)) if 0 < t.sum() < len(t) else None,
                "mean_pi_pos": float(sc[t == 1].mean()) if t.sum() else None,
                "mean_pi_neg": float(sc[t == 0].mean()) if (t == 0).sum() else None,
                "mean_w_pos": float((1 - sc[t == 1]).mean()) if t.sum() else None,
                "mean_w_neg": float((1 - sc[t == 0]).mean()) if (t == 0).sum() else None,
            }
        report["seeds"][f"seed{s}"] = {"folds": fold_info, "pairs": pair_report}
        print(f"SEED {s} PAIRS:", json.dumps(pair_report, indent=2), flush=True)

    g1 = report["geometry"]["simcse"]
    g0 = report["geometry"]["roberta"]
    # Random is the wrong null: EmoBank VAD pairs are globally close (base rate ~0.76).
    # The mechanism hypothesis is specifically that SimCSE degrades VAD-neighbour fidelity
    # relative to its own RoBERTa initialisation, creating false-negative repulsion.
    report["gate"] = {
        "G1_false_negative_prevalence": bool(
            g1["top10_close_rate"] <= g0["top10_close_rate"] - 0.05 and
            g1["top1pct_close_rate"] <= 0.95 and
            g1["spearman_sim_vs_negdist"] <= g0["spearman_sim_vs_negdist"] - 0.20)}
    g2_ok = 0
    for s in range(3):
        pr = report["seeds"].get(f"seed{s}", {}).get("pairs", {})
        if all((pr.get(d, {}).get("auroc") or 0) >= 0.80 for d in DIMS):
            g2_ok += 1
    report["gate"]["G2_reliability_auroc_ge_080_3dims"] = bool(g2_ok >= 2)
    g3_ok = 0
    for s in range(3):
        pr = report["seeds"].get(f"seed{s}", {}).get("pairs", {})
        if all((pr.get(d, {}).get("mean_w_pos") or 1) <= 0.50 and
               (pr.get(d, {}).get("mean_w_neg") or 1) >= 0.90 for d in DIMS):
            g3_ok += 1
    report["gate"]["G3_weight_separation"] = bool(g3_ok >= 2)
    report["gate"]["verdict"] = ("PASS" if all(report["gate"].values()) else "STOP")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print("GATE:", json.dumps(report["gate"], indent=2), flush=True)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
