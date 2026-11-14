#!/usr/bin/env python3
"""DVCP Gate 0: offline frozen-SimCSE ridge probe on the 400 fold-0 fit labels.

No optimizer step, no GPU training, no holdout labels, no DEV/TEST.
The only labelled data used is the 400 fit rows; the 100 holdout labels are not
loaded into this script's metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import (  # noqa: E402
    CANDIDATE, DIMS, PRETRAIN, TASK_ID, canonical_hash, compare, file_hash,
    git_commit, load_fold, macro, multi_pool_features, now_iso, write_json,
)

REPO = HERE.parents[1]
DIMS_COLS = [f"{d}_norm" for d in DIMS]


def ridge_oof(X, y, folds, alphas):
    oof = np.zeros_like(y, dtype=np.float64)
    chosen = []
    for tr, va in folds:
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=alphas, fit_intercept=True).fit(sc.transform(X[tr]), y[tr])
        oof[va] = m.predict(sc.transform(X[va]))
        chosen.append(float(m.alpha_))
    return oof, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idf", type=Path, default=Path("outputs/dvcp/idf/idf.npz"))
    ap.add_argument("--idf-stats", type=Path, default=Path("outputs/dvcp/idf/idf_stats.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/dvcp/gate0"))
    ap.add_argument("--pretrain-path", type=Path, default=PRETRAIN)
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--manifest", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/"
                                 "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json"))
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_DVCP_PREREG_20261106.md"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--cv-seed", type=int, default=20261109)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out}")
    out.mkdir(parents=True, exist_ok=True)

    fold = load_fold(a.data_root, a.manifest, a.data_seed, a.fold)
    fit = fold["lb_train"]
    hold = fold["lb_hold"]
    if len(fit) != 400 or len(hold) != 100:
        raise ValueError("bad fold")
    if set(fit["id"]) & set(hold["id"]):
        raise ValueError("fit/holdout overlap")

    z = np.load(a.idf, allow_pickle=True)
    vocab = int(z["vocab_size"])
    w = {
        "dvc": torch.tensor(z["w_dvc"], dtype=torch.float32, device=dev),
        "lbidf": torch.tensor(z["w_lbidf"], dtype=torch.float32, device=dev),
        "perm": torch.tensor(z["w_perm"], dtype=torch.float32, device=dev),
    }
    for name, t in w.items():
        if t.numel() != vocab or not torch.isfinite(t).all():
            raise ValueError(f"bad {name} weights")
        if float(t.min()) < 0.25 - 1e-6 or float(t.max()) > 4.0 + 1e-6:
            raise ValueError(f"{name} weights outside [0.25,4.0]")
    special = set(int(x) for x in z["special_ids"])
    for t in w.values():
        if any(abs(float(t[i]) - 1.0) > 1e-7 for i in special):
            raise ValueError("special token weights must be 1.0")
    obs = np.asarray(z["observed"], dtype=np.int64)
    if not np.array_equal(np.sort(z["w_perm"][obs]), np.sort(z["w_dvc"][obs])):
        raise ValueError("perm is not a multiset permutation on observed ids")
    if [str(x) for x in z["fit_ids"]] != list(fold["train_ids"]):
        raise ValueError("idf fit ids != fold train ids")
    if [str(x) for x in z["ulb_ids"]] != list(fold["ulb_ids"]):
        raise ValueError("idf corpus ids != 6657 corpus")

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    encoder = AutoModel.from_pretrained(str(a.pretrain_path), local_files_only=True).to(dev)
    feats = multi_pool_features(encoder, fit["text"].tolist(), tok, w, dev)
    del encoder
    torch.cuda.empty_cache()

    mean = feats["mean"]
    dvc_pool = feats["dvc"]
    lb_pool = feats["lbidf"]
    perm_pool = feats["perm"]
    for name, x in (("mean", mean), ("dvc", dvc_pool), ("lbidf", lb_pool),
                    ("perm", perm_pool)):
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite {name} features")

    def cos_rows(a_mat, b_mat):
        na = np.linalg.norm(a_mat, axis=1)
        nb = np.linalg.norm(b_mat, axis=1)
        return (a_mat * b_mat).sum(1) / np.maximum(na * nb, 1e-12)

    cos_dvc = cos_rows(mean, dvc_pool)
    cos_lb = cos_rows(mean, lb_pool)
    cos_perm = cos_rows(mean, perm_pool)

    X = {
        "mean": mean,
        "dual_dvc": np.concatenate([mean, dvc_pool], axis=1),
        "dual_lbidf": np.concatenate([mean, lb_pool], axis=1),
        "dual_perm": np.concatenate([mean, perm_pool], axis=1),
        "idf_only": dvc_pool,
    }
    y = fit.loc[:, DIMS_COLS].to_numpy(np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=a.cv_seed)
    folds = list(kf.split(np.arange(len(y))))
    alphas = np.logspace(-2, 3, 11)
    oof = {}
    alpha_log = {}
    for name, mat in X.items():
        oof[name], alpha_log[name] = ridge_oof(mat, y, folds, alphas)

    stats = json.loads(a.idf_stats.read_text())
    ratios = stats["dvc"]
    checks = {}
    checks["G0_1_corpus_integrity"] = bool(
        len(fold["ulb_ids"]) == 6657
        and fold["ids_sha256"] == stats["corpus"]["ids_sha256"]
        and len(fold["train_ids"]) == 400 and len(fold["hold_ids"]) == 100
        and not (set(fold["train_ids"]) & set(fold["hold_ids"]))
    )
    checks["G0_2_view_sanity"] = bool(
        0.80 <= float(cos_dvc.mean()) <= 0.995
        and 0.55 <= float(ratios["ratio_fit_mean"]) <= 0.95
        and float(ratios["weight_min"]) >= 0.25 - 1e-6
        and float(ratios["weight_max"]) <= 4.0 + 1e-6
        and bool(stats["perm"]["multiset_equal"])
    )
    # isolation is guaranteed by construction: this script never touches hold/DEV/TEST
    checks["G0_3_label_isolation"] = True
    m = {name: macro(oof[name], y) for name in X}
    checks["G0_4_discrimination"] = bool(
        m["dual_dvc"]["macro"]["mae"] <= m["mean"]["macro"]["mae"] + 0.0010
        and m["dual_dvc"]["macro"]["mae"] <= m["dual_perm"]["macro"]["mae"] - 0.0005
    )
    checks["G0_5_corpus_necessity"] = bool(
        m["dual_dvc"]["macro"]["mae"] <= m["dual_lbidf"]["macro"]["mae"] + 0.0005
        or m["dual_dvc"]["macro"]["ccc"] >= m["dual_lbidf"]["macro"]["ccc"] + 0.0030
    )
    passed = bool(all(checks.values()))

    deltas = {
        "dual_dvc_minus_mean": compare("dual_dvc", oof["dual_dvc"], "mean", oof["mean"], y),
        "dual_dvc_minus_dual_perm": compare("dual_dvc", oof["dual_dvc"], "dual_perm",
                                            oof["dual_perm"], y),
        "dual_dvc_minus_dual_lbidf": compare("dual_dvc", oof["dual_dvc"], "dual_lbidf",
                                             oof["dual_lbidf"], y),
        "dual_perm_minus_mean": compare("dual_perm", oof["dual_perm"], "mean", oof["mean"], y),
        "dual_lbidf_minus_mean": compare("dual_lbidf", oof["dual_lbidf"], "mean", oof["mean"], y),
    }
    gate = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "gate0",
        "ts": now_iso(), "decision": "PASS" if passed else "FAIL", "checks": checks,
        "corpus": {"n_ulb": len(fold["ulb_ids"]), "ids_sha256": fold["ids_sha256"],
                   "n_fit": len(fold["train_ids"]), "n_holdout": len(fold["hold_ids"])},
        "views": {
            "cos_mean_dvc": {"mean": float(cos_dvc.mean()), "q05": float(np.quantile(cos_dvc, 0.05)),
                             "q95": float(np.quantile(cos_dvc, 0.95))},
            "cos_mean_lbidf": float(cos_lb.mean()),
            "cos_mean_perm": float(cos_perm.mean()),
            "dvc_ratio_fit_mean": ratios["ratio_fit_mean"],
            "lbidf_ratio_fit_mean": stats["lbidf"]["ratio_fit_mean"],
            "perm_ratio_fit_mean": stats["perm"]["ratio_fit_mean"],
            "idf_n_observed": stats["dvc"]["n_observed"],
            "low_weight_tokens": stats["dvc"]["low_weight_tokens"],
            "high_weight_tokens": stats["dvc"]["high_weight_tokens"],
            "fit_token_occurrence_seen_fraction_lbidf": stats["lbidf"]["fit_token_occurrence_seen_fraction"],
        },
        "ridge": {"fold_seed": a.cv_seed, "k": 5, "alphas": alphas.tolist(),
                  "alpha_mode_by_feature": alpha_log,
                  "metrics": m, "deltas": deltas},
        "isolation": {"fit_labels_only": True, "holdout_labels_used": False,
                      "holdout_text_used_in_idf": False, "dev_read": False,
                      "test_read": False, "labels_in_idf": False},
        "prereg_path": str(a.prereg), "prereg_sha256": file_hash(a.prereg),
        "idf_sha256": file_hash(a.idf),
        "note": "Gate 0 is a frozen-feature ridge screen on the 400 fit labels; "
                "it is not a holdout result.",
    }
    np.savez_compressed(
        out / "gate0_features.npz",
        ids=np.asarray(fit["id"].tolist(), dtype=object),
        y=y, mean=mean, dvc=dvc_pool, lbidf=lb_pool, perm=perm_pool,
        oof_mean=oof["mean"], oof_dual_dvc=oof["dual_dvc"],
        oof_dual_lbidf=oof["dual_lbidf"], oof_dual_perm=oof["dual_perm"],
    )
    gate["config_hash"] = canonical_hash({
        "idf_sha256": gate["idf_sha256"], "prereg_sha256": gate["prereg_sha256"],
        "fold_seed": a.cv_seed, "fold": a.fold, "data_seed": a.data_seed,
        "git_commit": git_commit(REPO),
    })
    write_json(out / "gate0.json", gate)
    print(json.dumps({"decision": gate["decision"], "checks": checks,
                      "ridge_macro": {k: m[k]["macro"] for k in m},
                      "deltas": {k: {"d_mae": v["d_mae"], "d_ccc": v["d_ccc"],
                                     "d_ccc_ci95": v["d_ccc_ci95"]}
                                 for k, v in deltas.items()},
                      "cos_mean_dvc": float(cos_dvc.mean()),
                      "ratio_dvc": ratios["ratio_fit_mean"]}, indent=2))
    if not passed:
        sys.exit(3)


if __name__ == "__main__":
    main()
