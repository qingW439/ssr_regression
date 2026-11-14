#!/usr/bin/env python3
"""Build the frozen DVCP IDF weight tables from text only.

Reads:
  * lb500_s0/train_lb.parquet  -- id/text of the 500 TRAIN sentences (VAD columns unused)
  * lb500_s{0,1,2}/train_ulb.parquet -- id/text only
  * outputs/p0/fold_manifest.json -- fold-0 holdout ids
  * pretrained/roberta-base-simcse tokenizer

Writes idf.npz and idf_stats.json.  No optimizer step, no encoder forward pass.
No DEV/TEST, no holdout text, no VAD labels are read.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import (  # noqa: E402
    CANDIDATE, DATA_ROOT, MANIFEST, PRETRAIN, TASK_ID, canonical_hash, file_hash,
    git_commit, load_corpus, load_fold, now_iso, write_json,
)

REPO = HERE.parents[1]
EXPECTED_IDS_SHA = "b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05"


def iter_token_ids(texts, tok, max_length=128, bs=256):
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), truncation=True, max_length=max_length,
                  padding=False, add_special_tokens=True)
        for ids in enc["input_ids"]:
            yield ids


def build_weights(texts, tok, max_length=128):
    vocab = len(tok)
    special = set(int(x) for x in tok.all_special_ids)
    df = np.zeros(vocab, dtype=np.int64)
    occ = np.zeros(vocab, dtype=np.int64)
    for ids in iter_token_ids(texts, tok, max_length=max_length):
        for t in set(ids):
            if t not in special:
                df[t] += 1
        for t in ids:
            if t not in special:
                occ[t] += 1
    observed = np.flatnonzero(df > 0)
    idf = np.ones(vocab, dtype=np.float64)
    idf[observed] = np.log((len(texts) + 1.0) / (df[observed] + 1.0)) + 1.0
    m = float((idf[observed] * occ[observed]).sum() / occ[observed].sum())
    w = np.ones(vocab, dtype=np.float64)
    w[observed] = np.clip(idf[observed] / m, 0.25, 4.0)
    return {
        "vocab_size": vocab, "special_ids": sorted(special),
        "df": df, "occ": occ, "observed": observed, "idf_raw": idf,
        "occurrence_mean": m, "weights": w,
    }


def occurrence_ratio(texts, tok, weights, max_length=128):
    vals = []
    for ids in iter_token_ids(texts, tok, max_length=max_length):
        arr = np.asarray(ids, dtype=np.int64)
        special = np.isin(arr, tok.all_special_ids)
        keep = ~special
        if not keep.any():
            continue
        vals.append(float(weights[arr[keep]].sum() / keep.sum()))
    return np.asarray(vals, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pretrain-path", type=Path, default=PRETRAIN)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/dvcp/idf"))
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_DVCP_PREREG_20261106.md"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--perm-seed", type=int, default=20261109)
    a = ap.parse_args()

    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out}")
    out.mkdir(parents=True, exist_ok=True)

    fold = load_fold(a.data_root, a.manifest, a.data_seed, a.fold)
    train_ids = fold["train_ids"]
    hold_ids = fold["hold_ids"]
    fit_ids = train_ids
    fit_text = fold["lb_train"]["text"].tolist()
    if len(fit_ids) != 400:
        raise ValueError("fit must be 400")
    ulb_ids, ulb_text, ids_sha, _ = load_corpus(a.data_root)
    if ids_sha != EXPECTED_IDS_SHA:
        raise ValueError("corpus hash mismatch")

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    spec = build_weights(ulb_text, tok, a.max_length)
    lb_spec = build_weights(fit_text, tok, a.max_length)
    vocab = spec["vocab_size"]
    if lb_spec["vocab_size"] != vocab:
        raise ValueError("tokenizer vocabulary mismatch")

    w_ulb = spec["weights"]
    w_lb = lb_spec["weights"]
    observed = spec["observed"]
    rng = np.random.default_rng(a.perm_seed)
    perm_vals = w_ulb[observed].copy()
    rng.shuffle(perm_vals)
    w_perm = np.ones(vocab, dtype=np.float64)
    w_perm[observed] = perm_vals
    if not np.array_equal(np.sort(w_perm[observed]), np.sort(w_ulb[observed])):
        raise ValueError("perm is not a multiset permutation")

    # ---- view sanity on the 400 fit sentences (text only) ----
    ratio_ulb = occurrence_ratio(fit_text, tok, w_ulb, a.max_length)
    ratio_lb = occurrence_ratio(fit_text, tok, w_lb, a.max_length)
    ratio_perm = occurrence_ratio(fit_text, tok, w_perm, a.max_length)
    ratio_corpus = occurrence_ratio(ulb_text, tok, w_ulb, a.max_length)
    fit_occ_total = 0
    fit_occ_seen = 0
    for ids in iter_token_ids(fit_text, tok, a.max_length):
        arr = np.asarray(ids, dtype=np.int64)
        keep = ~np.isin(arr, tok.all_special_ids)
        fit_occ_total += int(keep.sum())
        fit_occ_seen += int((lb_spec["df"][arr[keep]] > 0).sum())
    lb_seen_fraction = fit_occ_seen / max(fit_occ_total, 1)

    # descriptive token examples (no affect lexicon is used)
    inv = {int(v): k for k, v in tok.get_vocab().items()}
    order = np.argsort(w_ulb[observed])
    low_ids = observed[order[:15]]
    high_ids = observed[order[-15:]]
    stats = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "idf_build",
        "ts": now_iso(),
        "corpus": {"n_ulb": len(ulb_ids), "ids_sha256": ids_sha,
                   "n_fit": len(fit_ids), "n_holdout": len(hold_ids)},
        "tokenizer": {"path": str(a.pretrain_path), "vocab_size": vocab,
                      "max_length": a.max_length,
                      "special_ids": spec["special_ids"]},
        "dvc": {
            "n_observed": int(len(observed)),
            "df_min": int(spec["df"][observed].min()),
            "df_max": int(spec["df"][observed].max()),
            "occurrence_mean": spec["occurrence_mean"],
            "weight_mean_occ": float((w_ulb * spec["occ"]).sum() / spec["occ"].sum()),
            "weight_min": float(w_ulb.min()), "weight_max": float(w_ulb.max()),
            "weight_q05": float(np.quantile(w_ulb[observed], 0.05)),
            "weight_q50": float(np.quantile(w_ulb[observed], 0.50)),
            "weight_q95": float(np.quantile(w_ulb[observed], 0.95)),
            "ratio_fit_mean": float(ratio_ulb.mean()),
            "ratio_fit_q05": float(np.quantile(ratio_ulb, 0.05)),
            "ratio_fit_q95": float(np.quantile(ratio_ulb, 0.95)),
            "ratio_corpus_mean": float(ratio_corpus.mean()),
            "low_weight_tokens": [inv[int(i)] for i in low_ids],
            "high_weight_tokens": [inv[int(i)] for i in high_ids],
        },
        "lbidf": {
            "n_observed": int(len(lb_spec["observed"])),
            "occurrence_mean": lb_spec["occurrence_mean"],
            "weight_min": float(w_lb.min()), "weight_max": float(w_lb.max()),
            "ratio_fit_mean": float(ratio_lb.mean()),
            "fit_token_occurrence_seen_fraction": float(lb_seen_fraction),
            "unused_var_note": "all weights finite; unobserved tokens are neutral 1.0",
        },
        "perm": {
            "seed": a.perm_seed,
            "multiset_equal": True,
            "ratio_fit_mean": float(ratio_perm.mean()),
            "weight_mean_occ": float((w_perm * spec["occ"]).sum() / spec["occ"].sum()),
        },
        "isolation": {
            "labels_read": False, "holdout_text_read": False,
            "dev_read": False, "test_read": False,
            "note": "only id/text of train_lb and train_ulb were read; no VAD column",
        },
    }
    np.savez_compressed(
        out / "idf.npz",
        vocab_size=np.array(vocab),
        w_dvc=w_ulb.astype(np.float32),
        w_lbidf=w_lb.astype(np.float32),
        w_perm=w_perm.astype(np.float32),
        observed=observed.astype(np.int64),
        df=spec["df"].astype(np.int64),
        occ=spec["occ"].astype(np.int64),
        df_lb=lb_spec["df"].astype(np.int64),
        occ_lb=lb_spec["occ"].astype(np.int64),
        special_ids=np.asarray(spec["special_ids"], dtype=np.int64),
        fit_ids=np.asarray(fit_ids, dtype=object),
        ulb_ids=np.asarray(ulb_ids, dtype=object),
        ids_sha256=np.array(ids_sha),
    )
    write_json(out / "idf_stats.json", stats)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "out_dir": str(out),
        "ts": now_iso(),
        "git_commit": git_commit(REPO),
        "prereg_sha256": file_hash(a.prereg),
        "ids_sha256": ids_sha,
        "data_file_sha256": {
            "train_lb": file_hash(a.data_root / "lb500_s0" / "train_lb.parquet"),
            "train_ulb_s0": file_hash(a.data_root / "lb500_s0" / "train_ulb.parquet"),
            "tokenizer_json": file_hash(a.pretrain_path / "tokenizer.json"),
            "vocab_json": file_hash(a.pretrain_path / "vocab.json"),
        },
        "idf_npz_sha256": file_hash(out / "idf.npz"),
        "stats_sha256": file_hash(out / "idf_stats.json"),
    }
    config["config_hash"] = canonical_hash(config)
    write_json(out / "run_config.json", config)
    print(f"built IDF: dvc_ratio={ratio_ulb.mean():.4f} lbidf_ratio={ratio_lb.mean():.4f} "
          f"corpus_n={len(ulb_ids)} observed={len(observed)}")
    print(f"perm multiset equal; fit seen fraction={lb_seen_fraction:.4f}")
    print(f"DONE {out}")


if __name__ == "__main__":
    main()
